# Economize — Pure-PyTorch Blackwell `FP8` `CUDAGraph` Engine, Sub-5ms Pinned-DMA Expert Hot-Swap & Zero-Copy `GGML` Bridge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B_CUDA-ee4c2c.svg)](requirements.txt)

**Economize** is a compact, zero-bloat systems-ML toolkit extracted from single-GPU inference efficiency and modular adaptation experiments on consumer **NVIDIA Blackwell (`sm_120`, RTX 5060 Ti 16GB)** hardware.

No `transformers`, no `triton`, no `vllm`, and zero marketing fluff—just **5 standalone, pure-Python / PyTorch / `ctypes` modules (~1,400 LOC total)** solving concrete GPU inference, hot-swappable adapter, `llama.cpp` white-box introspection, and hardware energy-accounting problems, accompanied by an honest [empirical negative-results post-mortem](NOTES_NEGATIVE_RESULTS.md).

---

## Core Engineering Modules

| Module | Problem Solved | Measured Performance (RTX 5060 Ti 16GB) |
|---|---|---|
| [`economize/fp8_cudagraph_engine.py`](economize/fp8_cudagraph_engine.py) | Pure-PyTorch Qwen3 engine with native Blackwell `sm_120` `FP8 (e4m3fn)` `torch._scaled_mm` SwiGLU MLPs, automatic tied-`lm_head` deduplication (`-593 MiB`), **Self-Advancing `K=4` Async Burst `CUDAGraph`**, and `M=16`-tile `B=3` parallel trajectory rollout. | **`108.96 tok/s`** (`K=4` burst), **`4.08 GiB`** allocated PyTorch VRAM, **`1.07 J/tok`** (`-25%` vs `BF16`), `100%` bit-exact `K=1 == K=4`. |
| [`economize/pinned_dma_hotswap.py`](economize/pinned_dma_hotswap.py) | `torch.cuda.CUDAGraph` freezes raw VRAM pointers, normally breaking dynamic LoRA/MoE hot-swapping. Pre-binds a fixed-address hot-slot with `FP8` disk/host storage, page-locked (`pin_memory`) non-blocking PCIe DMA streaming, and orthogonal `tanh(null_gate)` zero-perturbation invariance. | **`~4.5–6.9 ms`** PCIe DMA hot-swap (`55.39 MiB` `FP8` 6-layer expert payload), **`0` `CUDAGraph` recaptures**, **`286.85 tok/s`** `B=3` aggregate parallel rollout, `100%` bit-exact base invariance when zero-gated. |
| [`economize/ggml_zero_copy_bridge.py`](economize/ggml_zero_copy_bridge.py) | Pure-Python (`struct`) GGUF v2/v3 header & tensor-offset inspector (zero weight load), closed-form float64-SVD **Orthogonal Procrustes** cross-model subspace alignment, and a Windows x64 40-byte `VirtualAlloc` machine-code fast-filter (`~2 ns/node`) + `__cuda_array_interface__` zero-copy `CUDA0` tensor interceptor for `llama.cpp` (`ggml.dll`). | **`1.39 ms`** header parse on a `27.99 GB` GGUF shard; **`~2 ns/node`** native x64 GGML callback filtering across 6,774+ graph nodes; **`1.0000`** Procrustes cosine alignment (`3.3e-6` orthogonality error). |
| [`economize/nvml_joule_meter.py`](economize/nvml_joule_meter.py) | Cross-platform (Windows `nvml.dll` + Linux `libnvidia-ml.so.1`) zero-dependency `ctypes` 15ms background trapezoidal whole-board GPU energy (Joules) and peak VRAM context manager. | **`15 ms`** sampling resolution, zero third-party packages (`pynvml` not required). |
| [`economize/bytecode_sandbox.py`](economize/bytecode_sandbox.py) | Sub-millisecond AST + filename-filtered (`sys.settrace` counting only `<sandbox_candidate>` frames) 5-input boundary behavioral fingerprinter + `sys.addaudithook` zero-leakage benchmark isolation guard. | **`~0.7 ms/probe`** for 5 boundary probes (never false-timeouts on `collections.deque` / `heapq`), **`1.14 ms`** `while True` loop interception. |

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Host["Pinned Host RAM (pin_memory)"]
        C1["Expert Cartridge A (FP8, 55.4 MiB)"]
        C2["Expert Cartridge B (FP8, 55.4 MiB)"]
        CN["Expert Cartridge N (FP8, ...)"]
    end

    subgraph GPU["Single Consumer GPU (Blackwell sm_120 VRAM)"]
        PF["Eager Split Prefill (Layers 0..15 + 16..27)"]
        SLOT["Fixed-Address Hot-Slot Buffer (0 CUDAGraph Recapture)"]
        CG1["Self-Advancing K=4 Async Burst CUDAGraph (tok_buf / pos_buf / attn_bias in-graph)"]
        CG3["M=16-Tile B=3 Parallel Rollout CUDAGraph"]
        PF --> CG1
        PF --> CG3
        SLOT --> CG1
        SLOT --> CG3
    end

    C1 -. "~4.5 ms Async PCIe DMA" .-> SLOT
    C2 -. "~4.5 ms Async PCIe DMA" .-> SLOT
```

---

## Hardware Notes: Blackwell `sm_120` `torch._scaled_mm` Constraints

Running `torch._scaled_mm` on RTX 50-series (`sm_120`) GPUs inside a `CUDAGraph` with naive dynamic shapes or row-major weights will either fail alignment assertions or degrade throughput. [`economize/fp8_cudagraph_engine.py`](economize/fp8_cudagraph_engine.py) satisfies all four hardware constraints cleanly:

1. **`M` Multiple-of-16 Tile Alignment**: `sm_120` cuBLASLt `FP8` GEMM requires `M % 16 == 0`. For single-token (`M=1`) or parallel (`M=3`) decoding, copying quantized activations into pre-allocated static `[16, K]` `float8_e4m3fn` buffers (`_fp8_pad_in`, `_fp8_pad_mid`) satisfies Tensor-Core alignment with **zero dynamic allocator calls** inside `CUDAGraph`s.
2. **Column-Major Weight Views**: Weight matrix `B` (`[K, N]`) must have stride `(1, K)`—achieved by quantizing `[N, K]` contiguously in `float8_e4m3fn` and storing `.t()`.
3. **Scalar Tensor Scale + `BF16` Per-Channel Post-Scale**: Passing scalar `float32` device tensors for `scale_a` and `scale_b = 1.0` with `out_dtype=torch.bfloat16`, followed by broadcasting `out[:M] * ch_scale_bf16[1, N]`, preserves full per-output-channel quantization accuracy while hitting the fastest cuBLASLt kernel path.
4. **Automatic `BF16` Fallback**: On pre-SM89 GPUs without native `FP8` Tensor Cores, `supports_native_fp8()` automatically falls back to standard `BF16` `F.linear`.

---

## Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Benoai/Economize.git
cd Economize
pip install -r requirements.txt
# Or editable install:
pip install -e .
```

### 2. Benchmark the Pure-PyTorch `FP8` Self-Advancing Burst `CUDAGraph` Engine
Point `--model-dir` (or environment variable `QWEN3_MODEL_DIR`) to any local `Qwen3-1.7B` (or `Qwen3-0.6B / 4B / 8B`) HuggingFace `.safetensors` directory:

```bash
python examples/demo_fp8_engine.py --model-dir /path/to/Qwen3-1.7B
```
Verifies `100%` token-for-token bit-exactness between `burst_k=1` and `burst_k=4` self-advancing `CUDAGraph`s and prints `tok/s`, `TTFT`, `VRAM`, and `NVML Joules/token`.

### 3. Verify Sub-5ms Pinned-DMA Expert Hot-Swapping (`0` `CUDAGraph` Recaptures)
```bash
python examples/demo_hotswap_cartridge.py --model-dir /path/to/Qwen3-1.7B
```
Verifies `100%` bit-exact zero-gate invariance against the unmounted base model, streams two solidified `FP8` expert cartridges across 6 live hot-swaps via page-locked PCIe DMA, runs `M=16`-tile `B=3` parallel rollout, and verifies lossless base restoration upon deactivation.

### 4. Inspect Any GGUF v3 Binary, Test Orthogonal Procrustes & Run the Sub-ms Bytecode Sandbox
```bash
# Self-contained test (synthesizes a spec-compliant GGUF v3 header if --gguf is omitted):
python examples/demo_gguf_and_sandbox.py

# Or inspect any real local .gguf shard in ~1.4 ms without loading weights:
python examples/demo_gguf_and_sandbox.py --gguf /path/to/model.gguf
```

---

## Minimal Python API Examples

### A. `FP8` Burst `CUDAGraph` Inference + NVML Joule Metering
```python
from economize import NVMLJouleMeter, Qwen3FP8Model, SelfAdvancingCUDAGraphEngine

meter = NVMLJouleMeter()
model = Qwen3FP8Model("/path/to/Qwen3-1.7B", device="cuda")
engine = SelfAdvancingCUDAGraphEngine(model, max_seq_len=1024, burst_k=4)
engine.capture_graphs()

prompt_ids = model.format_chat([{"role": "user", "content": "Explain dynamic programming in 3 bullet points."}])
with meter.measure() as span:
    out = engine.generate(prompt_ids, max_new_tokens=160)

print(f"{out['decode_tps']:.1f} tok/s | TTFT {out['ttft_s']*1000:.1f} ms | {span.board_J:.2f} J ({span.peak_vram_MiB} MiB)")
print(out["text"])
```

### B. Sub-5ms Pinned-DMA Cartridge Hot-Swapping Inside Captured `CUDAGraph`s
```python
from economize import HotSwappableExpertCartridge, PinnedDMAHotSwapManager

hot_slot = HotSwappableExpertCartridge("slot0", d_model=model.d_model, device="cuda")
hot_slot.zero_all_gates()
model.mount_cartridges([(hot_slot, 1.0)])
engine.capture_graphs()  # Captured ONCE!

swap_mgr = PinnedDMAHotSwapManager(hot_slot)
swap_mgr.register_cartridge("sql_expert", "/path/to/sql_expert.safetensors")
swap_ms = swap_mgr.hot_swap("sql_expert", gain=0.85)  # Non-blocking PCIe DMA, 0 graph recapture!
```

### C. Sub-Millisecond Filename-Filtered Candidate Code Sandbox
```python
from economize import probe_python_function

res = probe_python_function("""
from collections import deque
def shortest_path(grid: list[list[int]]) -> int:
    return len(grid)
""")
print(res)  # {'syntax_ok': True, 'valid_probes': 5, 'timed_out': False, 'fingerprint': 'OUT5:1|2|3|2|2', ...}
```

---

## Empirical Post-Mortem & Negative Results

Before building test-time multi-branch verifiers or hand-partitioned continual-learning adapters on small models, read **[`NOTES_NEGATIVE_RESULTS.md`](NOTES_NEGATIVE_RESULTS.md)**, where we document:
1. Why adding `B=4` multi-branch "slow thinking" with a learned critic **initially dropped blind accuracy by `-5` points (`26/49 -> 21/49`)** due to a subtle token-length shortcut bias—and how equal-length counterfactual pairs fixed the regression.
2. Why manually partitioning domain cartridges hits a **plasticity–selectivity threshold dilemma (`0.22` cross-talk vs `0.54` false-negative rejection)**.
3. **Full Lifecycle GPU Joule Accounting**: why `135,981.5 J` of upfront distillation and continual update energy requires `~140–155` successful tasks to reach true energy break-even against a `35B` MoE baseline.

---

## Repository Structure

```text
.
├── economize/
│   ├── __init__.py
│   ├── fp8_cudagraph_engine.py    # Pure-PyTorch Blackwell FP8 + Self-Advancing Burst CUDAGraph Engine
│   ├── pinned_dma_hotswap.py      # Sub-5ms Pinned-DMA FP8 Expert Cartridge Hot-Swap (0 Graph Recapture)
│   ├── ggml_zero_copy_bridge.py   # GGUF v3 Binary Parser, Orthogonal Procrustes & x64 GGML CUDA0 Hook
│   ├── nvml_joule_meter.py        # Cross-platform ctypes NVML Whole-Board Joule & VRAM Meter
│   └── bytecode_sandbox.py        # Sub-ms Filename-Filtered 5-Probe Sandbox & Benchmark Isolation Lock
├── examples/
│   ├── demo_fp8_engine.py         # Benchmark & K=1 vs K=4 bit-exactness verification
│   ├── demo_hotswap_cartridge.py  # Zero-gate invariance, Pinned-DMA hot-swap & B=3 parallel rollout demo
│   └── demo_gguf_and_sandbox.py   # GGUF v3 header parser, Procrustes & bytecode sandbox self-test
├── NOTES_NEGATIVE_RESULTS.md      # Honest post-mortem on verifier length bias, gating trade-offs & Joules
├── pyproject.toml
├── requirements.txt
└── LICENSE                        # Apache-2.0
```

---

## License

Released under the [Apache-2.0 License](LICENSE).
