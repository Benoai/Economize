"""
demo_fp8_engine.py — Benchmark & bit-exactness verification for the Pure-PyTorch Blackwell FP8
Self-Advancing Multi-Step Async Burst CUDAGraph Engine.

Usage:
    python examples/demo_fp8_engine.py --model-dir /path/to/Qwen3-1.7B
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), os.environ.get("ECONOMIZE_VENDOR_DIR", "")):
    if _p and Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from economize import NVMLJouleMeter, Qwen3FP8Model, SelfAdvancingCUDAGraphEngine, supports_native_fp8


def main() -> None:
    parser = argparse.ArgumentParser(description="Economize Pure-PyTorch FP8 CUDAGraph Benchmark")
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("QWEN3_MODEL_DIR", ""),
        help="Path to Qwen3 .safetensors directory (or set QWEN3_MODEL_DIR).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Write a concise Python function using binary search to find the first index >= target in a sorted list, and state its time complexity.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    if not args.model_dir:
        raise SystemExit("Error: pass --model-dir /path/to/Qwen3-1.7B (or set QWEN3_MODEL_DIR).")

    meter = NVMLJouleMeter()
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"[GPU] {gpu_name} (compute capability sm_{cc[0]}{cc[1]}, native_fp8={supports_native_fp8()})")

    model = Qwen3FP8Model(args.model_dir, device="cuda", use_fp8_mlp=None)
    engine = SelfAdvancingCUDAGraphEngine(model, max_seq_len=1024, burst_k=4)
    engine.capture_graphs()

    prompt_ids = model.format_chat([{"role": "user", "content": args.prompt}], enable_thinking=False)

    # 1. Bit-exactness verification: K=1 single-step CUDAGraph vs K=4 self-advancing async burst CUDAGraph
    res_k1 = engine.generate(prompt_ids, max_new_tokens=args.max_new_tokens, burst_k=1)
    with meter.measure() as span_k4:
        res_k4 = engine.generate(prompt_ids, max_new_tokens=args.max_new_tokens, burst_k=4)

    bit_exact = res_k1["ids"] == res_k4["ids"]
    if not bit_exact:
        raise AssertionError("Mismatch between burst_k=1 and burst_k=4 CUDAGraph replay!")

    j_per_tok = span_k4.board_J / max(1, res_k4["tokens"])
    summary = {
        "gpu": gpu_name,
        "fp8_mlp_enabled": model.use_fp8_mlp,
        "tied_lm_head_deduplicated": model.tied_lm_head,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": res_k4["tokens"],
        "k1_decode_tps": round(res_k1["decode_tps"], 2),
        "k4_burst_decode_tps": round(res_k4["decode_tps"], 2),
        "ttft_s": round(res_k4["ttft_s"], 4),
        "k1_vs_k4_bit_exact": bit_exact,
        "peak_allocated_vram_GiB": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "nvml_peak_board_vram_MiB": span_k4.peak_vram_MiB,
        "nvml_board_J": round(span_k4.board_J, 3),
        "nvml_J_per_token": round(j_per_tok, 4),
    }
    print("\n=== Economize FP8 CUDAGraph Benchmark Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== Sample Output ===")
    print(res_k4["text"].strip())


if __name__ == "__main__":
    main()
