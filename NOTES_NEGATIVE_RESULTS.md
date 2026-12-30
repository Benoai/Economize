# Empirical Post-Mortem & Negative Results

In LLM systems and continual-learning research, negative results are rarely published—causing independent engineers and researchers to repeat the exact same dead ends. Here we document three counter-intuitive empirical findings measured on a single **NVIDIA GeForce RTX 5060 Ti 16GB (`Blackwell sm_120`)** under strict cold-subprocess isolation (`sys.addaudithook` physically blocking `.gguf` teacher weights and outbound sockets, evaluated on 49 sealed non-identity blind tasks across Algorithms, Quantitative Physics, Formal Logic/Protocols, and General CS/Math).

---

## 1. Why Adding Multi-Branch "Slow Thinking" Initially Dropped Blind Accuracy by `-5` Points (`26/49 -> 21/49`)

### What We Built
Using the `M=16` minimum Tensor-Core tile of Blackwell `torch._scaled_mm`, decoding `B=3` or `B=4` parallel trajectories (`Row 0: Base Greedy Anchor`, `Row 1: Full Expert Cartridge Greedy`, `Row 2..3: Gumbel-TopK Exploratory`) costs nearly the same FLOPs per step as `B=1`. We paired this parallel rollout with a learned `value_critic` trained to score and select the best candidate trajectory.

### What Happened on Sealed Blind Tasks
Instead of outperforming `B=1` greedy decoding (`Fast-B1`), the `B=4` multi-branch mode **underperformed `Fast-B1` by `-5` tasks** (`31/54 -> 26/54` raw; **`26/49 -> 21/49`** after excluding all 5 identity prompts) while consuming more wall-clock time (`95.4 s -> 112.8 s`) and GPU energy (`376.5 J -> 503.6 J` per pure successful task):

| Configuration (RTX 5060 Ti 16GB Cold Subprocess) | Pure Non-Identity Score (`49` Blind Tasks) | Wall Time (`54` Tasks) | Whole-Board GPU Energy | Energy per Pure Success |
|---|---:|---:|---:|---:|
| Native Dense `Qwen3-1.7B` (`BF16`) | `20/49` (`40.82%`) | `136.12 s` | `18,330.87 J` | `916.54 J` |
| **10-Layer Expert Cartridges · `Fast-B1` (Single Greedy)** | **`26/49` (`53.06%`)** | **`95.40 s`** | **`9,789.08 J`** | **`376.50 J`** |
| 10-Layer Expert Cartridges · `B=4` (With Length-Biased Critic) | `21/49` (`42.86%`) | `112.75 s` | `10,575.32 J` | `503.59 J` |
| 6-Layer KL-Restrained · `Fast-B1` | `20/49` (`40.82%`) | `88.90 s` | `9,433.03 J` | `471.65 J` |
| 6-Layer KL-Restrained · `B=3` (Length-Invariant Critic) | `20/49` (`40.82%`) | `140.79 s` | `14,109.06 J` | `705.45 J` |
| `35B-A3B` (`30.64 GiB` CPU+GPU Split MoE Baseline) | `32/49` (`65.31%`) | `852.59 s` | `43,237.07 J` | `1,351.16 J` |

### Root Cause & Fix
1. **Token-Length Shortcut Bias**: During verifier training, positive verified trajectories averaged longer reasoning chains than truncated or aborted synthetic negative samples. Because normalized sequence length was included in the `value_critic`'s 4-scalar summary vector, the critic learned a spurious shortcut: *"longer response = higher probability of correctness."* At test time, when an exploratory `T=0.30` branch rambled for 320 tokens with confident arithmetic hallucinations while `Row 1` solved the problem cleanly in 90 tokens, the critic systematically overruled the concise correct answer.
2. **Equal-Length Counterfactual Debiasing**: Zeroing out the length feature and retraining strictly on **length-matched counterfactual pairs** (same prompt, nearly identical token counts, opposite ground-truth verification outcomes -> `85.56%` 5-fold unseen-task cross-validation) eliminated the multi-branch regression (`20/49` vs `20/49`, with `+1` gain on physics).
3. **Engineering Takeaway**: *Test-time compute scaling on 1.7B–3B models is bounded by verifier calibration, not rollout throughput.* Unless a verifier is trained on length-matched hard negatives—or backed by deterministic execution checks like [`economize/bytecode_sandbox.py`](economize/bytecode_sandbox.py)—single-stream `Fast-B1` greedy decoding is strictly superior in accuracy-per-Joule.

---

## 2. The Plasticity–Selectivity Dilemma of Hand-Partitioned Expert Cartridges

When attaching hot-swappable parameter cartridges to a frozen 1.7B base model without prompt rules:
- **Run A (High Plasticity, Relaxed Receptive Threshold `r_floor = 0.22`, 10 Upper Layers)**: Training converged to `97.3%` sandbox verification on 112 curriculum tasks and lifted blind pure score from `20/49` (`40.82%`) to **`26/49` (`53.06%`)**, nearly matching the 35B MoE baseline on the 16-task `v2` blind split (`8/16` pure vs `9/16` for 35B). However, the `0.22` cosine threshold allowed occasional cross-talk between neighboring domains (e.g., general combinatorics vs custom formal protocols).
- **Run B (Strict Top-32 Base KL Restraint + Hard Lateral-Inhibition Threshold `r_floor = 0.54`, 6 Upper Layers)**: Cross-talk dropped to `0.0%` and decode throughput rose to `90.36 - 98.89 tok/s`, **but** the `0.54` cosine floor caused false-negative rejections (`gain = 0.0`) when blind test prompts used unfamiliar phrasing, dropping blind score back to `20/49`.

**Engineering Takeaway**: The systems mechanism (`PinnedDMAHotSwapManager`, sub-5ms `FP8` PCIe DMA swap, `zero_gate_bit_exact` invariance) is rock-solid, **but avoid hand-crafting growing taxonomies of narrow domains with manual cosine thresholds.** Use hot-swappable cartridges either for explicitly routed task/tenant adapters (multi-tenant LoRA/MoE serving, code vs prose, strict schema protocols) or partition modules automatically via gradient cosine conflict rather than human-named categories.

---

## 3. Full Lifecycle Joule Accounting (Inference Energy vs. Upfront Training Cost)

Efficiency benchmarks frequently report only *inference* Joules per token while omitting the energy spent distilling or fine-tuning the adapter. Using [`economize/nvml_joule_meter.py`](economize/nvml_joule_meter.py) (`15 ms` NVML whole-board trapezoidal integration), we tracked every Joule across the full lifecycle:

$$
\text{Amortized Cost per Success} = \frac{E_{\text{distill}} + E_{\text{continual\_train}} + N \cdot E_{\text{infer\_per\_success}}}{N}
$$

- **Stage-1 White-Box Orthogonal Procrustes + Predictor Distillation**: `5,253.70 J`
- **3-Cycle Candidate Exploration, Sandbox Verification & Cartridge Consolidation**: `130,727.77 J`
- **Total Upfront Learning Energy**: **`135,981.47 J`** (~0.0378 kWh on RTX 5060 Ti)
- **Inference Energy per Pure Successful Blind Task**:
  - `35B-A3B` CPU+GPU Hybrid MoE Baseline: `1,351.16 J / success`
  - Native `Qwen3-1.7B` (`BF16`): `916.54 J / success`
  - Economize `FP8` + 10-Layer Cartridge (`Fast-B1`): **`376.50 J / success`** (`-72.1%` vs 35B, `-58.9%` vs native 1.7B `BF16`)
- **True Break-Even Point**: Saving `974.66 J` per successful task (`1351.16 - 376.50`) requires **`139.5` successful tasks** (or **`154.6` tasks** under the 6-layer Run B profile) to fully amortize the `135,981.47 J` upfront training investment.
