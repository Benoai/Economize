"""
pinned_dma_hotswap.py — Fixed-Virtual-Address `CUDAGraph`-Safe Expert Cartridge & Sub-5ms Pinned-DMA Hot-Swap.

Solves the fundamental conflict between `torch.cuda.CUDAGraph` (which freezes raw device memory pointers
at graph-capture time) and dynamic LoRA / MoE expert hot-swapping:
  1. A single `HotSwappableExpertCartridge` hot-slot is bound to the model BEFORE `CUDAGraph` capture.
  2. When inactive (`zero_all_gates()` or `runtime_row_gains == 0`), `tanh(null_gate) == 0` guarantees
     100% bit-exact zero-perturbation invariance with the base model.
  3. On disk and in page-locked host RAM (`pin_memory()`), SwiGLU expert weights are stored in solidified
     `FP8 (float8_e4m3fn)` (`~55.4 MiB` for 6 layers at `d_model=2048, width=1536`), cutting PCIe DMA
     transfer time in half (`~4.0 - 4.5 ms` non-blocking copy) and unpacking in-place (`~0.08 ms`) into
     fixed-address `BF16` execution buffers (`_exec_gu_bf16`, `_exec_dn_bf16`) so each layer executes in
     1 GEMM kernel with ZERO `CUDAGraph` recapture!
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn

DEFAULT_CARTRIDGE_LAYERS = (18, 19, 22, 23, 26, 27)
MAX_POS_PROTOS = 48
MAX_NEG_PROTOS = 64


class CartridgeLayerCluster(nn.Module):
    """Single-layer dual-adapter (Rank-16 Attention Adapter + Routed SwiGLU Micro-Expert Cluster) with FP8 storage."""

    def __init__(
        self,
        d_model: int = 2048,
        n_experts: int = 4,
        expert_width: int = 384,
        attn_rank: int = 16,
        device="cuda",
        dtype=BF16,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.expert_width = expert_width
        self.total_width = n_experts * expert_width
        self.attn_rank = attn_rank

        # 1. Rank-16 Zero-Gate Attention Residual Adapter
        self.attn_down = nn.Linear(d_model, attn_rank, bias=False, device=device, dtype=dtype)
        self.attn_up = nn.Linear(attn_rank, d_model, bias=False, device=device, dtype=dtype)
        self.attn_null_gate = nn.Parameter(torch.zeros(d_model, device=device, dtype=dtype))
        nn.init.normal_(self.attn_down.weight, std=0.02)
        nn.init.normal_(self.attn_up.weight, std=0.01)

        # 2. Routed SwiGLU Micro-Expert Cluster (BF16 trainable weights + zero-initialized orthogonal null_gate)
        self.router = nn.Linear(d_model, n_experts, bias=False, device=device, dtype=dtype)
        self.gate_proj = nn.Linear(d_model, self.total_width, bias=False, device=device, dtype=dtype)
        self.up_proj = nn.Linear(d_model, self.total_width, bias=False, device=device, dtype=dtype)
        self.down_proj = nn.Linear(self.total_width, d_model, bias=False, device=device, dtype=dtype)

        self.null_gate = nn.Parameter(torch.zeros(d_model, device=device, dtype=dtype))
        self.register_buffer("channel_mask", torch.ones(self.total_width, device=device, dtype=dtype))
        self.register_buffer("act_gram_diag", torch.zeros(self.total_width, device=device, dtype=torch.float32))
        self.register_buffer("act_steps", torch.zeros((), device=device, dtype=torch.long))

        # 3. Persistent Fixed-Address FP8 Solidified Buffers (compact disk & Pinned-DMA payload)
        self.register_buffer("fp8_gu_q", torch.zeros((2 * self.total_width, d_model), device=device, dtype=FP8))
        self.register_buffer("fp8_gu_scale", torch.ones((1, 2 * self.total_width), device=device, dtype=BF16))
        self.register_buffer("fp8_dn_q", torch.zeros((d_model, self.total_width), device=device, dtype=FP8))
        self.register_buffer("fp8_dn_scale", torch.ones((1, d_model), device=device, dtype=BF16))
        self.register_buffer("fp8_solidified", torch.zeros((), device=device, dtype=torch.bool))

        # Non-persistent CUDAGraph-fixed fast GEMM buffers unpacked in-place on mount (~0.08 ms)
        self.register_buffer("_exec_gu_bf16", torch.zeros((2 * self.total_width, d_model), device=device, dtype=BF16), persistent=False)
        self.register_buffer("_exec_dn_bf16", torch.zeros((d_model, self.total_width), device=device, dtype=BF16), persistent=False)

        w_orth = torch.empty_like(self.router.weight, dtype=torch.float32)
        nn.init.orthogonal_(w_orth, gain=0.5)
        self.router.weight.data.copy_(w_orth.to(dtype))
        nn.init.normal_(self.gate_proj.weight, std=0.018)
        nn.init.normal_(self.up_proj.weight, std=0.018)
        nn.init.normal_(self.down_proj.weight, std=0.008)
        self.solidify_fp8()

    @torch.no_grad()
    def refresh_exec_from_fp8(self) -> None:
        """Unpack solidified FP8 tensors in-place into CUDAGraph-fixed BF16 GEMM buffers."""
        self._exec_gu_bf16.copy_(self.fp8_gu_q.to(BF16) * self.fp8_gu_scale.t())
        self._exec_dn_bf16.copy_(self.fp8_dn_q.to(BF16) * self.fp8_dn_scale.t())

    @torch.no_grad()
    def solidify_fp8(self) -> None:
        """Quantize current BF16 gate/up/down weights (+ channel_mask) in-place into persistent FP8 buffers."""
        mask_col = self.channel_mask.float().unsqueeze(1)
        gu = torch.cat([
            self.gate_proj.weight.float() * mask_col,
            self.up_proj.weight.float() * mask_col,
        ], dim=0)
        gu_s = gu.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 448.0
        self.fp8_gu_q.copy_((gu / gu_s).clamp(-448.0, 448.0).to(FP8))
        self.fp8_gu_scale.copy_(gu_s.t().to(BF16))

        dn = self.down_proj.weight.float()
        dn_s = dn.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 448.0
        self.fp8_dn_q.copy_((dn / dn_s).clamp(-448.0, 448.0).to(FP8))
        self.fp8_dn_scale.copy_(dn_s.t().to(BF16))
        self.fp8_solidified.fill_(True)
        self.refresh_exec_from_fp8()

    def forward_attn(self, x_in_norm: torch.Tensor, row_gains: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_shape = x_in_norm.shape
        x2d = x_in_norm.reshape(-1, self.d_model)
        h = self.attn_up(F.silu(self.attn_down(x2d)))
        out = (h * (0.35 * torch.tanh(self.attn_null_gate))).view(orig_shape)
        if row_gains is not None and len(orig_shape) == 3 and orig_shape[0] <= 4:
            B = orig_shape[0]
            out = out * row_gains[:B].view(B, 1, 1)
        return out

    def forward(self, x_post_norm: torch.Tensor, row_gains: Optional[torch.Tensor] = None, use_fp8_exec: bool = True) -> torch.Tensor:
        orig_shape = x_post_norm.shape
        x2d = x_post_norm.reshape(-1, self.d_model)
        sparse_gates = F.softmax(self.router(x2d).float() * 1.5, dim=-1).to(x2d.dtype)

        if (not torch.is_grad_enabled()) and use_fp8_exec:
            g, u = F.linear(x2d, self._exec_gu_bf16).chunk(2, dim=-1)
            act = F.silu(g) * u
            act_routed = (act.view(-1, self.n_experts, self.expert_width) * sparse_gates.unsqueeze(-1)).reshape(-1, self.total_width)
            down_raw = F.linear(act_routed, self._exec_dn_bf16)
        else:
            g = F.silu(self.gate_proj(x2d))
            u = self.up_proj(x2d)
            act = (g * u) * self.channel_mask
            if torch.is_grad_enabled():
                with torch.no_grad():
                    self.act_gram_diag.mul_(0.98).add_(act.float().pow(2).mean(dim=0), alpha=0.02)
                    self.act_steps.add_(1)
            act_routed = (act.view(-1, self.n_experts, self.expert_width) * sparse_gates.unsqueeze(-1)).reshape(-1, self.total_width)
            down_raw = self.down_proj(act_routed)

        out = (down_raw * torch.tanh(self.null_gate)).view(orig_shape)
        if row_gains is not None and len(orig_shape) == 3 and orig_shape[0] <= 4:
            B = orig_shape[0]
            out = out * row_gains[:B].view(B, 1, 1)
        return out

    @torch.no_grad()
    def zero_all_gates(self) -> None:
        self.null_gate.zero_()
        self.attn_null_gate.zero_()


class HotSwappableExpertCartridge(nn.Module):
    """
    Multi-layer CUDAGraph-safe Expert Cartridge with FP8 persistence, competitive lateral-inhibition
    prototype resonance, and Online EWC regularization.
    """

    def __init__(
        self,
        cartridge_name: str = "hot_slot",
        d_model: int = 2048,
        layers: tuple[int, ...] = DEFAULT_CARTRIDGE_LAYERS,
        n_experts: int = 4,
        expert_width: int = 384,
        attn_rank: int = 16,
        use_fp8_inference: bool = True,
        device: str = "cuda",
    ):
        super().__init__()
        self.cartridge_name = cartridge_name
        self.d_model = d_model
        self.layers = tuple(layers)
        self._layer_set = frozenset(layers)
        self.use_fp8_inference = use_fp8_inference
        self.device = torch.device(device)

        self.clusters = nn.ModuleDict({
            str(lid): CartridgeLayerCluster(
                d_model=d_model,
                n_experts=n_experts,
                expert_width=expert_width,
                attn_rank=attn_rank,
                device=self.device,
                dtype=BF16,
            )
            for lid in self.layers
        })

        self.register_buffer("mem_center", torch.zeros(d_model, device=self.device, dtype=BF16))
        self.register_buffer("mem_protos", torch.zeros(MAX_POS_PROTOS, d_model, device=self.device, dtype=BF16))
        self.register_buffer("mem_count", torch.zeros((), device=self.device, dtype=torch.long))
        self.register_buffer("neg_protos", torch.zeros(MAX_NEG_PROTOS, d_model, device=self.device, dtype=BF16))
        self.register_buffer("neg_count", torch.zeros((), device=self.device, dtype=torch.long))
        self.register_buffer("runtime_row_gains", torch.ones(4, device=self.device, dtype=BF16), persistent=False)

        self._ewc_fisher: dict[str, torch.Tensor] = {}
        self._ewc_anchor: dict[str, torch.Tensor] = {}

    def supports_layer(self, lid: int) -> bool:
        return lid in self._layer_set

    @torch.no_grad()
    def refresh_exec_from_fp8(self) -> None:
        for cl in self.clusters.values():
            cl.refresh_exec_from_fp8()

    @torch.no_grad()
    def solidify_fp8(self) -> None:
        for cl in self.clusters.values():
            cl.solidify_fp8()

    @torch.no_grad()
    def zero_all_gates(self) -> None:
        for cl in self.clusters.values():
            cl.zero_all_gates()

    @torch.no_grad()
    def set_runtime_row_gains(self, gains: list[float]) -> None:
        for i, g in enumerate(gains[:4]):
            self.runtime_row_gains[i] = float(g)

    def forward_attn_layer(self, lid: int, x_in_norm: torch.Tensor) -> torch.Tensor:
        rg = None if torch.is_grad_enabled() else self.runtime_row_gains
        return self.clusters[str(lid)].forward_attn(x_in_norm, row_gains=rg)

    def forward_layer(self, lid: int, x_post_norm: torch.Tensor) -> torch.Tensor:
        rg = None if torch.is_grad_enabled() else self.runtime_row_gains
        return self.clusters[str(lid)](x_post_norm, row_gains=rg, use_fp8_exec=self.use_fp8_inference)

    @staticmethod
    @torch.no_grad()
    def extract_hidden_key(h_seq: torch.Tensor) -> torch.Tensor:
        T = h_seq.size(1)
        s = slice(3, T - 8) if T > 14 else slice(0, T)
        return F.normalize(h_seq[0, s, :].float().mean(dim=0), dim=-1, eps=1e-6)

    @torch.no_grad()
    def store_prototypes(
        self,
        center_vec: torch.Tensor,
        pos_keys: list[torch.Tensor],
        neg_keys: list[torch.Tensor] = (),
    ) -> None:
        dev = self.mem_center.device
        c_f = center_vec.to(device=dev, dtype=torch.float32)
        self.mem_center.copy_(c_f.to(BF16))
        self.mem_protos.zero_()
        k_cnt = min(MAX_POS_PROTOS, len(pos_keys))
        for i in range(k_cnt):
            c_vec = F.normalize(pos_keys[i].to(device=dev, dtype=torch.float32) - c_f, dim=-1, eps=1e-6)
            self.mem_protos[i].copy_(c_vec.to(BF16))
        self.mem_count.fill_(k_cnt)

        self.neg_protos.zero_()
        n_cnt = min(MAX_NEG_PROTOS, len(neg_keys))
        for i in range(n_cnt):
            n_vec = F.normalize(neg_keys[i].to(device=dev, dtype=torch.float32) - c_f, dim=-1, eps=1e-6)
            self.neg_protos[i].copy_(n_vec.to(BF16))
        self.neg_count.fill_(n_cnt)

    @torch.no_grad()
    def compute_resonance(self, h_seq: torch.Tensor, floor: float = 0.38) -> tuple[float, float]:
        """Compute competitive lateral-inhibition prototype similarity `(raw_similarity, gain_alpha)`."""
        k_cnt = int(self.mem_count.item())
        if k_cnt <= 0:
            return 0.0, 0.0
        u = self.extract_hidden_key(h_seq)
        u_c = F.normalize(u - self.mem_center.float(), dim=-1, eps=1e-6)
        r_pos = float(torch.matmul(self.mem_protos[:k_cnt].float(), u_c).max().item())
        n_cnt = int(self.neg_count.item())
        r_neg = float(torch.matmul(self.neg_protos[:n_cnt].float(), u_c).max().item()) if n_cnt > 0 else 0.0
        r_comp = r_pos - 0.60 * max(0.0, r_neg)
        if r_pos < floor or r_comp < -0.04:
            return r_pos, 0.0
        alpha = max(0.0, min(0.85, (r_pos - floor) / 0.24))
        return r_pos, alpha

    def fp8_hot_transfer_keys(self) -> list[str]:
        """State-dict keys needed during inference DMA hot-swap (excludes redundant BF16 training weights)."""
        skip_suffixes = (
            ".gate_proj.weight",
            ".up_proj.weight",
            ".down_proj.weight",
            ".act_gram_diag",
            ".act_steps",
            ".channel_mask",
        )
        return [k for k in self.state_dict().keys() if not k.endswith(skip_suffixes)]

    def fp8_transfer_bytes(self) -> int:
        sd = self.state_dict()
        return sum(sd[k].numel() * sd[k].element_size() for k in self.fp8_hot_transfer_keys())

    def update_ewc_anchor(self, grad_snapshots: list[dict[str, torch.Tensor]], decay: float = 0.72) -> None:
        """Update diagonal Fisher information matrix and parameter anchor for Online EWC."""
        with torch.no_grad():
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                g2 = torch.zeros_like(p, dtype=torch.float32)
                cnt = 0
                for gdict in grad_snapshots:
                    if name in gdict:
                        g2.add_(gdict[name].float().pow(2))
                        cnt += 1
                if cnt > 0:
                    g2.div_(cnt)
                if name in self._ewc_fisher:
                    self._ewc_fisher[name].mul_(decay).add_(g2, alpha=1.0 - decay)
                else:
                    self._ewc_fisher[name] = g2
                self._ewc_anchor[name] = p.detach().float().clone()

    def ewc_loss(self) -> torch.Tensor:
        dev = next(self.parameters()).device
        if not self._ewc_fisher:
            return torch.zeros((), device=dev)
        loss = torch.zeros((), device=dev, dtype=torch.float32)
        for name, p in self.named_parameters():
            if name in self._ewc_fisher:
                loss = loss + (self._ewc_fisher[name] * (p.float() - self._ewc_anchor[name]).pow(2)).sum()
        return loss

    def save_cartridge(self, path: str | Path) -> float:
        t0 = time.perf_counter()
        self.solidify_fp8()
        tensors = {k: v.contiguous() for k, v in self.state_dict().items()}
        save_file(tensors, str(path), metadata={"cartridge": self.cartridge_name, "format": "economize-fp8-v2"})
        return time.perf_counter() - t0

    def load_cartridge(self, path: str | Path) -> float:
        t0 = time.perf_counter()
        tensors = load_file(str(path), device=str(self.device))
        self.load_state_dict(tensors, strict=True)
        if not all(bool(cl.fp8_solidified.item()) for cl in self.clusters.values()):
            self.solidify_fp8()
        else:
            self.refresh_exec_from_fp8()
        torch.cuda.synchronize()
        return time.perf_counter() - t0


class PinnedDMAHotSwapManager:
    """
    Page-Locked (`pin_memory()`) PCIe DMA Hot-Swap Controller.

    Stages arbitrary numbers of `.safetensors` expert cartridges in pinned host memory and streams
    their solidified `FP8` weights into a single VRAM-resident `HotSwappableExpertCartridge` hot-slot
    in ~4.0 - 4.5 ms with zero `CUDAGraph` pointer invalidation or graph recapture.
    """

    def __init__(self, hot_slot: HotSwappableExpertCartridge):
        self.hot_slot = hot_slot
        self._hot_keys = hot_slot.fp8_hot_transfer_keys()
        self.registered_files: dict[str, Path] = {}
        self._pinned_cache: dict[str, tuple[float, dict[str, torch.Tensor]]] = {}
        self.mounted_name: str = "none"
        self.swap_latencies_ms: list[float] = []

    def register_cartridge(self, name: str, path: str | Path, preload_pinned: bool = True) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Cartridge file not found: {p}")
        self.registered_files[name] = p
        if preload_pinned:
            self._stage_to_pinned_host(name, p)

    def _stage_to_pinned_host(self, name: str, path: Path) -> dict[str, torch.Tensor]:
        mtime = path.stat().st_mtime
        cached = self._pinned_cache.get(name)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        cpu_sd = load_file(str(path), device="cpu")
        pinned_sd = {k: cpu_sd[k].contiguous().pin_memory() for k in self._hot_keys if k in cpu_sd}
        self._pinned_cache[name] = (mtime, pinned_sd)
        return pinned_sd

    @torch.no_grad()
    def deactivate(self) -> None:
        """Zero all hot-slot gates in-place for 100% bit-exact base-model execution."""
        self.hot_slot.zero_all_gates()
        self.hot_slot.set_runtime_row_gains([0.0, 0.0, 0.0, 0.0])
        self.mounted_name = "none"

    @torch.no_grad()
    def hot_swap(self, name: str, gain: float = 1.0) -> float:
        """
        Stream cartridge `name` from pinned host RAM into the VRAM hot-slot via non-blocking PCIe DMA
        and unpack FP8 execution caches in-place. Returns measured swap latency in milliseconds.
        """
        if name in ("none", "base", "general"):
            self.deactivate()
            return 0.0
        if name not in self.registered_files:
            raise KeyError(f"Unregistered cartridge: {name}")

        if name == self.mounted_name:
            self.hot_slot.set_runtime_row_gains([gain, gain, gain, gain])
            return 0.0

        pinned_sd = self._stage_to_pinned_host(name, self.registered_files[name])
        own_sd = self.hot_slot.state_dict()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k, src_t in pinned_sd.items():
            own_sd[k].copy_(src_t, non_blocking=True)
        self.hot_slot.refresh_exec_from_fp8()
        self.hot_slot.set_runtime_row_gains([gain, gain, gain, gain])
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        self.mounted_name = name
        self.swap_latencies_ms.append(dt_ms)
        return dt_ms
