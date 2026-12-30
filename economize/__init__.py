"""
Economize — Pure-PyTorch Blackwell FP8 CUDAGraph Engine, Sub-5ms Pinned-DMA Expert Hot-Swap,
and Zero-Copy GGML/llama.cpp White-Box Bridge.

License: Apache-2.0
"""
from __future__ import annotations

__version__ = "0.2.0"

from .bytecode_sandbox import (
    extract_python_code_block,
    get_isolation_status,
    install_benchmark_isolation_guard,
    probe_python_function,
)
from .fp8_cudagraph_engine import (
    GatedDeltaRecurrentCell,
    Qwen3FP8Model,
    SelfAdvancingCUDAGraphEngine,
    SubspaceProjector,
    supports_native_fp8,
)
from .ggml_zero_copy_bridge import (
    CUDAPtrCache,
    GGMLTensor,
    GGMLZeroCopyInterceptor,
    build_x64_prefix_filter_stub,
    evaluate_procrustes_alignment,
    parse_gguf_header,
    solve_orthogonal_procrustes,
)
from .nvml_joule_meter import NVMLJouleMeter
from .pinned_dma_hotswap import (
    CartridgeLayerCluster,
    HotSwappableExpertCartridge,
    PinnedDMAHotSwapManager,
)

__all__ = [
    "__version__",
    "Qwen3FP8Model",
    "SelfAdvancingCUDAGraphEngine",
    "GatedDeltaRecurrentCell",
    "SubspaceProjector",
    "supports_native_fp8",
    "CartridgeLayerCluster",
    "HotSwappableExpertCartridge",
    "PinnedDMAHotSwapManager",
    "GGMLTensor",
    "CUDAPtrCache",
    "GGMLZeroCopyInterceptor",
    "build_x64_prefix_filter_stub",
    "parse_gguf_header",
    "solve_orthogonal_procrustes",
    "evaluate_procrustes_alignment",
    "NVMLJouleMeter",
    "extract_python_code_block",
    "probe_python_function",
    "install_benchmark_isolation_guard",
    "get_isolation_status",
]
