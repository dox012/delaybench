"""Prepare CUDA / cuDNN DLL search paths for the CUDA-enabled sherpa-onnx wheel on Windows.

The CUDA-enabled sherpa-onnx wheel (``sherpa_onnx-2.0.4+cuda12.cudnn9-...whl``)
loads ``onnxruntime_providers_cuda.dll`` and cuDNN sub-libraries lazily by DLL
base name. Python 3.8+ restricts DLL search paths, so we register the wheel's
``lib`` folder plus the NVIDIA pip package ``bin`` folders and pre-load the
cuDNN sub-libraries in dependency order before sherpa-onnx creates a CUDA
session. No-op on CPU-only environments / non-Windows platforms.
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
from pathlib import Path


def _site_packages() -> Path:
    return Path(sys.prefix) / "Lib" / "site-packages"


def setup_cuda_dlls() -> bool:
    """Register and preload CUDA libraries. Returns True when a CUDA wheel is present."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return False
    if os.environ.get("DELAYBENCH_CUDA_DLLS_READY") == "1":
        return True

    site = _site_packages()
    sherpa_lib = site / "sherpa_onnx" / "lib"
    if not (sherpa_lib / "onnxruntime_providers_cuda.dll").exists():
        return False

    nv = site / "nvidia"
    dirs = [sherpa_lib]
    for sub in ("cublas", "cuda_runtime", "cudnn", "cufft", "curand", "cuda_nvrtc", "nvjitlink"):
        d = nv / sub / "bin"
        if d.is_dir():
            dirs.append(d)
    for d in dirs:
        try:
            os.add_dll_directory(str(d))
        except OSError:
            pass

    foundation = [
        "cudart64_12.dll",
        "nvJitLink_120_0.dll",
        "nvrtc64_120_0.dll",
        "cublasLt64_12.dll",
        "cublas64_12.dll",
        "cufft64_11.dll",
        "curand64_10.dll",
    ]
    for d in dirs:
        for name in foundation:
            p = d / name
            if p.exists():
                try:
                    ctypes.WinDLL(str(p))
                except OSError:
                    pass

    cudnn_dlls = sorted(sherpa_lib.glob("cudnn*.dll"))
    # Load ops / frontend libraries first, then engines / graph, then the rest.
    def _rank(path: Path) -> tuple[int, str]:
        n = path.name
        if n == "cudnn_ops64_9.dll":
            return (0, n)
        if n in ("cudnn64_9.dll", "cudnn_graph64_9.dll", "cudnn_heuristic64_9.dll") or "engines" in n:
            return (1, n)
        return (2, n)

    for p in sorted(cudnn_dlls, key=_rank):
        try:
            ctypes.WinDLL(str(p))
        except OSError:
            pass
    os.environ["DELAYBENCH_CUDA_DLLS_READY"] = "1"
    return True
