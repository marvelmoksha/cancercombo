import os
import ctypes

def enforce_single_thread() -> None:
    """Forces all BLAS, OpenMP, MKL, and PyTorch execution threads to 1
    to prevent thread resource exhaustion (pthread_create failed) in constrained environments.
    """
    for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[key] = "1"

    for libname in ["libopenblas.so", "libopenblas.so.0", "libblas.so", "libmkl_rt.so", "libgomp.so.1"]:
        try:
            lib = ctypes.CDLL(libname)
            if hasattr(lib, "openblas_set_num_threads"):
                lib.openblas_set_num_threads(1)
            if hasattr(lib, "mkl_set_num_threads"):
                lib.mkl_set_num_threads(1)
        except Exception:
            pass

    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except Exception:
        pass

enforce_single_thread()

import torch
import numpy as np
import random
from typing import Dict, List, Tuple, Any
import shutil

def patch_triton_fallback() -> None:
    """Detects host C compiler and patches PyTorch native Triton eager ops with pure PyTorch fallback
    if host C compiler (gcc/clang) is missing or Triton compilation fails.
    """
    if "CC" not in os.environ:
        for cc_candidate in ["gcc", "g++", "clang", "cc"]:
            cc_path = shutil.which(cc_candidate)
            if cc_path:
                os.environ["CC"] = cc_path
                break

    try:
        import torch._native.ops.bmm_outer_product.triton_impl as triton_impl
        orig_impl = getattr(triton_impl, "_bmm_outer_product_impl", None)
        
        def fallback_bmm_outer_product(a, b):
            if orig_impl is not None:
                try:
                    return orig_impl(a, b)
                except Exception:
                    pass
            if a.dim() == 2:
                a = a.unsqueeze(-1)
            if b.dim() == 2:
                b = b.unsqueeze(1)
            return a * b

        triton_impl._bmm_outer_product_impl = fallback_bmm_outer_product
    except (ImportError, AttributeError):
        pass

    try:
        import torch._native.ops.bmm_outer_product.triton_kernels as triton_kernels
        orig_kernel = getattr(triton_kernels, "bmm_outer_product", None)

        def fallback_kernel(a, b):
            if orig_kernel is not None:
                try:
                    return orig_kernel(a, b)
                except Exception:
                    pass
            if a.dim() == 2:
                a = a.unsqueeze(-1)
            if b.dim() == 2:
                b = b.unsqueeze(1)
            return a * b

        triton_kernels.bmm_outer_product = fallback_kernel
    except (ImportError, AttributeError):
        pass

patch_triton_fallback()

def set_seed(seed: int = 42, deterministic_cudnn: bool = True) -> None:
    """Set random seed and deterministic cuDNN settings for reproducibility.

    Args:
        seed: Integer seed value.
        deterministic_cudnn: Whether to enable deterministic cuDNN kernels (with benchmark disabled).
    """
    patch_triton_fallback()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = bool(deterministic_cudnn)
