"""Pin a process to ONE GPU before CUDA starts.

On the shared lab server other users fill GPUs 0-3. If a process can see them, PyTorch / the CUDA
driver may create a context on GPU 0 (seeding, library handles) even when the work runs on GPU 4,
which fails with CUDA_ERROR_OUT_OF_MEMORY when GPU 0 is full. Hiding every other GPU avoids that.
Must be called before the first CUDA call (importing torch is fine; CUDA initialises lazily).
"""

from __future__ import annotations

import os


def pin_gpu(gpu: str | int) -> str:
    """'cpu' -> 'cpu'. '4' -> only physical GPU 4 is visible, returned as 'cuda:0'."""
    gpu = str(gpu)
    if gpu == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    return "cuda:0"
