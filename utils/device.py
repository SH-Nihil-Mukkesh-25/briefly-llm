"""
utils/device.py
================
Device utility module for GPU acceleration detection and management.
Exposes a unified device helper for the Briefly-LLM pipeline.
"""

from __future__ import annotations

import torch

_DEVICE_INITIALIZED = False

def get_device() -> torch.device:
    """
    Returns torch.device("cuda") if CUDA is available, otherwise torch.device("cpu").
    Prints GPU detection status once on first call.
    """
    global _DEVICE_INITIALIZED
    
    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")
    
    if not _DEVICE_INITIALIZED:
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else "N/A"
        cuda_version = torch.version.cuda if cuda_available else "N/A"
        
        print("\n" + "-" * 32)
        print(f"CUDA Available : {cuda_available}")
        print(f"GPU Name       : {gpu_name}")
        print(f"PyTorch CUDA   : {cuda_version}")
        print(f"Using Device   : {device.type}")
        print("-" * 32 + "\n")
        
        _DEVICE_INITIALIZED = True
        
    return device


def log_gpu_memory(stage_name: str) -> None:
    """
    Logs current allocated, reserved, and peak GPU memory if CUDA is available.
    """
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        max_allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(
            f" [GPU Memory - {stage_name}] "
            f"Allocated: {allocated:.2f} MB | "
            f"Reserved: {reserved:.2f} MB | "
            f"Peak: {max_allocated:.2f} MB"
        )

