#!/usr/bin/env python3
"""
CUDA Worker using Numba - Shows explicit CUDA kernel definition
Numba compiles Python to CUDA PTX at runtime
"""

import argparse
import math
import socket
import time
from datetime import datetime

import numpy as np
from numba import cuda


@cuda.jit
def compute_kernel(data, worker_id):
    """
    CUDA kernel defined in Python using Numba.
    Each thread processes one element.
    """
    idx = cuda.grid(1)
    if idx < data.shape[0]:
        val = data[idx]
        # Perform computation
        for _ in range(500):
            val = math.sin(val) * math.cos(val) + worker_id
        data[idx] = val


def get_gpu_info():
    """Get GPU device information."""
    device = cuda.get_current_device()
    return device.name.decode("utf-8")


def main():
    parser = argparse.ArgumentParser(description="CUDA Worker (Numba) for GPU sharing demo")
    parser.add_argument("worker_id", type=int, nargs="?", default=1, help="Worker ID (default: 1)")
    parser.add_argument(
        "iterations", type=int, nargs="?", default=5, help="Number of iterations (default: 5)"
    )
    args = parser.parse_args()

    worker_id = args.worker_id
    iterations = args.iterations
    hostname = socket.gethostname()[:12]

    # Get GPU info
    gpu_name = get_gpu_info()

    print("╔════════════════════════════════════════╗")
    print(f"║  Host: {hostname:<25}      ║")
    print(f"║  Worker ID: {worker_id:<3}                        ║")
    print(f"║  GPU: {gpu_name:<33}║")
    print("║  Backend: Numba CUDA                   ║")
    print("╚════════════════════════════════════════╝")

    # Allocate data (4M elements)
    n = 1 << 22
    data = np.zeros(n, dtype=np.float32)

    # Copy to GPU
    d_data = cuda.to_device(data)

    # Configure kernel launch
    threads_per_block = 256
    blocks_per_grid = (n + threads_per_block - 1) // threads_per_block

    print(f"[Worker {worker_id}] Starting {iterations} iterations...")
    print(f"[Worker {worker_id}] Grid: {blocks_per_grid} blocks × {threads_per_block} threads")

    for i in range(iterations):
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(
            f"[Worker {worker_id}] [{timestamp}] Iteration {i + 1}/{iterations} - Running kernel..."
        )

        # Launch kernel
        compute_kernel[blocks_per_grid, threads_per_block](d_data, worker_id)

        # Synchronize
        cuda.synchronize()

        # Sleep to show interleaving
        time.sleep(1)

    print(f"[Worker {worker_id}] ✓ Completed successfully!")


if __name__ == "__main__":
    main()
