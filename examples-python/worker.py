#!/usr/bin/env python3
"""
CUDA Worker - GPU computation for sharing demos
Uses CuPy for GPU operations (NumPy-like API)
"""

import argparse
import socket
import time
from datetime import datetime

import cupy as cp


def get_gpu_info():
    """Get GPU device information."""
    device = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(device.id)
    return props["name"].decode("utf-8")


def compute_kernel(data: cp.ndarray, worker_id: int, iterations: int = 1000):
    """
    GPU kernel that performs computation.
    CuPy automatically compiles and caches CUDA kernels.
    """
    for _ in range(iterations):
        data = cp.sin(data) * cp.cos(data) + worker_id
        data = data / 2
    return data


def main():
    parser = argparse.ArgumentParser(description="CUDA Worker for GPU sharing demo")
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
    print("╚════════════════════════════════════════╝")

    # Allocate GPU memory (4M elements)
    n = 1 << 22
    data = cp.zeros(n, dtype=cp.float32)

    print(f"[Worker {worker_id}] Starting {iterations} iterations...")

    for i in range(iterations):
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(
            f"[Worker {worker_id}] [{timestamp}] Iteration {i + 1}/{iterations} - Running kernel..."
        )

        # Run GPU computation
        data = compute_kernel(data, worker_id)

        # Synchronize to ensure kernel completes
        cp.cuda.Stream.null.synchronize()

        # Sleep to show interleaving
        time.sleep(1)

    print(f"[Worker {worker_id}] ✓ Completed successfully!")


if __name__ == "__main__":
    main()
