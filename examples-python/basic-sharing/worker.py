#!/usr/bin/env python3
"""
CUDA Worker for Docker container sharing demo.
Simplified version for container use.
"""

import argparse
import socket
import time
from datetime import datetime

import cupy as cp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("worker_id", type=int, nargs="?", default=1)
    parser.add_argument("iterations", type=int, nargs="?", default=5)
    args = parser.parse_args()

    worker_id = args.worker_id
    iterations = args.iterations
    hostname = socket.gethostname()[:12]

    # Get GPU info
    device = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(device.id)
    gpu_name = props["name"].decode("utf-8")

    print("╔════════════════════════════════════════╗")
    print(f"║  Container: {hostname:<20}       ║")
    print(f"║  Worker ID: {worker_id:<3}                        ║")
    print(f"║  GPU: {gpu_name:<33}║")
    print("╚════════════════════════════════════════╝")

    # Allocate GPU memory
    n = 1 << 22  # 4M elements
    data = cp.zeros(n, dtype=cp.float32)

    print(f"[Worker {worker_id}] Starting {iterations} iterations...")

    for i in range(iterations):
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(
            f"[Worker {worker_id}] [{timestamp}] Iteration {i + 1}/{iterations} - Running kernel..."
        )

        # GPU computation
        for _ in range(100):
            data = cp.sin(data) * cp.cos(data) + worker_id
            data = data / 2

        # Synchronize
        cp.cuda.Stream.null.synchronize()

        # Sleep to show interleaving
        time.sleep(1)

    print(f"[Worker {worker_id}] ✓ Completed successfully!")


if __name__ == "__main__":
    main()
