#!/bin/bash
# MPS Demo using Docker - All workers in ONE container
# MPS requires processes to share the same CUDA context, so they must be in the same container

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo "  NVIDIA MPS Demo (Docker + Python)"
echo "============================================"
echo ""

# Check for NVIDIA Container Toolkit
if ! docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi >/dev/null 2>&1; then
    echo "Error: Cannot access GPU via Docker"
    echo "Install NVIDIA Container Toolkit first - see README.md"
    exit 1
fi

echo "[Setup] Building Python CUDA image..."

# Build image with worker script
docker build -t cuda-mps-demo -f - "$PARENT_DIR" << 'DOCKERFILE'
FROM nvidia/cuda:12.6.0-devel-ubuntu22.04

RUN apt-get update && apt-get install -y python3 python3-pip bc && \
    pip3 install cupy-cuda12x && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY worker.py .

# Script to run MPS demo inside container
COPY mps/run_mps_inside_container.sh /app/run_demo.sh
RUN chmod +x /app/run_demo.sh

CMD ["/app/run_demo.sh"]
DOCKERFILE

echo ""
echo "[Setup] Running MPS demo inside container..."
echo "(MPS daemon and all workers run in the same container)"
echo ""

# Run the container with MPS demo
docker run --rm --gpus all \
    --cap-add=SYS_ADMIN \
    cuda-mps-demo
