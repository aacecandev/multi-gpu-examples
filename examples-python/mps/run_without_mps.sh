#!/bin/bash
# Run workers WITHOUT MPS for comparison
# Uses Docker - no local Python/CuPy required

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo "  Running WITHOUT MPS (baseline comparison)"
echo "============================================"
echo ""

# Check for GPU access via Docker
if ! docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi >/dev/null 2>&1; then
    echo "Error: Cannot access GPU via Docker"
    echo "Install NVIDIA Container Toolkit first"
    exit 1
fi

# Build the image if needed
echo "[Setup] Building container..."
docker build -t cuda-baseline-demo -q -f - "$PARENT_DIR" << 'DOCKERFILE'
FROM nvidia/cuda:12.6.0-devel-ubuntu22.04

RUN apt-get update && apt-get install -y python3 python3-pip bc && \
    pip3 install cupy-cuda12x && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY worker.py .
DOCKERFILE

echo ""
echo "Running 3 workers WITHOUT MPS..."
echo "(Each process has separate GPU context)"
echo ""

START_TIME=$(date +%s.%N)

# Run 3 containers in parallel (no MPS)
docker run --rm --gpus all cuda-baseline-demo python3 worker.py 1 3 &
PID1=$!
docker run --rm --gpus all cuda-baseline-demo python3 worker.py 2 3 &
PID2=$!
docker run --rm --gpus all cuda-baseline-demo python3 worker.py 3 3 &
PID3=$!

wait $PID1 $PID2 $PID3

END_TIME=$(date +%s.%N)
ELAPSED=$(echo "$END_TIME - $START_TIME" | bc)

echo ""
echo "============================================"
echo "  Baseline (No MPS) Complete"
echo "  Total time: ${ELAPSED}s"
echo "============================================"
echo ""
echo "Compare this time with 'make mps' to see the difference!"
