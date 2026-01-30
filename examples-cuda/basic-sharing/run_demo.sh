#!/bin/bash
# Basic GPU Sharing Demo - Multiple containers on one GPU
# No isolation, containers compete for GPU resources

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================"
echo "  Basic GPU Sharing Demo (Docker)"
echo "  Multiple containers sharing one GPU"
echo "============================================"
echo ""

# Check for NVIDIA Container Toolkit
if ! docker info 2>/dev/null | grep -q "Runtimes:.*nvidia"; then
    echo "Warning: NVIDIA runtime not detected in Docker"
    echo "Install nvidia-container-toolkit first"
    exit 1
fi

echo "[1/3] Building the container image..."
docker compose build

echo ""
echo "[2/3] Starting 3 containers sharing the GPU..."
echo "      Watch how they interleave execution!"
echo ""

# Run all containers and show interleaved output
docker compose up --abort-on-container-exit

echo ""
echo "[3/3] Cleaning up..."
docker compose down

echo ""
echo "============================================"
echo "  Demo Complete!"
echo "============================================"
echo ""
echo "What happened:"
echo "  - 3 containers ran simultaneously"
echo "  - All accessed the same GPU (no isolation)"
echo "  - Kernels were time-sliced by the GPU driver"
echo "  - No memory limits enforced between containers"
echo ""
echo "Limitations of basic sharing:"
echo "  - No memory isolation (one can OOM others)"
echo "  - No compute isolation (one can starve others)"
echo "  - No priority control"
