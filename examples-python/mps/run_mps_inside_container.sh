#!/bin/bash
# This script runs INSIDE the container
# Starts MPS daemon and runs workers in the same container

set -e

echo "============================================"
echo "  MPS Demo (inside container)"
echo "============================================"
echo ""

# Set up MPS
export CUDA_VISIBLE_DEVICES=0
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log

mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY

# Start MPS daemon
echo "[Setup] Starting MPS daemon..."
nvidia-cuda-mps-control -d
sleep 2
echo "[Setup] MPS daemon running"

# Cleanup function
cleanup() {
    echo ""
    echo "[Cleanup] Stopping MPS daemon..."
    echo quit | nvidia-cuda-mps-control 2>/dev/null || true
}
trap cleanup EXIT

echo ""
echo "============================================"
echo "  Running 3 workers WITH MPS"
echo "============================================"
echo ""

START_TIME=$(date +%s.%N)

# Run workers in parallel (same container = shared MPS context)
python3 /app/worker.py 1 3 &
PID1=$!
python3 /app/worker.py 2 3 &
PID2=$!
python3 /app/worker.py 3 3 &
PID3=$!

wait $PID1 $PID2 $PID3

END_TIME=$(date +%s.%N)
ELAPSED=$(echo "$END_TIME - $START_TIME" | bc)

echo ""
echo "============================================"
echo "  MPS Demo Complete"
echo "  Total time: ${ELAPSED}s"
echo "============================================"
echo ""
echo "Benefits of MPS:"
echo "  - Reduced context switching overhead"
echo "  - Concurrent kernel execution"
echo "  - Shared GPU memory management"
