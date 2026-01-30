#!/bin/bash
# Run workers WITHOUT MPS for comparison
# Shows baseline performance without MPS optimization

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo "  Running WITHOUT MPS (baseline comparison)"
echo "============================================"
echo ""

# Make sure MPS is stopped
echo quit | sudo nvidia-cuda-mps-control 2>/dev/null || true
sleep 1

# Check if nvcc is available, compile with Docker if not
if [ ! -f "$PARENT_DIR/shared_kernel" ]; then
    if command -v nvcc &> /dev/null; then
        echo "[Setup] Compiling shared_kernel.cu..."
        nvcc -arch=sm_52 -o "$PARENT_DIR/shared_kernel" "$PARENT_DIR/shared_kernel.cu"
    else
        echo "[Setup] Compiling shared_kernel.cu with Docker..."
        docker run --rm \
            -v "$PARENT_DIR:/workspace" \
            -w /workspace \
            nvidia/cuda:12.6.0-devel-ubuntu22.04 \
            nvcc -arch=sm_52 -o shared_kernel shared_kernel.cu
    fi
fi

echo ""
echo "Running 3 workers WITHOUT MPS..."
echo "(Each process has separate GPU context)"
echo ""

START_TIME=$(date +%s.%N)

"$PARENT_DIR/shared_kernel" 1 3 &
PID1=$!
"$PARENT_DIR/shared_kernel" 2 3 &
PID2=$!
"$PARENT_DIR/shared_kernel" 3 3 &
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
echo "Compare this time with the MPS demo to see the difference!"
