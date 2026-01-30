#!/bin/bash
# MPS (Multi-Process Service) Demo
# Shows how multiple CUDA processes can efficiently share the GPU

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo "  NVIDIA MPS (Multi-Process Service) Demo"
echo "============================================"
echo ""

# Check if nvcc is available
if ! command -v nvcc &> /dev/null; then
    echo "nvcc not found on host. Using Docker to compile..."
    echo ""

    # Compile using Docker
    docker run --rm \
        -v "$PARENT_DIR:/workspace" \
        -w /workspace \
        nvidia/cuda:12.6.0-devel-ubuntu22.04 \
        nvcc -arch=sm_52 -o shared_kernel shared_kernel.cu

    echo "Compiled successfully with Docker."
    echo ""
fi

# Check if running as root (MPS control often needs it)
if [ "$EUID" -ne 0 ]; then
    echo "Note: MPS daemon typically requires root. Using sudo..."
    SUDO="sudo"
else
    SUDO=""
fi

# Compile the shared kernel if needed (and nvcc is available)
if [ ! -f "$PARENT_DIR/shared_kernel" ]; then
    if command -v nvcc &> /dev/null; then
        echo "[Setup] Compiling shared_kernel.cu..."
        nvcc -arch=sm_52 -o "$PARENT_DIR/shared_kernel" "$PARENT_DIR/shared_kernel.cu"
    else
        echo "Error: shared_kernel not found and nvcc not available"
        exit 1
    fi
fi

# Function to cleanup MPS on exit
cleanup() {
    echo ""
    echo "[Cleanup] Stopping MPS daemon..."
    echo quit | $SUDO nvidia-cuda-mps-control 2>/dev/null || true
    $SUDO rm -rf /tmp/nvidia-mps 2>/dev/null || true
}
trap cleanup EXIT

# Stop any existing MPS daemon
echo "[Setup] Stopping any existing MPS daemon..."
echo quit | $SUDO nvidia-cuda-mps-control 2>/dev/null || true
sleep 1

# Set the GPU for MPS (use GPU 0)
export CUDA_VISIBLE_DEVICES=0

# Create MPS pipe directory
$SUDO mkdir -p /tmp/nvidia-mps
$SUDO chmod 777 /tmp/nvidia-mps

# Start MPS daemon
echo "[Setup] Starting MPS daemon..."
$SUDO nvidia-cuda-mps-control -d
sleep 2

# Verify MPS is running
if $SUDO nvidia-cuda-mps-control -l 2>/dev/null; then
    echo "[Setup] MPS daemon is running"
else
    echo "[Setup] MPS appears to be running (no active clients yet)"
fi

echo ""
echo "============================================"
echo "  Running 3 workers WITH MPS"
echo "  (Processes share GPU context efficiently)"
echo "============================================"
echo ""

# Run 3 workers in parallel with MPS
START_TIME=$(date +%s.%N)

"$PARENT_DIR/shared_kernel" 1 3 &
PID1=$!
"$PARENT_DIR/shared_kernel" 2 3 &
PID2=$!
"$PARENT_DIR/shared_kernel" 3 3 &
PID3=$!

# Wait for all to complete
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
echo "  - Better GPU utilization with concurrent kernels"
echo "  - Shared GPU memory management"
echo "  - Lower latency for multi-process workloads"
