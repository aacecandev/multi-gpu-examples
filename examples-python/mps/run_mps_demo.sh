#!/bin/bash
# MPS (Multi-Process Service) Demo - Python Version
# Shows how multiple Python CUDA processes can efficiently share the GPU

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo "  NVIDIA MPS Demo (Python + CuPy)"
echo "============================================"
echo ""

# Check for required Python packages
check_python_deps() {
    python3 -c "import cupy" 2>/dev/null
}

if ! check_python_deps; then
    echo "CuPy not found. Install with:"
    echo "  pip install cupy-cuda12x"
    echo ""
    echo "Or run with Docker:"
    echo "  ./run_mps_docker.sh"
    exit 1
fi

# Check if running as root (MPS control often needs it)
if [ "$EUID" -ne 0 ]; then
    echo "Note: MPS daemon typically requires root. Using sudo..."
    SUDO="sudo"
else
    SUDO=""
fi

# Function to cleanup MPS on exit
cleanup() {
    echo ""
    echo "[Cleanup] Stopping MPS daemon..."
    echo quit | $SUDO nvidia-cuda-mps-control 2>/dev/null || true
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

echo "[Setup] MPS daemon is running"
echo ""
echo "============================================"
echo "  Running 3 Python workers WITH MPS"
echo "  (Processes share GPU context efficiently)"
echo "============================================"
echo ""

# Run 3 workers in parallel with MPS
START_TIME=$(date +%s.%N)

python3 "$PARENT_DIR/worker.py" 1 3 &
PID1=$!
python3 "$PARENT_DIR/worker.py" 2 3 &
PID2=$!
python3 "$PARENT_DIR/worker.py" 3 3 &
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
