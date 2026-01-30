#!/bin/bash
# Basic GPU Sharing Demo - Python Version
# Multiple containers on one GPU

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================"
echo "  Basic GPU Sharing Demo (Python + Docker)"
echo "  Multiple containers sharing one GPU"
echo "============================================"
echo ""

# Check for NVIDIA Container Toolkit
if ! docker info 2>/dev/null | grep -q "nvidia"; then
    echo "Error: NVIDIA Container Toolkit not detected"
    echo ""
    echo "Install it with:"
    echo "  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg"
    echo "  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \\"
    echo "    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \\"
    echo "    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list"
    echo "  sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit"
    echo "  sudo nvidia-ctk runtime configure --runtime=docker"
    echo "  sudo systemctl restart docker"
    exit 1
fi

echo "[1/3] Building the Python CUDA container..."
docker compose build

echo ""
echo "[2/3] Starting 3 containers sharing the GPU..."
echo "      Watch how they interleave execution!"
echo ""

# Run all containers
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
echo "  - 3 Python containers ran simultaneously"
echo "  - All accessed the same GTX 980 Ti"
echo "  - CuPy handled GPU memory management"
echo "  - No isolation between containers"
