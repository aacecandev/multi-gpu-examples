#!/bin/bash
# Check CUDA files compile (compile only, no linking)
# Used by pre-commit

for f in "$@"; do
    echo "Checking $f..."
    docker run --rm -v "$(pwd):/workspace" -w /workspace \
        nvidia/cuda:12.6.0-devel-ubuntu22.04 \
        nvcc -arch=sm_52 -c "$f" -o /dev/null || exit 1
done
