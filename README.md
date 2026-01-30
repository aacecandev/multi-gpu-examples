# GTX 980 Ti CUDA Test Project

CUDA development and GPU sharing examples for NVIDIA GeForce GTX 980 Ti.

## GPU Specifications

| Spec | Value |
|------|-------|
| GPU | NVIDIA GeForce GTX 980 Ti |
| Architecture | Maxwell (GM200) |
| Compute Capability | 5.2 |
| CUDA Cores | 2816 |
| Memory | 6GB GDDR5 |

## Requirements

- NVIDIA drivers installed
- Docker
- NVIDIA Container Toolkit

## Quick Start

```bash
# Check dependencies
make check

# If missing NVIDIA Container Toolkit, see installation instructions
make deps

# Run the basic GPU sharing demo
make basic

# Run the MPS demo
make mps
```

## Make Targets

```bash
# See all available targets
make help
```

**Main targets:**

```text
┌───────────────┬────────────────────────────────────────────┐
│    Target     │                Description                 │
├───────────────┼────────────────────────────────────────────┤
│ make check    │ Verify Docker, NVIDIA toolkit, GPU access  │
├───────────────┼────────────────────────────────────────────┤
│ make mps      │ Run MPS demo (Docker + Python)             │
├───────────────┼────────────────────────────────────────────┤
│ make basic    │ Run basic sharing demo (Docker + Python)   │
├───────────────┼────────────────────────────────────────────┤
│ make baseline │ Run without MPS (for comparison)           │
├───────────────┼────────────────────────────────────────────┤
│ make build    │ Build all Docker images and compile C code │
├───────────────┼────────────────────────────────────────────┤
│ make clean    │ Remove build artifacts                     │
└───────────────┴────────────────────────────────────────────┘
```

**Variant targets** (if you have local CUDA/Python):

- `make mps-c` / `make basic-c` - C versions
- `make mps-python` / `make basic-python` - Local Python versions
- `make mps-docker` - Docker version (default)

## GPU Sharing Methods

The GTX 980 Ti supports two methods for sharing the GPU:

### 1. MPS (Multi-Process Service)

Allows multiple CUDA processes to share the GPU efficiently with reduced context switching.

```bash
make mps
```

### 2. Basic Container Sharing

Multiple containers access the same GPU without isolation.

```bash
make basic
```

### Not Supported on 980 Ti

| Feature | Minimum Requirement |
|---------|---------------------|
| Time Slicing (K8s) | Pascal (GTX 10xx) |
| MIG | Ampere (A100) |

## Project Structure

```text
.
├── CLAUDE.md              # AI assistant instructions
├── COMPATIBILITY.md       # CUDA version compatibility info
├── Makefile               # Build and run commands
├── README.md              # This file
├── examples/              # C/CUDA examples
│   ├── shared_kernel.cu
│   ├── mps/
│   └── basic-sharing/
└── examples-python/       # Python examples (CuPy/Numba)
    ├── worker.py
    ├── worker_numba.py
    ├── mps/
    └── basic-sharing/
```

## CUDA Compilation

For local development (requires CUDA toolkit):

```bash
# Compile for GTX 980 Ti
nvcc -arch=sm_52 -o program program.cu

# With optimization
nvcc -arch=sm_52 -O3 -o program program.cu
```

Or use Docker:

```bash
docker run --rm -v $(pwd):/workspace -w /workspace \
    nvidia/cuda:12.6.0-devel-ubuntu22.04 \
    nvcc -arch=sm_52 -o program program.cu
```

## Compatibility Note

The GTX 980 Ti requires **CUDA 12.x or older**. CUDA 13.x dropped support for Maxwell GPUs.

See [COMPATIBILITY.md](COMPATIBILITY.md) for details.
