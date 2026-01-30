# CUDA Compatibility for GTX 980 Ti

## The Problem

The NVIDIA GeForce GTX 980 Ti uses the **Maxwell architecture** with **compute capability 5.2**.

Modern CUDA toolkits have dropped support for older GPU architectures:

| CUDA Version | Minimum Compute Capability | Supported Architectures |
|--------------|---------------------------|------------------------|
| CUDA 13.x    | 7.5 (Turing)              | sm_75 and newer        |
| CUDA 12.x    | 5.0 (Maxwell)             | sm_50 and newer        |
| CUDA 11.x    | 3.5 (Kepler)              | sm_35 and newer        |

## Current System

- **GPU**: NVIDIA GeForce GTX 980 Ti
- **Compute Capability**: 5.2
- **Installed CUDA**: 13.1 (minimum supported: sm_75)

## Solution

To develop CUDA applications for the GTX 980 Ti, you need **CUDA 12.x or older**.

### Option 1: Install CUDA 12.x (Recommended)

CUDA 12.x is the latest version that supports Maxwell GPUs.

```bash
# Download CUDA 12.6 (or latest 12.x) from NVIDIA
# https://developer.nvidia.com/cuda-12-6-0-download-archive

# Install alongside existing CUDA (use runfile installer)
sudo sh cuda_12.6.0_560.28.03_linux.run --toolkit --silent --override

# Use the older toolkit explicitly
/usr/local/cuda-12.6/bin/nvcc -arch=sm_52 -o program program.cu
```

### Option 2: Use Environment Switching

If you have multiple CUDA versions installed:

```bash
# Create an alias or script
export CUDA_HOME=/usr/local/cuda-12.6
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Then compile normally
nvcc -arch=sm_52 -o program program.cu
```

### Option 3: Docker with Older CUDA

```bash
# Use NVIDIA's CUDA 12.x container
docker run --gpus all -it nvidia/cuda:12.6.0-devel-ubuntu22.04
```

## Compile Flags for GTX 980 Ti

Once you have a compatible CUDA version:

```bash
# Basic compilation
nvcc -arch=sm_52 -o program program.cu

# With optimizations
nvcc -arch=sm_52 -O3 -o program program.cu

# Generate code for multiple architectures (if sharing binaries)
nvcc -gencode arch=compute_52,code=sm_52 -o program program.cu
```

## References

- [CUDA Toolkit Archive](https://developer.nvidia.com/cuda-toolkit-archive)
- [CUDA Compatibility Guide](https://docs.nvidia.com/deploy/cuda-compatibility/)
- [GPU Compute Capability List](https://developer.nvidia.com/cuda-gpus)
