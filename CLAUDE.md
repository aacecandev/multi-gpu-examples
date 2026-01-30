# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

This is a CUDA test project for NVIDIA GeForce GTX 980 Ti GPU development and testing.

## GPU Specifications

- **GPU**: NVIDIA GeForce GTX 980 Ti
- **Architecture**: Maxwell (GM200)
- **Compute Capability**: 5.2
- **CUDA Cores**: 2816
- **Memory**: 6GB GDDR5

## Important: CUDA Version Compatibility

**The GTX 980 Ti requires CUDA 12.x or older.** CUDA 13.x dropped support for Maxwell GPUs.

See [COMPATIBILITY.md](COMPATIBILITY.md) for detailed information and solutions.

## Build Commands

```bash
# Compile CUDA source file
nvcc -arch=sm_52 -o program program.cu

# Compile with debugging symbols
nvcc -arch=sm_52 -g -G -o program program.cu

# Compile with optimization
nvcc -arch=sm_52 -O3 -o program program.cu
```

## Key CUDA Flags for 980 Ti

- `-arch=sm_52` - Target Maxwell architecture (compute capability 5.2)
- `-gencode arch=compute_52,code=sm_52` - Generate code for specific GPU

## Useful Commands

```bash
# Check CUDA installation
nvcc --version

# Query GPU information
nvidia-smi

# Check compute capability and device info
deviceQuery  # From CUDA samples
```
