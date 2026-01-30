# Python GPU Sharing Examples for GTX 980 Ti

Python versions of the GPU sharing demos using **CuPy** and **Numba**.

## Prerequisites

Install NVIDIA Container Toolkit:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

---

## Quick Start (Docker - Recommended)

### Basic Container Sharing

```bash
cd basic-sharing/
./run_demo.sh
```

### MPS with Docker

```bash
cd mps/
./run_mps_docker.sh
```

---

## Local Python Setup (Optional)

If you want to run without Docker:

```bash
# Install CuPy for CUDA 12.x
pip install cupy-cuda12x

# Or with Numba
pip install numba

# Test it works
python3 -c "import cupy; print(cupy.cuda.Device().name)"
```

---

## File Structure

```text
examples-python/
├── README.md
├── worker.py              # CuPy-based GPU worker
├── worker_numba.py        # Numba-based GPU worker (explicit kernels)
├── mps/
│   ├── run_mps_demo.sh      # MPS with local Python
│   ├── run_mps_docker.sh    # MPS with Docker containers
│   └── run_without_mps.sh   # Baseline comparison
└── basic-sharing/
    ├── Dockerfile
    ├── worker.py
    ├── docker-compose.yml
    └── run_demo.sh
```

---

## CuPy vs Numba

### CuPy (Recommended for simplicity)

```python
import cupy as cp

# NumPy-like API, runs on GPU
data = cp.zeros(1000000, dtype=cp.float32)
result = cp.sin(data) * cp.cos(data)
```

### Numba (For custom kernels)

```python
from numba import cuda
import math

@cuda.jit
def my_kernel(data):
    idx = cuda.grid(1)
    if idx < data.shape[0]:
        data[idx] = math.sin(data[idx])

# Launch kernel
my_kernel[blocks, threads](gpu_array)
```

---

## Examples Output

### Basic Sharing

```text
╔════════════════════════════════════════╗
║  Container: a1b2c3d4e5f6               ║
║  Worker ID: 1                          ║
║  GPU: NVIDIA GeForce GTX 980 Ti        ║
╚════════════════════════════════════════╝
[Worker 1] [14:30:01] Iteration 1/5 - Running kernel...
[Worker 2] [14:30:01] Iteration 1/5 - Running kernel...
[Worker 3] [14:30:01] Iteration 1/5 - Running kernel...
```

### MPS Demo

```text
============================================
  NVIDIA MPS Demo (Docker + Python)
============================================

[Setup] Starting MPS daemon on host...
[Setup] MPS daemon is running

Running 3 Docker workers WITH MPS...

[Worker 1] Starting 3 iterations...
[Worker 2] Starting 3 iterations...
[Worker 3] Starting 3 iterations...
...

============================================
  MPS Docker Demo Complete
  Total time: 4.52s
============================================
```

---

## Why Python for CUDA?

| Aspect | C/CUDA | Python (CuPy/Numba) |
|--------|--------|---------------------|
| Setup | Requires nvcc, compilation | `pip install cupy-cuda12x` |
| Development speed | Slower | Faster iteration |
| Performance | Maximum control | ~90-95% of C performance |
| Debugging | gdb, cuda-gdb | Python debugger + CUDA tools |
| Best for | Production, max perf | Prototyping, ML/data science |

For the GTX 980 Ti sharing demos, Python is simpler and the performance difference is negligible.
