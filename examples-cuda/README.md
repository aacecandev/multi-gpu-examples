# GPU Sharing Examples for GTX 980 Ti

Two methods for sharing your GPU between multiple processes/containers.

## Prerequisites

1. NVIDIA drivers installed
2. CUDA toolkit (for MPS example)
3. Docker + NVIDIA Container Toolkit (for basic sharing example)

```bash
# Install NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

---

## 1. MPS (Multi-Process Service)

**Best for:** Multiple CUDA processes on the same machine that need efficient GPU sharing.

```bash
cd mps/

# Run with MPS (optimized)
./run_mps_demo.sh

# Compare: run without MPS
./run_without_mps.sh
```

### How MPS Works

```text
Without MPS:                    With MPS:
┌─────────────┐                ┌─────────────┐
│  Process 1  │                │  Process 1  │
│  [Context]  │                │      │      │
└──────┬──────┘                └──────┼──────┘
       │                              │
┌──────▼──────┐                ┌──────▼──────┐
│  Process 2  │                │  MPS Server │◄── Shared Context
│  [Context]  │                │             │
└──────┬──────┘                └──────┼──────┘
       │                              │
┌──────▼──────┐                ┌──────▼──────┐
│  Process 3  │                │  Process 2  │
│  [Context]  │                │  Process 3  │
└──────┬──────┘                └──────┼──────┘
       │                              │
┌──────▼──────┐                ┌──────▼──────┐
│     GPU     │                │     GPU     │
│ (switching) │                │ (concurrent)│
└─────────────┘                └─────────────┘
```

### MPS Benefits

- Reduced context switch overhead
- Concurrent kernel execution
- Lower latency
- Better GPU utilization

---

## 2. Basic Container Sharing

**Best for:** Quick multi-container setups where isolation isn't critical.

```bash
cd basic-sharing/

# Run the demo
./run_demo.sh

# Or manually with docker compose
docker compose up --build
```

### What You'll See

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

### Limitations

- **No memory isolation** - one container can exhaust GPU memory
- **No compute isolation** - one container can monopolize the GPU
- **No priority control** - all containers are equal

---

## Comparison

| Feature | MPS | Basic Sharing |
|---------|-----|---------------|
| Context overhead | Low (shared) | High (separate) |
| Concurrent kernels | Yes | Limited |
| Memory isolation | No | No |
| Compute isolation | No | No |
| Setup complexity | Medium | Low |
| Container support | Yes | Yes |
| GTX 980 Ti | ✅ | ✅ |

---

## Not Available on 980 Ti

These features require newer GPUs:

- **Time Slicing** (K8s GPU Operator) - Requires Pascal (GTX 10xx) or newer
- **MIG** (Multi-Instance GPU) - Requires Ampere (A100) or newer
