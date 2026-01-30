# Makefile for GTX 980 Ti CUDA Examples
# Runs GPU sharing demos (MPS and Basic Sharing) in C and Python

.PHONY: all check deps help \
        mps mps-c mps-python mps-docker \
        basic basic-c basic-python \
        baseline baseline-c baseline-python \
        build build-c build-python \
        clean clean-c clean-python clean-docker \
        lint lint-install

# Default target
all: check
	@echo ""
	@echo "Dependencies OK. Run 'make help' to see available targets."

#──────────────────────────────────────────────────────────────────────────────
# Help
#──────────────────────────────────────────────────────────────────────────────
help:
	@echo "GTX 980 Ti GPU Sharing Examples"
	@echo "================================"
	@echo ""
	@echo "Setup:"
	@echo "  make check          - Check all dependencies"
	@echo "  make deps           - Show how to install dependencies"
	@echo ""
	@echo "Run Examples:"
	@echo "  make mps            - Run MPS demo (Docker/Python)"
	@echo "  make mps-c          - Run MPS demo (C version, needs local CUDA)"
	@echo "  make mps-python     - Run MPS demo (local Python + CuPy)"
	@echo "  make mps-docker     - Run MPS demo (Docker containers)"
	@echo ""
	@echo "  make basic          - Run basic sharing demo (Docker/Python)"
	@echo "  make basic-c        - Run basic sharing demo (C version)"
	@echo "  make basic-python   - Run basic sharing demo (Python version)"
	@echo ""
	@echo "  make baseline       - Run without MPS (for comparison)"
	@echo "  make baseline-c     - Run without MPS (C version)"
	@echo "  make baseline-python- Run without MPS (Python version)"
	@echo ""
	@echo "Build:"
	@echo "  make build          - Build all Docker images"
	@echo "  make build-c        - Compile C examples (requires nvcc or Docker)"
	@echo "  make build-python   - Build Python Docker images"
	@echo ""
	@echo "Clean:"
	@echo "  make clean          - Clean all build artifacts"
	@echo "  make clean-docker   - Remove Docker images"
	@echo ""
	@echo "Linting:"
	@echo "  make lint-install   - Install pre-commit hooks"
	@echo "  make lint           - Run all linters"
	@echo ""

#──────────────────────────────────────────────────────────────────────────────
# Dependency Checks
#──────────────────────────────────────────────────────────────────────────────
check: check-docker check-nvidia-toolkit check-gpu
	@echo ""
	@echo "✓ All dependencies satisfied"

check-docker:
	@printf "Checking Docker... "
	@if command -v docker >/dev/null 2>&1; then \
		echo "✓ $(shell docker --version)"; \
	else \
		echo "✗ Docker not found"; \
		echo "  Install: https://docs.docker.com/engine/install/"; \
		exit 1; \
	fi

check-nvidia-toolkit:
	@printf "Checking NVIDIA Container Toolkit... "
	@if docker info 2>/dev/null | grep -q "Runtimes.*nvidia\|nvidia-container-runtime"; then \
		echo "✓ installed"; \
	elif docker info 2>/dev/null | grep -qi nvidia; then \
		echo "✓ installed"; \
	else \
		echo "✗ not found"; \
		echo "  Run 'make deps' for installation instructions"; \
		exit 1; \
	fi

check-gpu:
	@printf "Checking GPU access... "
	@if docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi >/dev/null 2>&1; then \
		GPU_NAME=$$(docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1); \
		echo "✓ $$GPU_NAME"; \
	else \
		echo "✗ cannot access GPU"; \
		echo "  Ensure NVIDIA drivers and Container Toolkit are installed"; \
		exit 1; \
	fi

check-local-cuda:
	@printf "Checking local CUDA (nvcc)... "
	@if command -v nvcc >/dev/null 2>&1; then \
		echo "✓ $(shell nvcc --version | grep release | sed 's/.*release /CUDA /' | sed 's/,.*//'))"; \
	else \
		echo "✗ not found (will use Docker for compilation)"; \
	fi

check-local-python:
	@printf "Checking local Python + CuPy... "
	@if python3 -c "import cupy; print(f'✓ CuPy {cupy.__version__}')" 2>/dev/null; then \
		:; \
	else \
		echo "✗ not found (use Docker targets instead)"; \
	fi

deps:
	@echo "Installing NVIDIA Container Toolkit"
	@echo "===================================="
	@echo ""
	@echo "Run these commands:"
	@echo ""
	@echo "# Add NVIDIA GPG key and repository"
	@echo "curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \\"
	@echo "  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg"
	@echo ""
	@echo "curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \\"
	@echo "  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \\"
	@echo "  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list"
	@echo ""
	@echo "# Install"
	@echo "sudo apt-get update"
	@echo "sudo apt-get install -y nvidia-container-toolkit"
	@echo ""
	@echo "# Configure Docker"
	@echo "sudo nvidia-ctk runtime configure --runtime=docker"
	@echo "sudo systemctl restart docker"
	@echo ""
	@echo "# Verify"
	@echo "docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi"

#──────────────────────────────────────────────────────────────────────────────
# Build Targets
#──────────────────────────────────────────────────────────────────────────────
build: build-c build-python

build-c: examples/shared_kernel

examples/shared_kernel: examples/shared_kernel.cu
	@echo "Building C examples..."
	@if command -v nvcc >/dev/null 2>&1; then \
		nvcc -arch=sm_52 -o examples/shared_kernel examples/shared_kernel.cu; \
	else \
		echo "Using Docker to compile..."; \
		docker run --rm -v $(PWD)/examples:/workspace -w /workspace \
			nvidia/cuda:12.6.0-devel-ubuntu22.04 \
			nvcc -arch=sm_52 -o shared_kernel shared_kernel.cu; \
	fi
	@echo "✓ Built examples/shared_kernel"

build-python:
	@echo "Building Python Docker images..."
	cd examples-python/basic-sharing && docker compose build
	@echo "✓ Built Python containers"

#──────────────────────────────────────────────────────────────────────────────
# MPS Demos
#──────────────────────────────────────────────────────────────────────────────
mps: mps-docker

mps-c: build-c
	@echo "Running MPS demo (C version)..."
	./examples/mps/run_mps_demo.sh

mps-python:
	@echo "Running MPS demo (local Python)..."
	./examples-python/mps/run_mps_demo.sh

mps-docker: check
	@echo "Running MPS demo (Docker)..."
	./examples-python/mps/run_mps_docker.sh

#──────────────────────────────────────────────────────────────────────────────
# Basic Sharing Demos
#──────────────────────────────────────────────────────────────────────────────
basic: basic-python

basic-c: build-c
	@echo "Running basic sharing demo (C version)..."
	./examples/basic-sharing/run_demo.sh

basic-python: check
	@echo "Running basic sharing demo (Python)..."
	./examples-python/basic-sharing/run_demo.sh

#──────────────────────────────────────────────────────────────────────────────
# Baseline (No MPS) for Comparison
#──────────────────────────────────────────────────────────────────────────────
baseline: baseline-python

baseline-c: build-c
	@echo "Running baseline (no MPS, C version)..."
	./examples/mps/run_without_mps.sh

baseline-python:
	@echo "Running baseline (no MPS, Python)..."
	./examples-python/mps/run_without_mps.sh

#──────────────────────────────────────────────────────────────────────────────
# Clean
#──────────────────────────────────────────────────────────────────────────────
clean: clean-c clean-python

clean-c:
	@echo "Cleaning C build artifacts..."
	rm -f examples/shared_kernel
	rm -f examples/basic-sharing/worker

clean-python:
	@echo "Cleaning Python artifacts..."
	find examples-python -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find examples-python -type f -name "*.pyc" -delete 2>/dev/null || true

clean-docker:
	@echo "Removing Docker images..."
	docker rmi -f cuda-python-worker 2>/dev/null || true
	docker rmi -f cuda-mps-demo 2>/dev/null || true
	docker rmi -f cuda-baseline-demo 2>/dev/null || true
	cd examples/basic-sharing && docker compose down --rmi all 2>/dev/null || true
	cd examples-python/basic-sharing && docker compose down --rmi all 2>/dev/null || true
	@echo "✓ Docker images removed"

#──────────────────────────────────────────────────────────────────────────────
# Linting / Pre-commit
#──────────────────────────────────────────────────────────────────────────────
lint-install:
	@echo "Installing pre-commit..."
	pip install pre-commit
	pre-commit install
	@echo "✓ Pre-commit hooks installed"

lint:
	@echo "Running pre-commit on all files..."
	pre-commit run --all-files
