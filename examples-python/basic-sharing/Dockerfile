# Dockerfile for Python GPU sharing demo
# Must use devel image - CuPy needs CUDA headers for JIT compilation
FROM nvidia/cuda:12.6.0-devel-ubuntu22.04

# Install Python and CuPy
RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-pip && \
    pip3 install --no-cache-dir cupy-cuda12x && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the worker script
COPY worker.py .

# Default: run as worker 1 with 5 iterations
ENTRYPOINT ["python3", "worker.py"]
CMD ["1", "5"]
