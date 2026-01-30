# Dockerfile for basic GPU sharing demo
FROM nvidia/cuda:12.6.0-devel-ubuntu22.04

WORKDIR /app

# Copy the CUDA source
COPY worker.cu .

# Compile for GTX 980 Ti (sm_52)
RUN nvcc -arch=sm_52 -o worker worker.cu

# Default: run as worker 1 with 5 iterations
CMD ["./worker", "1", "5"]
