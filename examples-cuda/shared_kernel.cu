// shared_kernel.cu - Simple CUDA kernel for demonstrating GPU sharing
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

__global__ void workKernel(int *data, int n, int workerId) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Simulate some work with multiple iterations
        for (int i = 0; i < 1000; i++) {
            data[idx] = data[idx] * 2 + workerId;
            data[idx] = data[idx] / 2;
        }
        data[idx] = workerId;
    }
}

int main(int argc, char *argv[]) {
    int workerId = 1;
    int iterations = 5;

    if (argc > 1) workerId = atoi(argv[1]);
    if (argc > 2) iterations = atoi(argv[2]);

    const int N = 1 << 20;  // 1M elements
    size_t size = N * sizeof(int);

    int *d_data;
    cudaMalloc(&d_data, size);
    cudaMemset(d_data, 0, size);

    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;

    printf("[Worker %d] Starting %d iterations...\n", workerId, iterations);

    for (int i = 0; i < iterations; i++) {
        printf("[Worker %d] Iteration %d/%d\n", workerId, i + 1, iterations);

        workKernel<<<numBlocks, blockSize>>>(d_data, N, workerId);
        cudaDeviceSynchronize();

        // Small delay to make sharing more visible
        usleep(500000);  // 500ms
    }

    printf("[Worker %d] Completed!\n", workerId);

    cudaFree(d_data);
    return 0;
}
