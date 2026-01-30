// worker.cu - CUDA worker for container sharing demo
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <time.h>

__global__ void computeKernel(float *data, int n, int workerId) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Do some computation
        float val = (float)idx;
        for (int i = 0; i < 500; i++) {
            val = sinf(val) * cosf(val) + workerId;
        }
        data[idx] = val;
    }
}

int main(int argc, char *argv[]) {
    int workerId = 1;
    int iterations = 5;

    if (argc > 1) workerId = atoi(argv[1]);
    if (argc > 2) iterations = atoi(argv[2]);

    // Get hostname (container ID in Docker)
    char hostname[256];
    gethostname(hostname, sizeof(hostname));

    // Print GPU info
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    printf("╔════════════════════════════════════════╗\n");
    printf("║  Container: %.12s               ║\n", hostname);
    printf("║  Worker ID: %-3d                        ║\n", workerId);
    printf("║  GPU: %-33s║\n", prop.name);
    printf("╚════════════════════════════════════════╝\n");

    const int N = 1 << 22;  // 4M elements
    size_t size = N * sizeof(float);

    float *d_data;
    cudaMalloc(&d_data, size);

    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;

    printf("[Worker %d] Starting %d iterations...\n", workerId, iterations);

    for (int i = 0; i < iterations; i++) {
        time_t now = time(NULL);
        struct tm *t = localtime(&now);

        printf("[Worker %d] [%02d:%02d:%02d] Iteration %d/%d - Running kernel...\n",
               workerId, t->tm_hour, t->tm_min, t->tm_sec, i + 1, iterations);

        computeKernel<<<numBlocks, blockSize>>>(d_data, N, workerId);
        cudaDeviceSynchronize();

        // Check for errors
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("[Worker %d] CUDA Error: %s\n", workerId, cudaGetErrorString(err));
        }

        // Sleep to simulate longer workload and show interleaving
        sleep(1);
    }

    printf("[Worker %d] ✓ Completed successfully!\n", workerId);

    cudaFree(d_data);
    return 0;
}
