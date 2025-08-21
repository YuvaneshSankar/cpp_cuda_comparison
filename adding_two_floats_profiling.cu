#include <bits/stdc++.h>
#include <cuda_runtime.h>

using namespace std;
using namespace std::chrono;

#define CUDA_CHECK(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d -> %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(1); \
  } \
} while(0)

__global__ void kernel(float* A, float* B, float* C) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 1000) {
        C[idx] = A[idx] + B[idx];
    }
}

int main() {
    int n = 1000;
    int size = n * sizeof(float);

    float *h_a, *h_b, *h_c;
    float *d_a, *d_b, *d_c;

    cout << "Starting..." << endl;
    auto t_start = high_resolution_clock::now();

    // --- Step 1: Host malloc ---
    auto t1 = high_resolution_clock::now();
    h_a = (float*)malloc(size);
    h_b = (float*)malloc(size);
    h_c = (float*)malloc(size);
    auto t2 = high_resolution_clock::now();
    cout << "Host malloc: "
         << duration_cast<nanoseconds>(t2 - t1).count() << " ns ("
         << duration_cast<milliseconds>(t2 - t1).count() << " ms)" << endl;

    // --- Step 2: Fill host arrays ---
    auto t3 = high_resolution_clock::now();
    for (int i = 0; i < n; i++) {
        h_a[i] = i * 1.0f;
        h_b[i] = i * 2.0f;
    }
    auto t4 = high_resolution_clock::now();
    cout << "Host initialization: "
         << duration_cast<nanoseconds>(t4 - t3).count() << " ns ("
         << duration_cast<milliseconds>(t4 - t3).count() << " ms)" << endl;

    // --- Step 3: Device malloc ---
    auto t5 = high_resolution_clock::now();
    CUDA_CHECK(cudaMalloc(&d_a, size));
    CUDA_CHECK(cudaMalloc(&d_b, size));
    CUDA_CHECK(cudaMalloc(&d_c, size));
    auto t6 = high_resolution_clock::now();
    cout << "Device malloc: "
         << duration_cast<nanoseconds>(t6 - t5).count() << " ns ("
         << duration_cast<milliseconds>(t6 - t5).count() << " ms)" << endl;

    // --- Step 4: H2D copy ---
    auto t7 = high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice));
    auto t8 = high_resolution_clock::now();
    cout << "Memcpy H2D: "
         << duration_cast<nanoseconds>(t8 - t7).count() << " ns ("
         << duration_cast<milliseconds>(t8 - t7).count() << " ms)" << endl;

    // --- Step 5: Kernel Execution (with CUDA events) ---
    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    cudaEvent_t k_start, k_end;
    CUDA_CHECK(cudaEventCreate(&k_start));
    CUDA_CHECK(cudaEventCreate(&k_end));

    cudaEventRecord(k_start);
    kernel<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c);
    cudaEventRecord(k_end);
    CUDA_CHECK(cudaEventSynchronize(k_end));

    float kernelTime = 0.0f;
    cudaEventElapsedTime(&kernelTime, k_start, k_end); // ms
    cout << "Kernel execution: " << kernelTime * 1e6 << " ns (" << kernelTime << " ms)" << endl;

    CUDA_CHECK(cudaEventDestroy(k_start));
    CUDA_CHECK(cudaEventDestroy(k_end));

    // --- Step 6: D2H copy ---
    auto t9 = high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost));
    auto t10 = high_resolution_clock::now();
    cout << "Memcpy D2H: "
         << duration_cast<nanoseconds>(t10 - t9).count() << " ns ("
         << duration_cast<milliseconds>(t10 - t9).count() << " ms)" << endl;

    // --- Step 7: Print first 10 results ---
    auto t11 = high_resolution_clock::now();
    for (int i = 0; i < 10; i++) {
        printf("%f + %f = %f\n", h_a[i], h_b[i], h_c[i]);
    }
    auto t12 = high_resolution_clock::now();
    cout << "Printing results: "
         << duration_cast<nanoseconds>(t12 - t11).count() << " ns ("
         << duration_cast<milliseconds>(t12 - t11).count() << " ms)" << endl;

    // --- Step 8: Free memory ---
    auto t13 = high_resolution_clock::now();
    free(h_a);
    free(h_b);
    free(h_c);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    auto t14 = high_resolution_clock::now();
    cout << "Memory free: "
         << duration_cast<nanoseconds>(t14 - t13).count() << " ns ("
         << duration_cast<milliseconds>(t14 - t13).count() << " ms)" << endl;

    // --- Total runtime ---
    auto t_end = high_resolution_clock::now();
    cout << "Total runtime: "
         << duration_cast<nanoseconds>(t_end - t_start).count() << " ns ("
         << duration_cast<milliseconds>(t_end - t_start).count() << " ms)" << endl;

    return 0;
}
