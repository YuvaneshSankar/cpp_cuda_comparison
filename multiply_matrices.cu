#include <bits/stdc++.h>
#include <cuda_runtime.h>

using namespace std::chrono;
using namespace std;

#define CUDA_CHECK(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d -> %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(1); \
  } \
} while(0)

__global__ void kernel(float* A, float* B , float* C){
    int idx= threadIdx.x + blockIdx.x * blockDim.x;
    //as we have now 1024 threads so these extra 24 threads try to access out-of-bounds memory (A[idx], B[idx], C[idx]), which causes undefined behavior / memory errors.
    if(idx<1000){
        C[idx]=A[idx]*B[idx];
    }
}
int main() {
    int n=1000;
    int size=1000 * sizeof(float); // therfore 4000 bytes

    // h-> host_memory(CPU RAM)
    //these are pointers pointing the data inside the RAM
    float *h_a,*h_b,*h_c;
    
    cout<<"Starting..."<<endl;
    auto time1 = high_resolution_clock::now();

    // allocate space for storing these in RAM in cpu
    //malloc returns pointer
    h_a=(float*)malloc(size); //h_a points to the first float in an allocated memory block,then we will have 4000 floats going after that 
    h_b=(float*)malloc(size);
    h_c=(float*)malloc(size);


    // Fill h_a and h_b with data
    for (int i = 0; i < n; i++) {
        h_a[i] = i * 1.0f;
        h_b[i] = i * 2.0f;   
    }


    //d-> device_memory(GPU VRAM)    
    //these pointers are poiting data inside the VRAM in GPU
    float *d_a,*d_b,*d_c;
    //allocate devie memoery 
    //cudaMalloc does not return a pointer.Instead, it returns an error code (e.g., cudaSuccess if OK).
    //the address we are passing &d_a is the address that it is stored directly in vram also.
    CUDA_CHECK(cudaMalloc(&d_a, size));
    CUDA_CHECK(cudaMalloc(&d_b, size));
    CUDA_CHECK(cudaMalloc(&d_c, size));

    //lets copy the data from CPU RAM to GPU VRAM
    CUDA_CHECK(cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice));


    //Launch kernel with say 1000 threads (in blocks of 256)
    //so our needed size is 1000 so lets we need 1000 threads
    //so this 4 blocks of 256 threads if more than enough (1024 threads)
    //1000+255/256 =~ 4 (integer division)

    //call the kernel function
    int threadsPerBlock=256;
    int blocksPerGrid=(n+threadsPerBlock-1)/threadsPerBlock;
    kernel<<<blocksPerGrid, threadsPerBlock>>>(d_a,d_b,d_c); 

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());


    //now copy the result to from GPU VRAM to CPU RAM
    CUDA_CHECK(cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost));

    for (int i = 0; i < 10; i++) {
        printf("%f + %f = %f\n", h_a[i], h_b[i], h_c[i]);
    }


    //free the memoery in ram and vram
    free(h_a);
    free(h_b);
    free(h_c);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    auto time2 = high_resolution_clock::now();

    auto durations = duration_cast<milliseconds>(time2-time1);
    cout<<"Ending with "<<durations.count()<<" milliseconds(ms)"<<endl;
    return 0;
}



