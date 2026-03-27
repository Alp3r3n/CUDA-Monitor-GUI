#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>

#define BLOCK_SIZE 256
#define ARRAY_SIZE (1 << 26)

__global__ void flopsKernel(float* a, float* b, float* c, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < size; i += stride) {
        float val1 = a[i];
        float val2 = b[i];
        float val3 = c[i];

        for (int j = 0; j < 8; j++) {
            val1 = val1 * val2 + val3;
            val1 = sinf(val1) + cosf(val1);
            val1 = sqrtf(val1 + 1.0f);
            val1 = val1 * val2 - val3;
        }
        c[i] = val1;
    }
}

__global__ void memoryBandwidthKernel(float* a, float* b, float* c, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < size; i += stride) {
        float val = a[i];
        for (int j = 0; j < 16; j++) {
            val = val * 1.001f + b[i];
            b[i] = val;
        }
        c[i] = val;
    }
}
