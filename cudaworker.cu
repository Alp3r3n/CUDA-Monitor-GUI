#include "cudaworker.h"
#include <sys/time.h>
#include <stdlib.h>
#include <QDebug>

#define BLOCK_SIZE 256
#define ARRAY_SIZE (1 << 26)
#define WARMUP_ITERATIONS 10
#define BENCHMARK_ITERATIONS 100

extern __global__ void flopsKernel(float* a, float* b, float* c, int size);
extern __global__ void memoryBandwidthKernel(float* a, float* b, float* c, int size);

CUDAWorker::CUDAWorker(QObject* parent)
    : QObject(parent)
    , m_running(false)
    , m_avgFps(0)
    , m_minFps(1e9f)
    , m_maxFps(0)
    , m_sampleCount(0)
    , m_sampleIndex(0)
{
    qDebug() << "CUDAWorker: Created";
}

CUDAWorker::~CUDAWorker() {
    stopBenchmark();
}

void CUDAWorker::startBenchmark() {
    qDebug() << "CUDAWorker: startBenchmark() called";
    m_running = true;
    
    cudaDeviceProp prop;
    int deviceId;
    cudaGetDevice(&deviceId);
    cudaGetDeviceProperties(&prop, deviceId);
    
    qDebug() << "CUDAWorker: GPU:" << prop.name;
    
    GPUStats stats;
    stats.gpuName = prop.name;
    stats.coreCount = prop.multiProcessorCount * 128;
    stats.memoryTotalMB = prop.totalGlobalMem / (1024.0f * 1024.0f);
    
    size_t freeMem, totalMem;
    cudaMemGetInfo(&freeMem, &totalMem);
    stats.memoryUsedMB = (totalMem - freeMem) / (1024.0f * 1024.0f);
    stats.memoryUsagePercent = (stats.memoryUsedMB / stats.memoryTotalMB) * 100.0f;
    
    qDebug() << "CUDAWorker: Warming up...";
    
    for (int i = 0; i < WARMUP_ITERATIONS; i++) {
        float *d_a, *d_b, *d_c;
        int size = ARRAY_SIZE * sizeof(float);
        cudaMalloc(&d_a, size);
        cudaMalloc(&d_b, size);
        cudaMalloc(&d_c, size);
        
        float *h_a = (float*)malloc(size);
        float *h_b = (float*)malloc(size);
        for (int j = 0; j < ARRAY_SIZE; j++) {
            h_a[j] = (float)(rand() % 100) / 10.0f;
            h_b[j] = (float)(rand() % 100) / 10.0f;
        }
        cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);
        
        int blocks = (ARRAY_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE;
        flopsKernel<<<blocks, BLOCK_SIZE>>>(d_a, d_b, d_c, ARRAY_SIZE);
        memoryBandwidthKernel<<<blocks, BLOCK_SIZE>>>(d_a, d_b, d_c, ARRAY_SIZE);
        cudaDeviceSynchronize();
        
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        free(h_a);
        free(h_b);
    }
    
    qDebug() << "CUDAWorker: Warmup complete, starting benchmark loop";
    
    while (m_running) {
        runFLOPsBenchmark(stats);
        runMemoryBenchmark(stats);
        
        updateStats(stats.currentFps);
        stats.avgFps = m_avgFps;
        stats.minFps = m_minFps;
        stats.maxFps = m_maxFps;
        
        cudaMemGetInfo(&freeMem, &totalMem);
        stats.memoryUsedMB = (totalMem - freeMem) / (1024.0f * 1024.0f);
        stats.memoryUsagePercent = (stats.memoryUsedMB / stats.memoryTotalMB) * 100.0f;
        
        qDebug() << "CUDAWorker: Emitting stats - FPS:" << stats.currentFps;
        emit statsUpdated(stats);
        
        QThread::msleep(500);
    }
    
    qDebug() << "CUDAWorker: Benchmark stopped";
}

void CUDAWorker::stopBenchmark() {
    m_running = false;
}

void CUDAWorker::runFLOPsBenchmark(GPUStats& stats) {
    float *d_a, *d_b, *d_c;
    int size = ARRAY_SIZE * sizeof(float);
    
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);
    
    float *h_a = (float*)malloc(size);
    float *h_b = (float*)malloc(size);
    
    for (int i = 0; i < ARRAY_SIZE; i++) {
        h_a[i] = (float)(rand() % 100) / 10.0f;
        h_b[i] = (float)(rand() % 100) / 10.0f;
    }
    
    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);
    
    int blocks = (ARRAY_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    struct timeval tv_start, tv_end;
    gettimeofday(&tv_start, NULL);
    
    for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
        flopsKernel<<<blocks, BLOCK_SIZE>>>(d_a, d_b, d_c, ARRAY_SIZE);
    }
    cudaDeviceSynchronize();
    
    gettimeofday(&tv_end, NULL);
    
    double elapsed = (tv_end.tv_sec - tv_start.tv_sec) * 1000.0 +
                     (tv_end.tv_usec - tv_start.tv_usec) / 1000.0;
    
    double flops = (double)BENCHMARK_ITERATIONS * ARRAY_SIZE * 32 * 8;
    double gflops = flops / (elapsed * 1e6);
    
    stats.currentFps = (float)gflops;
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
}

void CUDAWorker::runMemoryBenchmark(GPUStats& stats) {
    float *d_a, *d_b, *d_c;
    int size = ARRAY_SIZE * sizeof(float);
    
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);
    
    float *h_a = (float*)malloc(size);
    float *h_b = (float*)malloc(size);
    
    for (int i = 0; i < ARRAY_SIZE; i++) {
        h_a[i] = (float)(rand() % 100) / 10.0f;
        h_b[i] = (float)(rand() % 100) / 10.0f;
    }
    
    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);
    
    int blocks = (ARRAY_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE;
    
    struct timeval tv_start, tv_end;
    gettimeofday(&tv_start, NULL);
    
    for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
        memoryBandwidthKernel<<<blocks, BLOCK_SIZE>>>(d_a, d_b, d_c, ARRAY_SIZE);
    }
    cudaDeviceSynchronize();
    
    gettimeofday(&tv_end, NULL);
    
    double elapsed = (tv_end.tv_sec - tv_start.tv_sec) * 1000.0 +
                     (tv_end.tv_usec - tv_start.tv_usec) / 1000.0;
    
    double bytes = (double)BENCHMARK_ITERATIONS * ARRAY_SIZE * sizeof(float) * 3 * 16;
    double gb_s = bytes / (elapsed * 1e6);
    
    stats.memoryBandwidth = (float)gb_s;
    
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
}

void CUDAWorker::updateStats(float fps) {
    QMutexLocker locker(&m_mutex);
    
    m_samples[m_sampleIndex] = fps;
    m_sampleIndex = (m_sampleIndex + 1) % 100;
    if (m_sampleCount < 100) m_sampleCount++;
    
    float sum = 0, min = 1e9f, max = 0;
    for (int i = 0; i < m_sampleCount; i++) {
        sum += m_samples[i];
        if (m_samples[i] < min) min = m_samples[i];
        if (m_samples[i] > max) max = m_samples[i];
    }
    
    m_avgFps = sum / m_sampleCount;
    m_minFps = min;
    m_maxFps = max;
}
