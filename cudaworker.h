#ifndef CUDAWORKER_H
#define CUDAWORKER_H

#include <QObject>
#include <QThread>
#include <QMutex>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

struct GPUStats {
    float currentFps;
    float avgFps;
    float minFps;
    float maxFps;
    float memoryBandwidth;
    float memoryUsedMB;
    float memoryTotalMB;
    float memoryUsagePercent;
    int coreCount;
    QString gpuName;
};

Q_DECLARE_METATYPE(GPUStats)

class CUDAWorker : public QObject {
    Q_OBJECT

public:
    explicit CUDAWorker(QObject* parent = nullptr);
    ~CUDAWorker();

signals:
    void statsUpdated(const GPUStats& stats);

public slots:
    void startBenchmark();
    void stopBenchmark();

private:
    QMutex m_mutex;
    bool m_running;
    float m_avgFps;
    float m_minFps;
    float m_maxFps;
    int m_sampleCount;
    float m_samples[100];
    int m_sampleIndex;

    void runFLOPsBenchmark(GPUStats& stats);
    void runMemoryBenchmark(GPUStats& stats);
    void updateStats(float fps);
};

#endif
