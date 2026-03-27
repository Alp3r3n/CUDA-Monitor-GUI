#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>
#include <QtCharts/QChartView>
#include <QtCharts/QLineSeries>
#include <QtCharts/QValueAxis>
#include <QTimer>
#include <QLabel>
#include <QProgressBar>
#include <QPushButton>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QFont>

#include "cudaworker.h"

QT_CHARTS_USE_NAMESPACE

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow();

private slots:
    void onStatsUpdated(const GPUStats& stats);
    void toggleBenchmark();

private:
    void setupUI();
    void setupChart();
    void updateStyleSheet();

    QWidget* centralWidget;
    QVBoxLayout* mainLayout;
    
    QLabel* gpuNameLabel;
    QLabel* coreCountLabel;
    QLabel* currentFpsLabel;
    QLabel* avgFpsLabel;
    QLabel* minFpsLabel;
    QLabel* maxFpsLabel;
    QLabel* memoryUsageLabel;
    QLabel* memoryBandwidthLabel;
    
    QProgressBar* fpsProgressBar;
    QProgressBar* memoryProgressBar;
    
    QPushButton* startStopButton;
    
    QChart* chart;
    QLineSeries* series;
    QChartView* chartView;
    QValueAxis* axisX;
    QValueAxis* axisY;
    
    QThread* workerThread;
    CUDAWorker* worker;
    
    int dataIndex;
    bool isRunning;
};

#endif
