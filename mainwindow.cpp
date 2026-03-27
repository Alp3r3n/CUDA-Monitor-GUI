#include "mainwindow.h"
#include <QGuiApplication>
#include <QScreen>
#include <QDebug>

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent)
    , dataIndex(0)
    , isRunning(false)
{
    qDebug() << "MainWindow: Starting...";
    
    setWindowTitle("CUDA Core Monitor - GPU Dashboard");
    setMinimumSize(900, 700);
    
    QScreen* screen = QGuiApplication::primaryScreen();
    QRect screenGeometry = screen->geometry();
    int x = (screenGeometry.width() - width()) / 2;
    int y = (screenGeometry.height() - height()) / 2;
    move(x, y);
    
    centralWidget = new QWidget(this);
    setCentralWidget(centralWidget);
    
    mainLayout = new QVBoxLayout(centralWidget);
    mainLayout->setSpacing(15);
    mainLayout->setContentsMargins(20, 20, 20, 20);
    
    setupUI();
    setupChart();
    updateStyleSheet();
    
    qDebug() << "MainWindow: Creating worker thread...";
    
    workerThread = new QThread(this);
    worker = new CUDAWorker();
    worker->moveToThread(workerThread);
    
    connect(workerThread, &QThread::started, worker, &CUDAWorker::startBenchmark);
    connect(worker, &CUDAWorker::statsUpdated, this, &MainWindow::onStatsUpdated, Qt::QueuedConnection);
    
    qDebug() << "MainWindow: Starting worker thread...";
    workerThread->start();
    isRunning = true;
    startStopButton->setText("Stop Benchmark");
    
    qDebug() << "MainWindow: Initialization complete";
}

MainWindow::~MainWindow() {
    worker->stopBenchmark();
    workerThread->quit();
    workerThread->wait();
    delete worker;
}

void MainWindow::setupUI() {
    QFont titleFont("Segoe UI", 18, QFont::Bold);
    QFont labelFont("Segoe UI", 11);
    QFont valueFont("Segoe UI", 14, QFont::Bold);
    
    QLabel* titleLabel = new QLabel("CUDA Core FPS Monitor", this);
    titleLabel->setFont(titleFont);
    titleLabel->setAlignment(Qt::AlignCenter);
    titleLabel->setStyleSheet("color: #00d4ff; background: transparent;");
    mainLayout->addWidget(titleLabel);
    
    QGroupBox* gpuInfoGroup = new QGroupBox("GPU Information", this);
    gpuInfoGroup->setFont(labelFont);
    QGridLayout* gpuInfoLayout = new QGridLayout(gpuInfoGroup);
    
    gpuNameLabel = new QLabel("Loading...", this);
    coreCountLabel = new QLabel("CUDA Cores: --", this);
    
    gpuInfoLayout->addWidget(gpuNameLabel, 0, 0, 1, 2);
    gpuInfoLayout->addWidget(coreCountLabel, 1, 0, 1, 2);
    
    mainLayout->addWidget(gpuInfoGroup);
    
    QGroupBox* fpsGroup = new QGroupBox("FPS Performance", this);
    fpsGroup->setFont(labelFont);
    QGridLayout* fpsLayout = new QGridLayout(fpsGroup);
    
    currentFpsLabel = new QLabel("Current: 0.00 GFLOPS/s", this);
    avgFpsLabel = new QLabel("Average: 0.00 GFLOPS/s", this);
    minFpsLabel = new QLabel("Min: 0.00 GFLOPS/s", this);
    maxFpsLabel = new QLabel("Max: 0.00 GFLOPS/s", this);
    
    currentFpsLabel->setFont(valueFont);
    avgFpsLabel->setFont(labelFont);
    minFpsLabel->setFont(labelFont);
    maxFpsLabel->setFont(labelFont);
    
    fpsLayout->addWidget(currentFpsLabel, 0, 0, 1, 2);
    fpsLayout->addWidget(avgFpsLabel, 1, 0);
    fpsLayout->addWidget(minFpsLabel, 1, 1);
    fpsLayout->addWidget(maxFpsLabel, 2, 0, 1, 2);
    
    fpsProgressBar = new QProgressBar(this);
    fpsProgressBar->setRange(0, 100);
    fpsProgressBar->setValue(0);
    fpsProgressBar->setTextVisible(false);
    fpsProgressBar->setMinimumHeight(30);
    fpsLayout->addWidget(fpsProgressBar, 3, 0, 1, 2);
    
    mainLayout->addWidget(fpsGroup);
    
    QGroupBox* memoryGroup = new QGroupBox("Memory & Bandwidth", this);
    memoryGroup->setFont(labelFont);
    QGridLayout* memoryLayout = new QGridLayout(memoryGroup);
    
    memoryUsageLabel = new QLabel("Memory: 0 MB / 0 MB (0%)", this);
    memoryBandwidthLabel = new QLabel("Bandwidth: 0.00 GB/s", this);
    
    memoryUsageLabel->setFont(labelFont);
    memoryBandwidthLabel->setFont(labelFont);
    
    memoryLayout->addWidget(memoryUsageLabel, 0, 0, 1, 2);
    memoryLayout->addWidget(memoryBandwidthLabel, 1, 0, 1, 2);
    
    memoryProgressBar = new QProgressBar(this);
    memoryProgressBar->setRange(0, 100);
    memoryProgressBar->setValue(0);
    memoryProgressBar->setTextVisible(true);
    memoryProgressBar->setMinimumHeight(25);
    memoryLayout->addWidget(memoryProgressBar, 2, 0, 1, 2);
    
    mainLayout->addWidget(memoryGroup);
    
    QHBoxLayout* buttonLayout = new QHBoxLayout();
    buttonLayout->addStretch();
    
    startStopButton = new QPushButton("Stop Benchmark", this);
    startStopButton->setFont(labelFont);
    startStopButton->setMinimumSize(150, 40);
    connect(startStopButton, &QPushButton::clicked, this, &MainWindow::toggleBenchmark);
    
    buttonLayout->addWidget(startStopButton);
    buttonLayout->addStretch();
    
    mainLayout->addLayout(buttonLayout);
}

void MainWindow::setupChart() {
    QGroupBox* chartGroup = new QGroupBox("FPS History", this);
    QVBoxLayout* chartLayout = new QVBoxLayout(chartGroup);
    
    chart = new QChart();
    chart->setBackgroundBrush(QBrush(QColor(30, 30, 30)));
    chart->setPlotAreaBackgroundBrush(QBrush(QColor(40, 40, 40)));
    chart->setPlotAreaBackgroundVisible(true);
    chart->legend()->hide();
    
    series = new QLineSeries();
    series->setName("FPS");
    series->setColor(QColor(0, 212, 255));
    series->setPen(QPen(QColor(0, 212, 255), 2));
    
    QList<QPointF> points;
    for (int i = 0; i < 60; i++) {
        points.append(QPointF(i, 0));
    }
    series->append(points);
    
    chart->addSeries(series);
    
    axisX = new QValueAxis();
    axisX->setRange(0, 60);
    axisX->setLabelFormat("");
    axisX->setGridLineColor(QColor(60, 60, 60));
    axisX->setLabelsColor(QColor(180, 180, 180));
    axisX->setLinePenColor(QColor(60, 60, 60));
    
    axisY = new QValueAxis();
    axisY->setRange(0, 5000);
    axisY->setLabelFormat("%.0f");
    axisY->setTitleText("GFLOPS/s");
    axisY->setTitleBrush(QBrush(QColor(180, 180, 180)));
    axisY->setLabelsColor(QColor(180, 180, 180));
    axisY->setGridLineColor(QColor(60, 60, 60));
    axisY->setLinePenColor(QColor(60, 60, 60));
    
    chart->addAxis(axisX, Qt::AlignBottom);
    chart->addAxis(axisY, Qt::AlignLeft);
    series->attachAxis(axisX);
    series->attachAxis(axisY);
    
    chartView = new QChartView(chart);
    chartView->setRenderHint(QPainter::Antialiasing);
    chartView->setMinimumHeight(200);
    chartView->setBackgroundBrush(QBrush(QColor(40, 40, 40)));
    
    chartLayout->addWidget(chartView);
    mainLayout->addWidget(chartGroup);
}

void MainWindow::updateStyleSheet() {
    setStyleSheet(R"(
        QMainWindow {
            background-color: #1a1a1a;
        }
        QGroupBox {
            color: #00d4ff;
            border: 2px solid #00d4ff;
            border-radius: 8px;
            margin-top: 10px;
            padding-top: 10px;
            background-color: #252525;
            font-weight: bold;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            subcontrol-position: top left;
            padding: 0 5px;
        }
        QLabel {
            color: #e0e0e0;
            background: transparent;
        }
        QProgressBar {
            border: 1px solid #444;
            border-radius: 5px;
            background-color: #333;
            text-align: center;
        }
        QProgressBar::chunk {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #00d4ff, stop:0.5 #00ff88, stop:1 #00d4ff);
            border-radius: 4px;
        }
        QPushButton {
            background-color: #00d4ff;
            color: #1a1a1a;
            border: none;
            border-radius: 5px;
            padding: 8px 20px;
            font-weight: bold;
        }
        QPushButton:hover {
            background-color: #00ffaa;
        }
        QPushButton:pressed {
            background-color: #0099cc;
        }
    )");
}

void MainWindow::onStatsUpdated(const GPUStats& stats) {
    qDebug() << "MainWindow: onStatsUpdated - FPS:" << stats.currentFps;
    gpuNameLabel->setText(QString("<b>GPU:</b> %1").arg(stats.gpuName));
    coreCountLabel->setText(QString("<b>CUDA Cores:</b> %1").arg(stats.coreCount));
    
    currentFpsLabel->setText(QString("Current: <span style='color: #00ff88;'>%1</span> GFLOPS/s").arg(stats.currentFps, 0, 'f', 2));
    avgFpsLabel->setText(QString("Average: %1 GFLOPS/s").arg(stats.avgFps, 0, 'f', 2));
    minFpsLabel->setText(QString("Min: <span style='color: #ff6b6b;'>%1</span> GFLOPS/s").arg(stats.minFps, 0, 'f', 2));
    maxFpsLabel->setText(QString("Max: <span style='color: #00ff88;'>%1</span> GFLOPS/s").arg(stats.maxFps, 0, 'f', 2));
    
    int fpsPercent = qMin(100, int((stats.currentFps / stats.maxFps) * 100));
    fpsProgressBar->setValue(fpsPercent);
    
    memoryUsageLabel->setText(QString("Memory: %1 MB / %2 MB (%3%)")
        .arg(stats.memoryUsedMB, 0, 'f', 1)
        .arg(stats.memoryTotalMB, 0, 'f', 1)
        .arg(stats.memoryUsagePercent, 0, 'f', 1));
    
    memoryBandwidthLabel->setText(QString("Bandwidth: <span style='color: #bf7fff;'>%1</span> GB/s").arg(stats.memoryBandwidth, 0, 'f', 2));
    memoryProgressBar->setValue(int(stats.memoryUsagePercent));
    
    if (stats.maxFps > 0) {
        axisY->setRange(0, stats.maxFps * 1.2);
    }
    
    QList<QPointF> points = series->points();
    if (points.size() >= 60) {
        points.removeAt(0);
        for (int i = 0; i < points.size(); i++) {
            points[i].setX(i);
        }
    }
    points.append(QPointF(points.size(), stats.currentFps));
    series->replace(points);
}

void MainWindow::toggleBenchmark() {
    if (isRunning) {
        worker->stopBenchmark();
        startStopButton->setText("Start Benchmark");
        isRunning = false;
    } else {
        workerThread->start();
        startStopButton->setText("Stop Benchmark");
        isRunning = true;
    }
}
