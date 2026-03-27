# CUDA Monitor GUI

A real-time GPU monitoring dashboard built with Qt5 and CUDA. Monitors CUDA core performance, memory usage, and bandwidth with live charts.

## Features

- Real-time FPS (GFLOPS/s) monitoring
- GPU information display (name, CUDA cores, memory)
- Memory usage and bandwidth tracking
- Live FPS history chart
- Dark theme UI
- Start/Stop benchmark control

## Requirements

- CUDA Toolkit 12.x
- Qt5 with Charts module
- CMake 3.18+
- NVIDIA GPU with compute capability 7.0+

## Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=75
make
```

## Run

```bash
./cuda_monitor_gui
```

## Build with Custom CUDA Path

```bash
cmake .. -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/path/to/nvcc
```

## Install Qt5 (Ubuntu/Debian)

```bash
sudo apt install qtbase5-dev qtcharts5-dev
```

## Screenshots

The dashboard displays:
- GPU name and CUDA core count
- Current/Average/Min/Max FPS
- Memory usage with progress bar
- Memory bandwidth (GB/s)
- Live FPS chart with 60-sample history

## License

MIT License
