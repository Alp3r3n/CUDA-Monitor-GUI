cmake_minimum_required(VERSION 3.18)
project(CUDAMonitorGUI LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

find_package(Qt5 REQUIRED COMPONENTS Widgets Charts)

set(CMAKE_CUDA_ARCHITECTURES 75)

include_directories(${CMAKE_SOURCE_DIR})
include_directories(/usr/local/cuda-12.8/include)

qt5_wrap_ui(UI_HEADERS mainwindow.ui)

add_library(cudakernels OBJECT cudakernels.cu)

add_executable(cuda_monitor_gui 
    main.cpp 
    mainwindow.cpp 
    cudaworker.cu
    ${UI_HEADERS}
)

target_link_libraries(cuda_monitor_gui 
    Qt5::Widgets 
    Qt5::Charts 
    cudakernels
    cudart
)
