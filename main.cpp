#include <QApplication>
#include "mainwindow.h"
#include "cudaworker.h"

int main(int argc, char *argv[]) {
    QApplication app(argc, argv);
    
    qRegisterMetaType<GPUStats>();
    
    app.setApplicationName("CUDA Monitor");
    app.setApplicationVersion("1.0");
    app.setQuitOnLastWindowClosed(true);
    
    MainWindow window;
    window.show();
    
    return app.exec();
}
