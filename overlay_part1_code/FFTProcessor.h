#ifndef FFTPROCESSOR_H
#define FFTPROCESSOR_H
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

#include <complex>  
#include "FFTProcessor_CUDA.cuh"
#include <cufft.h>

namespace fs = std::filesystem;

struct BoundingBox {
    float x, y, w, h;
    BoundingBox(float x_, float y_, float w_, float h_) : x(x_), y(y_), w(w_), h(h_) {}
};


struct FFTHelper {
    std::vector<double> frequencies;
    std::vector<double> magnitude;
    std::vector<std::complex<double>> complexSpectrum; 
    double peakPhase = 0.0;                            
    double deltaX = 0.0;                               
};

class FFTProcessor {
public:
    FFTProcessor(const cv::Mat& image,
        const std::string& outputDir,
        const std::vector<cv::Rect2f>& boundingBoxes);
    ~FFTProcessor();
    const std::vector<double>& getDeltaXs() const { return deltaXS_; }
    void run();

private:
    void computeAverageGray();
    void processSignals();
    void applyWindow(std::vector<double>& signal, const std::string& windowType);
    void zeroPad(std::vector<double>& signal, int targetLength);
    FFTHelper computeFFT(const std::vector<double>& signal, double samplingRate);
    void saveFFTResults();

    
    void computeFFT_GPU(const std::vector<double>& signal, FFTHelper& result, double samplingRate);

    
    void printTiming() const;

    
    void calculatePhaseDifference(FFTHelper& left, const FFTHelper& right);  

private:
    std::vector<double> deltaXS_;
    std::string imagePath_;
    std::string outputDir_;
    cv::Mat image_;
    cv::Mat imageRGB_;
    cv::Mat imageGray_;
    std::vector<cv::Rect2f> boundingBoxes_;
    std::vector<cv::Rect2f> bigBoxes_;
    std::vector<std::vector<double>> avgGraies_;
    std::vector<std::vector<float>> xRanges_;
    std::vector<FFTHelper> fftResults_;

    struct TimingResult {
        float initTime;
        float memcpyHtoD;
        float fftExec;
        float memcpyDtoH;
        float totalTime;
    };

    TimingResult lastTiming_;

    
    cufftHandle fftPlan_;
    cufftDoubleReal* d_signal_ = nullptr;
    cufftDoubleComplex* d_fftResult_ = nullptr;
    bool cufftInitialized_ = false;
};

#endif // FFTPROCESSOR_H