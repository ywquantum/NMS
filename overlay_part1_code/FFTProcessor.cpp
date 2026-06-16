#include "FFTProcessor.h"
#include <cmath>
#include <algorithm>
#include <numeric>  
#include <chrono>
#include <cuda_runtime_api.h>
#include <cuda_profiler_api.h>
#define USE_CUDA


//WINDOW TYPE
#define WINDOW_TYPE "blackman"

// FFT
#define TARGET_FFT_LENGTH 1024

//Sampling rate ：cycles/pixel
#define SAMPLING_RATE 1.0

static float interpolatePixel(const cv::Mat& img, float y, float x) {
    if (x < 0 || y < 0 || x >= img.cols - 1 || y >= img.rows - 1) {
        int xi = std::max(0, std::min(static_cast<int>(x), img.cols - 1));
        int yi = std::max(0, std::min(static_cast<int>(y), img.rows - 1));
        return static_cast<float>(img.at<uchar>(yi, xi));
    }

    int x0 = static_cast<int>(x);
    int y0 = static_cast<int>(y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float wx = x - x0;
    float wy = y - y0;

    float I00 = img.at<uchar>(y0, x0);
    float I01 = img.at<uchar>(y0, x1);
    float I10 = img.at<uchar>(y1, x0);
    float I11 = img.at<uchar>(y1, x1);

    return (1 - wx) * (1 - wy) * I00 +
        wx * (1 - wy) * I01 +
        (1 - wx) * wy * I10 +
        wx * wy * I11;
}

FFTProcessor::FFTProcessor(const cv::Mat& image,
    const std::string& outputDir,
    const std::vector<cv::Rect2f>& boundingBoxes)
    : image_(image.clone()),  
    outputDir_(outputDir),
    bigBoxes_(boundingBoxes)  
{
    cv::cvtColor(image_, imageRGB_, cv::COLOR_BGR2RGB);
    cv::cvtColor(image_, imageGray_, cv::COLOR_BGR2GRAY);

    // CUDA init
    cudaError_t cudaStatus = cudaSetDevice(0);
    if (cudaStatus != cudaSuccess) {
        throw std::runtime_error("Failed to set CUDA device");
    }
}

FFTProcessor::~FFTProcessor() {
    // Clean cuFF
    if (cufftInitialized_) {
        cufftDestroy(fftPlan_);
    }
    if (d_signal_ != nullptr) {
        cudaFree(d_signal_);
    }
    if (d_fftResult_ != nullptr) {
        cudaFree(d_fftResult_);
    }
}



void FFTProcessor::computeAverageGray() {
    for (const auto& rect : bigBoxes_) {
        std::vector<double> avgGray;
        std::vector<float> xRange;

        // 提取每列平均灰度值
        for (float fx = rect.x; fx < rect.x + rect.width; fx += 1.0f) {
            double sum = 0.0;
            int count = 0;
            for (float fy = rect.y; fy < rect.y + rect.height; fy += 1.0f) {
                sum += interpolatePixel(imageGray_, fy, fx);
                ++count;
            }
            avgGray.push_back(count > 0 ? sum / count : 0.0);
            xRange.push_back(fx);
        }
        {
            int width = 800, height = 400;
            int margin = 60;
            cv::Mat img = cv::Mat::zeros(height, width, CV_8UC3) + cv::Scalar(255, 255, 255);

            float min_x = *std::min_element(xRange.begin(), xRange.end());
            float max_x = *std::max_element(xRange.begin(), xRange.end());
            double min_y = *std::min_element(avgGray.begin(), avgGray.end());
            double max_y = *std::max_element(avgGray.begin(), avgGray.end());
            float range_x = max_x - min_x;
            double range_y = max_y - min_y;

            if (range_x == 0) range_x = 1.0f;
            if (range_y == 0) range_y = 1.0;

            cv::Point origin(margin, height - margin);
            cv::Point x_end(width - margin, height - margin);
            cv::Point y_end(margin, margin);
            cv::line(img, origin, x_end, cv::Scalar(0, 0, 0), 2);
            cv::line(img, origin, y_end, cv::Scalar(0, 0, 0), 2);

            cv::putText(img, "Original Gray Profile", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 1);
            cv::putText(img, "X Position (pixels)", cv::Point(width / 2 - 100, height - 10),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
            cv::putText(img, "Gray Value", cv::Point(10, margin / 2),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);

            for (size_t j = 0; j < xRange.size() - 1; ++j) {
                int x1 = margin + static_cast<int>((xRange[j] - min_x) / range_x * (width - 2 * margin));
                int y1 = height - margin - static_cast<int>((avgGray[j] - min_y) / range_y * (height - 2 * margin));
                int x2 = margin + static_cast<int>((xRange[j + 1] - min_x) / range_x * (width - 2 * margin));
                int y2 = height - margin - static_cast<int>((avgGray[j + 1] - min_y) / range_y * (height - 2 * margin));
                cv::line(img, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(255, 0, 0), 2);
            }

            std::string filename = outputDir_ + "/original_" + std::to_string(avgGraies_.size() + 1) + ".png";

            cv::imwrite(filename, img);
        }


        // ====== 3. 去均值后用于后续处理 ======
        double mean = std::accumulate(avgGray.begin(), avgGray.end(), 0.0) / avgGray.size();
        for (auto& val : avgGray) {
            val -= mean;
        }

        avgGraies_.push_back(avgGray);
        xRanges_.push_back(xRange);
    }
}


void FFTProcessor::calculatePhaseDifference(FFTHelper& left, const FFTHelper& right) {
    size_t len = std::min(left.complexSpectrum.size(), right.complexSpectrum.size());

    auto maxIt = std::max_element(left.magnitude.begin(), left.magnitude.end());
    size_t peakIndex = std::distance(left.magnitude.begin(), maxIt);

 
    if (peakIndex == 0 || peakIndex == left.complexSpectrum.size() - 1) {
        peakIndex = 1; 
    }


    std::complex<double> X = left.complexSpectrum[peakIndex];
    std::complex<double> Y = right.complexSpectrum[peakIndex];


    std::complex<double> cross = X * std::conj(Y);

    //arg(X * conj(Y)) = phase(X) - phase(Y)
    double phaseDiff = std::arg(cross);

   
    left.peakPhase = phaseDiff;
    left.deltaX = phaseDiff / (8.0 * CV_PI);

    std::cout << "Peak frequency: " << left.frequencies[peakIndex] << "\n"
        << "Phase difference: " << phaseDiff << " rad\n"
        << "Δx = " << left.deltaX << " pixels\n";
}

void FFTProcessor::processSignals() {
    const std::string windowType = WINDOW_TYPE;
    const int targetLength = TARGET_FFT_LENGTH;
    const double samplingRate = SAMPLING_RATE;

    
    for (size_t i = 0; i + 1 < avgGraies_.size(); i += 2) {
        applyWindow(avgGraies_[i], windowType);
        applyWindow(avgGraies_[i + 1], windowType);
        zeroPad(avgGraies_[i], targetLength);
        zeroPad(avgGraies_[i + 1], targetLength);

#ifdef USE_CUDA
        FFTHelper left, right;
        computeFFT_GPU(avgGraies_[i], left, samplingRate);
        computeFFT_GPU(avgGraies_[i + 1], right, samplingRate);
        // Calculate phase difference
        calculatePhaseDifference(left, right);
        fftResults_.push_back(left);   
#endif
    }
}

void FFTProcessor::applyWindow(std::vector<double>& signal, const std::string& windowType) {
    int N = signal.size();
    for (int i = 0; i < N; ++i) {
        double window = 1.0;
        if (windowType == "hann") {
            window = 0.5 * (1 - cos(2 * CV_PI * i / (N - 1)));
        }
        else if (windowType == "hamming") {
            window = 0.54 - 0.46 * cos(2 * CV_PI * i / (N - 1));
        }
        else if (windowType == "blackman") {
            window = 0.42 - 0.5 * cos(2 * CV_PI * i / (N - 1)) + 0.08 * cos(4 * CV_PI * i / (N - 1));
        }
        signal[i] *= window;
    }
}

void FFTProcessor::zeroPad(std::vector<double>& signal, int targetLength) {
    if (signal.size() >= targetLength) return;
    signal.resize(targetLength, 0.0);
}

FFTHelper FFTProcessor::computeFFT(const std::vector<double>& signal, double samplingRate) {
    cv::Mat padded = cv::Mat(signal).reshape(1);
    cv::Mat planes[] = { padded.clone(), cv::Mat::zeros(padded.size(), CV_64F) };
    cv::Mat complexI;
    cv::merge(planes, 2, complexI);
    cv::dft(complexI, complexI);
    cv::split(complexI, planes);  // planes[0] = Re, planes[1] = Im

    FFTHelper result;
    int n = signal.size();
    int w = n / 2;

    for (int i = 0; i < w; ++i) {
        double re = planes[0].at<double>(i);
        double im = planes[1].at<double>(i);
        double magnitude = std::sqrt(re * re + im * im);

        // Scale: same as GPU version
        if (i > 0 && i < w - 1) {
            magnitude *= 2.0 / n;
        }
        else {
            magnitude /= n;
        }

        result.frequencies.push_back(i * samplingRate / n);
        result.magnitude.push_back(magnitude);
        result.complexSpectrum.push_back(std::complex<double>(re / n, im / n));
    }

    return result;
}

void FFTProcessor::saveFFTResults() {
    deltaXS_.clear();

    for (size_t i = 0; i < fftResults_.size(); ++i) {
        auto& result = fftResults_[i];
        auto maxIt = std::max_element(result.magnitude.begin(), result.magnitude.end());
        size_t idx = std::distance(result.magnitude.begin(), maxIt);

        std::cout << "Signal Pair " << i + 1 << ":\n";
        std::cout << "  Peak frequency: " << result.frequencies[idx] << " cycles/pixel\n";
        std::cout << "  Peak magnitude: " << *maxIt << "\n";
        std::cout << "  Phase difference: " << result.peakPhase << " radians\n";
        std::cout << "  Δx = " << result.deltaX << " pixels\n\n";

        deltaXS_.push_back(result.deltaX);
    }
}

void FFTProcessor::run() {
    auto start = std::chrono::high_resolution_clock::now();  // start

    computeAverageGray();
    processSignals();
    saveFFTResults();

    auto end = std::chrono::high_resolution_clock::now();  // end
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Processing completed in " << duration.count() << " ms.\n";
    printTiming();  
}


void FFTProcessor::computeFFT_GPU(const std::vector<double>& signal, FFTHelper& result, double samplingRate) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    cudaEvent_t initStart, initStop;
    cudaEventCreate(&initStart);
    cudaEventCreate(&initStop);

    cudaEventRecord(initStart);
    const size_t signalSize = signal.size();
    const size_t fftSize = signalSize / 2 + 1;
    // Init Check
    if (!cufftInitialized_) {
        cufftPlan1d(&fftPlan_, signalSize, CUFFT_D2Z, 1);
        cudaMalloc(&d_signal_, signalSize * sizeof(cufftDoubleReal));
        cudaMalloc(&d_fftResult_, fftSize * sizeof(cufftDoubleComplex));
        cufftInitialized_ = true;
    }
    cudaEventRecord(initStop);
    cudaEventSynchronize(initStop);

    cudaEvent_t h2dStart, h2dStop;
    cudaEventCreate(&h2dStart);
    cudaEventCreate(&h2dStop);
    // FFT
    cudaEventRecord(h2dStart);
    cudaMemcpy(d_signal_, signal.data(), signalSize * sizeof(cufftDoubleReal), cudaMemcpyHostToDevice);
    cudaEventRecord(h2dStop);
    cudaEventSynchronize(h2dStop);
    

    cudaEvent_t fftStart, fftStop;
    cudaEventCreate(&fftStart);
    cudaEventCreate(&fftStop);

    cudaEventRecord(fftStart);
    cufftExecD2Z(fftPlan_, d_signal_, d_fftResult_);
    cudaEventRecord(fftStop);
    cudaEventSynchronize(fftStop);

    cudaEvent_t d2hStart, d2hStop;
    cudaEventCreate(&d2hStart);
    cudaEventCreate(&d2hStop);

    // get result
    std::vector<cufftDoubleComplex> h_fftResult(fftSize);
    cudaEventRecord(d2hStart);
    cudaMemcpy(h_fftResult.data(), d_fftResult_, fftSize * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost);
    cudaEventRecord(d2hStop);
    cudaEventSynchronize(d2hStop);


    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float initTime, h2dTime, fftTime, d2hTime, totalTime;
    cudaEventElapsedTime(&initTime, initStart, initStop);
    cudaEventElapsedTime(&h2dTime, h2dStart, h2dStop);
    cudaEventElapsedTime(&fftTime, fftStart, fftStop);
    cudaEventElapsedTime(&d2hTime, d2hStart, d2hStop);
    cudaEventElapsedTime(&totalTime, start, stop);

    lastTiming_ = {
    initTime,
    h2dTime,
    fftTime,
    d2hTime,
    totalTime
    };
  
    cudaEventDestroy(initStart); cudaEventDestroy(initStop);
    cudaEventDestroy(h2dStart); cudaEventDestroy(h2dStop);
    cudaEventDestroy(fftStart); cudaEventDestroy(fftStop);
    cudaEventDestroy(d2hStart); cudaEventDestroy(d2hStop);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    
    const double scale = 2.0 / signalSize;
    result.frequencies.clear();
    result.magnitude.clear();
    result.complexSpectrum.clear();
    for (size_t i = 0; i < fftSize; ++i) {
        double re = h_fftResult[i].x;
        double im = h_fftResult[i].y;

        double magnitude = sqrt(re * re + im * im);
        std::complex<double> complexVal(re, im);

        if (i > 0 && i < fftSize - 1) {
            magnitude *= scale;
            complexVal *= scale;
        }
        else {
            magnitude /= signalSize;
            complexVal /= signalSize;
        }
       
        result.frequencies.push_back(i * samplingRate / signalSize);
        result.magnitude.push_back(magnitude);
        result.complexSpectrum.push_back(complexVal);
    }
}
void FFTProcessor::printTiming() const {
    std::cout << "\n====== CUDA Timing Results ======\n";
    printf("Initialization Time: %8.3f ms\n", lastTiming_.initTime);
    printf("Host->Device Copy:  %8.3f ms\n", lastTiming_.memcpyHtoD);
    printf("FFT Execution:      %8.3f ms\n", lastTiming_.fftExec);
    printf("Device->Host Copy:  %8.3f ms\n", lastTiming_.memcpyDtoH);
    printf("--------------------------------\n");
    printf("Total GPU Time:     %8.3f ms\n", lastTiming_.totalTime);
}