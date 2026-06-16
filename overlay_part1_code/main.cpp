#include <iostream>
#include <string>
#include <fstream>
#include <opencv2/opencv.hpp>
#include <chrono>
#include "YOLOv12.h"
#include "FFTProcessor.h"

/**
 * @brief Setting up TensorRT logger
 */
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cout << msg << std::endl;
    }
} logger;

bool fileExists(const std::string& path) {
    std::ifstream f(path);
    return f.good();
}

int main(int argc, char** argv) {
    // Command parser
    cv::CommandLineParser parser(argc, argv,
        "{model  | C:/yw/1.05/overlay_update/overlay_update/overlay_v2.trt | tensorrt model file}"
        "{img    | C:/yw/nms_overlay_final/1.jpg | image's path}"
        "{save_path    | result.png | output image path}"
    );

    std::string ENGINE_PATH = parser.get<std::string>("model");
    std::string IMAGE_PATH = parser.get<std::string>("img");
    std::string OUTPUT_PATH = parser.get<std::string>("save_path");

    // check required arguments
    if (ENGINE_PATH.empty() || IMAGE_PATH.empty()) {
        std::cerr << "Error: Both --model and --img must be provided.\n";
        parser.printMessage();
        return -1;
    }

    // check engine/trt file
    if (!fileExists(ENGINE_PATH)) {
        std::cerr << "Engine file not found: " << ENGINE_PATH << std::endl;
        return -1;
    }
    std::cout << "TensorRT version: " << NV_TENSORRT_MAJOR << "."
        << NV_TENSORRT_MINOR << "."
        << NV_TENSORRT_PATCH << "."
        << NV_TENSORRT_BUILD << std::endl;

    if (!fileExists(IMAGE_PATH)) {
        std::cerr << "Image file not found: " << IMAGE_PATH << std::endl;
        return -1;
    }

    YOLOv12 model(ENGINE_PATH, logger);

    cv::Mat image = cv::imread(IMAGE_PATH);
    if (image.empty()) {
        std::cerr << "Failed to load image: " << IMAGE_PATH << std::endl;
        return -1;
    }

    // inference
    std::vector<Detection> objects;
    model.preprocess(image);
    auto start = std::chrono::high_resolution_clock::now();
    model.infer();
    auto end = std::chrono::high_resolution_clock::now();
    model.postprocess(image, objects);

    // save visualized image with detections(optional)
    model.draw(image, objects);

    auto ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;
    std::cout << "Inference time: " << ms << " ms" << std::endl;

    const auto& result = model.mark_results[0];


    if (!result.generated_boxes.empty()) {
        std::cout << "\n Final Result - Successfully generated "
            << result.generated_boxes.size() << " ROI(s) for FFT analysis.\n";


        for (size_t i = 0; i < result.generated_boxes.size(); ++i) {
            const auto& roi = result.generated_boxes[i];
            std::cout << "  ROI " << (i + 1) << ": x=" << roi.x
                << ", y=" << roi.y
                << ", w=" << roi.width
                << ", h=" << roi.height << "\n";
        }
    }
    else {
        std::cout << "\n Final Result - Failed to generate valid ROIs.\n";
        if (!result.error_msg.empty()) {
            std::cerr << "Error: " << result.error_msg << std::endl;
        }
    }

    // Save output image (optional)
    if (!cv::imwrite(OUTPUT_PATH, image)) {
        std::cerr << "Failed to save output image to: " << OUTPUT_PATH << std::endl;
        return -1;
    }


    cv::Mat original_image = cv::imread(IMAGE_PATH); 
    if (!result.generated_boxes.empty()) {
        FFTProcessor processor(original_image, "output/", result.generated_boxes);
        processor.run();

        const std::vector<double>& dxList = processor.getDeltaXs();
        for (size_t i = 0; i < dxList.size(); ++i) {
            std::cout << "  Pair " << i + 1 << ": Δx = " << dxList[i] << " pixels\n";
        }
    }

    return 0;
}