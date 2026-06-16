#include <iostream>
#include <string>
#include <fstream>
#include <opencv2/opencv.hpp>
#include <chrono>
#include "YOLOv12.h"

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
        "{model  | C:/yw/4.23/check_tensorrt_float/nms_v4.trt | tensorrt model file}"
        "{img    | C:/yw/1.05/001_tool/1.bmp | image's path}"
        "{save_path    | result.png | output image path}"
        "{zoom   | 20x | zoom mode: 5x or 20x}"  // new add
        "{mark   | 1  | mark type: 1/2/3/4 (only for 20x)}" //new add
    );


    std::string ENGINE_PATH = parser.get<std::string>("model");
    std::string IMAGE_PATH = parser.get<std::string>("img");
    std::string OUTPUT_PATH = parser.get<std::string>("save_path");
    std::string ZOOM_MODE = parser.get<std::string>("zoom");  // new add
	std::string MARK_TYPE = parser.get<std::string>("mark"); // new add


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
    model.setZoomSize(ZOOM_MODE);

    if (ZOOM_MODE == "20x") {
        model.setCurrentMarkType(MARK_TYPE);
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

    if (!result.centroids.empty()) {
        switch (result.status) {
        case 0: // Zoom Mark
            if (!result.zoom_levels.empty()) {
                std::cout << "\nFinal Result - Zoom: " << result.zoom_levels[0]
                    << " | Offset: (" << result.delta_x << ", " << result.delta_y << ")\n";
            }
            else {
                std::cout << "\nFinal Result - No valid zoom mark detected\n";
            }
            break;
        case 1: // Part Mark
            if (!result.part_marks.empty()) {
                std::cout << "\nFinal Result - Part Marks: ";
                for (const auto& mark : result.part_marks) {
                    std::cout << mark << " ";
                }
                std::cout << "| Offset: (" << result.delta_x << ", " << result.delta_y << ")\n";
            }
            else {
                std::cout << "\nFinal Result - No valid part marks detected\n";
            }
            break;
        default:
            std::cout << "\nFinal Result - Unknown status: " << result.status << "\n";
        }
    }
    else {
        std::cout << "\nFinal Result - No marks detected\n";
        if (!result.error_msg.empty()) {
            std::cerr << "Error: " << result.error_msg << std::endl;
        }
    }
	//save output image(optional)
    if (!cv::imwrite(OUTPUT_PATH, image)) {
        std::cerr << "Failed to save output image to: " << OUTPUT_PATH << std::endl;
        return -1;
    }

    return 0;
}