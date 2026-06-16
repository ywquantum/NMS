#pragma once  
#include <cuda_runtime.h>
#include "NvInfer.h"    // TensorRT library for high-performance inference
#include <opencv2/opencv.hpp>  // OpenCV for image processing

using namespace nvinfer1;  // Namespace for TensorRT
using namespace std;        // Use standard library namespace
using namespace cv;         // Use OpenCV namespace

// Struct to store detection results
struct Detection {
    int class_id;      // 1st
    float conf;        // 2nd
    cv::Rect bbox;     // 3rd
    cv::Point2f centroid;
};

struct AffineMatrix {
    float v0, v1, v2, v3, v4, v5;
};


struct MarkAnalysisResult {
    int status = -1;                 // 0: Zoom Mark, 1: Part Mark, -1: No Mark
	float delta_x = 0.0f;           // X direction offset (pixels)
	float delta_y = 0.0f;           // Y direction offset (pixels)
	std::vector<std::string> zoom_levels; // zoom Mark (e.g., "Mark_5x")
	std::vector<std::string> part_marks;  // part Mark (e.g., "Mark_L1")
    std::string error_msg;
	cv::Point2f avg_centroid; // all centroids average
	cv::Point2f img_center;   // imge center point
    std::vector<cv::Point2f> centroids;
};

// Main class for the YOLOv12 model
class YOLOv12 {

public:
    // Constructor: Loads the TensorRT engine and initializes the model
    YOLOv12(string model_path, nvinfer1::ILogger& logger);

    // Destructor: Cleans up resources used by the model
    ~YOLOv12();

    // Preprocess the input image to match the model's input format
    void preprocess(Mat& image);

    // Run inference on the preprocessed image
    void infer();
    std::vector<MarkAnalysisResult> mark_results;
    // Postprocess the model's output to extract detection results
    void postprocess(cv::Mat& image, std::vector<Detection>& output);

    // Draw bounding boxes and labels on the original image
    void draw(Mat& image, const vector<Detection>& output);


private:
    
    int m_src_w = 0;          
    int m_src_h = 0;
    AffineMatrix m_dst2src;  


private:
    // Initialize the TensorRT engine from a serialized model file
    void init(std::string engine_path, nvinfer1::ILogger& logger);

    // Device (GPU) buffers for input and output
    float* gpu_buffers[2];  //!< Input and output buffers allocated on the GPU

    // Host (CPU) buffer for storing inference output
    float* cpu_output_buffer;

    // CUDA stream for asynchronous execution
    cudaStream_t stream;

    // TensorRT runtime for deserializing the engine from file
    IRuntime* runtime;

    // TensorRT engine used to execute the network
    ICudaEngine* engine;

    // Execution context for running inference with the engine
    IExecutionContext* context;

    // Model parameters
    int input_w;  // Input image width expected by the model
    int input_h;  // Input image height expected by the model
    int num_detections;  // Number of detections output by the model
    int detection_attribute_size;  // Attributes (e.g., bbox, class) per detection
    int num_classes = 12;  // Number of classes (e.g., COCO dataset has 80 classes)

    // Confidence threshold for filtering detections
    float conf_threshold = 0.2f;

    // Non-Maximum Suppression (NMS) threshold to remove duplicate boxes
    float nms_threshold = 0.4f;



	//new added start
private:
    std::string zoom_size = "20x";              
    float symmetry_tolerance = 15.0f;           

 
    void applyZoomFilter(
        std::vector<Detection>& output,
        std::vector<cv::Point2f>& centroids,
        std::vector<std::string>& zoom_marks,
        std::vector<std::string>& part_marks,
        const cv::Mat& image);




    void apply20XZoomFilter(
        std::vector<Detection>& output,
        std::vector<cv::Point2f>& centroids,
        std::vector<std::string>& zoom_marks,
        std::vector<std::string>& part_marks,
        const cv::Mat& image);



    std::string current_mark_type_ = "1";


public:
    void setZoomSize(const std::string& size) {
        if (size == "5x" || size == "20x") zoom_size = size;
    }
    void setSymmetryTolerance(float tol) {
        if (tol > 0) symmetry_tolerance = tol;
    }
    void setCurrentMarkType(const std::string& mark_type) {
        current_mark_type_ = mark_type;
    }
//new add end
};
