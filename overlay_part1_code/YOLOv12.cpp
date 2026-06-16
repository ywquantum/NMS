#include "YOLOv12.h"
#include "logging.h"
#include "cuda_utils.h"
#include "macros.h"
#include "preprocess.h"
#include "common.h"
#include <fstream>
#include <iostream>


static Logger logger;
//#define isFP16 true
//#define warmup true


YOLOv12::YOLOv12(string model_path, nvinfer1::ILogger& logger){
    // Deserialize an engine
    init(model_path, logger);
    auto input_dims = engine->getTensorShape(engine->getIOTensorName(0));
    input_h = input_dims.d[2];
    input_w = input_dims.d[3];

}


void YOLOv12::init(std::string engine_path, nvinfer1::ILogger& logger){
    // Read the engine file
    ifstream engineStream(engine_path, ios::binary);
    engineStream.seekg(0, ios::end);
    const size_t modelSize = engineStream.tellg();
    engineStream.seekg(0, ios::beg);
    unique_ptr<char[]> engineData(new char[modelSize]);
    engineStream.read(engineData.get(), modelSize);
    engineStream.close();

    // Deserialize the tensorrt engine
    runtime = createInferRuntime(logger);
    engine = runtime->deserializeCudaEngine(engineData.get(), modelSize);
    context = engine->createExecutionContext();



    auto input_name = engine->getIOTensorName(0);
    auto output_name = engine->getIOTensorName(1);

    auto input_dims = engine->getTensorShape(input_name);
    auto output_dims = engine->getTensorShape(output_name);

    input_h = input_dims.d[2];
    input_w = input_dims.d[3];
    detection_attribute_size = output_dims.d[1];
    num_detections = output_dims.d[2];
    
    num_classes = detection_attribute_size - 4;




    // Initialize input buffers
    cpu_output_buffer = new float[detection_attribute_size * num_detections];
    CUDA_CHECK(cudaMalloc(&gpu_buffers[0], 3 * input_w * input_h * sizeof(float)));
   
    // Initialize output buffer
    CUDA_CHECK(cudaMalloc(&gpu_buffers[1], detection_attribute_size * num_detections * sizeof(float)));

    //cuda_preprocess_init(MAX_IMAGE_SIZE);

    CUDA_CHECK(cudaStreamCreate(&stream));

}

YOLOv12::~YOLOv12(){
    // Release stream and buffers
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    for (int i = 0; i < 2; i++)
        CUDA_CHECK(cudaFree(gpu_buffers[i]));
    delete[] cpu_output_buffer;

    // Destroy the engine
    //cuda_preprocess_destroy();
    delete context;
    delete engine;
    delete runtime;
}

void YOLOv12::preprocess(Mat& image) {
    // Preprocessing data on gpu
    cuda_preprocess(image.ptr(), image.cols, image.rows, gpu_buffers[0], input_w, input_h, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void YOLOv12::infer(){
// Register the input and output buffers
const char* input_name = engine->getIOTensorName(0);
const char* output_name = engine->getIOTensorName(1);

// Set the input tensor address
context->setTensorAddress(input_name, gpu_buffers[0]);
context->setTensorAddress(output_name, gpu_buffers[1]);


this->context->enqueueV3(this->stream);

}


void YOLOv12::postprocess(cv::Mat& image, std::vector<Detection>& output) {
    // 1. Copy output from device to host
    CUDA_CHECK(cudaMemcpyAsync(cpu_output_buffer, gpu_buffers[1],
        num_detections * detection_attribute_size * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // 2. Clear previous results
    output.clear();
    mark_results.clear();
    mark_results.resize(1);
    auto& result = mark_results[0];
    result.generated_boxes.clear();
    result.status = -1;
    result.error_msg = "";

    // 3. Calculate scale and padding
    float scale = std::min(static_cast<float>(input_w) / static_cast<float>(image.cols),
        static_cast<float>(input_h) / static_cast<float>(image.rows));
    int new_w = static_cast<int>(image.cols * scale);
    int new_h = static_cast<int>(image.rows * scale);
    float pad_x = (input_w - new_w) / 2.0f;
    float pad_y = (input_h - new_h) / 2.0f;

    // 4. Deal with detection results ¡ª USE FLOAT BOXES
    std::vector<cv::Rect2f> float_boxes; 
    std::vector<int> class_ids;
    std::vector<float> confidences;

    const cv::Mat det_output(detection_attribute_size, num_detections, CV_32F, cpu_output_buffer);

    for (int i = 0; i < det_output.cols; ++i) {
        const cv::Mat classes_scores = det_output.col(i).rowRange(4, 4 + num_classes);
        cv::Point class_id_point;
        double score;
        cv::minMaxLoc(classes_scores, nullptr, &score, nullptr, &class_id_point);

        if (score > conf_threshold) {
            float cx = det_output.at<float>(0, i);
            float cy = det_output.at<float>(1, i);
            float w = det_output.at<float>(2, i);
            float h = det_output.at<float>(3, i);

            float orig_cx = (cx - pad_x) / scale;
            float orig_cy = (cy - pad_y) / scale;
            float orig_w = w / scale;
            float orig_h = h / scale;

            float x1 = orig_cx - orig_w * 0.5f;
            float y1 = orig_cy - orig_h * 0.5f;
            float x2 = orig_cx + orig_w * 0.5f;
            float y2 = orig_cy + orig_h * 0.5f;

            // Store as float box (NO int cast!)
            cv::Rect2f float_box(x1, y1, x2 - x1, y2 - y1);
            float_boxes.push_back(float_box);
            class_ids.push_back(class_id_point.y);
            confidences.push_back(static_cast<float>(score));
        }
    }

    // 5. Apply NMS ¡ª need integer boxes for OpenCV NMS
    std::vector<cv::Rect> int_boxes_for_nms;
    for (const auto& fb : float_boxes) {
        int_boxes_for_nms.emplace_back(
            static_cast<int>(fb.x),
            static_cast<int>(fb.y),
            static_cast<int>(fb.width),
            static_cast<int>(fb.height)
        );
    }

    std::vector<int> nms_result;
    cv::dnn::NMSBoxes(int_boxes_for_nms, confidences, conf_threshold, nms_threshold, nms_result);

    // 6. Fill output with integer boxes (for drawing)
    for (size_t idx : nms_result) {
        // Convert float box to int rect for Detection
        const auto& fb = float_boxes[idx];
        cv::Rect int_box(
            static_cast<int>(fb.x),
            static_cast<int>(fb.y),
            static_cast<int>(fb.width),
            static_cast<int>(fb.height)
        );
        output.push_back({ class_ids[idx], confidences[idx], int_box });
    }

    std::vector<cv::Rect2f> class1_float_boxes;
    std::cout << "\nFound " << std::count_if(nms_result.begin(), nms_result.end(),
        [&](size_t idx) { return class_ids[idx] == 1; })
        << " Class1 boxes:\n";

    for (size_t idx : nms_result) {
        if (class_ids[idx] == 1) {
            const auto& fb = float_boxes[idx];
            float x1 = fb.x;
            float y1 = fb.y;
            float x2 = fb.x + fb.width;
            float y2 = fb.y + fb.height;
            float conf = confidences[idx];

            std::cout << "  Box - X: [" << x1 << " - " << x2
                << "], Y: [" << y1 << " - " << y2
                << "], Conf: " << conf << "\n";

            class1_float_boxes.push_back(fb);
        }
    }

    // 8. Generate ROI strips using HIGH-PRECISION float boxes
    if (class1_float_boxes.size() >= 2) {
        float y_min = class1_float_boxes[0].y;
        float y_max = class1_float_boxes[0].y + class1_float_boxes[0].height;
        for (const auto& box : class1_float_boxes) {
            y_min = std::min(y_min, box.y);
            y_max = std::max(y_max, box.y + box.height);
        }
        float y_range = y_max - y_min;

        if (y_range > 0) {
            std::sort(class1_float_boxes.begin(), class1_float_boxes.end(),
                [](const cv::Rect2f& a, const cv::Rect2f& b) {
                    return a.x < b.x;
                });

            const auto& left_box = class1_float_boxes.front();
            const auto& right_box = class1_float_boxes.back();

            float gap = right_box.x - (left_box.x + left_box.width);
            float margin = gap * 0.05f;
            float x1_new = (left_box.x + left_box.width) + margin;
            float x2_new = right_box.x - margin;

            if (x1_new >= x2_new) {
                x1_new = (left_box.x + left_box.width + right_box.x) * 0.5f - 10.0f;
                x2_new = x1_new + 20.0f;
            }

            std::vector<std::pair<float, float>> ratios = { {1.0f, 0.8f}, {0.6f, 0.4f}, {0.2f, 0.0f} };
            std::cout << "\nGenerated boxes:\n";
            for (const auto& ratio : ratios) {
                float r_high = ratio.first;
                float r_low = ratio.second;
                float y1 = y_max - (r_high * y_range);
                float y2 = y_max - (r_low * y_range);
                float w = x2_new - x1_new;
                float h = y2 - y1;

                if (w > 0 && h > 0) {
                    cv::Rect2f roi(x1_new, y1, w, h);
                    result.generated_boxes.push_back(roi);
                    std::cout << "{" << roi.x << ", " << roi.y << ", "
                        << roi.width << ", " << roi.height << "}, \\\n";
                }
            }
            result.status = 0;
        }
    }
    else {
        result.status = -1;
        result.error_msg = "Need at least two class=1 boxes";
    }
}




void YOLOv12::draw(cv::Mat& image, const std::vector<Detection>& output) {
    // 1. Draw raw detection boxes
    for (const auto& detection : output) {
        const auto& box = detection.bbox;
        int class_id = detection.class_id;
        float conf = detection.conf;

        if (class_id < 0 || class_id >= static_cast<int>(CLASS_NAMES.size())) continue;

        cv::Scalar color = cv::Scalar(COLORS[class_id][0], COLORS[class_id][1], COLORS[class_id][2]);
        rectangle(image, box, color, 2);

        std::string class_string = CLASS_NAMES[class_id] + ' ' + to_string(conf).substr(0, 4);
        cv::Size text_size = getTextSize(class_string, cv::FONT_HERSHEY_DUPLEX, 0.6, 2, nullptr);
        cv::Rect text_rect(box.x, box.y - 25, text_size.width + 10, text_size.height + 10);
        rectangle(image, text_rect, color, cv::FILLED);
        putText(image, class_string, cv::Point(box.x + 5, box.y - 5),
            cv::FONT_HERSHEY_DUPLEX, 0.6, cv::Scalar(0, 0, 0), 1);
    }

    // 2. Draw generated_boxes (if any)
    if (!mark_results.empty()) {
        const auto& result = mark_results[0];
        if (!result.generated_boxes.empty()) {
            cv::Scalar roi_color(255, 0, 255); 
            for (const auto& roi : result.generated_boxes) {
                cv::Rect r(
                    static_cast<int>(roi.x),
                    static_cast<int>(roi.y),
                    static_cast<int>(roi.width),
                    static_cast<int>(roi.height)
                );
                rectangle(image, r, roi_color, 2);
                putText(image, "ROI", cv::Point(r.x, r.y - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, roi_color, 1);
            }
            putText(image, "ROI Generated", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
        }
        else {
            putText(image, "No Valid ROI", cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);
        }
    }
}