#include "YOLOv12.h"
#include "logging.h"
#include "cuda_utils.h"
#include "macros.h"
#include "preprocess.h"
#include "common.h"
#include <fstream>
#include <iostream>
#include <unordered_set> 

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

// YOLOv12.cpp
void YOLOv12::postprocess(cv::Mat& image, std::vector<Detection>& output) {
	// 1. copy output from device to host
    CUDA_CHECK(cudaMemcpyAsync(cpu_output_buffer, gpu_buffers[1],
        num_detections * detection_attribute_size * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

	// 2. clear previous results
    output.clear();
    mark_results.clear();
    mark_results.resize(1); 
    auto& result = mark_results[0];

	// 3. calculate scale and padding
    float scale = std::min(static_cast<float>(input_w) / static_cast<float>(image.cols),
        static_cast<float>(input_h) / static_cast<float>(image.rows));
    int new_w = static_cast<int>(image.cols * scale);
    int new_h = static_cast<int>(image.rows * scale);
    float pad_x = (input_w - new_w) / 2.0f;
    float pad_y = (input_h - new_h) / 2.0f;

	// 4.deal with detection results
    std::vector<cv::Rect> orig_boxes;
    std::vector<int> class_ids;
    std::vector<float> confidences;
    std::vector<cv::Point2f> all_centroids;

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

            //int x1 = static_cast<int>(orig_cx - orig_w * 0.5f);
            //int y1 = static_cast<int>(orig_cy - orig_h * 0.5f);
            //int x2 = static_cast<int>(orig_cx + orig_w * 0.5f);
            //int y2 = static_cast<int>(orig_cy + orig_h * 0.5f);

            //cv::Rect orig_box(x1, y1, x2 - x1, y2 - y1);
            float x1 = orig_cx - orig_w * 0.5f;
            float y1 = orig_cy - orig_h * 0.5f;
            float x2 = orig_cx + orig_w * 0.5f;
            float y2 = orig_cy + orig_h * 0.5f;

            cv::Rect orig_box({ static_cast<int>(x1), static_cast<int>(y1), static_cast<int>(x2 - x1), static_cast<int>(y2 - y1) });
            orig_boxes.push_back(orig_box);
            class_ids.push_back(class_id_point.y);
            confidences.push_back(static_cast<float>(score));
        }
    }

    // 5. nms
    std::vector<int> nms_result;
    cv::dnn::NMSBoxes(orig_boxes, confidences, conf_threshold, nms_threshold, nms_result);

	// 6. prepare edge image for sub-pixel centroid calculation
    cv::Mat gray, edges;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    cv::Laplacian(gray, edges, CV_64F);
    cv::convertScaleAbs(edges, edges);

	// 7. deal with NMS results
    std::vector<std::string> zoom_marks;
    std::vector<std::string> part_marks;

    for (size_t idx : nms_result) {
        const auto& box = orig_boxes[idx];
        int class_id = class_ids[idx];
        float conf = confidences[idx];


        output.push_back({ class_id, conf, box });


        if (class_id >= 0 && class_id <= 2) {
            static const char* zoom_names[] = { "Mark_5x", "Mark_10x", "Mark_20x" };
            zoom_marks.push_back(zoom_names[class_id]);
        }
        else if (class_id >= 3 && class_id <= 11) {
            part_marks.push_back("Mark_L" + std::to_string(class_id - 2));
        }

		// 8. calculate sub-pixel centroid
        cv::Rect valid_box = box & cv::Rect(0, 0, image.cols, image.rows);
        if (valid_box.area() > 0) {
            cv::Mat roi = edges(valid_box);
            cv::Moments m = cv::moments(roi, true);
            if (m.m00 > 1e-6) { 
                cv::Point2f centroid(
                    static_cast<float>(m.m10 / m.m00) + valid_box.x,
                    static_cast<float>(m.m01 / m.m00) + valid_box.y
                );
                all_centroids.push_back(centroid);
            }
        }
    }

    if (zoom_size == "5x") {
        applyZoomFilter(output, all_centroids, zoom_marks, part_marks, image);
    }
    else if (zoom_size == "20x") {
        apply20XZoomFilter(output, all_centroids, zoom_marks, part_marks, image);
    }

	// 9. calculate global offset and fill result
    if (!all_centroids.empty()) {
        cv::Scalar mean_val = cv::mean(all_centroids);
        cv::Point2f avg_center(static_cast<float>(mean_val[0]), static_cast<float>(mean_val[1]));
        cv::Point2f img_center(static_cast<float>(image.cols) / 2.0f, static_cast<float>(image.rows) / 2.0f);

        std::cout << "[Debug] Avg Centroid: (" << avg_center.x << ", " << avg_center.y
            << "), Image Center: (" << img_center.x << ", " << img_center.y
            << "), Delta: (" << avg_center.x - img_center.x << ", " << avg_center.y - img_center.y << ")" << std::endl;

        result.delta_x = avg_center.x - img_center.x;   
        result.delta_y = avg_center.y - img_center.y;
        result.zoom_levels = zoom_marks;
        result.part_marks = part_marks;

        if (!zoom_marks.empty()) {
            result.status = 0; // Zoom Mark
        }
        else if (!part_marks.empty()) {
            result.status = 1; // Part Mark
        }
        else {
            result.status = -1;
        }
    }
    else {
        result.status = -1;
        result.error_msg = "No valid centroids found";
    }
    result.centroids = all_centroids;
}




void YOLOv12::draw(cv::Mat& image, const std::vector<Detection>& output) {
	// 1. draw detection boxes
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

	// 2. image center
    cv::Point2f img_center(static_cast<float>(image.cols) / 2.0f,
        static_cast<float>(image.rows) / 2.0f);
    circle(image, img_center, 8, cv::Scalar(0, 255, 255), -1);
    circle(image, img_center, 10, cv::Scalar(0, 0, 255), 2);

    const auto& centroids = mark_results[0].centroids;
    const auto& result = mark_results[0];

    if (centroids.empty()) {
        putText(image, "No valid marks detected", cv::Point(20, 50),
            cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);
        return;
    }

	// 3. draw individual centroids and lines to center
    for (const auto& centroid : centroids) {
        circle(image, centroid, 5, cv::Scalar(0, 255, 0), -1);
        line(image, centroid, img_center, cv::Scalar(0, 200, 0), 1, cv::LINE_AA);
    }

	// 4. calcuateate and draw average centroid
    cv::Point2f avg_centroid(0, 0);
    for (const auto& pt : centroids) {
        avg_centroid.x += pt.x;
        avg_centroid.y += pt.y;
    }
    avg_centroid.x /= static_cast<float>(centroids.size());
    avg_centroid.y /= static_cast<float>(centroids.size());

    circle(image, avg_centroid, 10, cv::Scalar(255, 0, 0), -1);
    circle(image, avg_centroid, 12, cv::Scalar(255, 255, 255), 2);
    line(image, avg_centroid, img_center, cv::Scalar(255, 0, 0), 3, cv::LINE_AA);

	// 5. show global offset and average centroid
    std::string offset_text =
        "Global Δx: " + std::to_string(static_cast<int>(result.delta_x)) + " px, "
        "Δy: " + std::to_string(static_cast<int>(result.delta_y)) + " px";
    putText(image, offset_text, cv::Point(10, 30),
        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);
    putText(image, offset_text, cv::Point(10, 30),
        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 200), 1);

    std::string centroid_text =
        "Avg Centroid: (" +
        std::to_string(static_cast<int>(avg_centroid.x)) + ", " +
        std::to_string(static_cast<int>(avg_centroid.y)) + ")";
    putText(image, centroid_text, cv::Point(10, 60),
        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
    putText(image, centroid_text, cv::Point(10, 60),
        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 0, 0), 1);
}




//new added function start
void YOLOv12::applyZoomFilter(
    std::vector<Detection>& output,
    std::vector<cv::Point2f>& centroids,
    std::vector<std::string>& zoom_marks,
    std::vector<std::string>& part_marks,
    const cv::Mat& image)
{
    if (zoom_size != "5x" || output.empty()) {
        return;
    }

    auto get_mark_type = [&](const Detection& det) -> std::string {
        if (det.class_id >= 0 && det.class_id < static_cast<int>(CLASS_NAMES.size())) {
            return CLASS_NAMES[det.class_id];
        }
        return "";
        };

    auto is_zoom_type = [](const std::string& mark_type) {
        return mark_type == "Mark_5x" ||
            mark_type == "Mark_10x" || mark_type == "Mark_20x";
        };

    auto is_part_type = [](const std::string& mark_type) {
        return mark_type.rfind("Mark_L", 0) == 0;
        };

    auto is_force_keep_part_type = [](const std::string& mark_type) {
        return mark_type == "Mark_L5" || mark_type == "Mark_L9";
        };

    // 1. 缓存所有 mark_type，避免后续重复提取
    std::vector<std::string> all_mark_types;
    all_mark_types.reserve(output.size());
    for (const auto& det : output) {
        all_mark_types.push_back(get_mark_type(det));
    }

    // 2. 寻找置信度最高的 Mark_5x
    cv::Rect ref_box;
    cv::Point2f ref_center;
    bool ref_found = false;
    float best_conf = -1.0f;
    size_t best_mark5x_idx = SIZE_MAX;

    for (size_t i = 0; i < output.size(); ++i) {
        if (all_mark_types[i] == "Mark_5x" && output[i].conf > best_conf) {
            best_conf = output[i].conf;
            ref_box = output[i].bbox;
            ref_center = cv::Point2f(
                ref_box.x + ref_box.width * 0.5f,
                ref_box.y + ref_box.height * 0.5f
            );
            ref_found = true;
            best_mark5x_idx = i;
        }
    }

    // 无 Mark_5x 参考框时，直接返回，不破坏原始数据
    if (!ref_found) {
        return;
    }

    std::unordered_set<size_t> keep_indices;
    keep_indices.reserve(output.size());

    // 恢复：将找到的 Mark_5x 参考框加入白名单
    keep_indices.insert(best_mark5x_idx);

    struct PartMark {
        size_t orig_idx;
        cv::Point2f centroid;
        cv::Rect bbox;
        std::string type;
    };

    std::vector<PartMark> inner_parts;
    for (size_t i = 0; i < output.size(); ++i) {
        // 双重条件：1. 是 Part Mark 类型 2. 质心在 Mark_5x 框内
        if (is_part_type(all_mark_types[i]) && i < centroids.size()) {
            if (ref_box.contains(centroids[i])) {
                inner_parts.push_back({ i, centroids[i], output[i].bbox, all_mark_types[i] });
            }
        }
    }

    std::cout << "[ZoomFilter] Inner part centroids: ";
    for (const auto& p : inner_parts) {
        std::cout << p.type << "(" << p.centroid.x << "," << p.centroid.y << ") ";
    }
    std::cout << std::endl;

    // 【阶段 5】核心筛选策略：强制保留 + 对称性偶数规则
    bool mark5x_center_in_L5_or_L9 = false;

    if (!inner_parts.empty()) {
        std::unordered_map<std::string, std::vector<size_t>> class_groups;
        for (size_t i = 0; i < inner_parts.size(); ++i) {
            const auto& pm = inner_parts[i];
            // 强制保留 - 如果 Part 框"包住"了 Mark_5x 中心 且 是关键标记(L5/L9)
            if (pm.bbox.contains(ref_center) && is_force_keep_part_type(pm.type)) {
                mark5x_center_in_L5_or_L9 = true;
                keep_indices.insert(pm.orig_idx);
            }
            else {
                // 不满足强制保留 → 按类型分组，等待对称性判断
                class_groups[pm.type].push_back(i);
            }
        }

        // 对称性筛选 - 同一类型的 Part 必须成对(偶数个)出现才可信
        for (const auto& [mark_type, indices] : class_groups) {
            if (indices.size() % 2 == 0) {
                for (size_t idx : indices) {
                    keep_indices.insert(inner_parts[idx].orig_idx);
                }
            }
        }
    }

    // 【阶段 6】数据重建
    // 如果 Mark_5x 没有被关键部件包含，且不保留孤立的 Mark_5x
    if (!mark5x_center_in_L5_or_L9) {
        keep_indices.erase(best_mark5x_idx);
    }


    std::vector<Detection> new_output;
    std::vector<cv::Point2f> new_centroids;
    std::vector<std::string> new_zoom, new_part;

    new_output.reserve(keep_indices.size());
    new_centroids.reserve(keep_indices.size());

    // 直接根据白名单重建数据，不做多余判断
    for (size_t i = 0; i < output.size(); ++i) {
        if (keep_indices.count(i)) {
            new_output.push_back(output[i]);

            if (i < centroids.size()) {
                new_centroids.push_back(centroids[i]);
            }

            const std::string& mark_type = all_mark_types[i];
            if (is_zoom_type(mark_type)) {
                new_zoom.push_back(mark_type);
            }
            else if (is_part_type(mark_type)) {
                new_part.push_back(mark_type);
            }
        }
    }

    output = std::move(new_output);
    centroids = std::move(new_centroids);
    zoom_marks = std::move(new_zoom);
    part_marks = std::move(new_part);

    // Debug log
    std::cout << "[ZoomFilter] Kept "
        << centroids.size() << " centroids | "
        << "Zoom: " << zoom_marks.size() << " (";
    for (size_t i = 0; i < zoom_marks.size(); ++i) {
        std::cout << zoom_marks[i];
        if (i + 1 < zoom_marks.size()) std::cout << ", ";
    }
    std::cout << "), Part: " << part_marks.size() << " (";
    for (size_t i = 0; i < part_marks.size(); ++i) {
        std::cout << part_marks[i];
        if (i + 1 < part_marks.size()) std::cout << ", ";
    }
    std::cout << ") | Mark_5x center in L5/L9: "
        << (mark5x_center_in_L5_or_L9 ? "YES" : "NO") << std::endl;
}
//new added function added end



void YOLOv12::apply20XZoomFilter(
    std::vector<Detection>& output,
    std::vector<cv::Point2f>& centroids,
    std::vector<std::string>& zoom_marks,
    std::vector<std::string>& part_marks,
    const cv::Mat& image)
{
    const auto* config = ::getMarkConfig(current_mark_type_);
    if (!config || output.empty()) {
        std::cerr << "[apply20XZoomFilter] ERROR: Invalid config" << std::endl;
        return;
    }

    cv::Matx22f sum_W = cv::Matx22f::zeros();
    cv::Vec2f sum_W_P(0.0f, 0.0f);
    const float EPSILON = 1e-6f;

    // ===== Step 1: Locate the Mark_20x reference frame =====
    cv::Rect box_20x;
    cv::Point2f center_20x;
    bool found_20x = false;
    float best_conf = -1.0f;

    for (const auto& det : output) {
        if (det.class_id == 2 && det.conf > best_conf) {
            best_conf = det.conf;
            box_20x = det.bbox;
            center_20x = cv::Point2f(box_20x.x + box_20x.width * 0.5f,
                box_20x.y + box_20x.height * 0.5f);
            found_20x = true;
        }
    }

    // ========== 完整性检查（基于config） ==========
    if (found_20x) {
        // 从配置中获取需要的标记数量映射：class_id -> {expected_count, name}
        std::unordered_map<int, std::pair<int, std::string>> required_info;
        for (const auto& sub : config->submarks) {
            required_info[sub.class_id] = { sub.expected_count, sub.name };
        }

        // 统计在Mark_20x框内实际检测到的标记：class_id -> 实际数量
        std::unordered_map<int, int> found_counts;

        // 先收集所有在框内的检测结果
        std::vector<const Detection*> valid_detections;
        for (const auto& det : output) {
            if (required_info.count(det.class_id)) {
                cv::Point2f mark_center(
                    det.bbox.x + det.bbox.width * 0.5f,
                    det.bbox.y + det.bbox.height * 0.5f
                );
                if (box_20x.contains(mark_center)) {
                    valid_detections.push_back(&det);
                }
            }
        }

        // 对每种class_id，按置信度排序，只取前expected_count个
        std::unordered_map<int, std::vector<const Detection*>> class_detections;
        for (const auto* det : valid_detections) {
            class_detections[det->class_id].push_back(det);
        }

        int total_required = 0;
        int total_valid = 0;

        for (auto& [class_id, dets] : class_detections) {
            int required = required_info[class_id].first;
            const std::string& class_name = required_info[class_id].second;
            total_required += required;

            // 按置信度降序排序
            std::sort(dets.begin(), dets.end(),
                [](const Detection* a, const Detection* b) {
                    return a->conf > b->conf;
                });

            // 只取前required个最高置信度的检测
            int valid_count = std::min(required, (int)dets.size());
            total_valid += valid_count;

            found_counts[class_id] = valid_count;


            std::cout << "[Check] " << class_name << " (class " << class_id << "): required " << required
                << ", found " << dets.size() << ", valid " << valid_count << std::endl;
        }

        // 计算检测比例
        float found_ratio = static_cast<float>(total_valid) / total_required;
        const float MIN_COMPLETE_RATIO = 0.8f;

        if (found_ratio < MIN_COMPLETE_RATIO) {
            output.clear();
            centroids.clear();
            zoom_marks.clear();
            part_marks.clear();
            std::cerr << "[apply20XZoomFilter] Partial structure detected for Mark type '"
                << current_mark_type_ << "': found " << total_valid << "/"
                << total_required << " valid marks (" << (found_ratio * 100) << "%), "
                << "required at least " << (MIN_COMPLETE_RATIO * 100) << "%" << std::endl;
            return;
        }

        std::cout << "[apply20XZoomFilter] Structure check passed for Mark type '"
            << current_mark_type_ << "': " << total_valid << "/"
            << total_required << " valid marks (" << (found_ratio * 100) << "%)" << std::endl;
    }
    else {
        output.clear();
        centroids.clear();
        zoom_marks.clear();
        part_marks.clear();
        std::cerr << "[apply20XZoomFilter] No Mark_20x detected" << std::endl;
        return;
    }
    // ========== 完整性检查结束 ==========



    // ===== Step 2: Group by Configuration =====
    std::vector<Detection> anchor_dets;
    std::vector<Detection> quad_dets;
    std::unordered_map<int, std::vector<Detection>> pair_groups;

    std::unordered_set<int> valid_classes;
    for (const auto& sub : config->submarks) {
        valid_classes.insert(sub.class_id);
    }

    for (const auto& det : output) {
        if (!valid_classes.count(det.class_id)) continue;
        int cls = det.class_id;

        if (cls == config->anchor_class_id) {
            anchor_dets.push_back(det);
        }
        else if (config->quad_class_id != -1 && cls == config->quad_class_id) {
            quad_dets.push_back(det);
        }
        else {
            pair_groups[cls].push_back(det);
        }
    }

    // ===== Step 3: Determine the optimal Anchor =====
    Detection* best_anchor = nullptr;
    float best_anchor_conf = -1.0f;

    for (auto& det : anchor_dets) {
        if (found_20x && det.bbox.contains(center_20x) && det.conf > best_anchor_conf) {
            best_anchor_conf = det.conf;
            best_anchor = &det;
        }
    }

    if (!best_anchor && !anchor_dets.empty()) {
        for (auto& det : anchor_dets) {
            if (det.conf > best_anchor_conf) {
                best_anchor_conf = det.conf;
                best_anchor = &det;
            }
        }
    }

    // ===== Step 4: Anchor point contribution =====
    if (best_anchor) {
        cv::Point2f p(best_anchor->bbox.x + best_anchor->bbox.width * 0.5f,
            best_anchor->bbox.y + best_anchor->bbox.height * 0.5f);
        float W_val = config->anchor_weight * best_anchor->conf;
        sum_W += cv::Matx22f::eye() * W_val;
        sum_W_P += cv::Vec2f(p.x, p.y) * W_val;


    }

    // ===== Step 5: Quaternary cluster calculation =====
    std::vector<Detection>* quad_list = nullptr;

    if (config->quad_class_id != -1 && quad_dets.size() >= 4) {
        quad_list = &quad_dets;
    }
    else if (anchor_dets.size() >= 4) {
        quad_list = &anchor_dets;
    }

    if (quad_list && quad_list->size() >= 4) {
        std::sort(quad_list->begin(), quad_list->end(),
            [](const Detection& a, const Detection& b) { return a.conf > b.conf; });

        float inv_sum = 0, px = 0, py = 0;
        int count = 0;

        for (size_t i = 0; i < quad_list->size() && count < 4; ++i) {
            const auto& d = (*quad_list)[i];
            // skip anchor
            if (quad_list == &anchor_dets && &d == best_anchor) continue;

            inv_sum += 1.0f / std::max(d.conf, EPSILON);
            px += d.bbox.x + d.bbox.width * 0.5f;
            py += d.bbox.y + d.bbox.height * 0.5f;
            count++;
        }

        if (count >= 4 && inv_sum > EPSILON) {
            float c_quad = count / inv_sum;
            cv::Point2f p_quad(px / count, py / count);
            float W_val = config->quad_weight * c_quad;
            sum_W += cv::Matx22f::eye() * W_val;
            sum_W_P += cv::Vec2f(p_quad.x, p_quad.y) * W_val;

            //std::cout << "[HTWF] Quad: pos=(" << p_quad.x << "," << p_quad.y
            //    << ") count=" << count << std::endl;
        }
    }

    // ===== Step 6: Symmetric duality calculation =====
    for (const auto& [cls_a, cls_b, decay_K] : config->symmetric_pairs) {
        if (cls_a == cls_b) {
            
            auto it = pair_groups.find(cls_a);
            if (it != pair_groups.end() && it->second.size() >= 2) {
                // Select two highest confidence level
                std::sort(it->second.begin(), it->second.end(),
                    [](const Detection& a, const Detection& b) { return a.conf > b.conf; });

                const auto& d1 = it->second[0];
                const auto& d2 = it->second[1];

                // Calculate the positions of two points
                cv::Point2f p1(d1.bbox.x + d1.bbox.width * 0.5f, d1.bbox.y + d1.bbox.height * 0.5f);
                cv::Point2f p2(d2.bbox.x + d2.bbox.width * 0.5f, d2.bbox.y + d2.bbox.height * 0.5f);

               
                cv::Point2f midpoint((p1.x + p2.x) * 0.5f, (p1.y + p2.y) * 0.5f);

                // mean confidence
                float c_pair = 2.0f / (1.0f / std::max(d1.conf, EPSILON) + 1.0f / std::max(d2.conf, EPSILON));


                float W_val = decay_K * c_pair;
                sum_W += cv::Matx22f::eye() * W_val;
                sum_W_P += cv::Vec2f(midpoint.x, midpoint.y) * W_val;

                //std::cout << "[HTWF] Pair L" << (cls_a - 2)
                //    << ": P1=(" << p1.x << "," << p1.y << ")"
                //    << " P2=(" << p2.x << "," << p2.y << ")"
                //    << " Midpoint=(" << midpoint.x << "," << midpoint.y << ")"
                //    << " conf=" << c_pair << std::endl;
            }
        }
    }


// ===== Step 7: solve =====
    if (sum_W(0, 0) < EPSILON || sum_W(1, 1) < EPSILON) {
        std::cerr << "[apply20XZoomFilter] ERROR: Insufficient weights" << std::endl;


        //if (!anchor_dets.empty()) {
        //    cv::Point2f avg_center(0, 0);
        //    for (const auto& det : anchor_dets) {
        //        avg_center.x += det.bbox.x + det.bbox.width * 0.5f;
        //        avg_center.y += det.bbox.y + det.bbox.height * 0.5f;
        //    }
        //    avg_center.x /= anchor_dets.size();
        //    avg_center.y /= anchor_dets.size();

        //    centroids.clear();
        //    centroids.push_back(avg_center);

        //    std::cout << "[apply20XZoomFilter] Fallback: using anchor average center" << std::endl;
        //    return;
        //}

        return;
    }

    cv::Vec2f center = sum_W.inv(cv::DECOMP_SVD) * sum_W_P;
    cv::Point2f htwf_center(center(0), center(1));

    // ===== Step 8: update output =====
    cv::Point2f img_center(image.cols / 2.0f, image.rows / 2.0f);
    centroids.clear();
    centroids.push_back(htwf_center);

    if (std::find(zoom_marks.begin(), zoom_marks.end(), "Mark_20x") == zoom_marks.end()) {
        zoom_marks.push_back("Mark_20x");
    }

    //std::cout << "[HTWF] Final: Center=(" << htwf_center.x << ", " << htwf_center.y << ")"
    //    << " Delta=(" << htwf_center.x - img_center.x << ", "
    //    << htwf_center.y - img_center.y << ")" << std::endl;
}

