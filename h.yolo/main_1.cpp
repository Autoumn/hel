#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <openvino/openvino.hpp>
#include <iostream>
#include <string>
#include <vector>
#include "parse_yolo.hpp"

static std::string colorToString(Color c) {
    switch (c) {
        case blue: return "BLUE";
        case red: return "RED";
        case extinguish: return "EXTINGUISH";
        case purple: return "PURPLE";
    }
    return "UNKNOWN";
} //将颜色转换成对应的字符串

static std::string nameToString(ArmorName n) {
    switch (n) {
        case one: return "HERO";
        case two: return "ENGINEER";
        case three: return "INFANTRY3";
        case four: return "INFANTRY4";
        case five: return "INFANTRY5";
        case sentry: return "SENTRY";
        case outpost: return "OUTPOST";
        case base: return "BASE";
        case not_armor: return "NOT_ARMOR";
    }
    return "UNKNOWN";
} //将装甲名称转换成对应的字符串

int main(int argc, char** argv) {
    std::string model_xml = "yolov5.xml"; //模型结构文件
    std::string model_bin = "yolov5.bin"; //模型权重文件
    std::string image_path = "test.jpg";  // 默认测试图片路径
    int target_color = -1; // -1 表示不限制颜色，0=蓝色，1=红色，2=熄灭，3=紫色

    if (argc >= 2) image_path = argv[1];
    if (argc >= 3) target_color = std::stoi(argv[2]);
    //从命令行参数获取图片路径和目标颜色

    //================= 读取图片 =================
    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        std::cerr << "Failed to read image: " << image_path << std::endl;
        return -1;
    }

    // ================= Letterbox 预处理 =================
    int img_w = img.cols;
    int img_h = img.rows;

    double r = std::min(640.0 / img_w, 640.0 / img_h);
    int new_w = static_cast<int>(std::round(img_w * r));
    int new_h = static_cast<int>(std::round(img_h * r));

    //缩放
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(new_w, new_h));  // cv::Size 是 (宽, 高)——所以这里是 (new_w, new_h)

    //创建画布（640*640），填充灰色
    cv::Mat canvas(640, 640, CV_8UC3, cv::Scalar(114, 114, 114));
        int pad_x = (640 - new_w) / 2;
    int pad_y = (640 - new_h) / 2;
    resized.copyTo(canvas(cv::Rect(pad_x, pad_y, new_w, new_h))); //将缩放后的图像复制到画布的中心位置

    // 还原坐标用的缩放和偏移
    double scale = 1.0 / r;
    cv::Point2f offset(-pad_x / r, -pad_y / r); //偏移量

    // ================= OpenVINO 加载与推理 =================
    ov::Core core;
    std::shared_ptr<ov::Model> model = core.read_model(model_xml, model_bin);

    // 打印输入输出形状，方便排查
    std::cout << "Model input shape: ";
    for (auto d : model->input().get_shape()) std::cout << d << " ";
    std::cout << std::endl;

    std::cout << "Model output shape: ";
    for (auto d : model->output().get_shape()) std::cout << d << " ";
    std::cout << std::endl;

    // AUTO 自动选择 CPU/GPU；也可指定 "CPU" 或 "GPU"
    ov::CompiledModel compiled_model = core.compile_model(model, "AUTO");
    ov::InferRequest infer_request = compiled_model.create_infer_request();

    // 构造输入张量 [1, 3, 640, 640]，BGR -> RGB，归一化到 [0,1]  
    ov::Tensor input_tensor(ov::element::f32, {1, 3, 640, 640});
    float* input_data = input_tensor.data<float>();

    // 将 canvas 的像素数据转换为输入张量
    for (int y = 0; y < 640; ++y) {
        for (int x = 0; x < 640; ++x) {
            cv::Vec3b bgr = canvas.at<cv::Vec3b>(y, x);
            input_data[0 * 640 * 640 + y * 640 + x] = bgr[2] / 255.0f; // R
            input_data[1 * 640 * 640 + y * 640 + x] = bgr[1] / 255.0f; // G
            input_data[2 * 640 * 640 + y * 640 + x] = bgr[0] / 255.0f; // B
        }
    }

    //申请并执行推理
    infer_request.set_input_tensor(input_tensor);
    infer_request.infer();

    ov::Tensor output_tensor = infer_request.get_output_tensor();
    auto shape = output_tensor.get_shape();

    // 打印输出张量形状
    std::cout << "Actual output shape: ";
    for (auto d : shape) std::cout << d << " ";
    std::cout << std::endl;

    // 转成 cv::Mat [N, 22] CV_32F（兼容 8400 或 25200）
    cv::Mat output;

    // 检查输出张量的数据类型，防止出现不支持的类型
    if (output_tensor.get_element_type() == ov::element::f32) { 
        const float* ptr = output_tensor.data<const float>();
        if (shape.size() == 3 && shape[2] == 22) {
            int rows = static_cast<int>(shape[1]); // 25200 自适应
            output = cv::Mat(rows, 22, CV_32F, const_cast<float*>(ptr)).clone();
        } else if (shape.size() == 2 && shape[1] == 22) {
            int rows = static_cast<int>(shape[0]);
            output = cv::Mat(rows, 22, CV_32F, const_cast<float*>(ptr)).clone();
        } else if (shape.size() == 3 && shape[1] == 22) { 
            int cols = static_cast<int>(shape[2]);
            cv::Mat tmp(22, cols, CV_32F, const_cast<float*>(ptr));
            cv::Mat transposed = tmp.t();
            output = transposed.clone(); 
        } else {
            std::cerr << "Unsupported output shape!" << std::endl;
            return -1;
        }
    } else if (output_tensor.get_element_type() == ov::element::f16) {
        int rows = (shape.size() == 3) ? static_cast<int>(shape[1]) : static_cast<int>(shape[0]);
        const ov::float16* ptr = output_tensor.data<const ov::float16>();
        output = cv::Mat(rows, 22, CV_32F);
        float* dst = output.ptr<float>(0);
        for (size_t i = 0; i < static_cast<size_t>(rows) * 22; ++i) {
            dst[i] = static_cast<float>(ptr[i]);
        }
    } else {
        std::cerr << "Unsupported output element type!" << std::endl;
        return -1;
    }

    // 打印输出矩阵的尺寸
    std::cout << "Output Mat: " << output.rows << " x " << output.cols << std::endl; 

    // ================= 后处理 =================
    std::vector<Armor> armors = parse_yolo_output(output, scale, offset, target_color);
    //调用函数后依次传入输出矩阵、缩放比例、偏移量和目标颜色，返回解析后的装甲板信息
    std::cout << "Detected armors: " << armors.size() << std::endl;


    // ================= 可视化 =================
    cv::Mat vis = img.clone();
    for (const auto& a : armors) {
        // 根据颜色选择画框颜色（OpenCV 是 BGR 顺序）
        cv::Scalar drawColor;
        switch (a.color) {
            case blue:       drawColor = cv::Scalar(255, 0, 0);   break; // 蓝
            case red:        drawColor = cv::Scalar(0, 0, 255);   break; // 红
            case purple:     drawColor = cv::Scalar(255, 0, 255); break; // 紫
            case extinguish: drawColor = cv::Scalar(180, 180, 180); break; // 灰
            default:         drawColor = cv::Scalar(0, 255, 0);   break;
        }

    // 画四边形
    for (int i = 0; i < 4; ++i) {
        cv::line(vis, a.points[i], a.points[(i + 1) % 4], drawColor, 2);
    }
    // 画外接框
    cv::rectangle(vis, a.box, drawColor, 1);

    // 文字
    std::string label = colorToString(a.color) + " " + nameToString(a.name)
                        + " " + std::to_string(a.confidence).substr(0, 4);
    cv::putText(vis, label,
                cv::Point(a.box.x, std::max(15, a.box.y - 5)),
                cv::FONT_HERSHEY_SIMPLEX, 0.5,
                drawColor, 2);
}

    cv::imwrite("result.jpg", vis);
    std::cout << "Result saved to result.jpg" << std::endl;

    cv::imshow("Result", vis);
    cv::waitKey(0);
    return 0;
}