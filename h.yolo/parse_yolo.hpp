#ifndef PARSE_YOLO_HPP
#define PARSE_YOLO_HPP

/**
 * @file parse_yolo.hpp
 * @brief YOLOv5 后处理考核题目 — 头文件
 */

#include <opencv2/core.hpp>
#include <vector>


/// 装甲板颜色
enum Color {
  blue= 0,        // 蓝色
  red = 1,       // 红色
  extinguish = 2, // 熄灭（无颜色）
  purple = 3      // 紫色
};

/// 装甲板编号
enum ArmorName {
  one = 0,       // 英雄
  two = 1,       // 工程
  three = 2,     // 3号步兵
  four = 3,      // 4号步兵
  five = 4,      // 5号步兵
  sentry = 5,    // 哨兵
  outpost = 6,   // 前哨站
  base = 7,      // 基地
  not_armor = 8  // 非装甲板（无效目标）
};

/// 装甲板大小类型
enum ArmorType {
  big = 0,   // 大装甲板
  small = 1  // 小装甲板
};

/**
 * @brief 装甲板检测结果
 */
struct Armor {
  Color color;                     // 颜色
  ArmorName name;                  // 编号
  ArmorType type;                  // 大小类型
  float confidence;                // 置信度 [0, 1]
  std::vector<cv::Point2f> points; // 四个角点（原图坐标），顺序：TL→TR→BR→BL(左上 → 右上 → 右下 → 左下（顺时针）)
  cv::Rect box;                    // 外接边界框（原图坐标），x,y,w,h

  Armor() = default;
};


/**
 * @brief 解析 YOLOv5 模型原始输出，得到装甲板列表
 *
 *
 *
 * 至少包含以下步骤，期待你的小巧思：
 * 
 * 1. 置信度过滤：对第 8 列做 sigmoid，低于阈值的行直接丢弃
 * 2. 颜色过滤：从颜色 logits 取 argmax，按 target_color 筛选目标颜色
 * 3. 坐标还原：将关键点坐标从 640 尺度还原到原图坐标系
 * 4. 关键点排序：重排为统一的 TL→TR→BR→BL 顺序
 * 5. NMS（非极大值抑制）：去除重叠过高的冗余检测框
 * 6. 装甲板类型判断：根据编号确定 ArmorType，并校验合法性
 *
 * @param output       模型输出张量，形状 [8400, 22]，类型 CV_32F
 * @param scale        图像缩放到 640 的比例因子
 * @param offset       ROI 在原图中的左上角偏移量，未使用 ROI 时为 (0, 0)
 * @param target_color 目标颜色，0=blue, 1=red
 * @return             解析后的装甲板列表
 */
std::vector<Armor> parse_yolo_output(
    const cv::Mat & output,
    double scale,
    cv::Point2f offset = cv::Point2f(0, 0),
    int target_color = 0);

#endif // PARSE_YOLO_HPP