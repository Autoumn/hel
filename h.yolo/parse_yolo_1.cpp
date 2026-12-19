#include "parse_yolo.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
#include <opencv2/imgproc.hpp>
#include <iostream>

static inline float sigmoid(float x) {   //static 防止同名
    return 1.0f / (1.0f + std::exp(-x));
}    //定义损失函数 sigmoid

static float iou(const cv::Rect& a,const cv::Rect& b) {   //计算两个矩形的交并比
    cv::Rect inter = a& b;
    float inter_area = static_cast<float>(inter.area());   //安全转换为浮点数
    float union_area = static_cast<float>(a.area() + b.area()) - inter_area;
    return union_area > 0.0f ? inter_area / union_area : 0.0f;
}    //计算两个矩形的交并比

static int argmax_range(const float* row,int start,int count) {
    int idx = 0;   //相对下标
    float best = row[start];
    for (int i = 1; i< count; i++) {
        if (row[start + i] > best) {
            best = row[start + i];
            idx = i;
        }
    }
    return idx;
}   //返回最有可能的类的相对下标

std::vector<Armor> parse_yolo_output(
    const cv::Mat& output,
    double scale,
    cv::Point2f offset,
    int target_color)
{
    std::vector<Armor> armors;
    const float CONF_THRES = 0.5f;   //置信度阈值
    const float NMS_THRES = 0.45f;   //非极大值抑制阈值

    const ArmorName cls_to_name[9] = {
        sentry, one, two, three, four, five, outpost, base, not_armor 
    };   //类别列 13~21 映射到 ArmorName
         // 13:哨兵, 14:英雄, 15:工程, 16:3号, 17:4号, 18:5号, 19:前哨站, 20:基地, 21:非装甲板

    for (int i = 0; i < output.rows; i++) {
        const float* row = output.ptr<float>(i);
        
        //1.置信度过滤
        float conf = sigmoid(row[8]);
        if (conf < CONF_THRES) continue;
        
        //2.颜色过滤
        int color_idx = 0;
        float max_color_logit = row[9];
        for (int c = 1; c < 4; c++) {
            if (row[9 + c] > max_color_logit) {
                max_color_logit = row[9 + c];
                color_idx = c;
            }
        }//遍历蓝色到紫色的logit值，找到最大值对应的颜色索引
        if (target_color >= 0 && color_idx != target_color) continue;   
         //如果指定了目标颜色且当前颜色不匹配，则跳过该行
        
        //3.编号/类型判断
        int name_idx = argmax_range(row, 13, 9); // 13~21列是类别logit值，找到最大值对应的类别索引
        ArmorName armor_name = cls_to_name[name_idx]; //根据类别索引获取装甲板名称
        if (armor_name == not_armor) continue;   //如果是非装甲板，则跳过该行

        //4.关键点坐标还原
        //原始顺序：kpt0=TL(0,1), kpt1=BL(2,3), kpt2=BR(4,5), kpt3=TR(6,7)
        cv::Point2f tl(row[0], row[1]);
        cv::Point2f bl(row[2], row[3]);
        cv::Point2f br(row[4], row[5]);
        cv::Point2f tr(row[6], row[7]);
    
        auto restore = [&](cv::Point2f p) {   //定义一个lambda函数用于还原坐标
            return cv::Point2f(
                static_cast<float>(p.x * scale + offset.x),
                static_cast<float>(p.y * scale + offset.y)
                //按比例缩放并加上偏移量，恢复到原图坐标系
            );
        };

        tl = restore(tl);
        bl = restore(bl);
        br = restore(br);
        tr = restore(tr);

        //目标顺序：TL→TR→BR→BL(左上 → 右上 → 右下 → 左下（顺时针）)
        Armor armor;
        armor.points = {tl, tr, br, bl};
        armor.confidence = conf;
        armor.color = static_cast<Color>(color_idx);
        armor.name = armor_name;

        //5.外接矩形
        armor.box = cv::boundingRect(armor.points);
            //遍历角点，计算外接矩形，并存储在装甲板结构体中
        
        //6.大小类型判断（可根据编号/宽高比自定义）
        if (armor_name == one || armor_name == outpost || armor_name == base) {
            armor.type = big;
        } else {
            armor.type = small;
        }

        armors.push_back(armor);   //将解析出的装甲板信息添加到结果向量中

    }   
    
    //7.非极大值抑制（NMS）
    std::sort(armors.begin(), armors.end(),
              [](const Armor& a, const Armor& b) {
                  return a.confidence > b.confidence;
              });   //按置信度从高到低排序

    std::vector<Armor> result;
    std::vector<bool> keep(armors.size(), true);
    //用于标记哪些装甲板需要保留

    for (size_t i = 0; i < armors.size(); i++) {
        if (!keep[i]) continue;
        result.push_back(armors[i]);
        for (size_t j = i + 1; j < armors.size(); j++) {
            if (!keep[j]) continue;
            if (iou(armors[i].box, armors[j].box) > NMS_THRES) {
                keep[j] = false;
            }   //如果两个装甲板的IOU大于阈值，则标记后者为不保留
        }
    }

    return result;   //返回最终保留的装甲板列表
}