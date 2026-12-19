cmake_minimum_required(VERSION 3.11)
project(h.yolo)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(OpenVINO QUIET)

add_executable(vision_test_h main_1.cpp parse_yolo_1.cpp)
target_include_directories(vision_test_h PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(vision_test_h PRIVATE ${OpenCV_LIBS})

if (OpenVINO_FOUND)
    target_link_libraries(vision_test_h PRIVATE openvino::runtime)
else()
    target_link_libraries(vision_test_h PRIVATE openvino)
endif()
