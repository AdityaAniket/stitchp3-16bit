cmake_minimum_required(VERSION 3.22.1)
project(stitchp3_native)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_library(log-lib log)

set(OPENCV_SDK_DIR "$ENV{OPENCV_ANDROID_SDK}")
set(OpenCV_DIR "${OPENCV_SDK_DIR}/sdk/native/jni")
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs features2d stitching)

add_library(stitchp3_native SHARED stitch_engine.cpp)
target_include_directories(stitchp3_native PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    "${OPENCV_SDK_DIR}/sdk/native/3rdparty/libs/arm64-v8a/libpng"
    "${OPENCV_SDK_DIR}/sdk/native/jni/include/opencv2"
)
target_link_options(stitchp3_native PRIVATE -Wl,-z,max-page-size=16384)
target_link_libraries(stitchp3_native PRIVATE ${OpenCV_LIBS} ${log-lib})
