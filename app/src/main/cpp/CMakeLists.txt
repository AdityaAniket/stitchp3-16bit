cmake_minimum_required(VERSION 3.22.1)
project(stitchp3_native)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LIBPNG_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libpng")
set(PNG_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/png_generated")
file(MAKE_DIRECTORY "${PNG_GENERATED_DIR}")
if(EXISTS "${LIBPNG_SRC_DIR}/scripts/pnglibconf.h.prebuilt")
    configure_file(
        "${LIBPNG_SRC_DIR}/scripts/pnglibconf.h.prebuilt"
        "${PNG_GENERATED_DIR}/pnglibconf.h"
        COPYONLY
    )
endif()

find_library(log-lib log)

set(OPENCV_SDK_DIR "$ENV{OPENCV_ANDROID_SDK}")
set(OpenCV_DIR "${OPENCV_SDK_DIR}/sdk/native/jni")
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs features2d stitching)

add_library(stitchp3_native SHARED stitch_engine.cpp)
target_include_directories(stitchp3_native PRIVATE
    "${LIBPNG_SRC_DIR}"
    "${PNG_GENERATED_DIR}"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_options(stitchp3_native PRIVATE -Wl,-z,max-page-size=16384)
target_link_libraries(stitchp3_native PRIVATE ${OpenCV_LIBS} ${log-lib})
