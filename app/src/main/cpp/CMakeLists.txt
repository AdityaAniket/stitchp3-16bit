cmake_minimum_required(VERSION 3.22.1)
project("stitchp3_native" LANGUAGES CXX C)

include(FetchContent)

set(ZLIB_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(ZLIB_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZLIB_BUILD_STATIC ON CACHE BOOL "" FORCE)

FetchContent_Declare(
    zlib_src
    URL https://github.com/madler/zlib/archive/refs/tags/v1.3.1.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(zlib_src)

set(PNG_SHARED OFF CACHE BOOL "" FORCE)
set(PNG_STATIC ON CACHE BOOL "" FORCE)
set(PNG_TESTS OFF CACHE BOOL "" FORCE)
set(PNG_TOOLS OFF CACHE BOOL "" FORCE)
set(PNG_HARDWARE_OPTIMIZATIONS ON CACHE BOOL "" FORCE)
set(ZLIB_ROOT "${zlib_src_SOURCE_DIR}" CACHE PATH "" FORCE)
set(ZLIB_LIBRARY zlibstatic CACHE STRING "" FORCE)
set(ZLIB_INCLUDE_DIR "${zlib_src_SOURCE_DIR};${zlib_src_BINARY_DIR}" CACHE STRING "" FORCE)

FetchContent_Declare(
    png_src
    URL https://github.com/pnggroup/libpng/archive/refs/tags/v1.6.44.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(png_src)

add_library(
    stitchp3_native
    SHARED
    stitch_engine.cpp
)

target_include_directories(
    stitchp3_native
    PRIVATE
    ${png_src_SOURCE_DIR}
    ${png_src_BINARY_DIR}
    ${zlib_src_SOURCE_DIR}
    ${zlib_src_BINARY_DIR}
)

find_library(
    log-lib
    log
)

target_link_libraries(
    stitchp3_native
    png_static
    zlibstatic
    ${log-lib}
)
