cmake_minimum_required(VERSION 3.22.1)
project("stitchp3_native" LANGUAGES CXX)

add_library(
    stitchp3_native
    SHARED
    stitch_engine.cpp
)

find_library(
    log-lib
    log
)

target_link_libraries(
    stitchp3_native
    ${log-lib}
)
