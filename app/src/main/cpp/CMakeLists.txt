cmake_minimum_required(VERSION 3.22.1)
project("stitchp3_native" LANGUAGES CXX C)

set(ZLIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/zlib")
set(LIBPNG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libpng")

# --- zlib static library ---
set(ZLIB_SRCS
    "${ZLIB_DIR}/adler32.c"
    "${ZLIB_DIR}/compress.c"
    "${ZLIB_DIR}/crc32.c"
    "${ZLIB_DIR}/deflate.c"
    "${ZLIB_DIR}/gzclose.c"
    "${ZLIB_DIR}/gzlib.c"
    "${ZLIB_DIR}/gzread.c"
    "${ZLIB_DIR}/gzwrite.c"
    "${ZLIB_DIR}/infback.c"
    "${ZLIB_DIR}/inffast.c"
    "${ZLIB_DIR}/inflate.c"
    "${ZLIB_DIR}/inftrees.c"
    "${ZLIB_DIR}/trees.c"
    "${ZLIB_DIR}/uncompr.c"
    "${ZLIB_DIR}/zutil.c"
)

add_library(zlib_static STATIC ${ZLIB_SRCS})
target_include_directories(zlib_static PUBLIC "${ZLIB_DIR}")
target_compile_definitions(zlib_static PRIVATE -DHAVE_STDARG_H -DHAVE_VSNPRINTF -DHAVE_UNISTD_H)

# --- libpng headers & static library ---
configure_file("${LIBPNG_DIR}/scripts/pnglibconf.h.prebuilt" "${CMAKE_CURRENT_BINARY_DIR}/pnglibconf.h" COPYONLY)

set(LIBPNG_SRCS
    "${LIBPNG_DIR}/png.c"
    "${LIBPNG_DIR}/pngerror.c"
    "${LIBPNG_DIR}/pngget.c"
    "${LIBPNG_DIR}/pngmem.c"
    "${LIBPNG_DIR}/pngpread.c"
    "${LIBPNG_DIR}/pngread.c"
    "${LIBPNG_DIR}/pngrio.c"
    "${LIBPNG_DIR}/pngrtran.c"
    "${LIBPNG_DIR}/pngrutil.c"
    "${LIBPNG_DIR}/pngset.c"
    "${LIBPNG_DIR}/pngtrans.c"
    "${LIBPNG_DIR}/pngwio.c"
    "${LIBPNG_DIR}/pngwrite.c"
    "${LIBPNG_DIR}/pngwtran.c"
    "${LIBPNG_DIR}/pngwutil.c"
    "${LIBPNG_DIR}/arm/arm_init.c"
    "${LIBPNG_DIR}/arm/filter_neon_intrinsics.c"
    "${LIBPNG_DIR}/arm/palette_neon_intrinsics.c"
)

add_library(png_static STATIC ${LIBPNG_SRCS})
target_include_directories(
    png_static
    PUBLIC
    "${LIBPNG_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${ZLIB_DIR}"
)
target_compile_definitions(
    png_static
    PRIVATE
    -DPNG_ARM_NEON_OPT=2
    -DPNG_POWERPC_VSX_OPT=0
    -DPNG_INTEL_SSE_OPT=0
    -DPNG_MIPS_MSA_OPT=0
)
target_link_libraries(png_static PUBLIC zlib_static)

# --- StitchP3 JNI shared library ---
add_library(
    stitchp3_native
    SHARED
    stitch_engine.cpp
)

target_include_directories(
    stitchp3_native
    PRIVATE
    "${LIBPNG_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${ZLIB_DIR}"
)

find_library(log-lib log)
find_library(m-lib m)

target_link_libraries(
    stitchp3_native
    PRIVATE
    png_static
    zlib_static
    ${log-lib}
    ${m-lib}
)

set(OpenCV_DIR "$ENV{OPENCV_ANDROID_SDK}/sdk/native/jni")
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs features2d stitching)
target_include_directories(stitchp3_native PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(stitchp3_native PRIVATE ${OpenCV_LIBS})
