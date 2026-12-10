#include <jni.h>
#include <android/log.h>
#include <png.h>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define LOG_TAG "StitchP3Native"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct PngErrorContext {
    std::string lastError;
};

void onPngError(png_structp png_ptr, png_const_charp error_msg) {
    auto* ctx = static_cast<PngErrorContext*>(png_get_error_ptr(png_ptr));
    if (ctx && error_msg) {
        ctx->lastError = error_msg;
    }
    LOGE("libpng error: %s", error_msg ? error_msg : "unknown");
    longjmp(png_jmpbuf(png_ptr), 1);
}

void onPngWarning(png_structp /* png_ptr */, png_const_charp warning_msg) {
    LOGI("libpng warning: %s", warning_msg ? warning_msg : "");
}

// Writes a 16-bit per channel (RGB, 48-bit/pixel) lossless PNG with cHRM Display P3 primaries & gamma ~2.2.
bool write16BitDisplayP3Png(
        const std::string& outPath,
        uint32_t width,
        uint32_t height,
        const std::vector<uint16_t>& rgb16Interleaved,
        std::string& outDetail) {
    if (width == 0 || height == 0 || rgb16Interleaved.size() != static_cast<size_t>(width) * height * 3) {
        outDetail = "invalid buffer dimensions";
        return false;
    }

    errno = 0;
    FILE* fp = std::fopen(outPath.c_str(), "wb");
    if (!fp) {
        int err = errno;
        outDetail = std::string("fopen failed: ") + std::strerror(err);
        LOGE("Failed to open %s: %s", outPath.c_str(), std::strerror(err));
        return false;
    }

    PngErrorContext errCtx;
    png_structp png_ptr = png_create_write_struct(
            PNG_LIBPNG_VER_STRING,
            &errCtx,
            onPngError,
            onPngWarning);
    if (!png_ptr) {
        std::fclose(fp);
        outDetail = "png_create_write_struct failed";
        return false;
    }

    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr) {
        png_destroy_write_struct(&png_ptr, nullptr);
        std::fclose(fp);
        outDetail = "png_create_info_struct failed";
        return false;
    }

    if (setjmp(png_jmpbuf(png_ptr))) {
        outDetail = errCtx.lastError.empty() ? "libpng longjmp error" : errCtx.lastError;
        png_destroy_write_struct(&png_ptr, &info_ptr);
        std::fclose(fp);
        return false;
    }

    png_init_io(png_ptr, fp);

    // Quality-first lossless PNG settings
    png_set_compression_level(png_ptr, 6);
    png_set_filter(png_ptr, PNG_FILTER_TYPE_BASE, PNG_ALL_FILTERS);

    // Fixed 16-bit depth, RGB color type
    png_set_IHDR(
            png_ptr,
            info_ptr,
            width,
            height,
            16,
            PNG_COLOR_TYPE_RGB,
            PNG_INTERLACE_NONE,
            PNG_COMPRESSION_TYPE_DEFAULT,
            PNG_FILTER_TYPE_DEFAULT);

    // Display P3 chromaticities (D65 white point + Display P3 RGB primaries) & gamma (~2.2)
    png_set_cHRM(
            png_ptr,
            info_ptr,
            0.3127, 0.3290, // white x, y (D65)
            0.6800, 0.3200, // red x, y (Display P3)
            0.2650, 0.6900, // green x, y (Display P3)
            0.1500, 0.0600  // blue x, y (Display P3)
    );
    png_set_gAMA(png_ptr, info_ptr, 1.0 / 2.2);

    png_write_info(png_ptr, info_ptr);

    // PNG expects big-endian 16-bit samples
    png_set_swap(png_ptr);

    const size_t rowSamples = static_cast<size_t>(width) * 3;
    for (uint32_t y = 0; y < height; ++y) {
        const png_byte* rowPtr = reinterpret_cast<const png_byte*>(
                &rgb16Interleaved[static_cast<size_t>(y) * rowSamples]);
        png_write_row(png_ptr, rowPtr);
    }

    png_write_end(png_ptr, info_ptr);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    std::fclose(fp);

    outDetail = "16-bit RGB Display P3 primaries + gamma";
    LOGI("Wrote 16-bit Display P3 lossless PNG (%ux%u) to %s", width, height, outPath.c_str());
    return true;
}

} // namespace

extern "C"
JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativePipelineStatus(
        JNIEnv* env,
        jobject /* thiz */) {
    LOGI("StitchP3 native core initialized (libpng %s)", PNG_LIBPNG_VER_STRING);
    std::string status = std::string("16-bit Display P3 PNG (libpng ") + PNG_LIBPNG_VER_STRING + ") | Max 1000 MP";
    return env->NewStringUTF(status.c_str());
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativeWriteTestPatternP3Png(
        JNIEnv* env,
        jobject /* thiz */,
        jstring outPathJstr) {
    const char* cPath = env->GetStringUTFChars(outPathJstr, nullptr);
    std::string outPath(cPath ? cPath : "");
    env->ReleaseStringUTFChars(outPathJstr, cPath);

    const uint32_t width = 512;
    const uint32_t height = 256;
    std::vector<uint16_t> pixels(static_cast<size_t>(width) * height * 3);

    for (uint32_t y = 0; y < height; ++y) {
        double v = static_cast<double>(y) / static_cast<double>(height - 1);
        for (uint32_t x = 0; x < width; ++x) {
            double u = static_cast<double>(x) / static_cast<double>(width - 1);
            double r = u;
            double g = 1.0 - std::abs(u - v);
            double b = v;
            size_t idx = (static_cast<size_t>(y) * width + x) * 3;
            pixels[idx + 0] = static_cast<uint16_t>(r * 65535.0 + 0.5);
            pixels[idx + 1] = static_cast<uint16_t>(g * 65535.0 + 0.5);
            pixels[idx + 2] = static_cast<uint16_t>(b * 65535.0 + 0.5);
        }
    }

    std::string detail;
    bool ok = write16BitDisplayP3Png(outPath, width, height, pixels, detail);
    std::string result = ok
        ? ("EXPORTED 16-BIT P3 PNG (" + detail + ") -> " + outPath)
        : ("FAILED (" + detail + ") -> " + outPath);
    return env->NewStringUTF(result.c_str());
}
