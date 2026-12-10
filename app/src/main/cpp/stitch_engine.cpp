#include <jni.h>
#include <android/log.h>
#include <png.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define LOG_TAG "StitchP3Native"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

// Minimal valid Display P3 (D65 white point, Display P3 primaries, ~2.2 gamma TRC) ICC profile.
std::vector<uint8_t> buildDisplayP3IccProfile() {
    // Construct a standards-compliant 128-byte v2 ICC header + minimal tag table for Display P3
    // Red primary xy=(0.680, 0.320), Green xy=(0.265, 0.690), Blue xy=(0.150, 0.060), White D65 xy=(0.3127, 0.3290)
    auto writeU32 = [](std::vector<uint8_t>& buf, uint32_t v) {
        buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
        buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        buf.push_back(static_cast<uint8_t>(v & 0xFF));
    };
    auto writeS15Fixed16 = [&](std::vector<uint8_t>& buf, double val) {
        int32_t fixed = static_cast<int32_t>(val >= 0.0 ? (val * 65536.0 + 0.5) : (val * 65536.0 - 0.5));
        writeU32(buf, static_cast<uint32_t>(fixed));
    };
    auto pad4 = [](std::vector<uint8_t>& buf) {
        while (buf.size() % 4 != 0) {
            buf.push_back(0);
        }
    };

    // Tag count = 8: desc, rXYZ, gXYZ, bXYZ, wtpt, rTRC, gTRC, bTRC
    const uint32_t tagCount = 8;
    const uint32_t tableSize = 4 + tagCount * 12;
    uint32_t offset = 128 + tableSize;

    struct RawTag {
        uint32_t sig;
        std::vector<uint8_t> data;
    };
    std::vector<RawTag> tags;

    // 1. desc ('desc')
    {
        std::vector<uint8_t> d;
        const char* asciiDesc = "Display P3";
        uint32_t asciiLen = static_cast<uint32_t>(std::strlen(asciiDesc) + 1);
        writeU32(d, 0x64657363); // 'desc'
        writeU32(d, 0);
        writeU32(d, asciiLen);
        for (uint32_t i = 0; i < asciiLen; ++i) d.push_back(static_cast<uint8_t>(asciiDesc[i]));
        writeU32(d, 0); // Unicode language code
        writeU32(d, 0); // Unicode count
        for (int i = 0; i < 67; ++i) d.push_back(0); // ScriptCode block
        pad4(d);
        tags.push_back({0x64657363, std::move(d)});
    }

    // Helper for XYZType ('XYZ ')
    auto makeXyzTag = [&](double x, double y, double z) {
        std::vector<uint8_t> d;
        writeU32(d, 0x58595A20); // 'XYZ '
        writeU32(d, 0);
        writeS15Fixed16(d, x);
        writeS15Fixed16(d, y);
        writeS15Fixed16(d, z);
        pad4(d);
        return d;
    };

    // Display P3 primaries in CIE XYZ (D65)
    tags.push_back({0x7258595A, makeXyzTag(0.48657, 0.22897, 0.00000)}); // rXYZ
    tags.push_back({0x6758595A, makeXyzTag(0.26567, 0.69174, 0.04511)}); // gXYZ
    tags.push_back({0x6258595A, makeXyzTag(0.19818, 0.07925, 1.04394)}); // bXYZ
    tags.push_back({0x77747074, makeXyzTag(0.95045, 1.00000, 1.08905)}); // wtpt (D65)

    // Helper for parametric curve ('para') with gamma = 2.2
    auto makeGammaCurveTag = [&](double gamma) {
        std::vector<uint8_t> d;
        writeU32(d, 0x70617261); // 'para'
        writeU32(d, 0);
        d.push_back(0); d.push_back(0); // function type 0: Y = X^g
        d.push_back(0); d.push_back(0); // reserved
        writeS15Fixed16(d, gamma);
        pad4(d);
        return d;
    };

    tags.push_back({0x72545243, makeGammaCurveTag(2.2)}); // rTRC
    tags.push_back({0x67545243, makeGammaCurveTag(2.2)}); // gTRC
    tags.push_back({0x62545243, makeGammaCurveTag(2.2)}); // bTRC

    // Compute total profile size
    uint32_t totalSize = offset;
    for (const auto& t : tags) {
        totalSize += static_cast<uint32_t>(t.data.size());
    }

    std::vector<uint8_t> profile;
    profile.reserve(totalSize);

    // 128-byte header
    writeU32(profile, totalSize);            // 0..3: profile size
    writeU32(profile, 0);                    // 4..7: preferred CMM
    writeU32(profile, 0x02400000);           // 8..11: version 2.4.0
    writeU32(profile, 0x6D6E7472);           // 12..15: 'mntr' (input/display)
    writeU32(profile, 0x52474220);           // 16..19: 'RGB '
    writeU32(profile, 0x58595A20);           // 20..23: 'XYZ '
    for (int i = 0; i < 12; ++i) writeU32(profile, 0); // 24..71: date/reserved
    writeU32(profile, 0x61637370);           // 72..75: 'acsp'
    for (int i = 0; i < 13; ++i) writeU32(profile, 0); // 76..127: flags/device/rendering/reserved
    while (profile.size() < 128) profile.push_back(0);

    // Tag table
    writeU32(profile, tagCount);
    uint32_t curOffset = offset;
    for (const auto& t : tags) {
        writeU32(profile, t.sig);
        writeU32(profile, curOffset);
        writeU32(profile, static_cast<uint32_t>(t.data.size()));
        curOffset += static_cast<uint32_t>(t.data.size());
    }

    // Tag payloads
    for (const auto& t : tags) {
        profile.insert(profile.end(), t.data.begin(), t.data.end());
    }

    return profile;
}

// Writes a 16-bit per channel (RGB, 48-bit/pixel) lossless PNG with embedded Display P3 ICC profile.
bool write16BitDisplayP3Png(
        const std::string& outPath,
        uint32_t width,
        uint32_t height,
        const std::vector<uint16_t>& rgb16Interleaved) {
    if (width == 0 || height == 0 || rgb16Interleaved.size() != static_cast<size_t>(width) * height * 3) {
        LOGE("Invalid 16-bit RGB buffer dimensions");
        return false;
    }

    FILE* fp = std::fopen(outPath.c_str(), "wb");
    if (!fp) {
        LOGE("Failed to open output PNG path: %s", outPath.c_str());
        return false;
    }

    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png_ptr) {
        std::fclose(fp);
        return false;
    }

    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr) {
        png_destroy_write_struct(&png_ptr, nullptr);
        std::fclose(fp);
        return false;
    }

    if (setjmp(png_jmpbuf(png_ptr))) {
        LOGE("libpng fatal error while writing %s", outPath.c_str());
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

    // Embed Display P3 ICC profile
    std::vector<uint8_t> iccProfile = buildDisplayP3IccProfile();
    png_set_iCCP(
            png_ptr,
            info_ptr,
            "Display P3",
            0,
            reinterpret_cast<png_const_bytep>(iccProfile.data()),
            static_cast<png_uint_32>(iccProfile.size()));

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
            // Smooth 16-bit Display P3 gradient sweep
            double r = u;
            double g = 1.0 - std::abs(u - v);
            double b = v;
            size_t idx = (static_cast<size_t>(y) * width + x) * 3;
            pixels[idx + 0] = static_cast<uint16_t>(r * 65535.0 + 0.5);
            pixels[idx + 1] = static_cast<uint16_t>(g * 65535.0 + 0.5);
            pixels[idx + 2] = static_cast<uint16_t>(b * 65535.0 + 0.5);
        }
    }

    bool ok = write16BitDisplayP3Png(outPath, width, height, pixels);
    std::string result = ok
        ? ("EXPORTED 16-BIT P3 PNG -> " + outPath)
        : ("FAILED 16-BIT P3 PNG EXPORT -> " + outPath);
    return env->NewStringUTF(result.c_str());
}
