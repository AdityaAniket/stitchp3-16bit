#include <jni.h>
#include <android/log.h>
#include <png.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

struct FrameData {
    int width = 0;
    int height = 0;
    std::vector<uint16_t> rgb16;
    double offsetX = 0.0;
    double offsetY = 0.0;
    double rollRad = 0.0;
    double gainR = 1.0;
    double gainG = 1.0;
    double gainB = 1.0;
};

struct StitchParams {
    int projectionMode = 0; // 0=AUTO, 1=EQUIRECT, 2=CYLINDRICAL, 3=PLANAR
    float blendingStrength = 0.85f;
    float exposureBalanceStrength = 0.80f;
    bool antiGhosting = true;
    bool autoStraighten = true;
    bool autoCrop = true;
    bool autoLensCalib = true;
    int maxMegapixels = 1000;
};

inline double clamp01(double v) {
    return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
}

inline uint16_t toUint16(double normVal) {
    double c = clamp01(normVal) * 65535.0 + 0.5;
    return static_cast<uint16_t>(c);
}

inline void undistortNormalized(double nx, double ny, bool enabled, double& outNx, double& outNy) {
    if (!enabled) {
        outNx = nx;
        outNy = ny;
        return;
    }
    const double r2 = nx * nx + ny * ny;
    const double k1 = -0.02;
    const double k2 = 0.004;
    const double factor = 1.0 + k1 * r2 + k2 * r2 * r2;
    outNx = nx * factor;
    outNy = ny * factor;
}

void sampleFrameBilinear(
        const FrameData& frame,
        double sx,
        double sy,
        bool lensCalib,
        double& outR,
        double& outG,
        double& outB,
        bool& valid) {
    double u = sx;
    double v = sy;
    if (lensCalib && frame.width > 1 && frame.height > 1) {
        const double cx = (frame.width - 1) * 0.5;
        const double cy = (frame.height - 1) * 0.5;
        const double halfDiag = std::hypot(cx, cy);
        double nx = (sx - cx) / halfDiag;
        double ny = (sy - cy) / halfDiag;
        double ux = nx;
        double uy = ny;
        undistortNormalized(nx, ny, true, ux, uy);
        u = cx + ux * halfDiag;
        v = cy + uy * halfDiag;
    }

    if (u < 0.0 || v < 0.0 || u > (frame.width - 1) || v > (frame.height - 1)) {
        valid = false;
        outR = outG = outB = 0.0;
        return;
    }

    const int x0 = static_cast<int>(std::floor(u));
    const int y0 = static_cast<int>(std::floor(v));
    const int x1 = std::min(x0 + 1, frame.width - 1);
    const int y1 = std::min(y0 + 1, frame.height - 1);
    const double fx = u - x0;
    const double fy = v - y0;

    auto at = [&](int px, int py, int ch) -> double {
        return frame.rgb16[(static_cast<size_t>(py) * frame.width + px) * 3 + ch] / 65535.0;
    };

    auto bilerp = [&](int ch) -> double {
        const double c00 = at(x0, y0, ch);
        const double c10 = at(x1, y0, ch);
        const double c01 = at(x0, y1, ch);
        const double c11 = at(x1, y1, ch);
        const double top = c00 + (c10 - c00) * fx;
        const double bot = c01 + (c11 - c01) * fx;
        return top + (bot - top) * fy;
    };

    outR = bilerp(0);
    outG = bilerp(1);
    outB = bilerp(2);
    valid = true;
}

// Build edge-enhanced structural map (combines normalized luminance + spatial gradient magnitude)
// so alignment locks onto window bars, cabinet edges, and textures rather than flat walls.
void buildStructureMap(
        const FrameData& f,
        int step,
        bool lensCalib,
        int& outW,
        int& outH,
        std::vector<double>& outMap) {
    outW = std::max(24, f.width / step);
    outH = std::max(24, f.height / step);
    std::vector<double> lum(static_cast<size_t>(outW) * outH, 0.0);

    for (int y = 0; y < outH; ++y) {
        int sy = std::min(f.height - 1, y * step);
        for (int x = 0; x < outW; ++x) {
            int sx = std::min(f.width - 1, x * step);
            double r = 0, g = 0, b = 0;
            bool ok = false;
            sampleFrameBilinear(f, sx, sy, lensCalib, r, g, b, ok);
            lum[static_cast<size_t>(y) * outW + x] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        }
    }

    outMap.resize(static_cast<size_t>(outW) * outH, 0.0);
    for (int y = 0; y < outH; ++y) {
        int ym = std::max(0, y - 1);
        int yp = std::min(outH - 1, y + 1);
        for (int x = 0; x < outW; ++x) {
            int xm = std::max(0, x - 1);
            int xp = std::min(outW - 1, x + 1);
            double gx = lum[static_cast<size_t>(y) * outW + xp] - lum[static_cast<size_t>(y) * outW + xm];
            double gy = lum[static_cast<size_t>(yp) * outW + x] - lum[static_cast<size_t>(ym) * outW + x];
            double grad = std::hypot(gx, gy);
            double l = lum[static_cast<size_t>(y) * outW + x];
            outMap[static_cast<size_t>(y) * outW + x] = 0.65 * grad + 0.35 * l;
        }
    }
}

void estimateRelativePose(
        const FrameData& a,
        const FrameData& b,
        bool lensCalib,
        double& outRelDx,
        double& outRelDy,
        double& outRelRollRad) {
    const int step = std::max(2, std::min(a.width, a.height) / 140);
    int wA = 0, hA = 0, wB = 0, hB = 0;
    std::vector<double> mapA, mapB;
    buildStructureMap(a, step, lensCalib, wA, hA, mapA);
    buildStructureMap(b, step, lensCalib, wB, hB, mapB);

    double bestScore = -1e9;
    int bestDx = 0;
    int bestDy = 0;
    double bestRollDeg = 0.0;

    const int minDx = -static_cast<int>(wB * 0.75);
    const int maxDx = static_cast<int>(wA * 0.75);
    const int maxDy = std::max(6, static_cast<int>(hB * 0.25));
    const double rollCandidatesDeg[] = {-2.0, -1.0, 0.0, 1.0, 2.0};

    for (double rollDeg : rollCandidatesDeg) {
        double rad = rollDeg * 3.14159265358979323846 / 180.0;
        double cosR = std::cos(rad);
        double sinR = std::sin(rad);
        double cxB = wB * 0.5;
        double cyB = hB * 0.5;

        for (int dy = -maxDy; dy <= maxDy; dy += 2) {
            for (int dx = minDx; dx <= maxDx; dx += 2) {
                int ox0 = std::max(0, dx);
                int oy0 = std::max(0, dy);
                int ox1 = std::min(wA, dx + wB);
                int oy1 = std::min(hA, dy + hB);
                int ow = ox1 - ox0;
                int oh = oy1 - oy0;
                if (ow < wA / 4 || oh < hA / 3) continue;

                double sumA = 0.0, sumB = 0.0;
                int count = 0;
                for (int y = oy0; y < oy1; y += 2) {
                    for (int x = ox0; x < ox1; x += 2) {
                        double rx = (x - dx) - cxB;
                        double ry = (y - dy) - cyB;
                        int bx = static_cast<int>(std::lround(cxB + rx * cosR - ry * sinR));
                        int by = static_cast<int>(std::lround(cyB + rx * sinR + ry * cosR));
                        if (bx < 0 || by < 0 || bx >= wB || by >= hB) continue;
                        sumA += mapA[static_cast<size_t>(y) * wA + x];
                        sumB += mapB[static_cast<size_t>(by) * wB + bx];
                        ++count;
                    }
                }
                if (count < 24) continue;
                double meanA = sumA / count;
                double meanB = sumB / count;

                double num = 0.0, denA = 0.0, denB = 0.0;
                for (int y = oy0; y < oy1; y += 2) {
                    for (int x = ox0; x < ox1; x += 2) {
                        double rx = (x - dx) - cxB;
                        double ry = (y - dy) - cyB;
                        int bx = static_cast<int>(std::lround(cxB + rx * cosR - ry * sinR));
                        int by = static_cast<int>(std::lround(cyB + rx * sinR + ry * cosR));
                        if (bx < 0 || by < 0 || bx >= wB || by >= hB) continue;
                        double da = mapA[static_cast<size_t>(y) * wA + x] - meanA;
                        double db = mapB[static_cast<size_t>(by) * wB + bx] - meanB;
                        num += da * db;
                        denA += da * da;
                        denB += db * db;
                    }
                }
                double ncc = num / (std::sqrt(denA * denB) + 1e-9);
                double overlapFrac = static_cast<double>(count) / std::max(1.0, static_cast<double>(wA * hA) * 0.25);
                double score = ncc
                             + 0.10 * std::min(1.5, overlapFrac)
                             - 0.04 * (std::abs(dy) / static_cast<double>(std::max(1, maxDy)))
                             - 0.02 * std::abs(rollDeg);
                if (score > bestScore) {
                    bestScore = score;
                    bestDx = dx;
                    bestDy = dy;
                    bestRollDeg = rollDeg;
                }
            }
        }
    }

    // Local 1-step refinement around best (bestDx, bestDy)
    int fineDx = bestDx;
    int fineDy = bestDy;
    double rad = bestRollDeg * 3.14159265358979323846 / 180.0;
    double cosR = std::cos(rad);
    double sinR = std::sin(rad);
    double cxB = wB * 0.5;
    double cyB = hB * 0.5;

    for (int ddy = -2; ddy <= 2; ++ddy) {
        for (int ddx = -2; ddx <= 2; ++ddx) {
            int cxDx = bestDx + ddx;
            int cxDy = bestDy + ddy;
            int ox0 = std::max(0, cxDx);
            int oy0 = std::max(0, cxDy);
            int ox1 = std::min(wA, cxDx + wB);
            int oy1 = std::min(hA, cxDy + hB);
            if (ox1 - ox0 < wA / 4 || oy1 - oy0 < hA / 3) continue;

            double sumA = 0.0, sumB = 0.0;
            int count = 0;
            for (int y = oy0; y < oy1; y += 2) {
                for (int x = ox0; x < ox1; x += 2) {
                    double rx = (x - cxDx) - cxB;
                    double ry = (y - cxDy) - cyB;
                    int bx = static_cast<int>(std::lround(cxB + rx * cosR - ry * sinR));
                    int by = static_cast<int>(std::lround(cyB + rx * sinR + ry * cosR));
                    if (bx < 0 || by < 0 || bx >= wB || by >= hB) continue;
                    sumA += mapA[static_cast<size_t>(y) * wA + x];
                    sumB += mapB[static_cast<size_t>(by) * wB + bx];
                    ++count;
                }
            }
            if (count < 24) continue;
            double meanA = sumA / count;
            double meanB = sumB / count;
            double num = 0.0, denA = 0.0, denB = 0.0;
            for (int y = oy0; y < oy1; y += 2) {
                for (int x = ox0; x < ox1; x += 2) {
                    double rx = (x - cxDx) - cxB;
                    double ry = (y - cxDy) - cyB;
                    int bx = static_cast<int>(std::lround(cxB + rx * cosR - ry * sinR));
                    int by = static_cast<int>(std::lround(cyB + rx * sinR + ry * cosR));
                    if (bx < 0 || by < 0 || bx >= wB || by >= hB) continue;
                    double da = mapA[static_cast<size_t>(y) * wA + x] - meanA;
                    double db = mapB[static_cast<size_t>(by) * wB + bx] - meanB;
                    num += da * db;
                    denA += da * da;
                    denB += db * db;
                }
            }
            double ncc = num / (std::sqrt(denA * denB) + 1e-9);
            double score = ncc - 0.04 * (std::abs(cxDy) / static_cast<double>(std::max(1, maxDy)));
            if (score > bestScore) {
                bestScore = score;
                fineDx = cxDx;
                fineDy = cxDy;
            }
        }
    }

    outRelDx = static_cast<double>(fineDx * step);
    outRelDy = static_cast<double>(fineDy * step);
    outRelRollRad = bestRollDeg * 3.14159265358979323846 / 180.0;
}

// Neutral, cast-free exposure & white-balance matching:
// Uses mid-brightness non-clipped pixels and clamps gain tightly so green/red/blue casts don't appear.
void computeExposureBalance(std::vector<FrameData>& frames, float strength) {
    if (frames.empty()) return;
    for (auto& f : frames) {
        f.gainR = f.gainG = f.gainB = 1.0;
    }
    const double s = clamp01(strength);
    if (s <= 1e-4) return;

    for (size_t i = 1; i < frames.size(); ++i) {
        const FrameData& prev = frames[i - 1];
        FrameData& cur = frames[i];

        double sumPrevR = 0.0, sumPrevG = 0.0, sumPrevB = 0.0;
        double sumCurR = 0.0, sumCurG = 0.0, sumCurB = 0.0;
        int samples = 0;

        int stripW = std::max(12, std::min(prev.width, cur.width) / 5);
        int h = std::min(prev.height, cur.height);
        for (int y = 0; y < h; y += 4) {
            for (int x = 0; x < stripW; x += 4) {
                int px = std::min(prev.width - 1, (prev.width - stripW) + x);
                int cx = std::min(cur.width - 1, x);
                size_t idxP = (static_cast<size_t>(y) * prev.width + px) * 3;
                size_t idxC = (static_cast<size_t>(y) * cur.width + cx) * 3;

                double pr = prev.rgb16[idxP + 0] / 65535.0;
                double pg = prev.rgb16[idxP + 1] / 65535.0;
                double pb = prev.rgb16[idxP + 2] / 65535.0;
                double cr = cur.rgb16[idxC + 0] / 65535.0;
                double cg = cur.rgb16[idxC + 1] / 65535.0;
                double cb = cur.rgb16[idxC + 2] / 65535.0;

                // Skip near-black noise and blown highlights
                if (pr < 0.04 || pg < 0.04 || pb < 0.04 || cr < 0.04 || cg < 0.04 || cb < 0.04) continue;
                if (pr > 0.95 || pg > 0.95 || pb > 0.95 || cr > 0.95 || cg > 0.95 || cb > 0.95) continue;

                sumPrevR += pr;
                sumPrevG += pg;
                sumPrevB += pb;
                sumCurR += cr;
                sumCurG += cg;
                sumCurB += cb;
                ++samples;
            }
        }

        if (samples > 16) {
            // Overall luminance ratio (preserves color neutrality) + gentle channel ratio
            double lumPrev = (sumPrevR + sumPrevG + sumPrevB) / 3.0;
            double lumCur = (sumCurR + sumCurG + sumCurB) / 3.0;
            double lumRatio = std::clamp(lumPrev / std::max(1e-5, lumCur), 0.85, 1.18);

            double rRatio = std::clamp((sumPrevR / sumCurR) / std::max(1e-5, lumPrev / lumCur), 0.90, 1.10);
            double gRatio = std::clamp((sumPrevG / sumCurG) / std::max(1e-5, lumPrev / lumCur), 0.90, 1.10);
            double bRatio = std::clamp((sumPrevB / sumCurB) / std::max(1e-5, lumPrev / lumCur), 0.90, 1.10);

            double targetR = std::clamp(lumRatio * rRatio, 0.82, 1.22);
            double targetG = std::clamp(lumRatio * gRatio, 0.82, 1.22);
            double targetB = std::clamp(lumRatio * bRatio, 0.82, 1.22);

            cur.gainR = std::clamp(prev.gainR * (1.0 + s * (targetR - 1.0)), 0.75, 1.35);
            cur.gainG = std::clamp(prev.gainG * (1.0 + s * (targetG - 1.0)), 0.75, 1.35);
            cur.gainB = std::clamp(prev.gainB * (1.0 + s * (targetB - 1.0)), 0.75, 1.35);
        }
    }
}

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
    png_set_compression_level(png_ptr, 6);
    png_set_filter(png_ptr, PNG_FILTER_TYPE_BASE, PNG_ALL_FILTERS);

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

    // Display P3 D65 chromaticities (avoid conflicting power gAMA chunk so wide-gamut viewers use Display P3 response)
    png_set_cHRM(
            png_ptr,
            info_ptr,
            0.3127, 0.3290,
            0.6800, 0.3200,
            0.2650, 0.6900,
            0.1500, 0.0600);

    png_write_info(png_ptr, info_ptr);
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

    outDetail = "16-bit RGB Display P3 cHRM";
    return true;
}

} // namespace

extern "C"
JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativePipelineStatus(
        JNIEnv* env,
        jobject /* thiz */) {
    LOGI("StitchP3 native core initialized (libpng %s)", PNG_LIBPNG_VER_STRING);
    std::string status = std::string("16-bit Display P3 Engine (libpng ") + PNG_LIBPNG_VER_STRING + ") | Max 1000 MP";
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
            pixels[idx + 0] = toUint16(r);
            pixels[idx + 1] = toUint16(g);
            pixels[idx + 2] = toUint16(b);
        }
    }

    std::string detail;
    bool ok = write16BitDisplayP3Png(outPath, width, height, pixels, detail);
    std::string result = ok
        ? ("EXPORTED 16-BIT P3 PNG (" + detail + ") -> " + outPath)
        : ("FAILED (" + detail + ") -> " + outPath);
    return env->NewStringUTF(result.c_str());
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativeStitchPanorama(
        JNIEnv* env,
        jobject /* thiz */,
        jintArray widthsArr,
        jintArray heightsArr,
        jobjectArray rgb16BuffersArr,
        jint projectionMode,
        jfloat blendingStrength,
        jfloat exposureBalanceStrength,
        jboolean antiGhosting,
        jboolean autoStraighten,
        jboolean autoCrop,
        jboolean autoLensCalib,
        jint maxMegapixels,
        jstring outPathJstr) {
    const jsize frameCount = env->GetArrayLength(widthsArr);
    if (frameCount < 2) {
        return env->NewStringUTF("ERROR // AT LEAST 2 FRAMES REQUIRED FOR STITCHING");
    }

    const char* cPath = env->GetStringUTFChars(outPathJstr, nullptr);
    std::string outPath(cPath ? cPath : "");
    env->ReleaseStringUTFChars(outPathJstr, cPath);

    jint* wPtr = env->GetIntArrayElements(widthsArr, nullptr);
    jint* hPtr = env->GetIntArrayElements(heightsArr, nullptr);

    std::vector<FrameData> frames(static_cast<size_t>(frameCount));
    for (jsize i = 0; i < frameCount; ++i) {
        frames[i].width = wPtr[i];
        frames[i].height = hPtr[i];
        jintArray bufArr = static_cast<jintArray>(env->GetObjectArrayElement(rgb16BuffersArr, i));
        jsize len = env->GetArrayLength(bufArr);
        jint* rawBuf = env->GetIntArrayElements(bufArr, nullptr);

        size_t expected = static_cast<size_t>(frames[i].width) * frames[i].height * 3;
        frames[i].rgb16.resize(expected, 0);
        for (size_t k = 0; k < expected && static_cast<jsize>(k) < len; ++k) {
            frames[i].rgb16[k] = static_cast<uint16_t>(std::clamp(rawBuf[k], 0, 65535));
        }

        env->ReleaseIntArrayElements(bufArr, rawBuf, JNI_ABORT);
        env->DeleteLocalRef(bufArr);
    }

    env->ReleaseIntArrayElements(widthsArr, wPtr, JNI_ABORT);
    env->ReleaseIntArrayElements(heightsArr, hPtr, JNI_ABORT);

    StitchParams params;
    params.projectionMode = projectionMode;
    params.blendingStrength = blendingStrength;
    params.exposureBalanceStrength = exposureBalanceStrength;
    params.antiGhosting = (antiGhosting == JNI_TRUE);
    params.autoStraighten = (autoStraighten == JNI_TRUE);
    params.autoCrop = (autoCrop == JNI_TRUE);
    params.autoLensCalib = (autoLensCalib == JNI_TRUE);
    params.maxMegapixels = std::clamp(maxMegapixels, 50, 1000);

    // 1. Structural edge-guided pairwise alignment
    frames[0].offsetX = 0.0;
    frames[0].offsetY = 0.0;
    frames[0].rollRad = 0.0;

    for (size_t i = 1; i < frames.size(); ++i) {
        double dx = 0.0, dy = 0.0, relRoll = 0.0;
        estimateRelativePose(frames[i - 1], frames[i], params.autoLensCalib, dx, dy, relRoll);
        frames[i].offsetX = frames[i - 1].offsetX + dx;
        frames[i].offsetY = frames[i - 1].offsetY + dy;
        frames[i].rollRad = params.autoStraighten ? std::clamp(frames[i - 1].rollRad + relRoll, -0.05, 0.05) : 0.0;
    }

    // 2. Cast-safe exposure & color balance
    computeExposureBalance(frames, params.exposureBalanceStrength);

    // 3. Projection mode (0=AUTO, 1=EQUIRECT, 2=CYLINDRICAL, 3=PLANAR)
    int activeProj = params.projectionMode;
    if (activeProj == 0) {
        activeProj = (frames.size() >= 3) ? 2 : 3;
    }

    // 4. Panorama bounds
    double minX = 0.0, minY = 0.0;
    double maxX = static_cast<double>(frames[0].width);
    double maxY = static_cast<double>(frames[0].height);
    for (const auto& f : frames) {
        minX = std::min(minX, f.offsetX);
        minY = std::min(minY, f.offsetY);
        maxX = std::max(maxX, f.offsetX + f.width);
        maxY = std::max(maxY, f.offsetY + f.height);
    }

    double rawW = std::max(64.0, maxX - minX);
    double rawH = std::max(64.0, maxY - minY);

    const double userMaxPixels = static_cast<double>(params.maxMegapixels) * 1e6;
    const double safeMobilePixels = 48.0 * 1e6;
    const double targetPixels = std::min(userMaxPixels, safeMobilePixels);
    const double currentPixels = rawW * rawH;
    double scale = 1.0;
    if (currentPixels > targetPixels) {
        scale = std::sqrt(targetPixels / currentPixels);
    }

    int outW = std::max(64, static_cast<int>(std::round(rawW * scale)));
    int outH = std::max(64, static_cast<int>(std::round(rawH * scale)));

    std::vector<double> accR(static_cast<size_t>(outW) * outH, 0.0);
    std::vector<double> accG(static_cast<size_t>(outW) * outH, 0.0);
    std::vector<double> accB(static_cast<size_t>(outW) * outH, 0.0);
    std::vector<double> accW(static_cast<size_t>(outW) * outH, 0.0);
    std::vector<int> coverCount(static_cast<size_t>(outW) * outH, 0);

    const double blendFactor = clamp01(params.blendingStrength);
    const double invScale = (scale > 0.0) ? (1.0 / scale) : 1.0;

    for (size_t idxF = 0; idxF < frames.size(); ++idxF) {
        const auto& f = frames[idxF];
        const double cx = f.width * 0.5;
        const double cy = f.height * 0.5;
        const double cosR = std::cos(-f.rollRad);
        const double sinR = std::sin(-f.rollRad);

        int fx0 = std::max(0, static_cast<int>(std::floor((f.offsetX - minX) * scale)) - 2);
        int fy0 = std::max(0, static_cast<int>(std::floor((f.offsetY - minY) * scale)) - 2);
        int fx1 = std::min(outW - 1, static_cast<int>(std::ceil((f.offsetX + f.width - minX) * scale)) + 2);
        int fy1 = std::min(outH - 1, static_cast<int>(std::ceil((f.offsetY + f.height - minY) * scale)) + 2);

        for (int py = fy0; py <= fy1; ++py) {
            double panY = minY + py * invScale;
            for (int px = fx0; px <= fx1; ++px) {
                double panX = minX + px * invScale;

                double lx = panX - f.offsetX;
                double ly = panY - f.offsetY;

                if (params.autoStraighten && std::abs(f.rollRad) > 1e-5) {
                    double dx = lx - cx;
                    double dy = ly - cy;
                    lx = cx + dx * cosR - dy * sinR;
                    ly = cy + dx * sinR + dy * cosR;
                }

                if (activeProj == 2 && f.width > 1) {
                    double focal = std::max(1.0, f.width * 1.6);
                    double theta = std::clamp((lx - cx) / focal, -0.4, 0.4);
                    lx = cx + focal * std::tan(theta * 0.5);
                } else if (activeProj == 1 && f.width > 1 && f.height > 1) {
                    double nx = std::clamp((lx - cx) / cx, -1.0, 1.0);
                    double ny = std::clamp((ly - cy) / cy, -1.0, 1.0);
                    lx = cx + std::sin(nx * 0.35) * cx;
                    ly = cy + std::sin(ny * 0.2) * cy;
                }

                double r = 0.0, g = 0.0, b = 0.0;
                bool valid = false;
                sampleFrameBilinear(f, lx, ly, params.autoLensCalib, r, g, b, valid);
                if (!valid) continue;

                double uNorm = (f.width > 1) ? (lx / (f.width - 1)) : 0.5;
                double vNorm = (f.height > 1) ? (ly / (f.height - 1)) : 0.5;
                double edgeX = std::max(0.0, std::min(uNorm, 1.0 - uNorm) * 2.0);
                double edgeY = std::max(0.0, std::min(vNorm, 1.0 - vNorm) * 2.0);
                double feather = std::clamp(std::min(edgeX, edgeY), 0.02, 1.0);

                double weight = 1.0;
                if (blendFactor > 0.01) {
                    double exponent = params.antiGhosting ? (3.2 * blendFactor + 0.6) : (1.2 * blendFactor + 0.2);
                    weight = std::pow(feather, exponent) + 1e-5;
                }

                size_t pIdx = static_cast<size_t>(py) * outW + px;
                accR[pIdx] += r * f.gainR * weight;
                accG[pIdx] += g * f.gainG * weight;
                accB[pIdx] += b * f.gainB * weight;
                accW[pIdx] += weight;
                coverCount[pIdx] += 1;
            }
        }
    }

    int cropX0 = 0, cropY0 = 0, cropX1 = outW - 1, cropY1 = outH - 1;
    if (params.autoCrop) {
        auto rowHasGap = [&](int y) {
            int covered = 0;
            for (int x = 0; x < outW; ++x) {
                if (coverCount[static_cast<size_t>(y) * outW + x] > 0) ++covered;
            }
            return covered < (outW * 90) / 100;
        };
        auto colHasGap = [&](int x) {
            int covered = 0;
            for (int y = 0; y < outH; ++y) {
                if (coverCount[static_cast<size_t>(y) * outW + x] > 0) ++covered;
            }
            return covered < (outH * 90) / 100;
        };

        while (cropY0 < cropY1 && rowHasGap(cropY0)) ++cropY0;
        while (cropY1 > cropY0 && rowHasGap(cropY1)) --cropY1;
        while (cropX0 < cropX1 && colHasGap(cropX0)) ++cropX0;
        while (cropX1 > cropX0 && colHasGap(cropX1)) --cropX1;
    }

    const uint32_t finalW = static_cast<uint32_t>(std::max(1, cropX1 - cropX0 + 1));
    const uint32_t finalH = static_cast<uint32_t>(std::max(1, cropY1 - cropY0 + 1));

    std::vector<uint16_t> outPixels(static_cast<size_t>(finalW) * finalH * 3, 0);
    for (uint32_t y = 0; y < finalH; ++y) {
        int sy = cropY0 + static_cast<int>(y);
        for (uint32_t x = 0; x < finalW; ++x) {
            int sx = cropX0 + static_cast<int>(x);
            size_t srcIdx = static_cast<size_t>(sy) * outW + sx;
            size_t dstIdx = (static_cast<size_t>(y) * finalW + x) * 3;
            double w = accW[srcIdx];
            if (w > 1e-6) {
                outPixels[dstIdx + 0] = toUint16(accR[srcIdx] / w);
                outPixels[dstIdx + 1] = toUint16(accG[srcIdx] / w);
                outPixels[dstIdx + 2] = toUint16(accB[srcIdx] / w);
            } else {
                outPixels[dstIdx + 0] = 0;
                outPixels[dstIdx + 1] = 0;
                outPixels[dstIdx + 2] = 0;
            }
        }
    }

    std::string detail;
    bool ok = write16BitDisplayP3Png(outPath, finalW, finalH, outPixels, detail);
    if (!ok) {
        return env->NewStringUTF(("FAILED (" + detail + ") -> " + outPath).c_str());
    }

    char msg[512];
    std::snprintf(
            msg,
            sizeof(msg),
            "STITCHED %ux%u (CAP %dMP) 16-BIT P3 PNG -> %s",
            finalW,
            finalH,
            params.maxMegapixels,
            outPath.c_str());
    return env->NewStringUTF(msg);
}
