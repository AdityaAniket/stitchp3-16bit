#include <jni.h>
#include <png.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/stitching.hpp>
#include <opencv2/stitching/warpers.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {
// 8-bit BGR (Display P3 values) -> tagged 16-bit RGB PNG
bool writeP3Png(const std::string& path, const cv::Mat& img) {
    std::vector<png_byte> row(static_cast<size_t>(img.cols) * 6);
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    if (!info || setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info); std::fclose(fp); return false;
    }
    png_init_io(png, fp);
    png_set_IHDR(png, info, img.cols, img.rows, 16, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_set_gAMA(png, info, 0.45455);
    png_set_cHRM(png, info, .3127, .329, .68, .32, .265, .69, .15, .06);
    png_write_info(png, info);
    const png_byte name[5] = {'c','I','C','P',0};
    const png_byte p3[4] = {12, 13, 0, 1};   // P3 primaries, sRGB curve, RGB, full range
    png_write_chunk(png, name, p3, 4);
    for (int y = 0; y < img.rows; ++y) {
        const cv::Vec3b* s = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < img.cols; ++x)
            for (int c = 0; c < 3; ++c)
                row[x * 6 + c * 2] = row[x * 6 + c * 2 + 1] = s[x][2 - c];
        png_write_row(png, row.data());
    }
    png_write_end(png, info);
    png_destroy_write_struct(&png, &info);
    return std::fclose(fp) == 0;
}

// Trim the emptiest edge until no uncovered pixels touch the border
cv::Rect innerCrop(const cv::Mat& m) {
    cv::Rect r(0, 0, m.cols, m.rows);
    while (r.width > 16 && r.height > 16) {
        auto gap = [&](cv::Rect e) { return 1.0 - double(cv::countNonZero(m(e))) / e.area(); };
        double g[4] = {gap({r.x, r.y, r.width, 1}), gap({r.x, r.y + r.height - 1, r.width, 1}),
                       gap({r.x, r.y, 1, r.height}), gap({r.x + r.width - 1, r.y, 1, r.height})};
        int i = int(std::max_element(g, g + 4) - g);
        if (g[i] == 0) break;
        if (i == 0) { ++r.y; --r.height; } else if (i == 1) --r.height;
        else if (i == 2) { ++r.x; --r.width; } else --r.width;
    }
    return r;
}

std::string str(JNIEnv* env, jstring s) {
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c); env->ReleaseStringUTFChars(s, c); return out;
}
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativePipelineStatus(JNIEnv* env, jobject) {
    return env->NewStringUTF("OpenCV stitching | 16-bit P3 PNG");
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativeWriteTestPatternP3Png(JNIEnv* env, jobject, jstring out) {
    cv::Mat m(256, 512, CV_8UC3);
    for (int y = 0; y < 256; ++y)
        for (int x = 0; x < 512; ++x) m.at<cv::Vec3b>(y, x) = cv::Vec3b(y, 255 - std::abs(x / 2 - y), x / 2);
    return env->NewStringUTF(writeP3Png(str(env, out), m) ? "EXPORTED TEST PNG" : "FAILED");
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativeStitchPanorama(
        JNIEnv* env, jobject, jintArray ws, jintArray hs, jobjectArray bufs, jint projection,
        jfloat blend, jfloat exposure, jboolean seams, jboolean straighten, jboolean autoCrop,
        jboolean /*lensCalib*/, jint /*maxMp*/, jstring outPath) {
    try {
        std::vector<cv::Mat> imgs;
        for (jsize i = 0; i < env->GetArrayLength(ws); ++i) {
            jint w, h; env->GetIntArrayRegion(ws, i, 1, &w); env->GetIntArrayRegion(hs, i, 1, &h);
            auto a = static_cast<jintArray>(env->GetObjectArrayElement(bufs, i));
            cv::Mat m(h, w, CV_8UC3);
            std::vector<jint> row(w * 3);
            for (int y = 0; y < h; ++y) {
                env->GetIntArrayRegion(a, y * w * 3, w * 3, row.data());
                for (int x = 0; x < w; ++x)
                    m.at<cv::Vec3b>(y, x) = cv::Vec3b(row[x*3+2] >> 8, row[x*3+1] >> 8, row[x*3] >> 8);
            }
            env->DeleteLocalRef(a);
            imgs.push_back(m);
        }
        auto st = cv::Stitcher::create(cv::Stitcher::PANORAMA);
        st->setFeaturesFinder(cv::SIFT::create(6000));
        st->setRegistrationResol(1.0);
        st->setCompositingResol(cv::Stitcher::ORIG_RESOL);
        st->setWaveCorrection(straighten);
        if (seams) st->setSeamFinder(cv::makePtr<cv::detail::GraphCutSeamFinder>("COST_COLOR_GRAD"));
        else st->setSeamFinder(cv::makePtr<cv::detail::NoSeamFinder>());
        if (exposure > 0.01f) st->setExposureCompensator(cv::makePtr<cv::detail::BlocksGainCompensator>());
        else st->setExposureCompensator(cv::makePtr<cv::detail::NoExposureCompensator>());
        st->setBlender(cv::makePtr<cv::detail::MultiBandBlender>(false, 1 + int(std::lround(blend * 5))));

        if (st->estimateTransform(imgs) != cv::Stitcher::OK)
            return env->NewStringUTF("FAILED // NOT ENOUGH MATCHING DETAIL OR OVERLAP");

        if (projection == 0) {   // flat for narrow views, spherical for wide ones
            double widest = 0;
            for (auto& a : st->cameras()) for (auto& b : st->cameras()) {
                cv::Mat ra, rb; a.R.convertTo(ra, CV_64F); b.R.convertTo(rb, CV_64F);
                widest = std::max(widest, std::acos(std::clamp(ra.col(2).dot(rb.col(2)), -1.0, 1.0)));
            }
            projection = widest < 0.6 ? 3 : 1;
        }
        if (projection == 3) st->setWarper(cv::makePtr<cv::PlaneWarper>());
        else if (projection == 2) st->setWarper(cv::makePtr<cv::CylindricalWarper>());
        else st->setWarper(cv::makePtr<cv::SphericalWarper>());

        cv::Mat pano;
        if (st->composePanorama(pano) != cv::Stitcher::OK) return env->NewStringUTF("FAILED // COMPOSE");
        if (pano.depth() != CV_8U) pano.convertTo(pano, CV_8U);
        if (autoCrop) pano = pano(innerCrop(st->resultMask().getMat(cv::ACCESS_READ))).clone();
        if (!writeP3Png(str(env, outPath), pano)) return env->NewStringUTF("FAILED // PNG WRITE");
        std::string msg = "STITCHED " + std::to_string(pano.cols) + "x" + std::to_string(pano.rows)
                + " (" + std::to_string(st->component().size()) + " FRAMES USED)";
        return env->NewStringUTF(msg.c_str());
    } catch (const std::exception& e) {
        return env->NewStringUTF((std::string("FAILED // ") + e.what()).c_str());
    }
}
