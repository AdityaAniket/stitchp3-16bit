#include <jni.h>
#include <png.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/stitching.hpp>
#include <opencv2/stitching/warpers.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
bool writeP3Png(const std::string& path, const cv::Mat& img) {
    if (img.empty() || img.cols < 32 || img.rows < 32) return false;
    std::vector<png_byte> row(static_cast<size_t>(img.cols) * 6);
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    if (!info || setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return false;
    }
    png_init_io(png, fp);
    png_set_IHDR(png, info, img.cols, img.rows, 16, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_set_gAMA(png, info, 0.45455);
    png_set_cHRM(png, info, .3127, .329, .68, .32, .265, .69, .15, .06);
    png_write_info(png, info);
    const png_byte name[5] = {'c','I','C','P',0};
    const png_byte p3[4] = {12, 13, 0, 1};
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

cv::Rect safeInnerCrop(const cv::Mat& mask, const cv::Size& panoSize) {
    cv::Rect full(0, 0, panoSize.width, panoSize.height);
    if (mask.empty() || mask.cols <= 64 || mask.rows <= 64) return full;

    cv::Mat m8;
    if (mask.channels() != 1) cv::cvtColor(mask, m8, cv::COLOR_BGR2GRAY);
    else m8 = mask;
    if (m8.depth() != CV_8U) m8.convertTo(m8, CV_8U);

    // Find bounding box of non-zero mask pixels first
    std::vector<cv::Point> pts;
    cv::findNonZero(m8, pts);
    if (pts.empty()) return full;
    cv::Rect r = cv::boundingRect(pts);

    const int minW = std::max(128, panoSize.width / 4);
    const int minH = std::max(128, panoSize.height / 4);
    while (r.width > minW && r.height > minH) {
        auto gap = [&](cv::Rect e) {
            e &= cv::Rect(0, 0, m8.cols, m8.rows);
            if (e.width <= 0 || e.height <= 0) return 1.0;
            return 1.0 - double(cv::countNonZero(m8(e))) / double(e.area());
        };
        double g[4] = {
            gap({r.x, r.y, r.width, 1}),
            gap({r.x, r.y + r.height - 1, r.width, 1}),
            gap({r.x, r.y, 1, r.height}),
            gap({r.x + r.width - 1, r.y, 1, r.height})
        };
        int idx = int(std::max_element(g, g + 4) - g);
        if (g[idx] <= 0.02) break;
        if (idx == 0) { ++r.y; --r.height; }
        else if (idx == 1) --r.height;
        else if (idx == 2) { ++r.x; --r.width; }
        else --r.width;
    }

    r &= full;
    if (r.width < 128 || r.height < 128) return full;
    return r;
}

std::string str(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c ? c : "");
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativeStitchPanorama(
        JNIEnv* env, jobject, jobjectArray paths, jint projection, jboolean autoCrop, jstring outPath) {
    try {
        const jsize n = env->GetArrayLength(paths);
        std::vector<cv::Mat> imgs;
        imgs.reserve(static_cast<size_t>(n));
        for (jsize i = 0; i < n; ++i) {
            auto js = static_cast<jstring>(env->GetObjectArrayElement(paths, i));
            std::string p = str(env, js);
            env->DeleteLocalRef(js);
            cv::Mat m = cv::imread(p, cv::IMREAD_COLOR);
            if (!m.empty()) {
                if (m.depth() != CV_8U) m.convertTo(m, CV_8U, 1.0 / 256.0);
                const int maxSide = 2048;
                int longest = std::max(m.cols, m.rows);
                if (longest > maxSide) {
                    double s = static_cast<double>(maxSide) / static_cast<double>(longest);
                    cv::resize(m, m, cv::Size(), s, s, cv::INTER_AREA);
                }
                imgs.push_back(m);
            }
        }
        if (imgs.size() < 2) {
            return env->NewStringUTF("FAILED // COULD NOT LOAD AT LEAST 2 IMAGES");
        }

        auto st = cv::Stitcher::create(cv::Stitcher::PANORAMA);
        st->setFeaturesFinder(cv::SIFT::create(4000));
        st->setRegistrationResol(0.8);
        st->setCompositingResol(0.8);
        st->setPanoConfidenceThresh(0.6);
        st->setWaveCorrection(true);
        st->setSeamFinder(cv::makePtr<cv::detail::GraphCutSeamFinder>(cv::detail::GraphCutSeamFinderBase::COST_COLOR_GRAD));
        st->setExposureCompensator(cv::makePtr<cv::detail::BlocksGainCompensator>());
        st->setBlender(cv::makePtr<cv::detail::MultiBandBlender>(0, 4));

        if (st->estimateTransform(imgs) != cv::Stitcher::OK) {
            return env->NewStringUTF("FAILED // NOT ENOUGH MATCHING DETAIL OR OVERLAP");
        }

        int proj = projection;
        if (proj == 0) {
            double widest = 0;
            for (const auto& a : st->cameras()) {
                for (const auto& b : st->cameras()) {
                    cv::Mat ra, rb;
                    a.R.convertTo(ra, CV_64F);
                    b.R.convertTo(rb, CV_64F);
                    widest = std::max(widest, std::acos(std::clamp(ra.col(2).dot(rb.col(2)), -1.0, 1.0)));
                }
            }
            proj = widest < 0.6 ? 3 : 1;
        }
        if (proj == 3) st->setWarper(cv::makePtr<cv::PlaneWarper>());
        else if (proj == 2) st->setWarper(cv::makePtr<cv::CylindricalWarper>());
        else st->setWarper(cv::makePtr<cv::SphericalWarper>());

        cv::Mat pano;
        cv::Stitcher::Status status = st->composePanorama(imgs, pano);
        const size_t usedCount = st->component().size();
        imgs.clear();

        if (status != cv::Stitcher::OK || pano.empty() || pano.cols < 128 || pano.rows < 128) {
            return env->NewStringUTF("FAILED // DEGENERATE OR EMPTY PANORAMA");
        }
        if (static_cast<uint64_t>(pano.cols) * static_cast<uint64_t>(pano.rows) > 48000000ULL) {
            return env->NewStringUTF("FAILED // PANORAMA EXCEEDED SAFE PIXEL BUDGET");
        }
        if (pano.depth() != CV_8U) pano.convertTo(pano, CV_8U);

        if (autoCrop) {
            cv::Mat mask = st->resultMask().getMat(cv::ACCESS_READ);
            cv::Rect roi = safeInnerCrop(mask, pano.size());
            if (roi.width >= 128 && roi.height >= 128) {
                pano = pano(roi).clone();
            }
        }

        if (!writeP3Png(str(env, outPath), pano)) {
            return env->NewStringUTF("FAILED // PNG WRITE");
        }

        std::string msg = "STITCHED " + std::to_string(pano.cols) + "x" + std::to_string(pano.rows)
                + " (" + std::to_string(usedCount) + " FRAMES USED)";
        return env->NewStringUTF(msg.c_str());
    } catch (const std::exception& e) {
        return env->NewStringUTF((std::string("FAILED // ") + e.what()).c_str());
    }
}
