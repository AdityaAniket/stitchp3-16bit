#include <jni.h>
#include <png.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/stitching.hpp>
#include <opencv2/stitching/detail/autocalib.hpp>
#include <opencv2/stitching/detail/blenders.hpp>
#include <opencv2/stitching/detail/camera.hpp>
#include <opencv2/stitching/detail/exposure_compensate.hpp>
#include <opencv2/stitching/detail/matchers.hpp>
#include <opencv2/stitching/detail/motion_estimators.hpp>
#include <opencv2/stitching/detail/seam_finders.hpp>
#include <opencv2/stitching/detail/timelapsers.hpp>
#include <opencv2/stitching/detail/warpers.hpp>
#include <opencv2/stitching/warpers.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
bool writeP3Png(const std::string& path, const cv::Mat& img) {
    if (img.empty() || img.cols <= 0 || img.rows <= 0) return false;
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

cv::Rect innerCrop(const cv::Mat& m) {
    if (m.empty() || m.cols <= 16 || m.rows <= 16) return cv::Rect(0, 0, m.cols, m.rows);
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
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c ? c : "");
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}

cv::Ptr<cv::WarperCreator> makeWarperCreator(int proj) {
    if (proj == 3) return cv::makePtr<cv::PlaneWarper>();
    if (proj == 2) return cv::makePtr<cv::CylindricalWarper>();
    return cv::makePtr<cv::SphericalWarper>();
}

bool blendFrames(
    bool useMultiBand,
    const cv::Rect& dstRoi,
    const std::vector<cv::UMat>& imgsWarped,
    const std::vector<cv::UMat>& masksWarped,
    const std::vector<cv::Point>& corners,
    cv::Mat& outResult,
    cv::Mat& outMask
) {
    try {
        cv::Ptr<cv::detail::Blender> blender;
        if (useMultiBand) {
            auto mbb = cv::makePtr<cv::detail::MultiBandBlender>(false, 3);
            blender = mbb;
        } else {
            blender = cv::makePtr<cv::detail::FeatherBlender>(0.05f);
        }
        blender->prepare(dstRoi);
        for (size_t i = 0; i < imgsWarped.size(); ++i) {
            cv::Mat img8 = imgsWarped[i].getMat(cv::ACCESS_READ);
            cv::Mat mask8 = masksWarped[i].getMat(cv::ACCESS_READ);
            if (img8.empty() || mask8.empty() || img8.size() != mask8.size()) continue;
            if (mask8.channels() != 1) cv::cvtColor(mask8, mask8, cv::COLOR_BGR2GRAY);
            if (mask8.depth() != CV_8U) mask8.convertTo(mask8, CV_8U);
            cv::Mat w16;
            img8.convertTo(w16, CV_16SC3);
            blender->feed(w16, mask8, corners[i]);
        }
        blender->blend(outResult, outMask);
        return !outResult.empty();
    } catch (...) {
        return false;
    }
}
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativeStitchPanorama(
        JNIEnv* env, jobject, jobjectArray paths, jint projection, jboolean autoCrop, jstring outPath) {
    try {
        const jsize n = env->GetArrayLength(paths);
        std::vector<cv::Mat> fullImgs;
        fullImgs.reserve(static_cast<size_t>(n));
        for (jsize i = 0; i < n; ++i) {
            auto js = static_cast<jstring>(env->GetObjectArrayElement(paths, i));
            std::string p = str(env, js);
            env->DeleteLocalRef(js);
            cv::Mat m = cv::imread(p, cv::IMREAD_COLOR);
            if (!m.empty()) {
                if (m.depth() != CV_8U) m.convertTo(m, CV_8U, 1.0 / 256.0);
                const int maxSide = 2560;
                int longest = std::max(m.cols, m.rows);
                if (longest > maxSide) {
                    double s = static_cast<double>(maxSide) / static_cast<double>(longest);
                    cv::resize(m, m, cv::Size(), s, s, cv::INTER_AREA);
                }
                fullImgs.push_back(m);
            }
        }
        if (fullImgs.size() < 2) {
            return env->NewStringUTF("FAILED // COULD NOT LOAD AT LEAST 2 IMAGES");
        }

        std::vector<cv::Mat> workImgs;
        workImgs.reserve(fullImgs.size());
        double workScale = 1.0;
        {
            int longest = 0;
            for (const auto& im : fullImgs) longest = std::max(longest, std::max(im.cols, im.rows));
            if (longest > 1280) workScale = 1280.0 / static_cast<double>(longest);
            for (const auto& im : fullImgs) {
                if (workScale < 0.999) {
                    cv::Mat sm;
                    cv::resize(im, sm, cv::Size(), workScale, workScale, cv::INTER_AREA);
                    workImgs.push_back(sm);
                } else {
                    workImgs.push_back(im.clone());
                }
            }
        }

        auto finder = cv::SIFT::create(4000);
        std::vector<cv::detail::ImageFeatures> features(workImgs.size());
        for (size_t i = 0; i < workImgs.size(); ++i) {
            cv::detail::computeImageFeatures(finder, workImgs[i], features[i]);
        }

        cv::detail::BestOf2NearestMatcher matcher(false, 0.3f);
        std::vector<cv::detail::MatchesInfo> pairwiseMatches;
        matcher(features, pairwiseMatches);
        matcher.collectGarbage();

        cv::detail::HomographyBasedEstimator estimator;
        std::vector<cv::detail::CameraParams> cameras;
        if (!estimator(features, pairwiseMatches, cameras)) {
            return env->NewStringUTF("FAILED // CAMERA ESTIMATION FAILED");
        }

        for (auto& cam : cameras) {
            cv::Mat R;
            cam.R.convertTo(R, CV_32F);
            cam.R = R;
            if (!std::isfinite(cam.focal) || cam.focal <= 50.0 || cam.focal > 15000.0) {
                cam.focal = 1000.0;
            }
        }

        cv::detail::BundleAdjusterRay adjuster;
        adjuster.setConfThresh(0.6f);
        if (!adjuster(features, pairwiseMatches, cameras)) {
            return env->NewStringUTF("FAILED // BUNDLE ADJUSTMENT FAILED");
        }

        std::vector<double> focals;
        focals.reserve(cameras.size());
        for (const auto& cam : cameras) {
            if (std::isfinite(cam.focal) && cam.focal > 50.0 && cam.focal < 15000.0) {
                focals.push_back(cam.focal);
            }
        }
        if (focals.empty()) {
            return env->NewStringUTF("FAILED // INVALID FOCAL ESTIMATE");
        }
        std::sort(focals.begin(), focals.end());
        double medianFocal = focals[focals.size() / 2] / workScale;

        int proj = projection;
        if (proj == 0) {
            double widest = 0;
            for (const auto& a : cameras) {
                for (const auto& b : cameras) {
                    cv::Mat ra, rb;
                    a.R.convertTo(ra, CV_64F);
                    b.R.convertTo(rb, CV_64F);
                    widest = std::max(widest, std::acos(std::clamp(ra.col(2).dot(rb.col(2)), -1.0, 1.0)));
                }
            }
            proj = widest < 0.6 ? 3 : 1;
        }

        auto warperCreator = makeWarperCreator(proj);
        cv::Ptr<cv::detail::RotationWarper> warper = warperCreator->create(static_cast<float>(medianFocal));

        const size_t numImgs = fullImgs.size();
        std::vector<cv::Point> corners(numImgs);
        std::vector<cv::UMat> masksWarped(numImgs);
        std::vector<cv::Size> sizes(numImgs);

        for (size_t i = 0; i < numImgs; ++i) {
            sizes[i] = fullImgs[i].size();
            cv::Mat K;
            cameras[i].K().convertTo(K, CV_32F);
            double invWork = 1.0 / workScale;
            K.at<float>(0, 0) = static_cast<float>(K.at<float>(0, 0) * invWork);
            K.at<float>(1, 1) = static_cast<float>(K.at<float>(1, 1) * invWork);
            K.at<float>(0, 2) = static_cast<float>(K.at<float>(0, 2) * invWork);
            K.at<float>(1, 2) = static_cast<float>(K.at<float>(1, 2) * invWork);

            cv::UMat mask(sizes[i], CV_8U, cv::Scalar::all(255));
            corners[i] = warper->warp(fullImgs[i], K, cameras[i].R, cv::INTER_LANCZOS4, cv::BORDER_REFLECT, masksWarped[i]);
            cv::UMat maskOut;
            warper->warp(mask, K, cameras[i].R, cv::INTER_NEAREST, cv::BORDER_CONSTANT, maskOut);
            masksWarped[i] = maskOut;
        }

        cv::Rect dstRoi = cv::detail::resultRoi(corners, sizes);
        const uint64_t maxPixels = 64000000ULL;
        if (dstRoi.width <= 0 || dstRoi.height <= 0 ||
            static_cast<uint64_t>(dstRoi.width) * static_cast<uint64_t>(dstRoi.height) > maxPixels) {
            return env->NewStringUTF("FAILED // WARPED CANVAS EXCEEDED SAFE MEMORY LIMIT");
        }

        std::vector<cv::UMat> imgsWarped(numImgs);
        for (size_t i = 0; i < numImgs; ++i) {
            cv::Mat K;
            cameras[i].K().convertTo(K, CV_32F);
            double invWork = 1.0 / workScale;
            K.at<float>(0, 0) = static_cast<float>(K.at<float>(0, 0) * invWork);
            K.at<float>(1, 1) = static_cast<float>(K.at<float>(1, 1) * invWork);
            K.at<float>(0, 2) = static_cast<float>(K.at<float>(0, 2) * invWork);
            K.at<float>(1, 2) = static_cast<float>(K.at<float>(1, 2) * invWork);
            warper->warp(fullImgs[i], K, cameras[i].R, cv::INTER_LANCZOS4, cv::BORDER_REFLECT, imgsWarped[i]);
        }
        fullImgs.clear();
        workImgs.clear();

        cv::Ptr<cv::detail::ExposureCompensator> compensator =
            cv::makePtr<cv::detail::BlocksGainCompensator>();
        compensator->feed(corners, imgsWarped, masksWarped);
        for (size_t i = 0; i < numImgs; ++i) {
            compensator->apply(static_cast<int>(i), corners[i], imgsWarped[i], masksWarped[i]);
        }

        cv::Ptr<cv::detail::SeamFinder> seamFinder =
            cv::makePtr<cv::detail::GraphCutSeamFinder>(cv::detail::GraphCutSeamFinderBase::COST_COLOR_GRAD);
        std::vector<cv::UMat> imgsWarpedF(numImgs);
        for (size_t i = 0; i < numImgs; ++i) {
            imgsWarped[i].convertTo(imgsWarpedF[i], CV_32F);
        }
        seamFinder->find(imgsWarpedF, corners, masksWarped);
        imgsWarpedF.clear();

        cv::Mat result, resultMask;
        if (!blendFrames(true, dstRoi, imgsWarped, masksWarped, corners, result, resultMask)) {
            if (!blendFrames(false, dstRoi, imgsWarped, masksWarped, corners, result, resultMask)) {
                return env->NewStringUTF("FAILED // BLEND RETURNED EMPTY IMAGE");
            }
        }

        cv::Mat pano8;
        result.convertTo(pano8, CV_8U);
        if (autoCrop && !resultMask.empty()) {
            cv::Rect roi = innerCrop(resultMask);
            if (roi.width > 0 && roi.height > 0 &&
                roi.x >= 0 && roi.y >= 0 &&
                roi.x + roi.width <= pano8.cols && roi.y + roi.height <= pano8.rows) {
                pano8 = pano8(roi).clone();
            }
        }

        if (!writeP3Png(str(env, outPath), pano8)) {
            return env->NewStringUTF("FAILED // PNG WRITE");
        }

        std::string msg = "STITCHED " + std::to_string(pano8.cols) + "x" + std::to_string(pano8.rows)
                + " (" + std::to_string(numImgs) + " FRAMES USED)";
        return env->NewStringUTF(msg.c_str());
    } catch (const std::exception& e) {
        return env->NewStringUTF((std::string("FAILED // ") + e.what()).c_str());
    }
}
