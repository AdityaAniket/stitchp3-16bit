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
#include <opencv2/stitching/detail/warpers.hpp>
#include <opencv2/stitching/warpers.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
bool writeP3PngHeader(
    const std::string& path,
    int width,
    int height,
    FILE** outFp,
    png_structpp outPng,
    png_infopp outInfo,
    std::vector<png_byte>& rowBuf
) {
    if (width < 32 || height < 32) return false;
    rowBuf.assign(static_cast<size_t>(width) * 6, 0);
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
    png_set_IHDR(png, info, width, height, 16, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_set_gAMA(png, info, 0.45455);
    png_set_cHRM(png, info, .3127, .329, .68, .32, .265, .69, .15, .06);
    png_write_info(png, info);
    const png_byte name[5] = {'c','I','C','P',0};
    const png_byte p3[4] = {12, 13, 0, 1};
    png_write_chunk(png, name, p3, 4);
    *outFp = fp;
    *outPng = png;
    *outInfo = info;
    return true;
}

bool writeP3Row(png_structp png, const cv::Mat& bgr8Row, std::vector<png_byte>& rowBuf) {
    if (bgr8Row.empty() || bgr8Row.cols * 6 > static_cast<int>(rowBuf.size())) return false;
    const cv::Vec3b* s = bgr8Row.ptr<cv::Vec3b>(0);
    for (int x = 0; x < bgr8Row.cols; ++x) {
        for (int c = 0; c < 3; ++c) {
            rowBuf[x * 6 + c * 2] = rowBuf[x * 6 + c * 2 + 1] = s[x][2 - c];
        }
    }
    png_write_row(png, rowBuf.data());
    return true;
}

void finishP3Png(FILE** fp, png_structpp png, png_infopp info) {
    if (*png && *info) {
        png_write_end(*png, *info);
    }
    png_destroy_write_struct(png, info);
    if (*fp) {
        std::fclose(*fp);
        *fp = nullptr;
    }
}

cv::Rect safeInnerCrop(const cv::Mat& mask, const cv::Size& panoSize) {
    cv::Rect full(0, 0, panoSize.width, panoSize.height);
    if (mask.empty() || mask.cols <= 64 || mask.rows <= 64) return full;

    cv::Mat m8;
    if (mask.channels() != 1) cv::cvtColor(mask, m8, cv::COLOR_BGR2GRAY);
    else m8 = mask;
    if (m8.depth() != CV_8U) m8.convertTo(m8, CV_8U);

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

cv::Ptr<cv::WarperCreator> makeWarperCreator(int proj) {
    if (proj == 3) return cv::makePtr<cv::PlaneWarper>();
    if (proj == 2) return cv::makePtr<cv::CylindricalWarper>();
    return cv::makePtr<cv::SphericalWarper>();
}

double clampFocal(double f, double fallback = 900.0) {
    if (!std::isfinite(f) || f < 150.0 || f > 3500.0) return fallback;
    return f;
}

// Blend a single padded tile using a wide smooth distance/seam weight so tile edges never show
bool blendPaddedTile(
    const cv::Rect& paddedWorldRect,
    const cv::Rect& outputWorldRect,
    const std::vector<cv::Mat>& imgsWarped,
    const std::vector<cv::Mat>& masksWarped,
    const std::vector<cv::Point>& corners,
    cv::Mat& outTileBgr8,
    cv::Mat& outTileMask8
) {
    const int pw = paddedWorldRect.width;
    const int ph = paddedWorldRect.height;
    if (pw <= 0 || ph <= 0) return false;

    cv::Mat accumRgb(ph, pw, CV_32FC3, cv::Scalar(0, 0, 0));
    cv::Mat accumWeight(ph, pw, CV_32FC1, cv::Scalar(0.0f));
    cv::Mat combinedMask(ph, pw, CV_8UC1, cv::Scalar(0));

    for (size_t i = 0; i < imgsWarped.size(); ++i) {
        const cv::Mat& img = imgsWarped[i];
        const cv::Mat& mask = masksWarped[i];
        if (img.empty() || mask.empty() || img.size() != mask.size()) continue;

        cv::Rect imgWorldRect(corners[i].x, corners[i].y, img.cols, img.rows);
        cv::Rect interWorld = paddedWorldRect & imgWorldRect;
        if (interWorld.width <= 0 || interWorld.height <= 0) continue;

        cv::Rect srcSub(
            interWorld.x - imgWorldRect.x,
            interWorld.y - imgWorldRect.y,
            interWorld.width,
            interWorld.height
        );
        cv::Rect dstSub(
            interWorld.x - paddedWorldRect.x,
            interWorld.y - paddedWorldRect.y,
            interWorld.width,
            interWorld.height
        );

        cv::Mat subImg = img(srcSub);
        cv::Mat subMask = mask(srcSub);
        cv::Mat m8;
        if (subMask.channels() != 1) cv::cvtColor(subMask, m8, cv::COLOR_BGR2GRAY);
        else m8 = subMask;
        if (m8.depth() != CV_8U) m8.convertTo(m8, CV_8U);

        // Smooth feather mask inside each frame so seam/overlap transitions stay soft without tile marks
        cv::Mat binaryMask;
        cv::threshold(m8, binaryMask, 127, 255, cv::THRESH_BINARY);

        cv::Mat distFloat;
        cv::distanceTransform(binaryMask, distFloat, cv::DIST_L2, 3);
        // Smooth transition over ~32 pixels near mask boundaries
        cv::Mat weight;
        cv::min(distFloat / 32.0f, 1.0f, weight);
        cv::max(weight, 0.001f, weight);
        weight.setTo(0.0f, binaryMask == 0);

        cv::Mat subImgF;
        subImg.convertTo(subImgF, CV_32FC3);

        cv::Mat dstAccRgb = accumRgb(dstSub);
        cv::Mat dstAccW = accumWeight(dstSub);
        cv::Mat dstMask = combinedMask(dstSub);

        for (int y = 0; y < interWorld.height; ++y) {
            const cv::Vec3f* sRow = subImgF.ptr<cv::Vec3f>(y);
            const float* wRow = weight.ptr<float>(y);
            cv::Vec3f* rgbRow = dstAccRgb.ptr<cv::Vec3f>(y);
            float* sumWRow = dstAccW.ptr<float>(y);
            uchar* mRow = dstMask.ptr<uchar>(y);
            for (int x = 0; x < interWorld.width; ++x) {
                float w = wRow[x];
                if (w > 0.0f) {
                    rgbRow[x] += sRow[x] * w;
                    sumWRow[x] += w;
                    mRow[x] = 255;
                }
            }
        }
    }

    cv::Mat blendedBgr8(ph, pw, CV_8UC3, cv::Scalar(0, 0, 0));
    for (int y = 0; y < ph; ++y) {
        const cv::Vec3f* rgbRow = accumRgb.ptr<cv::Vec3f>(y);
        const float* sumWRow = accumWeight.ptr<float>(y);
        cv::Vec3b* outRow = blendedBgr8.ptr<cv::Vec3b>(y);
        for (int x = 0; x < pw; ++x) {
            float sw = sumWRow[x];
            if (sw > 1e-5f) {
                cv::Vec3f v = rgbRow[x] / sw;
                outRow[x][0] = static_cast<uchar>(std::clamp(std::lround(v[0]), 0L, 255L));
                outRow[x][1] = static_cast<uchar>(std::clamp(std::lround(v[1]), 0L, 255L));
                outRow[x][2] = static_cast<uchar>(std::clamp(std::lround(v[2]), 0L, 255L));
            }
        }
    }

    // Crop strictly back to the halo-free output tile rectangle
    cv::Rect cropLocal(
        outputWorldRect.x - paddedWorldRect.x,
        outputWorldRect.y - paddedWorldRect.y,
        outputWorldRect.width,
        outputWorldRect.height
    );
    outTileBgr8 = blendedBgr8(cropLocal).clone();
    outTileMask8 = combinedMask(cropLocal).clone();
    return !outTileBgr8.empty();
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
                const int maxSide = 2048;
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
            if (longest > 1024) workScale = 1024.0 / static_cast<double>(longest);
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

        auto finder = cv::SIFT::create(2500);
        std::vector<cv::detail::ImageFeatures> features(workImgs.size());
        for (size_t i = 0; i < workImgs.size(); ++i) {
            cv::detail::computeImageFeatures(finder, workImgs[i], features[i]);
        }
        workImgs.clear();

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
            cam.focal = clampFocal(cam.focal, 900.0);
        }

        cv::detail::BundleAdjusterRay adjuster;
        adjuster.setConfThresh(0.6f);
        if (!adjuster(features, pairwiseMatches, cameras)) {
            return env->NewStringUTF("FAILED // BUNDLE ADJUSTMENT FAILED");
        }
        features.clear();
        pairwiseMatches.clear();

        std::vector<double> focals;
        focals.reserve(cameras.size());
        for (auto& cam : cameras) {
            cam.focal = clampFocal(cam.focal, 900.0);
            focals.push_back(cam.focal);
        }
        std::sort(focals.begin(), focals.end());
        double medianFocal = clampFocal(focals[focals.size() / 2] / workScale, 900.0);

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

        const size_t numImgs = fullImgs.size();
        std::vector<cv::Point> corners(numImgs);
        std::vector<cv::Mat> masksWarped(numImgs);
        std::vector<cv::Size> sizes(numImgs);
        double warpScale = 1.0;
        cv::Rect dstRoi;

        for (int attempt = 0; attempt < 4; ++attempt) {
            auto warperCreator = makeWarperCreator(proj);
            cv::Ptr<cv::detail::RotationWarper> warper =
                warperCreator->create(static_cast<float>(medianFocal * warpScale));

            for (size_t i = 0; i < numImgs; ++i) {
                int w = std::max(1, static_cast<int>(std::round(fullImgs[i].cols * warpScale)));
                int h = std::max(1, static_cast<int>(std::round(fullImgs[i].rows * warpScale)));
                sizes[i] = cv::Size(w, h);

                cv::Mat K;
                cameras[i].K().convertTo(K, CV_32F);
                double scaleFactor = warpScale / workScale;
                K.at<float>(0, 0) = static_cast<float>(clampFocal(K.at<float>(0, 0) * scaleFactor, 900.0 * scaleFactor));
                K.at<float>(1, 1) = static_cast<float>(clampFocal(K.at<float>(1, 1) * scaleFactor, 900.0 * scaleFactor));
                K.at<float>(0, 2) = static_cast<float>(K.at<float>(0, 2) * scaleFactor);
                K.at<float>(1, 2) = static_cast<float>(K.at<float>(1, 2) * scaleFactor);

                cv::Mat mask(sizes[i], CV_8U, cv::Scalar::all(255));
                cv::UMat maskOut;
                corners[i] = warper->warp(mask, K, cameras[i].R, cv::INTER_NEAREST, cv::BORDER_CONSTANT, maskOut);
                masksWarped[i] = maskOut.getMat(cv::ACCESS_READ).clone();
            }

            dstRoi = cv::detail::resultRoi(corners, sizes);
            if (dstRoi.width < 128 || dstRoi.height < 128) {
                return env->NewStringUTF("FAILED // DEGENERATE WARPED ROI");
            }
            uint64_t area = static_cast<uint64_t>(dstRoi.width) * static_cast<uint64_t>(dstRoi.height);
            const uint64_t targetMaxPixels = 36000000ULL;
            if (area <= targetMaxPixels) {
                break;
            }
            double ratio = std::sqrt(static_cast<double>(targetMaxPixels) / static_cast<double>(area)) * 0.9;
            warpScale = std::max(0.05, warpScale * ratio);
            if (attempt == 3) {
                return env->NewStringUTF("FAILED // WARPED CANVAS EXCEEDED SAFE MEMORY LIMIT");
            }
        }

        auto warperCreator = makeWarperCreator(proj);
        cv::Ptr<cv::detail::RotationWarper> warper =
            warperCreator->create(static_cast<float>(medianFocal * warpScale));

        std::vector<cv::Mat> imgsWarped(numImgs);
        for (size_t i = 0; i < numImgs; ++i) {
            cv::Mat src = fullImgs[i];
            if (warpScale < 0.999) {
                cv::resize(src, src, sizes[i], 0, 0, cv::INTER_AREA);
            }
            cv::Mat K;
            cameras[i].K().convertTo(K, CV_32F);
            double scaleFactor = warpScale / workScale;
            K.at<float>(0, 0) = static_cast<float>(clampFocal(K.at<float>(0, 0) * scaleFactor, 900.0 * scaleFactor));
            K.at<float>(1, 1) = static_cast<float>(clampFocal(K.at<float>(1, 1) * scaleFactor, 900.0 * scaleFactor));
            K.at<float>(0, 2) = static_cast<float>(K.at<float>(0, 2) * scaleFactor);
            K.at<float>(1, 2) = static_cast<float>(K.at<float>(1, 2) * scaleFactor);

            cv::UMat warpedU;
            warper->warp(src, K, cameras[i].R, cv::INTER_LANCZOS4, cv::BORDER_REFLECT, warpedU);
            imgsWarped[i] = warpedU.getMat(cv::ACCESS_READ).clone();
        }
        fullImgs.clear();

        // Global exposure gain compensation across frames so tiles share uniform exposure
        cv::Ptr<cv::detail::ExposureCompensator> compensator =
            cv::makePtr<cv::detail::BlocksGainCompensator>();
        {
            std::vector<cv::UMat> compImgs(numImgs), compMasks(numImgs);
            for (size_t i = 0; i < numImgs; ++i) {
                compImgs[i] = imgsWarped[i].getUMat(cv::ACCESS_RW);
                compMasks[i] = masksWarped[i].getUMat(cv::ACCESS_RW);
            }
            compensator->feed(corners, compImgs, compMasks);
            for (size_t i = 0; i < numImgs; ++i) {
                compensator->apply(static_cast<int>(i), corners[i], compImgs[i], compMasks[i]);
                imgsWarped[i] = compImgs[i].getMat(cv::ACCESS_READ).clone();
                masksWarped[i] = compMasks[i].getMat(cv::ACCESS_READ).clone();
            }
        }

        // Determine final output crop rectangle in world coordinates before tiled streaming
        cv::Rect finalWorldRect = dstRoi;
        if (autoCrop) {
            cv::Mat fullMask(dstRoi.height, dstRoi.width, CV_8UC1, cv::Scalar(0));
            for (size_t i = 0; i < numImgs; ++i) {
                if (masksWarped[i].empty()) continue;
                cv::Rect rWorld(corners[i].x, corners[i].y, masksWarped[i].cols, masksWarped[i].rows);
                cv::Rect inter = dstRoi & rWorld;
                if (inter.width <= 0 || inter.height <= 0) continue;
                cv::Mat m8;
                if (masksWarped[i].channels() != 1) cv::cvtColor(masksWarped[i], m8, cv::COLOR_BGR2GRAY);
                else m8 = masksWarped[i];
                if (m8.depth() != CV_8U) m8.convertTo(m8, CV_8U);
                cv::Mat srcSub = m8(cv::Rect(inter.x - rWorld.x, inter.y - rWorld.y, inter.width, inter.height));
                cv::Mat dstSub = fullMask(cv::Rect(inter.x - dstRoi.x, inter.y - dstRoi.y, inter.width, inter.height));
                cv::bitwise_or(dstSub, srcSub, dstSub);
            }
            cv::Rect localCrop = safeInnerCrop(fullMask, dstRoi.size());
            if (localCrop.width >= 128 && localCrop.height >= 128) {
                finalWorldRect = cv::Rect(
                    dstRoi.x + localCrop.x,
                    dstRoi.y + localCrop.y,
                    localCrop.width,
                    localCrop.height
                );
            }
        }

        const int outW = finalWorldRect.width;
        const int outH = finalWorldRect.height;
        const int tileSize = 1024;
        const int halo = 64;

        FILE* fp = nullptr;
        png_structp png = nullptr;
        png_infop info = nullptr;
        std::vector<png_byte> rowBuf;
        if (!writeP3PngHeader(str(env, outPath), outW, outH, &fp, &png, &info, rowBuf)) {
            return env->NewStringUTF("FAILED // PNG HEADER WRITE");
        }

        // Process horizontal strip bands of tileSize rows with vertical halo and horizontal halo-padded tiles
        for (int yOff = 0; yOff < outH; yOff += tileSize) {
            int bandH = std::min(tileSize, outH - yOff);
            cv::Mat bandBgr(bandH, outW, CV_8UC3, cv::Scalar(0, 0, 0));

            for (int xOff = 0; xOff < outW; xOff += tileSize) {
                int tileW = std::min(tileSize, outW - xOff);
                cv::Rect outTileWorld(
                    finalWorldRect.x + xOff,
                    finalWorldRect.y + yOff,
                    tileW,
                    bandH
                );

                int padLeft = std::min(halo, outTileWorld.x - dstRoi.x);
                int padTop = std::min(halo, outTileWorld.y - dstRoi.y);
                int padRight = std::min(halo, (dstRoi.x + dstRoi.width) - (outTileWorld.x + outTileWorld.width));
                int padBottom = std::min(halo, (dstRoi.y + dstRoi.height) - (outTileWorld.y + outTileWorld.height));

                cv::Rect paddedWorld(
                    outTileWorld.x - std::max(0, padLeft),
                    outTileWorld.y - std::max(0, padTop),
                    outTileWorld.width + std::max(0, padLeft) + std::max(0, padRight),
                    outTileWorld.height + std::max(0, padTop) + std::max(0, padBottom)
                );

                cv::Mat tileBgr, tileMask;
                if (!blendPaddedTile(paddedWorld, outTileWorld, imgsWarped, masksWarped, corners, tileBgr, tileMask)) {
                    finishP3Png(&fp, &png, &info);
                    return env->NewStringUTF("FAILED // TILED BLEND FAILED");
                }
                tileBgr.copyTo(bandBgr(cv::Rect(xOff, 0, tileW, bandH)));
            }

            for (int r = 0; r < bandH; ++r) {
                if (!writeP3Row(png, bandBgr.row(r), rowBuf)) {
                    finishP3Png(&fp, &png, &info);
                    return env->NewStringUTF("FAILED // PNG ROW WRITE");
                }
            }
        }

        finishP3Png(&fp, &png, &info);

        std::string msg = "STITCHED " + std::to_string(outW) + "x" + std::to_string(outH)
                + " (" + std::to_string(numImgs) + " FRAMES USED)";
        return env->NewStringUTF(msg.c_str());
    } catch (const std::exception& e) {
        return env->NewStringUTF((std::string("FAILED // ") + e.what()).c_str());
    }
}
