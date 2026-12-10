#include <jni.h>
#include <png.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/stitching.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {
struct Img { cv::Mat px; std::vector<png_byte> icc; bool srgb = false; };

// Any PNG -> 16-bit BGR, keeping its colour profile
bool readPng(const std::string& path, Img& out) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    if (!info || setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr); std::fclose(fp); return false;
    }
    png_init_io(png, fp);
    png_read_info(png, info);
    png_set_expand_16(png);
    png_set_gray_to_rgb(png);
    png_set_strip_alpha(png);
    png_set_swap(png);
    png_set_bgr(png);
    const int passes = png_set_interlace_handling(png);
    png_read_update_info(png, info);
    out.px.create(png_get_image_height(png, info), png_get_image_width(png, info), CV_16UC3);
    for (int p = 0; p < passes; ++p)
        for (int y = 0; y < out.px.rows; ++y) png_read_row(png, out.px.ptr(y), nullptr);
    png_charp name; int comp; png_bytep prof; png_uint_32 len;
    if (png_get_iCCP(png, info, &name, &comp, &prof, &len)) out.icc.assign(prof, prof + len);
    out.srgb = png_get_valid(png, info, PNG_INFO_sRGB) != 0;
    png_destroy_read_struct(&png, &info, nullptr);
    std::fclose(fp);
    return true;
}

bool writePng(const std::string& path, const cv::Mat& img, const Img& colour) {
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
    if (!colour.icc.empty())
        png_set_iCCP(png, info, "ICC", PNG_COMPRESSION_TYPE_BASE, colour.icc.data(),
                     static_cast<png_uint_32>(colour.icc.size()));
    else if (colour.srgb) png_set_sRGB(png, info, PNG_sRGB_INTENT_PERCEPTUAL);
    png_write_info(png, info);
    if (colour.icc.empty() && !colour.srgb) {   // untagged input: assume Display P3
        const png_byte name[5] = {'c','I','C','P',0}, p3[4] = {12, 13, 0, 1};
        png_write_chunk(png, name, p3, 4);
    }
    png_set_swap(png);
    png_set_bgr(png);
    for (int y = 0; y < img.rows; ++y) png_write_row(png, img.ptr(y));
    png_write_end(png, info);
    png_destroy_write_struct(&png, &info);
    return std::fclose(fp) == 0;
}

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

// Smooth, low-frequency version of an image
cv::Mat lowPass(const cv::Mat& m) {
    cv::Mat small, out;
    cv::resize(m, small, cv::Size(), 1.0 / 16, 1.0 / 16, cv::INTER_AREA);
    cv::GaussianBlur(small, small, cv::Size(), 2.0);
    cv::resize(small, out, m.size(), 0, 0, cv::INTER_LINEAR);
    return out;
}

std::string str(JNIEnv* env, jstring s) {
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c); env->ReleaseStringUTFChars(s, c); return out;
}

std::string stitch(const std::vector<std::string>& paths, int projection, bool crop,
                   const std::string& outPath) {
    std::vector<Img> in(paths.size());
    std::vector<cv::Mat> small;
    double s = 1.0;
    for (size_t i = 0; i < paths.size(); ++i) {
        if (!readPng(paths[i], in[i])) return "FAILED // COULD NOT READ IMAGE " + std::to_string(i + 1);
        if (i == 0) s = std::min(1.0, std::sqrt(1.5e6 / double(in[0].px.total())));
        cv::Mat eight, reduced;
        in[i].px.convertTo(eight, CV_8U, 1.0 / 257);   // 8-bit copy for matching only
        cv::resize(eight, reduced, cv::Size(), s, s, cv::INTER_AREA);
        small.push_back(reduced);
    }

    std::vector<cv::detail::CameraParams> cams;
    std::vector<int> used;
    {
        auto st = cv::Stitcher::create(cv::Stitcher::PANORAMA);
        st->setFeaturesFinder(cv::SIFT::create(6000));
        st->setRegistrationResol(cv::Stitcher::ORIG_RESOL);
        if (st->estimateTransform(small) != cv::Stitcher::OK) return "FAILED // NOT ENOUGH OVERLAP";
        cams = st->cameras();
        used = st->component();
    }
    const size_t n = used.size();

    std::vector<double> focals;
    double widest = 0;
    for (auto& a : cams) {
        focals.push_back(a.focal);
        for (auto& b : cams) {
            cv::Mat ra, rb; a.R.convertTo(ra, CV_64F); b.R.convertTo(rb, CV_64F);
            widest = std::max(widest, std::acos(std::clamp(ra.col(2).dot(rb.col(2)), -1.0, 1.0)));
        }
    }
    std::sort(focals.begin(), focals.end());
    const float scale = float((focals[(n - 1) / 2] + focals[n / 2]) * 0.5 / s);
    if (projection == 0) projection = widest < 0.6 ? 3 : 1;
    cv::Ptr<cv::WarperCreator> maker;
    if (projection == 3) maker = cv::makePtr<cv::PlaneWarper>();
    else if (projection == 2) maker = cv::makePtr<cv::CylindricalWarper>();
    else maker = cv::makePtr<cv::SphericalWarper>();
    auto warper = maker->create(scale);

    // Warp the 16-bit originals with Lanczos (sharper than bilinear)
    std::vector<cv::Mat> img(n), mask(n);
    std::vector<cv::Point> corner(n);
    cv::Rect canvas;
    for (size_t i = 0; i < n; ++i) {
        cv::Mat K, R;
        cams[i].K().convertTo(K, CV_32F); cams[i].R.convertTo(R, CV_32F);
        K.at<float>(0, 0) /= s; K.at<float>(1, 1) /= s; K.at<float>(0, 2) /= s; K.at<float>(1, 2) /= s;
        cv::Mat& src = in[used[i]].px;
        const cv::Rect roi = warper->warpRoi(src.size(), K, R);
        if (roi.area() > 100000000) return "FAILED // OUTPUT TOO LARGE, TRY CYLINDRICAL";
        cv::Mat full(src.size(), CV_8U, cv::Scalar(255));
        corner[i] = warper->warp(src, K, R, cv::INTER_LANCZOS4, cv::BORDER_REFLECT, img[i]);
        warper->warp(full, K, R, cv::INTER_NEAREST, cv::BORDER_CONSTANT, mask[i]);
        src.release();
        const cv::Rect r(corner[i], img[i].size());
        canvas = i == 0 ? r : (canvas | r);
    }
    if (canvas.area() > 120000000) return "FAILED // OUTPUT TOO LARGE, TRY CYLINDRICAL";

    // One exposure gain per photo, then graph-cut seams, both on small copies
    const double ss = std::min(1.0, std::sqrt(4e5 / double(img[0].total())));
    std::vector<cv::UMat> low8(n), seam(n), low32(n);
    std::vector<cv::Point> at(n);
    for (size_t i = 0; i < n; ++i) {
        cv::Mat a, b;
        cv::resize(img[i], a, cv::Size(), ss, ss, cv::INTER_AREA);
        a.convertTo(b, CV_8U, 1.0 / 257);
        b.copyTo(low8[i]);
        cv::resize(mask[i], a, b.size(), 0, 0, cv::INTER_NEAREST);
        a.copyTo(seam[i]);
        at[i] = cv::Point(cvRound(corner[i].x * ss), cvRound(corner[i].y * ss));
    }
    cv::Ptr<cv::detail::ExposureCompensator> gain = cv::makePtr<cv::detail::GainCompensator>();
    gain->feed(at, low8, seam);
    for (size_t i = 0; i < n; ++i) {
        gain->apply(int(i), corner[i], img[i], mask[i]);
        gain->apply(int(i), at[i], low8[i], seam[i]);
        low8[i].convertTo(low32[i], CV_32F);
    }
    cv::Ptr<cv::detail::SeamFinder> finder =
            cv::makePtr<cv::detail::GraphCutSeamFinder>("COST_COLOR_GRAD");
    finder->find(low32, at, seam);

    // Each pixel gets exactly one owner, so fine detail is never averaged
    cv::Mat owned = cv::Mat::zeros(canvas.size(), CV_8U);
    std::vector<cv::Mat> own(n);
    for (int pass = 0; pass < 2; ++pass)
        for (size_t i = 0; i < n; ++i) {
            cv::Mat cand, inv, take;
            if (pass == 0) {
                cv::resize(seam[i], cand, mask[i].size(), 0, 0, cv::INTER_LINEAR);
                cv::threshold(cand, cand, 127, 255, cv::THRESH_BINARY);
                cv::bitwise_and(cand, mask[i], cand);
                own[i] = cv::Mat::zeros(mask[i].size(), CV_8U);
            } else cand = mask[i];
            cv::Mat o = owned(cv::Rect(corner[i] - canvas.tl(), mask[i].size()));
            cv::bitwise_not(o, inv);
            cv::bitwise_and(cand, inv, take);
            own[i].setTo(255, take);
            o.setTo(255, take);
        }

    // Two-band float blend: brightness/colour feathered, detail from the owner only
    cv::Mat base = cv::Mat::zeros(canvas.size(), CV_32FC3);
    cv::Mat detail = cv::Mat::zeros(canvas.size(), CV_32FC3);
    cv::Mat weight = cv::Mat::zeros(canvas.size(), CV_32F);
    for (size_t i = 0; i < n; ++i) {
        const cv::Rect roi(corner[i] - canvas.tl(), img[i].size());
        cv::Mat f, w, w3, weighted;
        img[i].convertTo(f, CV_32F);
        img[i].release();
        cv::Mat lo = lowPass(f);
        own[i].convertTo(w, CV_32F, 1.0 / 255);
        w = lowPass(w);
        w.setTo(0, mask[i] == 0);
        f -= lo;
        cv::Mat d = detail(roi), b = base(roi), ws = weight(roi);
        f.copyTo(d, own[i]);
        cv::merge(std::vector<cv::Mat>{w, w, w}, w3);
        cv::multiply(lo, w3, weighted);
        b += weighted;
        ws += w;
    }
    cv::Mat w3, pano;
    cv::merge(std::vector<cv::Mat>{weight, weight, weight}, w3);
    w3 += cv::Scalar::all(1e-6);
    cv::divide(base, w3, base);
    base += detail;
    base.convertTo(pano, CV_16U);
    pano.setTo(cv::Scalar::all(0), owned == 0);
    if (crop) pano = pano(innerCrop(owned)).clone();
    if (!writePng(outPath, pano, in[used[0]])) return "FAILED // PNG WRITE";
    return "STITCHED " + std::to_string(pano.cols) + "x" + std::to_string(pano.rows)
            + " (" + std::to_string(n) + "/" + std::to_string(paths.size()) + " FRAMES)";
}
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_stitchp3_pano_MainActivity_nativeStitchPanorama(
        JNIEnv* env, jobject, jobjectArray pathArr, jint projection, jboolean crop, jstring out) {
    std::string result;
    try {
        std::vector<std::string> paths;
        for (jsize i = 0; i < env->GetArrayLength(pathArr); ++i)
            paths.push_back(str(env, static_cast<jstring>(env->GetObjectArrayElement(pathArr, i))));
        result = stitch(paths, projection, crop, str(env, out));
    } catch (const std::exception& e) {
        result = std::string("FAILED // ") + e.what();
    }
    return env->NewStringUTF(result.c_str());
}
