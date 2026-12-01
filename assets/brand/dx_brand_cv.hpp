// dx_brand_cv.hpp - the DEEPX brand for OpenCV-drawn demo UIs (header only).
//
//   #include "<dx-demos>/assets/brand/dx_brand_cv.hpp"     link: opencv_freetype (part of OpenCV_LIBS)
//
//   dxbrand::cv_color::kBlue                  brand colours as cv::Scalar (BGR)
//   dxbrand::drawText(img, "FPS 30", {x, baseline_y}, 24, dxbrand::Weight::Bold, color)
//   dxbrand::textSize("FPS 30", 24, dxbrand::Weight::Bold, &descent) -> {width, cap height}; *descent =
//                                             room below the baseline for g/j/p/y, like cv::getTextSize
//   dxbrand::drawLogo(img, {x, y}, 32)        the official white DEEPX wordmark, 32 px tall, aspect kept
//
// Colours, gradients and the rules behind them: BRAND.md next to this file.
// Text is Pretendard (the DEEPX typeface) through cv::freetype; each string is rendered once per
// (text, size, weight) into a cached mask, then blended, so redrawing a HUD every frame is cheap.
// Thread-safe. Falls back to cv::FONT_HERSHEY_SIMPLEX only if no Pretendard file can be found.
#pragma once

#include <opencv2/freetype.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

namespace dxbrand {

// ---- colours (brand.pdf p.13-14), BGR for OpenCV ----
namespace cv_color {
// blue family
const cv::Scalar kBlueLight(252, 247, 177);   // #B1F7FC
const cv::Scalar kCyan(244, 215, 0);          // #00D7F4
const cv::Scalar kBlue(255, 73, 41);          // #2949FF  primary
const cv::Scalar kBlueDeep(165, 50, 19);      // #1332A5
// violet family
const cv::Scalar kVioletLight(244, 195, 225); // #E1C3F4
const cv::Scalar kVioletMid(221, 111, 199);   // #C76FDD
const cv::Scalar kViolet(243, 0, 197);        // #C500F3
const cv::Scalar kVioletDeep(165, 5, 134);    // #8605A5
// warm family
const cv::Scalar kYellow(6, 205, 251);        // #FBCD06
const cv::Scalar kOrange(0, 115, 255);        // #FF7300
const cv::Scalar kPink(113, 15, 219);         // #DB0F71
const cv::Scalar kWine(74, 12, 130);          // #820C4A
// green family
const cv::Scalar kMintLight(207, 250, 128);   // #80FACF
const cv::Scalar kMint(160, 245, 0);          // #00F5A0
const cv::Scalar kGreen(120, 184, 0);         // #00B878
const cv::Scalar kGreenDeep(80, 123, 0);      // #007B50
// roles
const cv::Scalar kAccent = kBlue;
const cv::Scalar kAccentDark = kBlueDeep;
const cv::Scalar kHighlight = kCyan;
const cv::Scalar kOk = kGreen;
const cv::Scalar kWarn = kOrange;
const cv::Scalar kCaution = kYellow;
const cv::Scalar kError = kPink;
const cv::Scalar kBlack(29, 8, 4);            // #04081D, the dark end of the main gradient
}  // namespace cv_color

enum class Weight { Regular, Medium, SemiBold, Bold, ExtraBold };

namespace detail {

inline const char* weight_name(Weight w)
{
    switch (w) {
    case Weight::Regular: return "Regular";
    case Weight::Medium: return "Medium";
    case Weight::SemiBold: return "SemiBold";
    case Weight::Bold: return "Bold";
    case Weight::ExtraBold: return "ExtraBold";
    }
    return "Regular";
}

inline bool file_exists(const std::string& path)
{
    std::ifstream f(path);
    return f.good();
}

inline std::string home()
{
    const char* h = std::getenv("HOME");
    return h ? h : "/home/deepx";
}

// the brand folder: $DX_BRAND_DIR, else ~/dx-demos/assets/brand
inline std::string brand_dir()
{
    const char* d = std::getenv("DX_BRAND_DIR");
    return d && *d ? d : home() + "/dx-demos/assets/brand";
}

inline std::string font_path(Weight w)
{
    const std::string file = std::string("Pretendard-") + weight_name(w) + ".otf";
    for (const std::string& dir : {home() + "/.local/share/fonts/Pretendard", std::string("/usr/share/fonts/opentype/pretendard"),
                                   std::string("/usr/local/share/fonts/Pretendard"), home() + "/dx-launcher/assets/fonts"}) {
        if (file_exists(dir + "/" + file)) {
            return dir + "/" + file;
        }
    }
    return {};
}

struct Mask {
    cv::Mat alpha;     // CV_8U, the text, ascent+descent tall
    int baseline = 0;  // rows from the top of the mask to the baseline
};

class TextCache {
public:
    static TextCache& instance()
    {
        static TextCache cache;
        return cache;
    }

    // nullptr when Pretendard is not available
    std::shared_ptr<const Mask> mask(const std::string& text, int height, Weight w)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto key = std::make_tuple(text, height, static_cast<int>(w));
        auto it = masks_.find(key);
        if (it != masks_.end()) {
            return it->second;
        }
        cv::Ptr<cv::freetype::FreeType2> ft = face(w);
        if (!ft) {
            return nullptr;
        }
        int baseline = 0;
        const cv::Size size = ft->getTextSize(text, height, -1, &baseline);
        auto m = std::make_shared<Mask>();
        const int pad = std::max(2, height / 6);
        // cv::freetype::putText (bottomLeftOrigin=false) starts the ink ~0.25 em below org.y and puts
        // the baseline ~1 em below it (measured: baseline_offset); descenders go ~0.3 em further.
        // Render on a canvas with room for all of that, then keep only the rows with ink.
        const int base = baseline_offset(ft, height, w);
        cv::Mat canvas = cv::Mat::zeros(pad + base + height / 2 + pad, std::max(1, size.width + 2 * pad + height / 4), CV_8UC3);
        ft->putText(canvas, text, cv::Point(pad, pad), height, cv::Scalar(255, 255, 255), -1, cv::LINE_AA, false);
        cv::cvtColor(canvas, canvas, cv::COLOR_BGR2GRAY);
        int top = 0, bottom = canvas.rows;
        while (top < canvas.rows && cv::countNonZero(canvas.row(top)) == 0) ++top;
        while (bottom > top && cv::countNonZero(canvas.row(bottom - 1)) == 0) --bottom;
        if (bottom <= top) {   // nothing visible (spaces only)
            top = 0;
            bottom = 1;
        }
        m->alpha = canvas.rowRange(top, bottom).clone();
        m->baseline = pad + base - top;
        if (masks_.size() > 4096) {
            masks_.clear();   // a HUD with ever-changing numbers: start over rather than grow
        }
        masks_[key] = m;
        return m;
    }

    cv::Size size(const std::string& text, int height, Weight w, int* baseline)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cv::Ptr<cv::freetype::FreeType2> ft = face(w);
        if (!ft) {
            int b = 0;
            const double scale = height / 30.0;
            cv::Size s = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, std::max(1, height / 14), &b);
            if (baseline) *baseline = b;
            return s;
        }
        int b = 0;
        const cv::Size s = ft->getTextSize(text, height, -1, &b);
        const int ascent = baseline_offset(ft, height, w) - cap_top(ft, height, w);   // baseline to the top of "H"
        if (baseline) *baseline = descent(ft, height, w);
        return cv::Size(s.width, ascent);
    }

private:
    // where cv::freetype puts the baseline below org.y: the bottom of a rendered "H"
    int baseline_offset(const cv::Ptr<cv::freetype::FreeType2>& ft, int height, Weight w)
    {
        const auto key = std::make_pair(height, static_cast<int>(w));
        auto it = baselines_.find(key);
        if (it != baselines_.end()) {
            return it->second;
        }
        cv::Mat probe = cv::Mat::zeros(height * 3, height * 2, CV_8UC3);   // freetype draws on 3 channels only
        ft->putText(probe, "H", cv::Point(0, 0), height, cv::Scalar(255, 255, 255), -1, cv::LINE_8, false);
        cv::cvtColor(probe, probe, cv::COLOR_BGR2GRAY);
        int bottom = 0;
        for (int r = probe.rows - 1; r >= 0; --r) {
            if (cv::countNonZero(probe.row(r)) > 0) {
                bottom = r + 1;
                break;
            }
        }
        baselines_[key] = bottom;
        return bottom;
    }

    // rows of ink of a probe string drawn at org.y = 0: first and last+1
    static std::pair<int, int> ink_rows(const cv::Ptr<cv::freetype::FreeType2>& ft, const char* probe_text, int height)
    {
        cv::Mat probe = cv::Mat::zeros(height * 3, height * 4, CV_8UC3);
        ft->putText(probe, probe_text, cv::Point(0, 0), height, cv::Scalar(255, 255, 255), -1, cv::LINE_8, false);
        cv::cvtColor(probe, probe, cv::COLOR_BGR2GRAY);
        int first = 0, last = probe.rows;
        while (first < probe.rows && cv::countNonZero(probe.row(first)) == 0) ++first;
        while (last > first && cv::countNonZero(probe.row(last - 1)) == 0) --last;
        return {first, last};
    }

    // where the top of a capital lands below org.y
    int cap_top(const cv::Ptr<cv::freetype::FreeType2>& ft, int height, Weight w)
    {
        const auto key = std::make_pair(height, static_cast<int>(w));
        auto it = cap_tops_.find(key);
        if (it == cap_tops_.end()) {
            it = cap_tops_.emplace(key, ink_rows(ft, "H", height).first).first;
        }
        return it->second;
    }

    // how far descenders reach below the baseline
    int descent(const cv::Ptr<cv::freetype::FreeType2>& ft, int height, Weight w)
    {
        const auto key = std::make_pair(height, static_cast<int>(w));
        auto it = descents_.find(key);
        if (it == descents_.end()) {
            it = descents_.emplace(key, std::max(0, ink_rows(ft, "gjpqy", height).second - baseline_offset(ft, height, w))).first;
        }
        return it->second;
    }

    cv::Ptr<cv::freetype::FreeType2> face(Weight w)
    {
        const int k = static_cast<int>(w);
        auto it = faces_.find(k);
        if (it != faces_.end()) {
            return it->second;
        }
        cv::Ptr<cv::freetype::FreeType2> ft;
        const std::string path = font_path(w);
        if (!path.empty()) {
            try {
                ft = cv::freetype::createFreeType2();
                ft->loadFontData(path, 0);
            } catch (const cv::Exception&) {
                ft.release();
            }
        }
        faces_[k] = ft;
        return ft;
    }

    std::mutex mutex_;
    std::map<int, cv::Ptr<cv::freetype::FreeType2>> faces_;
    std::map<std::tuple<std::string, int, int>, std::shared_ptr<const Mask>> masks_;
    std::map<std::pair<int, int>, int> baselines_;
    std::map<std::pair<int, int>, int> cap_tops_;
    std::map<std::pair<int, int>, int> descents_;
};

// blend a solid colour through an 8-bit mask at (x, y), clipped to img
inline void blend_mask(cv::Mat& img, const cv::Mat& alpha, int x, int y, const cv::Scalar& color, double opacity = 1.0)
{
    const cv::Rect dst = cv::Rect(x, y, alpha.cols, alpha.rows) & cv::Rect(0, 0, img.cols, img.rows);
    if (dst.empty() || img.type() != CV_8UC3) {
        return;
    }
    const cv::Rect src(dst.x - x, dst.y - y, dst.width, dst.height);
    for (int r = 0; r < dst.height; ++r) {
        const uchar* a = alpha.ptr<uchar>(src.y + r) + src.x;
        cv::Vec3b* p = img.ptr<cv::Vec3b>(dst.y + r) + dst.x;
        for (int c = 0; c < dst.width; ++c) {
            if (!a[c]) continue;
            const double k = a[c] / 255.0 * opacity;
            for (int ch = 0; ch < 3; ++ch) {
                p[c][ch] = cv::saturate_cast<uchar>(p[c][ch] * (1.0 - k) + color[ch] * k);
            }
        }
    }
}

}  // namespace detail

// Size of a string as cv::getTextSize reports it: width, height above the baseline; *baseline = below it.
inline cv::Size textSize(const std::string& text, int height_px, Weight w = Weight::Regular, int* baseline = nullptr)
{
    return detail::TextCache::instance().size(text, height_px, w, baseline);
}

// Draw UTF-8 text with its baseline starting at org (as cv::putText). height_px ~ cap height + descent.
inline void drawText(cv::Mat& img, const std::string& text, cv::Point org, int height_px, Weight w,
                     const cv::Scalar& color, double opacity = 1.0)
{
    if (text.empty() || height_px <= 0) {
        return;
    }
    auto m = detail::TextCache::instance().mask(text, height_px, w);
    if (!m) {   // no Pretendard on this machine
        const double scale = height_px / 30.0;
        cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, color, std::max(1, height_px / 14), cv::LINE_AA);
        return;
    }
    const int pad = std::max(2, height_px / 6);
    detail::blend_mask(img, m->alpha, org.x - pad, org.y - m->baseline, color, opacity);
}

// ---- the logo ----

// The official DEEPX wordmark (white, for dark backgrounds; "blue" / "black" for light ones),
// scaled to height_px with its proportions kept (never below the 16 px minimum).
inline cv::Mat logo(int height_px, const std::string& variant = "white")
{
    static std::mutex mutex;
    static std::map<std::pair<std::string, int>, cv::Mat> cache;
    static std::map<std::string, cv::Mat> source;
    height_px = std::max(16, height_px);
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(variant, height_px);
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    cv::Mat& src = source[variant];
    if (src.empty()) {
        src = cv::imread(detail::brand_dir() + "/deepx-logo-" + variant + ".png", cv::IMREAD_UNCHANGED);
    }
    cv::Mat out;
    if (!src.empty() && src.channels() == 4) {
        const int w = std::max(1, static_cast<int>(src.cols * static_cast<double>(height_px) / src.rows + 0.5));
        cv::resize(src, out, cv::Size(w, height_px), 0, 0, cv::INTER_AREA);
    }
    cache[key] = out;
    return out;
}

inline int logoWidth(int height_px)
{
    const cv::Mat m = logo(height_px);
    return m.empty() ? 0 : m.cols;
}

// Draw the wordmark with its top-left at tl. Returns the rectangle it took (empty if the file is missing).
// Keep at least 0.5x the logo height clear around it.
inline cv::Rect drawLogo(cv::Mat& img, cv::Point tl, int height_px, const std::string& variant = "white")
{
    const cv::Mat m = logo(height_px, variant);
    if (m.empty() || img.type() != CV_8UC3) {
        return {};
    }
    // the wordmark is one flat colour: blend that colour through its alpha
    cv::Mat alpha;
    cv::extractChannel(m, alpha, 3);
    const cv::Scalar flat = variant == "blue" ? cv_color::kBlue : variant == "black" ? cv::Scalar(0, 0, 0) : cv::Scalar(255, 255, 255);
    detail::blend_mask(img, alpha, tl.x, tl.y, flat);
    return cv::Rect(tl.x, tl.y, m.cols, m.rows) & cv::Rect(0, 0, img.cols, img.rows);
}

}  // namespace dxbrand
