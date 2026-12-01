#include "ocr_engine.hpp"

#include <opencv2/opencv.hpp>

#include <QApplication>
#include <QCheckBox>
#include <QCloseEvent>
#include <QDateTime>
#include <QFile>
#include <QFileInfo>
#include <QFont>
#include <QFontDatabase>
#include <QFrame>
#include <QGridLayout>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QImage>
#include <QKeyEvent>
#include <QLabel>
#include <QPainter>
#include <QPixmap>
#include <QPushButton>
#include <QResizeEvent>
#include <QScreen>
#include <QSlider>
#include <QTextEdit>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

#include "dx_brand_qt.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cmath>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;
using OcrResultPtr = std::shared_ptr<camocr::OcrResult>;

Q_DECLARE_METATYPE(cv::Mat)
Q_DECLARE_METATYPE(OcrResultPtr)

namespace {

constexpr double kConfidenceThreshold = 0.2;

const char* kBg = "#1e1e1e";
const char* kPanel = "#252526";
const char* kCard = "#2d2d30";
const char* kAccent = "#2949FF";      // DEEPX primary blue
const char* kAccentDark = "#1332A5";  // DEEPX accent dark
const char* kHighlight = "#00D7F4";   // DEEPX highlight cyan
const char* kText = "#cccccc";
const char* kTextDim = "#858585";
const char* kBorder = "#3c3c3c";

// The layout was designed for a 1920x1080 screen. Every pixel value in the UI
// code is a base value at that size and is multiplied by the current UI scale,
// which follows the window size (fullscreen: the screen size).
constexpr double kBaseScreenWidth = 1920.0;
constexpr double kBaseScreenHeight = 1080.0;

double uiScaleForSize(const QSize& size)
{
    if (size.width() <= 0 || size.height() <= 0) {
        return 1.0;
    }
    const double scale = std::min(
        static_cast<double>(size.width()) / kBaseScreenWidth,
        static_cast<double>(size.height()) / kBaseScreenHeight);
    return std::clamp(scale, 0.25, 4.0);
}

QSize initialScreenSize()
{
    if (const QScreen* screen = QGuiApplication::primaryScreen()) {
        return screen->geometry().size();
    }
    return QSize(static_cast<int>(kBaseScreenWidth), static_cast<int>(kBaseScreenHeight));
}

int scaledPx(int basePx, double scale)
{
    if (basePx == 0) {
        return 0;
    }
    return std::max(1, static_cast<int>(std::lround(basePx * scale)));
}

QString scaledPxText(int basePx, double scale)
{
    return QString::number(scaledPx(basePx, scale));
}

struct CameraConfig {
    int deviceIndex = 0;
    int width = 1920;
    int height = 1080;
    int cropSize = 1024;
    double fps = 30.0;
};

enum class SharpnessMode {
    Off,
    Soft,
    Medium,
    Strong,
};

const char* sharpnessModeName(SharpnessMode mode)
{
    switch (mode) {
    case SharpnessMode::Off:
        return "off";
    case SharpnessMode::Soft:
        return "soft";
    case SharpnessMode::Medium:
        return "medium";
    case SharpnessMode::Strong:
        return "strong";
    }
    return "off";
}

cv::Mat applyOcrSharpness(const cv::Mat& frame, SharpnessMode mode)
{
    if (frame.empty() || mode == SharpnessMode::Off) {
        return frame;
    }

    struct UnsharpParams {
        double srcWeight;
        double blurWeight;
        double sigma;
    };

    UnsharpParams params{};
    switch (mode) {
    case SharpnessMode::Soft:
        params = {1.25, -0.25, 0.8};
        break;
    case SharpnessMode::Medium:
        params = {1.5, -0.5, 1.0};
        break;
    case SharpnessMode::Strong:
        params = {1.8, -0.8, 1.2};
        break;
    case SharpnessMode::Off:
        return frame;
    }

    cv::Mat lab;
    cv::cvtColor(frame, lab, cv::COLOR_BGR2Lab);

    std::vector<cv::Mat> channels;
    cv::split(lab, channels);

    cv::Mat blurredL;
    cv::GaussianBlur(channels[0], blurredL, cv::Size(0, 0), params.sigma);
    cv::addWeighted(channels[0], params.srcWeight, blurredL, params.blurWeight, 0.0, channels[0]);

    cv::merge(channels, lab);

    cv::Mat sharpened;
    cv::cvtColor(lab, sharpened, cv::COLOR_Lab2BGR);
    return sharpened;
}

cv::Mat centerCropToSize(const cv::Mat& frame, int cropSize)
{
    if (frame.empty()) {
        return {};
    }

    if (frame.cols >= cropSize && frame.rows >= cropSize) {
        const int x = (frame.cols - cropSize) / 2;
        const int y = (frame.rows - cropSize) / 2;
        return frame(cv::Rect(x, y, cropSize, cropSize)).clone();
    }

    const int squareSize = std::min(frame.cols, frame.rows);
    const int x = std::max(0, (frame.cols - squareSize) / 2);
    const int y = std::max(0, (frame.rows - squareSize) / 2);
    cv::Mat cropped = frame(cv::Rect(x, y, squareSize, squareSize));
    cv::Mat resized;
    cv::resize(cropped, resized, cv::Size(cropSize, cropSize), 0.0, 0.0, cv::INTER_LINEAR);
    return resized;
}

fs::path defaultRoot()
{
#ifdef CAM_OCR_ROOT_DIR
    return CAM_OCR_ROOT_DIR;
#else
    return fs::current_path();
#endif
}

fs::path defaultModelsBaseDir(const fs::path& root)
{
#ifdef DOCTR_DEFAULT_MODEL_DIR
    (void)root;
    return DOCTR_DEFAULT_MODEL_DIR;
#else
    return (root / "../../workspace/models/ocr/doctr").lexically_normal();
#endif
}

void notifyLauncherReady()
{
    const char* readyPath = std::getenv("DX_LAUNCHER_READY_FILE");
    if (!readyPath || std::string(readyPath).empty()) {
        return;
    }
    try {
        fs::path path(readyPath);
        fs::create_directories(path.parent_path());
        std::ofstream out(path);
        out << "ready\n";
    } catch (...) {
    }
}

QImage matToQImageRgb(const cv::Mat& bgr)
{
    if (bgr.empty()) {
        return {};
    }
    cv::Mat rgb;
    if (bgr.channels() == 3) {
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    } else if (bgr.channels() == 1) {
        cv::cvtColor(bgr, rgb, cv::COLOR_GRAY2RGB);
    } else {
        cv::cvtColor(bgr, rgb, cv::COLOR_BGRA2RGB);
    }
    return QImage(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888).copy();
}

cv::Mat qImageToBgr(const QImage& image)
{
    QImage rgb = image.convertToFormat(QImage::Format_RGB888);
    cv::Mat rgbMat(rgb.height(), rgb.width(), CV_8UC3, const_cast<uchar*>(rgb.bits()), rgb.bytesPerLine());
    cv::Mat bgr;
    cv::cvtColor(rgbMat, bgr, cv::COLOR_RGB2BGR);
    return bgr.clone();
}

void setScaledPixmap(QLabel* label, const cv::Mat& bgr)
{
    if (!label || bgr.empty()) {
        return;
    }
    QImage image = matToQImageRgb(bgr);
    const QSize target = label->contentsRect().size().isValid() ? label->contentsRect().size() : label->size();
    label->setPixmap(QPixmap::fromImage(image).scaled(
        target, Qt::KeepAspectRatio, Qt::SmoothTransformation));
}

// Size an image of srcSize gets when fitted (aspect kept) into the label's
// drawable area. Returns an empty size when the label has no usable area.
cv::Size labelDisplaySize(const QLabel* label, const cv::Size& srcSize)
{
    if (!label || srcSize.width <= 0 || srcSize.height <= 0) {
        return {};
    }
    const QSize area = label->contentsRect().size().isValid() ? label->contentsRect().size() : label->size();
    if (area.width() <= 0 || area.height() <= 0) {
        return {};
    }
    QSize fitted(srcSize.width, srcSize.height);
    fitted.scale(area, Qt::KeepAspectRatio);
    return cv::Size(std::max(1, fitted.width()), std::max(1, fitted.height()));
}

// Returns bgr itself (shared storage) when no resize is needed.
cv::Mat resizeForDisplay(const cv::Mat& bgr, const cv::Size& displaySize)
{
    if (bgr.empty() || displaySize.width <= 0 || displaySize.height <= 0 || displaySize == bgr.size()) {
        return bgr;
    }
    cv::Mat resized;
    const bool shrinking = displaySize.width < bgr.cols || displaySize.height < bgr.rows;
    cv::resize(bgr, resized, displaySize, 0.0, 0.0, shrinking ? cv::INTER_AREA : cv::INTER_LINEAR);
    return resized;
}

constexpr int kSimilarityThumbnailSize = 64;

cv::Mat makeSimilarityThumbnail(const cv::Mat& image)
{
    if (image.empty()) {
        return {};
    }

    cv::Mat thumbnail;
    cv::resize(
        image,
        thumbnail,
        cv::Size(kSimilarityThumbnailSize, kSimilarityThumbnailSize),
        0.0,
        0.0,
        cv::INTER_AREA);

    cv::Mat gray;
    if (thumbnail.channels() == 3) {
        cv::cvtColor(thumbnail, gray, cv::COLOR_BGR2GRAY);
    } else if (thumbnail.channels() == 4) {
        cv::cvtColor(thumbnail, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = thumbnail;
    }

    cv::Mat normalized;
    gray.convertTo(normalized, CV_32F, 1.0 / 255.0);
    return normalized;
}

bool similarityThumbnailsMatch(const cv::Mat& current, const cv::Mat& reference)
{
    if (current.empty() || reference.empty() ||
        current.size() != reference.size() || current.type() != reference.type()) {
        return false;
    }

    const double meanAbsoluteDifference =
        cv::norm(current, reference, cv::NORM_L1) /
        static_cast<double>(current.total());
    if (meanAbsoluteDifference > 0.08) {
        return false;
    }

    cv::Scalar currentMean;
    cv::Scalar currentStddev;
    cv::Scalar referenceMean;
    cv::Scalar referenceStddev;
    cv::meanStdDev(current, currentMean, currentStddev);
    cv::meanStdDev(reference, referenceMean, referenceStddev);

    // Nearly uniform frames have no useful correlation denominator. In that
    // case, the absolute-difference test above is sufficient.
    if (currentStddev[0] < 0.01 || referenceStddev[0] < 0.01) {
        return meanAbsoluteDifference <= 0.03;
    }

    const cv::Mat currentCentered = current - currentMean[0];
    const cv::Mat referenceCentered = reference - referenceMean[0];
    const double denominator = cv::norm(currentCentered) * cv::norm(referenceCentered);
    if (denominator <= 1e-12) {
        return false;
    }
    const double correlation = currentCentered.dot(referenceCentered) / denominator;
    return correlation >= 0.90;
}

cv::Mat fitToRecordingTile(const cv::Mat& image, int tileWidth, int tileHeight)
{
    cv::Mat tile(tileHeight, tileWidth, CV_8UC3, cv::Scalar(45, 45, 48));
    if (image.empty()) {
        return tile;
    }

    const double scale = std::min(
        static_cast<double>(tileWidth) / image.cols,
        static_cast<double>(tileHeight) / image.rows);
    const cv::Size fittedSize(
        std::max(1, static_cast<int>(std::round(image.cols * scale))),
        std::max(1, static_cast<int>(std::round(image.rows * scale))));
    cv::Mat fitted;
    cv::resize(image, fitted, fittedSize, 0.0, 0.0,
               scale < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);
    const int x = (tileWidth - fitted.cols) / 2;
    const int y = (tileHeight - fitted.rows) / 2;
    fitted.copyTo(tile(cv::Rect(x, y, fitted.cols, fitted.rows)));
    return tile;
}

cv::Mat makeRecordingFrame(const cv::Mat& left, const cv::Mat& right)
{
    cv::Mat combined;
    cv::hconcat(
        fitToRecordingTile(left, 1024, 1024),
        fitToRecordingTile(right, 800, 1024),
        combined);
    return combined;
}

std::vector<std::vector<cv::Point>> toIntPolys(
    const std::vector<std::vector<cv::Point2f>>& boxes,
    double scaleX = 1.0,
    double scaleY = 1.0)
{
    std::vector<std::vector<cv::Point>> polys;
    polys.reserve(boxes.size());
    for (const auto& box : boxes) {
        std::vector<cv::Point> poly;
        poly.reserve(box.size());
        for (const auto& p : box) {
            poly.emplace_back(
                static_cast<int>(std::round(p.x * scaleX)),
                static_cast<int>(std::round(p.y * scaleY)));
        }
        polys.push_back(poly);
    }
    return polys;
}

void drawDashedLine(
    cv::Mat& image,
    cv::Point p0,
    cv::Point p1,
    const cv::Scalar& color,
    int thickness,
    int dashLength,
    int gapLength)
{
    const double dx = static_cast<double>(p1.x - p0.x);
    const double dy = static_cast<double>(p1.y - p0.y);
    const double length = std::hypot(dx, dy);
    if (length < 1.0) {
        return;
    }

    const double ux = dx / length;
    const double uy = dy / length;
    double traveled = 0.0;
    bool drawSegment = true;

    while (traveled < length) {
        const double segmentLength = drawSegment ? static_cast<double>(dashLength) : static_cast<double>(gapLength);
        const double next = std::min(traveled + segmentLength, length);
        if (drawSegment) {
            const cv::Point start(
                static_cast<int>(std::round(p0.x + ux * traveled)),
                static_cast<int>(std::round(p0.y + uy * traveled)));
            const cv::Point end(
                static_cast<int>(std::round(p0.x + ux * next)),
                static_cast<int>(std::round(p0.y + uy * next)));
            cv::line(image, start, end, color, thickness, cv::LINE_AA);
        }
        traveled = next;
        drawSegment = !drawSegment;
    }
}

void drawDashedPolyline(
    cv::Mat& image,
    const std::vector<cv::Point>& poly,
    const cv::Scalar& color,
    int thickness,
    int dashLength = 6,
    int gapLength = 4)
{
    if (poly.size() < 2) {
        return;
    }

    for (std::size_t i = 0; i < poly.size(); ++i) {
        drawDashedLine(image, poly[i], poly[(i + 1) % poly.size()], color, thickness, dashLength, gapLength);
    }
}

std::unordered_set<int> recognizedBoxIndices(const std::vector<camocr::OcrText>& texts)
{
    std::unordered_set<int> indices;
    indices.reserve(texts.size());
    for (const auto& item : texts) {
        if (item.bboxIndex >= 0 && !item.text.empty() && item.score > kConfidenceThreshold) {
            indices.insert(item.bboxIndex);
        }
    }
    return indices;
}

struct RightTextLayout {
    QString text;
    int originX = 0;
    int originY = 0;
    int boxW = 0;
    int boxH = 0;
    int padding = 0;
    int fontSize = 0;
    int pendingFontSize = 0;
    int pendingFontDirection = 0;
    int pendingFontCount = 0;
};

using RightTextLayoutCache = std::unordered_map<int, RightTextLayout>;

bool isSimilarLayoutText(const QString& previous, const QString& current)
{
    if (previous == current) {
        return true;
    }
    if (previous.isEmpty() || current.isEmpty()) {
        return false;
    }

    const int previousLen = previous.size();
    const int currentLen = current.size();
    const int maxLen = std::max(previousLen, currentLen);
    const int allowedDistance = std::max(1, maxLen / 5);
    if (std::abs(previousLen - currentLen) > allowedDistance) {
        return false;
    }

    std::vector<int> prevRow(currentLen + 1);
    std::vector<int> curRow(currentLen + 1);
    for (int j = 0; j <= currentLen; ++j) {
        prevRow[j] = j;
    }
    for (int i = 1; i <= previousLen; ++i) {
        curRow[0] = i;
        int rowMin = curRow[0];
        for (int j = 1; j <= currentLen; ++j) {
            const int substitutionCost = previous[i - 1] == current[j - 1] ? 0 : 1;
            curRow[j] = std::min({
                prevRow[j] + 1,
                curRow[j - 1] + 1,
                prevRow[j - 1] + substitutionCost,
            });
            rowMin = std::min(rowMin, curRow[j]);
        }
        if (rowMin > allowedDistance) {
            return false;
        }
        std::swap(prevRow, curRow);
    }
    return prevRow[currentLen] <= allowedDistance;
}

// Draws the detection overlay at displaySize (default: the source size) so box
// strokes stay crisp on screen. strokeScale is the UI scale relative to the
// 1920x1080 design, where strokes are 1px and dashes 6px/4px.
cv::Mat makeLeftDisplayImage(
    const cv::Mat& bgr,
    const std::vector<std::vector<cv::Point2f>>& boxes,
    const std::vector<camocr::OcrText>& texts,
    const cv::Size& displaySize = {},
    double strokeScale = 1.0)
{
    if (bgr.empty()) {
        return {};
    }

    cv::Mat display = resizeForDisplay(bgr, displaySize);
    if (display.data == bgr.data) {
        display = bgr.clone();
    }
    const auto polys = toIntPolys(
        boxes,
        static_cast<double>(display.cols) / static_cast<double>(bgr.cols),
        static_cast<double>(display.rows) / static_cast<double>(bgr.rows));
    const auto recognized = recognizedBoxIndices(texts);
    const int strokeThickness = std::max(1, static_cast<int>(std::lround(strokeScale)));
    const int dashLength = std::max(2, static_cast<int>(std::lround(6.0 * strokeScale)));
    const int gapLength = std::max(1, static_cast<int>(std::lround(4.0 * strokeScale)));

    constexpr double kFillAlpha = 0.14;
    const cv::Scalar accentFill(255, 73, 41);       // BGR #2949FF (kAccent)
    const cv::Scalar accentBorder(244, 215, 0);     // BGR #00D7F4 (kHighlight)
    const cv::Scalar emptyBorder(133, 133, 133);    // BGR #858585 (kTextDim)

    cv::Mat overlay = display.clone();
    std::vector<std::vector<cv::Point>> recognizedPolys;
    recognizedPolys.reserve(recognized.size());
    for (std::size_t i = 0; i < polys.size(); ++i) {
        const auto& poly = polys[i];
        if (poly.size() < 3) {
            continue;
        }

        if (recognized.count(static_cast<int>(i)) > 0) {
            recognizedPolys.push_back(poly);
        }
    }
    if (!recognizedPolys.empty()) {
        cv::fillPoly(overlay, recognizedPolys, accentFill);
        cv::addWeighted(display, 1.0 - kFillAlpha, overlay, kFillAlpha, 0.0, display);
    }

    for (std::size_t i = 0; i < polys.size(); ++i) {
        const auto& poly = polys[i];
        if (poly.size() < 3) {
            continue;
        }
        if (recognized.count(static_cast<int>(i)) > 0) {
            cv::polylines(display, poly, true, accentBorder, strokeThickness, cv::LINE_AA);
        } else {
            drawDashedPolyline(display, poly, emptyBorder, strokeThickness, dashLength, gapLength);
        }
    }

    return display;
}

QString fontPathForLanguage(const fs::path& root)
{
    const fs::path v6AssetFontPath = root / "assets" / "NotoSansJP-VariableFont_wght.ttf";
    if (fs::exists(v6AssetFontPath)) {
        return QString::fromStdString(v6AssetFontPath.string());
    }

    fs::path fontPath = root / "engine" / "fonts" / "NotoSansJP-VariableFont_wght.ttf";
    if (fs::exists(fontPath)) {
        return QString::fromStdString(fontPath.string());
    }

    return QString::fromStdString(fontPath.string());
}

QString fontFamilyFromPath(const QString& fontPath)
{
    const int fontId = QFontDatabase::addApplicationFont(fontPath);
    if (fontId >= 0) {
        const QStringList families = QFontDatabase::applicationFontFamilies(fontId);
        if (!families.isEmpty()) {
            return families.front();
        }
    }
    return "Sans Serif";
}

// Layout below is computed in source-image coordinates; the painter maps them
// to outputSize (default: the source size) so text is rasterized at the size
// it is shown on screen instead of being resampled afterwards.
cv::Mat makeRightDisplayImage(
    const cv::Mat& bgr,
    const std::vector<camocr::OcrText>& texts,
    const QString& fontFamily,
    RightTextLayoutCache* layoutCache,
    const cv::Size& outputSize = {})
{
    if (bgr.empty()) {
        return {};
    }

    const cv::Size canvasSize =
        (outputSize.width > 0 && outputSize.height > 0) ? outputSize : bgr.size();
    QImage canvas(canvasSize.width, canvasSize.height, QImage::Format_RGB888);
    canvas.fill(Qt::white);

    QPainter painter(&canvas);
    painter.setRenderHint(QPainter::TextAntialiasing, true);
    painter.setPen(Qt::black);
    painter.scale(
        static_cast<double>(canvasSize.width) / static_cast<double>(bgr.cols),
        static_cast<double>(canvasSize.height) / static_cast<double>(bgr.rows));

    constexpr int kPositionSnap = 4;
    constexpr int kFontSizeSnap = 2;
    constexpr int kMinReadableFontPixels = 16;
    constexpr double kFontHeightRatio = 0.86;
    constexpr double kMinHorizontalTextScale = 0.72;
    constexpr double kSizeHysteresisRatio = 0.15;
    constexpr int kFontChangeConfirmFrames = 3;
    const auto snapToGrid = [](float value, int grid) {
        return static_cast<int>(std::round(value / static_cast<float>(grid))) * grid;
    };
    const auto withinRatio = [](int previous, int current, double ratio) {
        if (previous <= 0 || current <= 0) {
            return false;
        }
        return std::abs(previous - current) <= static_cast<int>(std::round(previous * ratio));
    };
    const auto boxIoU = [](int ax, int ay, int aw, int ah, int bx, int by, int bw, int bh) {
        const int left = std::max(ax, bx);
        const int top = std::max(ay, by);
        const int right = std::min(ax + aw, bx + bw);
        const int bottom = std::min(ay + ah, by + bh);
        const int intersectionW = std::max(0, right - left);
        const int intersectionH = std::max(0, bottom - top);
        const int intersection = intersectionW * intersectionH;
        const int areaA = std::max(0, aw) * std::max(0, ah);
        const int areaB = std::max(0, bw) * std::max(0, bh);
        const int united = areaA + areaB - intersection;
        return united > 0 ? static_cast<double>(intersection) / static_cast<double>(united) : 0.0;
    };
    const auto makeOverlayFont = [&](int pixelSize) {
        QFont font(fontFamily);
        font.setPixelSize(pixelSize);
        font.setWeight(QFont::Normal);
        return font;
    };
    const auto fitFontSize = [&](const QString& text, int targetBoxW, int targetBoxH, int targetPadding) {
        const int availableW = std::max(8, targetBoxW - 2 * targetPadding);
        const int availableH = std::max(8, targetBoxH - 2 * targetPadding);
        int size = std::max(
            kMinReadableFontPixels,
            snapToGrid(static_cast<float>(targetBoxH) * kFontHeightRatio, kFontSizeSnap));
        QFont font = makeOverlayFont(size);
        for (; size > kMinReadableFontPixels; size -= kFontSizeSnap) {
            font.setPixelSize(size);
            QFontMetrics metrics(font);
            if (metrics.horizontalAdvance(text) <= availableW &&
                metrics.height() <= availableH) {
                break;
            }
        }
        return std::max(size, kMinReadableFontPixels);
    };

    std::unordered_set<int> visibleKeys;
    int fallbackKey = -1;
    for (const auto& item : texts) {
        if (item.text.empty() || item.bbox.size() != 4) {
            continue;
        }

        float minX = item.bbox[0].x;
        float maxX = item.bbox[0].x;
        float minY = item.bbox[0].y;
        float maxY = item.bbox[0].y;
        for (const auto& p : item.bbox) {
            minX = std::min(minX, p.x);
            maxX = std::max(maxX, p.x);
            minY = std::min(minY, p.y);
            maxY = std::max(maxY, p.y);
        }

        const int originX = std::clamp(snapToGrid(minX, kPositionSnap), 0, bgr.cols - 1);
        const int originY = std::clamp(snapToGrid(minY, kPositionSnap), 0, bgr.rows - 1);
        const int boxW = std::max(10, snapToGrid(maxX - minX, kPositionSnap));
        const int boxH = std::max(10, snapToGrid(maxY - minY, kPositionSnap));
        const int padding = std::max(2, std::min(boxW, boxH) / 20);
        const QString qText = QString::fromUtf8(item.text.c_str());

        int drawOriginX = originX;
        int drawOriginY = originY;
        int drawBoxW = boxW;
        int drawBoxH = boxH;
        int drawPadding = padding;
        int pendingFontSize = 0;
        int pendingFontDirection = 0;
        int pendingFontCount = 0;

        const int cacheKey = item.bboxIndex >= 0 ? item.bboxIndex : fallbackKey--;
        visibleKeys.insert(cacheKey);
        bool hasReusableCache = false;
        bool hasSimilarText = false;
        if (layoutCache) {
            auto cached = layoutCache->find(cacheKey);
            if (cached != layoutCache->end()) {
                pendingFontSize = cached->second.pendingFontSize;
                pendingFontDirection = cached->second.pendingFontDirection;
                pendingFontCount = cached->second.pendingFontCount;

                hasSimilarText = isSimilarLayoutText(cached->second.text, qText);
                const bool stableMove =
                    std::abs(cached->second.originX - originX) <= kPositionSnap &&
                    std::abs(cached->second.originY - originY) <= kPositionSnap;
                const bool stableSize =
                    withinRatio(cached->second.boxW, boxW, kSizeHysteresisRatio) &&
                    withinRatio(cached->second.boxH, boxH, kSizeHysteresisRatio);
                const double overlap = boxIoU(
                    cached->second.originX,
                    cached->second.originY,
                    cached->second.boxW,
                    cached->second.boxH,
                    originX,
                    originY,
                    boxW,
                    boxH);
                const bool stableOverlap = overlap >= 0.70;

                if (hasSimilarText && ((stableMove && stableSize) || stableOverlap)) {
                    drawOriginX = cached->second.originX;
                    drawOriginY = cached->second.originY;
                    drawBoxW = cached->second.boxW;
                    drawBoxH = cached->second.boxH;
                    drawPadding = cached->second.padding;
                    hasReusableCache = true;
                }
            }
        }

        const int desiredFontSize = fitFontSize(qText, drawBoxW, drawBoxH, drawPadding);
        int fontSize = desiredFontSize;
        if (layoutCache) {
            auto cached = layoutCache->find(cacheKey);
            if (cached != layoutCache->end() && cached->second.fontSize > 0 &&
                hasSimilarText && desiredFontSize != cached->second.fontSize) {
                const int direction = desiredFontSize > cached->second.fontSize ? 1 : -1;
                if (cached->second.pendingFontDirection == direction &&
                    cached->second.pendingFontSize == desiredFontSize) {
                    pendingFontCount = cached->second.pendingFontCount + 1;
                } else {
                    pendingFontCount = 1;
                }
                pendingFontDirection = direction;
                pendingFontSize = desiredFontSize;
                if (pendingFontCount < kFontChangeConfirmFrames) {
                    fontSize = cached->second.fontSize;
                } else {
                    pendingFontSize = 0;
                    pendingFontDirection = 0;
                    pendingFontCount = 0;
                }
            } else if (cached != layoutCache->end() && hasReusableCache) {
                fontSize = cached->second.fontSize;
                pendingFontSize = 0;
                pendingFontDirection = 0;
                pendingFontCount = 0;
            }
        }

        QFont font = makeOverlayFont(fontSize);
        if (layoutCache) {
            (*layoutCache)[cacheKey] = RightTextLayout{
                qText,
                drawOriginX,
                drawOriginY,
                drawBoxW,
                drawBoxH,
                drawPadding,
                fontSize,
                pendingFontSize,
                pendingFontDirection,
                pendingFontCount,
            };
        }
        painter.setFont(font);
        const QFontMetrics metrics(font);
        const int availableW = std::max(8, drawBoxW - 2 * drawPadding);
        const int textWidth = std::max(1, metrics.horizontalAdvance(qText));
        const double horizontalScale =
            textWidth > availableW
                ? std::max(kMinHorizontalTextScale, static_cast<double>(availableW) / static_cast<double>(textWidth))
                : 1.0;
        const double baselineX = static_cast<double>(drawOriginX + drawPadding);
        const double centeredBaselineY =
            static_cast<double>(drawOriginY) +
            (static_cast<double>(drawBoxH - metrics.height()) / 2.0) +
            static_cast<double>(metrics.ascent());
        const double baselineY = std::clamp(
            centeredBaselineY,
            static_cast<double>(metrics.ascent()),
            static_cast<double>(std::max(metrics.ascent(), bgr.rows - metrics.descent())));

        painter.save();
        painter.translate(baselineX, baselineY);
        painter.scale(horizontalScale, 1.0);
        painter.drawText(QPointF(0.0, 0.0), qText);
        painter.restore();
    }
    if (layoutCache) {
        for (auto it = layoutCache->begin(); it != layoutCache->end();) {
            if (visibleKeys.count(it->first) == 0) {
                it = layoutCache->erase(it);
            } else {
                ++it;
            }
        }
    }
    painter.end();
    return qImageToBgr(canvas);
}

QString appStyleSheet()
{
    return QString(R"(
        QWidget {
            background-color: %1;
            color: %2;
        }
        QLabel {
            color: %2;
        }
        QScrollArea {
            border: 1px solid %3;
            border-radius: 8px;
            background-color: %4;
        }
    )").arg(kBg, kText, kBorder, kCard);
}

}  // namespace

class CameraThread : public QThread {
    Q_OBJECT

public:
    explicit CameraThread(
        CameraConfig cameraConfig,
        QString videoPath = {},
        SharpnessMode sharpnessMode = SharpnessMode::Off,
        bool sharpnessEnabled = false,
        QObject* parent = nullptr)
        : QThread(parent),
          videoPath_(std::move(videoPath)),
          cameraConfig_(cameraConfig),
          sharpnessMode_(sharpnessMode),
          sharpnessEnabled_(sharpnessEnabled)
    {
    }

    void stop()
    {
        running_.store(false);
        wait();
    }

    void enqueueFocusUi(int value)
    {
        std::lock_guard<std::mutex> lock(focusMutex_);
        pendingFocus_ = std::max(0, std::min(100, value));
        hasPendingFocus_ = true;
    }

    void setSharpnessEnabled(bool enabled)
    {
        sharpnessEnabled_.store(enabled);
    }

    void setSharpnessMode(SharpnessMode mode)
    {
        sharpnessMode_.store(mode);
    }

    void setPaused(bool paused)
    {
        paused_.store(paused, std::memory_order_relaxed);
    }

signals:
    void frameReady(quint64 frameId, const cv::Mat& frame);
    void ocrFrameReady(quint64 frameId, const cv::Mat& frame);
    void cameraFocusState(int ui, bool focusOk);

protected:
    void run() override
    {
        cv::VideoCapture cap;
        const bool useVideo = !videoPath_.isEmpty();
        if (useVideo) {
            const std::string path = videoPath_.toStdString();
            cap.open(path);
            if (!cap.isOpened()) {
                std::cerr << "Failed to open video: " << path << std::endl;
                return;
            }
            cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
            std::cout << "Video input: " << path << std::endl;
        } else {
            cap.open(cameraConfig_.deviceIndex, cv::CAP_V4L2);
            if (!cap.isOpened()) {
                std::cerr << "Failed to open camera " << cameraConfig_.deviceIndex << std::endl;
                return;
            }
            // No CAP_PROP_BUFFERSIZE=1 here: on this UVC camera a single driver buffer halves
            // the frame rate. The loop below reads continuously, so frames do not go stale.
            cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
            cap.set(cv::CAP_PROP_FRAME_WIDTH, cameraConfig_.width);
            cap.set(cv::CAP_PROP_FRAME_HEIGHT, cameraConfig_.height);
            cap.set(cv::CAP_PROP_FPS, cameraConfig_.fps);
            std::cout << "Camera input: /dev/video" << cameraConfig_.deviceIndex
                      << " requested " << cameraConfig_.width << "x" << cameraConfig_.height
                      << " @ " << cameraConfig_.fps << " FPS"
                      << " format MJPG" << std::endl;
            setAutoFocus(cap, false);
        }

        std::cout << "w: " << cap.get(cv::CAP_PROP_FRAME_WIDTH)
                  << ", h: " << cap.get(cv::CAP_PROP_FRAME_HEIGHT)
                  << ", FPS: " << cap.get(cv::CAP_PROP_FPS)
                  << ", CC: " << cap.get(cv::CAP_PROP_FOURCC) << std::endl;

        if (!useVideo) {
            double rawFocus = cap.get(cv::CAP_PROP_FOCUS);
            int uiFocus = static_cast<int>(rawFocus / 10.0);
            bool ok = uiFocus >= 0;
            uiFocus = std::max(0, std::min(100, uiFocus));
            emit cameraFocusState(uiFocus, ok);
        }

        running_.store(true);
        quint64 nextFrameId = 1;

        while (running_.load()) {
            if (paused_.load(std::memory_order_relaxed)) {
                msleep(10);
                continue;
            }

            if (!useVideo) {
                drainFocus(cap);
            }

            cv::Mat frame;
            if (!cap.read(frame) || frame.empty()) {
                if (useVideo) {
                    cap.set(cv::CAP_PROP_POS_FRAMES, 0);
                }
                continue;
            }

            frame = centerCropToSize(frame, cameraConfig_.cropSize);

            if (sharpnessEnabled_.load()) {
                frame = applyOcrSharpness(frame, sharpnessMode_.load());
            }
            const quint64 frameId = nextFrameId++;
            // Both consumers are connected with Qt::DirectConnection and retain
            // reference-counted snapshots before this frame leaves the loop.
            emit frameReady(frameId, frame);
            emit ocrFrameReady(frameId, frame);

            if (useVideo) {
                msleep(100);
            }
        }
        if (!useVideo) {
            setAutoFocus(cap, true);
        }
        cap.release();
    }

private:
    static void setAutoFocus(cv::VideoCapture& cap, bool enabled)
    {
        const bool ok = cap.set(cv::CAP_PROP_AUTOFOCUS, enabled ? 1.0 : 0.0);
        std::cout << "Camera autofocus " << (enabled ? "enable" : "disable")
                  << (ok ? " requested" : " request failed") << std::endl;
    }

    void drainFocus(cv::VideoCapture& cap)
    {
        int value = 0;
        {
            std::lock_guard<std::mutex> lock(focusMutex_);
            if (!hasPendingFocus_) {
                return;
            }
            value = pendingFocus_;
            hasPendingFocus_ = false;
        }
        cap.set(cv::CAP_PROP_FOCUS, value * 10.0);
    }

    QString videoPath_;
    CameraConfig cameraConfig_;
    std::atomic_bool running_{false};
    std::atomic_bool paused_{false};
    std::atomic<SharpnessMode> sharpnessMode_{SharpnessMode::Off};
    std::atomic_bool sharpnessEnabled_{false};
    std::mutex focusMutex_;
    int pendingFocus_ = 0;
    bool hasPendingFocus_ = false;
};

class OcrProcessThread : public QThread {
    Q_OBJECT

public:
    explicit OcrProcessThread(std::shared_ptr<camocr::DocTrOcrEngine> engine, QObject* parent = nullptr)
        : QThread(parent), engine_(std::move(engine))
    {
    }

    void processFrame(quint64 frameId, quint64 epoch, const cv::Mat& frame)
    {
        // cv::Mat is reference-counted. Capture publishes an immutable frame,
        // so the preview mailbox and OCR queue can safely share its storage.
        cv::Mat frameCopy = frame;
        std::lock_guard<std::mutex> lock(mutex_);
        if (paused_) {
            return;
        }
        constexpr std::size_t kMaxQueuedFrames = 6;
        if (queue_.size() >= kMaxQueuedFrames) {
            queue_.pop_front();
        }
        queue_.push_back({frameId, epoch, std::move(frameCopy)});
        cv_.notify_one();
    }

    void stop()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            running_ = false;
        }
        cv_.notify_one();
        wait();
    }

    void setPaused(bool paused)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        paused_ = paused;
        if (paused_) {
            queue_.clear();
        }
    }

signals:
    void resultReady(quint64 frameId, quint64 epoch, OcrResultPtr result);

protected:
    void run() override
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            running_ = true;
        }

        while (true) {
            QueuedFrame queuedFrame;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait_for(lock, std::chrono::milliseconds(50), [&] {
                    return !running_ || !queue_.empty();
                });
                if (!running_) {
                    break;
                }
                if (queue_.empty()) {
                    continue;
                }
                queuedFrame = queue_.back();
                queue_.clear();
            }

            try {
                auto result = std::make_shared<camocr::OcrResult>(engine_->run(queuedFrame.frame));
                emit resultReady(queuedFrame.frameId, queuedFrame.epoch, result);
            } catch (const std::exception& e) {
                std::cerr << "OCR processing error: " << e.what() << std::endl;
            }
        }
    }

private:
    struct QueuedFrame {
        quint64 frameId = 0;
        quint64 epoch = 0;
        cv::Mat frame;
    };

    std::shared_ptr<camocr::DocTrOcrEngine> engine_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<QueuedFrame> queue_;
    bool running_ = false;
    bool paused_ = false;
};

class VideoRecorderThread : public QThread {
public:
    VideoRecorderThread(fs::path outputPath, double fps, QObject* parent = nullptr)
        : QThread(parent), outputPath_(std::move(outputPath)), fps_(std::clamp(fps, 1.0, 30.0))
    {
    }

    void enqueue(cv::Mat frame)
    {
        if (frame.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (!accepting_) {
            return;
        }
        constexpr std::size_t kMaxPendingWrites = 2;
        if (queue_.size() >= kMaxPendingWrites) {
            queue_.pop_front();
        }
        queue_.push_back(std::move(frame));
        cv_.notify_one();
    }

    void stop()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            accepting_ = false;
            stopRequested_ = true;
        }
        cv_.notify_one();
        wait();
    }

    const fs::path& outputPath() const { return outputPath_; }

protected:
    void run() override
    {
        try {
            fs::create_directories(outputPath_.parent_path());
        } catch (const std::exception& e) {
            std::cerr << "[REC] Failed to create output directory: " << e.what() << std::endl;
            return;
        }

        constexpr int kOutputWidth = 1824;
        constexpr int kOutputHeight = 1024;
        cv::VideoWriter writer(
            outputPath_.string(),
            cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
            fps_,
            cv::Size(kOutputWidth, kOutputHeight),
            true);
        if (!writer.isOpened()) {
            std::cerr << "[REC] Failed to open video writer: " << outputPath_ << std::endl;
            std::lock_guard<std::mutex> lock(mutex_);
            accepting_ = false;
            return;
        }

        std::cout << "[REC] Recording " << kOutputWidth << "x" << kOutputHeight
                  << " @ " << fps_ << " FPS: " << outputPath_ << std::endl;
        while (true) {
            cv::Mat frame;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return stopRequested_ || !queue_.empty(); });
                if (queue_.empty()) {
                    if (stopRequested_) {
                        break;
                    }
                    continue;
                }
                frame = std::move(queue_.back());
                queue_.clear();
            }
            writer.write(frame);
        }
        writer.release();
        std::cout << "[REC] Saved video: " << outputPath_ << std::endl;
    }

private:
    fs::path outputPath_;
    double fps_ = 30.0;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<cv::Mat> queue_;
    bool accepting_ = true;
    bool stopRequested_ = false;
};

class PerformanceInfoWidget : public QWidget {
    Q_OBJECT

public:
    explicit PerformanceInfoWidget(
        SharpnessMode sharpnessMode,
        bool sharpnessEnabled,
        QWidget* parent = nullptr)
        : QWidget(parent)
    {
        layout_ = new QHBoxLayout(this);
        layout_->setContentsMargins(0, 0, 0, 0);
        setStyleSheet("background:transparent; border:none;");

        sharpnessCheckBox_ = new QCheckBox("Sharpness");
        sharpnessCheckBox_->setChecked(sharpnessEnabled);
        sharpnessCheckBox_->setToolTip(
            QString("Enable sharpening for preview and OCR input (mode: %1)")
                .arg(sharpnessModeName(sharpnessMode)));
        connect(sharpnessCheckBox_, &QCheckBox::toggled, this, &PerformanceInfoWidget::sharpnessToggled);
        layout_->addWidget(sharpnessCheckBox_, 1);

        pauseButton_ = new QPushButton("Pause");
        pauseButton_->setFocusPolicy(Qt::NoFocus);
        pauseButton_->setToolTip("Freeze capture, OCR processing, and both result views");
        connect(pauseButton_, &QPushButton::clicked, this, &PerformanceInfoWidget::pauseRequested);
        layout_->addWidget(pauseButton_);

        layout_->addWidget(createMetricCard("E2E FPS", &e2eValue_), 1);
        applyUiScale(1.0);
        updateData({});
    }

    // Base sizes are for a 1920x1080 screen; scale multiplies all of them.
    void applyUiScale(double scale)
    {
        const auto px = [scale](int base) { return scaledPx(base, scale); };
        const auto pxText = [scale](int base) { return scaledPxText(base, scale); };

        layout_->setSpacing(px(16));
        setFixedHeight(px(72));

        sharpnessCheckBox_->setStyleSheet(QString(R"(
            QCheckBox {
                color: %1;
                font-size: %6px;
                font-weight: 600;
                border: none;
                background: transparent;
                spacing: %7px;
            }
            QCheckBox::indicator {
                width: %8px;
                height: %8px;
            }
            QCheckBox::indicator:unchecked {
                border: %9px solid %2;
                background: %3;
                border-radius: %10px;
            }
            QCheckBox::indicator:checked {
                border: %9px solid %4;
                background: %5;
                border-radius: %10px;
            }
        )").arg(kTextDim, kBorder, kCard, kAccent, kAccent,
                pxText(20), pxText(12), pxText(24), pxText(2))
           .arg(pxText(5)));

        pauseButton_->setFixedSize(px(152), px(72));
        pauseButton_->setStyleSheet(QString(R"(
            QPushButton {
                color: #f4f4f5;
                background-color: %1;
                border: %5px solid %2;
                border-radius: %6px;
                font-size: %7px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #36363a; border-color: %3; }
            QPushButton:pressed { background-color: %4; }
        )").arg(kCard, kBorder, kAccent, kAccentDark, pxText(1), pxText(8), pxText(20)));

        metricFrame_->setFixedHeight(px(72));
        metricFrame_->setStyleSheet(
            QString("QFrame { background-color:%1; border:%3px solid %2; border-radius:%4px; }")
                .arg(kCard, kBorder, pxText(1), pxText(8)));
        metricLayout_->setContentsMargins(px(18), px(8), px(18), px(8));
        metricLayout_->setSpacing(px(18));
        metricName_->setStyleSheet(
            QString("font-size:%2px; font-weight:bold; color:%1; border:none; background:transparent;")
                .arg(kTextDim, pxText(18)));
        e2eValue_->setStyleSheet(
            QString("font-size:%2px; font-weight:bold; color:%1; border:none; background:transparent;")
                .arg(kAccent, pxText(32)));
    }

    void updateData(const camocr::PerfStats& stats)
    {
        e2eValue_->setText(fpsText(stats.e2eTimeMs));
    }

    void setPaused(bool paused)
    {
        pauseButton_->setText(paused ? "Resume" : "Pause");
        pauseButton_->setToolTip(
            paused
                ? "Resume capture, OCR processing, and both result views"
                : "Freeze capture, OCR processing, and both result views");
    }
    void showSaveFeedback(bool) {}
signals:
    void pauseRequested();
    void saveRequested();
    void sharpnessToggled(bool enabled);

private:
    static QString fpsText(double ms)
    {
        if (ms <= 0.0) {
            return "--";
        }
        return QString::number(1000.0 / (ms + 1e-10), 'f', 2);
    }

    QFrame* createMetricCard(const QString& label, QLabel** valueLabel)
    {
        metricFrame_ = new QFrame();
        metricLayout_ = new QHBoxLayout(metricFrame_);

        metricName_ = new QLabel(label);
        metricLayout_->addWidget(metricName_);
        metricLayout_->addStretch(1);

        auto* value = new QLabel("--");
        value->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        metricLayout_->addWidget(value);

        *valueLabel = value;
        return metricFrame_;
    }
    QHBoxLayout* layout_ = nullptr;
    QCheckBox* sharpnessCheckBox_ = nullptr;
    QPushButton* pauseButton_ = nullptr;
    QFrame* metricFrame_ = nullptr;
    QHBoxLayout* metricLayout_ = nullptr;
    QLabel* metricName_ = nullptr;
    QLabel* e2eValue_ = nullptr;
};

class ImageViewerApp : public QWidget {
    Q_OBJECT

public:
    ImageViewerApp(
        std::shared_ptr<camocr::DocTrOcrEngine> engine,
        fs::path rootDir,
        CameraConfig cameraConfig,
        QString videoPath,
        SharpnessMode sharpnessMode,
        bool sharpnessEnabled,
        bool saveVideo,
        bool showExitButton,
        QWidget* parent = nullptr)
        : QWidget(parent),
          engine_(std::move(engine)),
          rootDir_(std::move(rootDir)),
          cameraConfig_(cameraConfig),
          videoPath_(std::move(videoPath)),
          sharpnessMode_(sharpnessMode),
          sharpnessEnabled_(sharpnessEnabled),
          saveVideo_(saveVideo),
          showExitButton_(showExitButton),
          fontPath_(fontPathForLanguage(rootDir_)),
          fontFamily_(fontFamilyFromPath(fontPath_))
    {
        setWindowTitle("DEEPX DX-M1 Live docTR Wide Demo");
        initUi();
        // Size for the screen up front; resizeEvent follows the real window.
        applyUiScale(uiScaleForSize(initialScreenSize()));
        previewTimer_ = new QTimer(this);
        previewTimer_->setTimerType(Qt::PreciseTimer);
        previewTimer_->setInterval(34);  // At most 29.4 preview updates per second.
        connect(previewTimer_, &QTimer::timeout, this, &ImageViewerApp::displayLatestPreview);
        previewTimer_->start();
    }

    void startCamera()
    {
        if (cameraActive_) {
            return;
        }
        hasShownResultFrameId_ = false;
        lastShownResultFrameId_ = 0;
        paused_ = false;
        capturePaused_.store(false);
        ocrEpoch_.store(0);
        launcherReadyNotified_ = false;
        pausedFrameId_ = 0;
        performanceWidget_->setPaused(false);
        lastResult_.reset();
        lastResultThumbnail_.release();
        lastRightImage_.release();
        rightTextLayoutCache_.clear();
        rightTextLayoutCacheBeforeLast_.clear();
        {
            std::lock_guard<std::mutex> lock(previewMutex_);
            pendingPreviewFrame_.release();
            pendingPreviewFrameId_ = 0;
            hasPendingPreview_ = false;
        }
        cameraThread_ = new CameraThread(cameraConfig_, videoPath_, sharpnessMode_, sharpnessEnabled_, this);
        ocrThread_ = new OcrProcessThread(engine_, this);

        connect(cameraThread_, &CameraThread::frameReady,
                this, &ImageViewerApp::enqueuePreviewFrame,
                Qt::DirectConnection);
        connect(cameraThread_, &CameraThread::ocrFrameReady,
                this,
                [this](quint64 frameId, const cv::Mat& frame) {
                    if (!capturePaused_.load(std::memory_order_relaxed)) {
                        OcrProcessThread* worker = ocrThread_;
                        if (worker) {
                            worker->processFrame(
                                frameId,
                                ocrEpoch_.load(std::memory_order_relaxed),
                                frame);
                        }
                    }
                },
                Qt::DirectConnection);
        connect(cameraThread_, &CameraThread::cameraFocusState, this, &ImageViewerApp::onCameraFocusState);
        connect(ocrThread_, &OcrProcessThread::resultReady, this, &ImageViewerApp::onOcrResult);

        ocrThread_->start();
        cameraThread_->start();
        cameraActive_ = true;
    }

    void stopCamera()
    {
        if (cameraThread_) {
            cameraThread_->stop();
            cameraThread_->deleteLater();
            cameraThread_ = nullptr;
        }
        if (ocrThread_) {
            ocrThread_->stop();
            ocrThread_->deleteLater();
            ocrThread_ = nullptr;
        }
        if (recorderThread_) {
            recorderThread_->stop();
            recorderThread_->deleteLater();
            recorderThread_ = nullptr;
        }
        {
            std::lock_guard<std::mutex> lock(previewMutex_);
            pendingPreviewFrame_.release();
            hasPendingPreview_ = false;
        }
        cameraActive_ = false;
        if (videoPath_.isEmpty()) {
            focusSlider_->setEnabled(false);
        }
    }

protected:
    void closeEvent(QCloseEvent* event) override
    {
        stopCamera();
        QWidget::closeEvent(event);
    }

    void keyPressEvent(QKeyEvent* event) override
    {
        if (event->key() == Qt::Key_Escape || event->key() == Qt::Key_Q) {
            close();
            return;
        }
        QWidget::keyPressEvent(event);
    }

    void resizeEvent(QResizeEvent* event) override
    {
        // Use the widget's current size: with a fullscreen request the
        // pending resize event can still carry the pre-fullscreen size.
        const double scale = uiScaleForSize(size());
        const bool scaleChanged = std::abs(scale - uiScale_) > 1e-3;
        if (scaleChanged) {
            applyUiScale(scale);
        }
        if (!lastFrame_.empty()) {
            updateLeftPreview(lastFrame_);
        }
        if (scaleChanged) {
            rerenderRightOverlay();
        } else if (!lastRightImage_.empty()) {
            setScaledPixmap(rightImageLabel_, lastRightImage_);
        }
        QWidget::resizeEvent(event);
    }

private slots:
    void enqueuePreviewFrame(quint64 frameId, const cv::Mat& frame)
    {
        if (capturePaused_.load(std::memory_order_relaxed)) {
            return;
        }
        // Keep only a reference-counted snapshot; a newer frame replaces it.
        cv::Mat frameCopy = frame;
        std::lock_guard<std::mutex> lock(previewMutex_);
        pendingPreviewFrame_ = std::move(frameCopy);
        pendingPreviewFrameId_ = frameId;
        hasPendingPreview_ = true;
    }

    void displayLatestPreview()
    {
        if (paused_) {
            return;
        }

        cv::Mat frame;
        quint64 frameId = 0;
        {
            std::lock_guard<std::mutex> lock(previewMutex_);
            if (!hasPendingPreview_) {
                return;
            }
            frame = std::move(pendingPreviewFrame_);
            frameId = pendingPreviewFrameId_;
            hasPendingPreview_ = false;
        }

        lastCameraFrameId_ = frameId;
        lastFrame_ = std::move(frame);
        const cv::Mat leftDisplay = updateLeftPreview(lastFrame_);
        if (!launcherReadyNotified_) {
            notifyLauncherReady();
            launcherReadyNotified_ = true;
        }
        enqueueRecordingFrame(leftDisplay);
    }

    void onOcrResult(quint64 frameId, quint64 epoch, OcrResultPtr result)
    {
        if (!result) {
            return;
        }
        // An inference already running when Pause was pressed cannot be
        // cancelled safely. Discard its result so both views stay frozen.
        if (paused_ || epoch != ocrEpoch_.load(std::memory_order_relaxed)) {
            return;
        }
        if (hasShownResultFrameId_ && frameId <= lastShownResultFrameId_) {
            std::cout << "[OCR] Drop stale result frame_id=" << frameId
                      << " last_shown_result_frame_id=" << lastShownResultFrameId_ << std::endl;
            return;
        }
        hasShownResultFrameId_ = true;
        lastShownResultFrameId_ = frameId;
        lastResult_ = result;
        if (!videoPath_.isEmpty()) {
            lastResultThumbnail_ = makeSimilarityThumbnail(result->preprocessedImage);
        }
        updatePerformance(*result);
        updateRightOverlay(*result);
    }

    void onCameraFocusState(int ui, bool focusOk)
    {
        focusSlider_->blockSignals(true);
        focusSlider_->setValue(ui);
        focusSlider_->blockSignals(false);
        focusSlider_->setEnabled(focusOk && videoPath_.isEmpty());
    }

    void onFocusChanged(int value)
    {
        if (cameraThread_ && cameraActive_ && videoPath_.isEmpty()) {
            cameraThread_->enqueueFocusUi(value);
        }
    }

    void onSharpnessToggled(bool enabled)
    {
        sharpnessEnabled_ = enabled;
        if (cameraThread_) {
            cameraThread_->setSharpnessEnabled(enabled);
        }
    }

    void onPauseRequested()
    {
        paused_ = !paused_;
        capturePaused_.store(paused_, std::memory_order_relaxed);
        if (cameraThread_) {
            cameraThread_->setPaused(paused_);
        }
        if (ocrThread_) {
            ocrThread_->setPaused(paused_);
        }
        if (paused_) {
            ocrEpoch_.fetch_add(1, std::memory_order_relaxed);
            pausedFrameId_ = lastCameraFrameId_;
            std::lock_guard<std::mutex> lock(previewMutex_);
            pendingPreviewFrame_.release();
            hasPendingPreview_ = false;
            std::cout << "[UI] Pause at frame_id=" << pausedFrameId_ << std::endl;
        } else {
            std::cout << "[UI] Resume camera preview and OCR updates" << std::endl;
        }
        performanceWidget_->setPaused(paused_);
    }

    void onSaveRequested()
    {
        const fs::path savedPath = saveCurrentCompositeImage();
        const bool ok = !savedPath.empty();
        performanceWidget_->showSaveFeedback(ok);
        if (ok) {
            std::cout << "[UI] Saved capture: " << savedPath.string() << std::endl;
        } else {
            std::cerr << "[UI] Failed to save capture" << std::endl;
        }
    }

private:
    // Builds the widget tree. All sizes, margins and font sizes are set in
    // applyUiScale() so they can follow the window size.
    void initUi()
    {
        auto* rootLayout = new QGridLayout(this);
        rootLayout->setContentsMargins(0, 0, 0, 0);
        rootLayout->setSpacing(0);
        // The fixed-size content must not pin the window's minimum size, or a
        // shrinking window could never trigger a smaller UI scale.
        rootLayout->setSizeConstraint(QLayout::SetNoConstraint);

        content_ = new QWidget();
        content_->setStyleSheet("background:transparent; border:none;");

        auto* outerLayout = new QVBoxLayout(content_);
        outerLayout->setContentsMargins(0, 0, 0, 0);
        outerLayout->setSpacing(0);

        titleBar_ = new QFrame();
        titleLayout_ = new QHBoxLayout(titleBar_);

        const auto& selection = engine_->selection();
        titleDetector_ = QString::fromStdString(selection.detector).toHtmlEscaped();
        titleRecognizer_ = QString::fromStdString(selection.recognizer).toHtmlEscaped();
        // [DEEPX wordmark] DX-M1 Live OCR Demo  |  <models>, centred as one group
        titleLayout_->setSpacing(0);
        titleLayout_->addStretch(1);
        logoLabel_ = new QLabel();
        logoLabel_->setStyleSheet("background:transparent; border:none;");
        titleLayout_->addWidget(logoLabel_, 0, Qt::AlignVCenter);
        titleLabel_ = new QLabel("DX-M1 Live OCR Demo");
        titleLabel_->setTextFormat(Qt::PlainText);
        titleLabel_->setStyleSheet("color:#f4f4f5; background:transparent; border:none;");
        titleLayout_->addWidget(titleLabel_, 0, Qt::AlignVCenter);
        titleInfoLabel_ = new QLabel();
        titleInfoLabel_->setTextFormat(Qt::RichText);
        titleInfoLabel_->setStyleSheet("background:transparent; border:none;");
        titleLayout_->addWidget(titleInfoLabel_, 0, Qt::AlignVCenter);
        titleLayout_->addStretch(1);
        outerLayout->addWidget(titleBar_);

        body_ = new QWidget();
        body_->setStyleSheet("background:transparent; border:none;");

        auto* contentLayout = new QHBoxLayout(body_);
        contentLayout->setContentsMargins(0, 0, 0, 0);
        contentLayout->setSpacing(0);

        leftImageLabel_ = new QLabel("Waiting for camera");
        leftImageLabel_->setAlignment(Qt::AlignCenter);
        contentLayout->addWidget(leftImageLabel_);

        rightPane_ = new QWidget();
        rightPane_->setStyleSheet("background:transparent; border:none;");
        auto* rightColumn = new QVBoxLayout(rightPane_);
        rightColumn->setContentsMargins(0, 0, 0, 0);
        rightColumn->setSpacing(0);

        rightImageLabel_ = new QLabel("Waiting for OCR");
        rightImageLabel_->setAlignment(Qt::AlignCenter);
        rightColumn->addWidget(rightImageLabel_);

        controlsPanel_ = new QFrame();
        controlsLayout_ = new QVBoxLayout(controlsPanel_);

        performanceWidget_ = new PerformanceInfoWidget(sharpnessMode_, sharpnessEnabled_);
        connect(performanceWidget_, &PerformanceInfoWidget::sharpnessToggled,
                this, &ImageViewerApp::onSharpnessToggled);
        connect(performanceWidget_, &PerformanceInfoWidget::pauseRequested,
                this, &ImageViewerApp::onPauseRequested);
        controlsLayout_->addWidget(performanceWidget_);

        focusRow_ = new QWidget();
        focusRow_->setStyleSheet("background:transparent; border:none;");
        focusLayout_ = new QHBoxLayout(focusRow_);
        focusLayout_->setContentsMargins(0, 0, 0, 0);
        focusLabel_ = new QLabel("AF Control");
        focusSlider_ = new QSlider(Qt::Horizontal);
        focusSlider_->setRange(0, 100);
        focusSlider_->setEnabled(false);
        connect(focusSlider_, &QSlider::valueChanged, this, &ImageViewerApp::onFocusChanged);
        focusLayout_->addWidget(focusLabel_);
        focusLayout_->addWidget(focusSlider_, 1);
        controlsLayout_->addWidget(focusRow_);

        auto* actionRow = new QHBoxLayout();
        actionRow->setContentsMargins(0, 0, 0, 0);
        actionRow->addStretch(1);
        exitButton_ = new QPushButton("Exit");
        exitButton_->setFocusPolicy(Qt::NoFocus);
        connect(exitButton_, &QPushButton::clicked, this, &QWidget::close);
        actionRow->addWidget(exitButton_);
        controlsLayout_->addLayout(actionRow);

        rightColumn->addWidget(controlsPanel_);
        contentLayout->addWidget(rightPane_);
        outerLayout->addWidget(body_);
        rootLayout->addWidget(content_, 0, 0, Qt::AlignCenter);
    }

    QString titleHtml(double scale) const
    {
        return QString(
            "<span style='color:%1; font-size:%4px;'>&nbsp;&nbsp;|&nbsp;&nbsp;docTR:&nbsp;</span>"
            "<span style='color:%6; font-size:%4px; font-weight:600;'>%2</span>"
            "<span style='color:%1; font-size:%5px;'> (DET)&nbsp;&nbsp;+&nbsp;&nbsp;</span>"
            "<span style='color:%6; font-size:%4px; font-weight:600;'>%3</span>"
            "<span style='color:%1; font-size:%5px;'> (RET)</span>")
            .arg(kTextDim, titleDetector_, titleRecognizer_,
                 scaledPxText(19, scale), scaledPxText(17, scale), kHighlight);
    }

    // Applies the 1920x1080 design sizes multiplied by scale. The design is a
    // 1824x1072 block (1024px camera view + 800px OCR column under a 48px
    // title bar) centred on the screen.
    void applyUiScale(double scale)
    {
        uiScale_ = scale;
        const auto px = [scale](int base) { return scaledPx(base, scale); };
        const auto pxText = [scale](int base) { return scaledPxText(base, scale); };

        // Derive totals from the parts so rounding can never leave a gap.
        const int leftSide = px(1024);
        const int rightWidth = px(800);
        const int titleHeight = px(48);
        const int contentWidth = leftSide + rightWidth;
        const int bodyHeight = leftSide;

        content_->setFixedSize(contentWidth, titleHeight + bodyHeight);

        titleBar_->setFixedSize(contentWidth, titleHeight);
        titleBar_->setStyleSheet(QString(
            "QFrame { background-color:%1; border:%3px solid %2; }")
            .arg(kPanel, kBorder, pxText(1)));
        titleLayout_->setContentsMargins(px(24), 0, px(24), 0);
        // the official wordmark, aspect kept, >= 16 px, with >= 0.5x its height clear before the title
        const int logoHeight = std::max(16, px(18));
        logoLabel_->setPixmap(QPixmap::fromImage(dxbrand::qt::logo(logoHeight)));
        titleLabel_->setFont(dxbrand::qt::font(px(20), QFont::ExtraBold));
        titleLabel_->setContentsMargins(std::max(px(12), (logoHeight + 1) / 2), 0, 0, 0);
        titleInfoLabel_->setText(titleHtml(scale));

        body_->setFixedSize(contentWidth, bodyHeight);

        const QString imageLabelStyle = QString(
            "border:%4px solid %1; background-color:%2; color:%3; font-size:%5px;")
            .arg(kBorder, kPanel, kTextDim, pxText(2), pxText(20));
        leftImageLabel_->setFixedSize(leftSide, leftSide);
        leftImageLabel_->setStyleSheet(imageLabelStyle);

        rightPane_->setFixedSize(rightWidth, bodyHeight);
        rightImageLabel_->setFixedSize(rightWidth, rightWidth);
        rightImageLabel_->setStyleSheet(imageLabelStyle);

        controlsPanel_->setFixedSize(rightWidth, bodyHeight - rightWidth);
        controlsPanel_->setStyleSheet(QString(
            "QFrame { background-color:%1; border:%3px solid %2; }")
            .arg(kPanel, kBorder, pxText(1)));
        controlsLayout_->setContentsMargins(px(18), px(14), px(18), px(14));
        controlsLayout_->setSpacing(px(10));

        performanceWidget_->applyUiScale(scale);

        focusRow_->setFixedHeight(px(48));
        focusLayout_->setSpacing(px(16));
        focusLabel_->setFixedWidth(px(126));
        focusLabel_->setStyleSheet(QString(
            "color:%1; font-size:%2px; font-weight:600; border:none; background:transparent;")
            .arg(kTextDim, pxText(18)));

        // Derive margin/radius from the rounded sizes so the handle stays a
        // circle (a radius above half its size makes Qt draw a square).
        const int grooveHeight = px(8);
        const int handleSize = std::max(grooveHeight, px(22));
        focusSlider_->setStyleSheet(QString(R"(
            QSlider::groove:horizontal { height: %4px; background: %1; border-radius: %5px; }
            QSlider::handle:horizontal { background: %2; width: %6px; margin: -%7px 0; border-radius: %8px; }
            QSlider::sub-page:horizontal { background: %3; border-radius: %5px; }
        )").arg(kBorder, kAccent, kAccentDark,
                QString::number(grooveHeight), QString::number(grooveHeight / 2),
                QString::number(handleSize), QString::number((handleSize - grooveHeight) / 2),
                QString::number(handleSize / 2)));

        exitButton_->setFixedSize(px(180), px(44));
        exitButton_->setStyleSheet(QString(R"(
            QPushButton {
                color: #f4f4f5;
                background-color: %1;
                border: %5px solid %2;
                border-radius: %6px;
                font-size: %7px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #36363a; border-color: %3; }
            QPushButton:pressed { background-color: %4; }
        )").arg(kCard, kBorder, kAccent, kAccentDark, pxText(1), pxText(8), pxText(18)));

        std::cout << "[UI] scale " << scale << " (content "
                  << contentWidth << "x" << (titleHeight + bodyHeight) << ")" << std::endl;
    }

    cv::Mat updateLeftPreview(const cv::Mat& frame)
    {
        if (frame.empty()) {
            return {};
        }

        bool showOcrBoxes = static_cast<bool>(lastResult_);
        if (showOcrBoxes && !videoPath_.isEmpty()) {
            const cv::Mat currentThumbnail = makeSimilarityThumbnail(frame);
            showOcrBoxes = similarityThumbnailsMatch(currentThumbnail, lastResultThumbnail_);
        }

        // Render at the on-screen size so box strokes scale with the UI
        // instead of being resampled with the whole image.
        const cv::Size displaySize = labelDisplaySize(leftImageLabel_, frame.size());
        cv::Mat display;
        if (showOcrBoxes) {
            display = makeLeftDisplayImage(
                frame, lastResult_->boxes, lastResult_->texts, displaySize, uiScale_);
        } else {
            display = resizeForDisplay(frame, displaySize);
        }
        setScaledPixmap(leftImageLabel_, display);
        return display;
    }

    void enqueueRecordingFrame(const cv::Mat& leftDisplay)
    {
        if (!saveVideo_ || leftDisplay.empty()) {
            return;
        }
        if (!recorderThread_) {
            const fs::path saveDir = rootDir_ / "captures";
            const std::string timestamp =
                QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz").toStdString();
            const fs::path outputPath = saveDir / ("doctr_record_" + timestamp + ".mp4");
            const double outputFps = videoPath_.isEmpty()
                                         ? std::clamp(cameraConfig_.fps, 1.0, 30.0)
                                         : 10.0;
            recorderThread_ = new VideoRecorderThread(outputPath, outputFps, this);
            recorderThread_->start();
        }
        recorderThread_->enqueue(makeRecordingFrame(leftDisplay, lastRightImage_));
    }

    void updateRightOverlay(const camocr::OcrResult& result)
    {
        // Keep the cache state this frame started from so a resize can redraw
        // exactly the same layout at the new size.
        rightTextLayoutCacheBeforeLast_ = rightTextLayoutCache_;
        lastRightImage_ = makeRightDisplayImage(
            result.preprocessedImage,
            result.texts,
            fontFamily_,
            &rightTextLayoutCache_,
            labelDisplaySize(rightImageLabel_, result.preprocessedImage.size()));
        if (!lastRightImage_.empty()) {
            setScaledPixmap(rightImageLabel_, lastRightImage_);
        }
    }

    // Redraws the last OCR text view for the current label size (text is
    // rasterized at that size, so it stays sharp after a scale change).
    void rerenderRightOverlay()
    {
        if (lastResult_ && !lastResult_->preprocessedImage.empty()) {
            RightTextLayoutCache cache = rightTextLayoutCacheBeforeLast_;
            lastRightImage_ = makeRightDisplayImage(
                lastResult_->preprocessedImage,
                lastResult_->texts,
                fontFamily_,
                &cache,
                labelDisplaySize(rightImageLabel_, lastResult_->preprocessedImage.size()));
        }
        if (!lastRightImage_.empty()) {
            setScaledPixmap(rightImageLabel_, lastRightImage_);
        }
    }

    void updatePerformance(const camocr::OcrResult& result)
    {
        performanceWidget_->updateData(result.perf);
    }

    void updateTextInfo(const camocr::OcrResult& result)
    {
        QString text;
        text += "  recognized text : confidence score\n\n";
        int index = 1;
        for (const auto& item : result.texts) {
            if (item.score > kConfidenceThreshold) {
                text += QString("%1. %2 : %3\n")
                            .arg(index++)
                            .arg(QString::fromUtf8(item.text.c_str()))
                            .arg(item.score, 0, 'f', 2);
            }
        }
        infoText_->setText(text);
    }

    static cv::Mat toBgr8(const cv::Mat& image)
    {
        if (image.empty()) {
            return {};
        }

        cv::Mat u8;
        if (image.depth() == CV_8U) {
            u8 = image;
        } else {
            image.convertTo(u8, CV_8U);
        }

        cv::Mat bgr;
        if (u8.channels() == 3) {
            bgr = u8.clone();
        } else if (u8.channels() == 1) {
            cv::cvtColor(u8, bgr, cv::COLOR_GRAY2BGR);
        } else if (u8.channels() == 4) {
            cv::cvtColor(u8, bgr, cv::COLOR_BGRA2BGR);
        }
        return bgr;
    }

    static cv::Mat resizeToHeight(const cv::Mat& image, int targetHeight)
    {
        if (image.empty() || targetHeight <= 0 || image.rows == targetHeight) {
            return image.clone();
        }

        const double scale = static_cast<double>(targetHeight) / static_cast<double>(image.rows);
        const int targetWidth = std::max(1, static_cast<int>(std::round(image.cols * scale)));
        cv::Mat resized;
        cv::resize(image, resized, cv::Size(targetWidth, targetHeight), 0.0, 0.0, cv::INTER_AREA);
        return resized;
    }

    fs::path saveCurrentCompositeImage()
    {
        cv::Mat left;
        if (!lastFrame_.empty() && lastResult_) {
            left = makeLeftDisplayImage(lastFrame_, lastResult_->boxes, lastResult_->texts);
        } else if (!lastFrame_.empty()) {
            left = lastFrame_.clone();
        }
        left = toBgr8(left);
        if (left.empty()) {
            return {};
        }

        cv::Mat right = toBgr8(lastRightImage_);
        if (right.empty() && lastResult_) {
            RightTextLayoutCache saveLayoutCache;
            right = toBgr8(makeRightDisplayImage(
                lastResult_->preprocessedImage,
                lastResult_->texts,
                fontFamily_,
                &saveLayoutCache));
        }
        if (right.empty()) {
            right = cv::Mat(left.rows, left.cols, CV_8UC3, cv::Scalar(255, 255, 255));
        }

        const int targetHeight = std::max(left.rows, right.rows);
        left = resizeToHeight(left, targetHeight);
        right = resizeToHeight(right, targetHeight);

        cv::Mat combined;
        cv::hconcat(left, right, combined);

        try {
            const fs::path saveDir = rootDir_ / "captures";
            fs::create_directories(saveDir);

            const std::string timestamp =
                QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz").toStdString();
            const std::string stem = "doctr_capture_" + timestamp;
            fs::path savePath = saveDir / (stem + ".png");
            for (int suffix = 1; fs::exists(savePath); ++suffix) {
                savePath = saveDir / (stem + "_" + std::to_string(suffix) + ".png");
            }

            if (!cv::imwrite(savePath.string(), combined)) {
                return {};
            }
            return savePath;
        } catch (const std::exception& e) {
            std::cerr << "[UI] Save error: " << e.what() << std::endl;
            return {};
        }
    }

    std::shared_ptr<camocr::DocTrOcrEngine> engine_;
    fs::path rootDir_;
    CameraConfig cameraConfig_;
    QString videoPath_;
    SharpnessMode sharpnessMode_ = SharpnessMode::Off;
    bool sharpnessEnabled_ = false;
    bool saveVideo_ = false;
    bool showExitButton_ = false;
    QString fontPath_;
    QString fontFamily_;

    double uiScale_ = 0.0;
    QString titleDetector_;
    QString titleRecognizer_;
    QWidget* content_ = nullptr;
    QFrame* titleBar_ = nullptr;
    QHBoxLayout* titleLayout_ = nullptr;
    QLabel* logoLabel_ = nullptr;
    QLabel* titleLabel_ = nullptr;
    QLabel* titleInfoLabel_ = nullptr;
    QWidget* body_ = nullptr;
    QWidget* rightPane_ = nullptr;
    QFrame* controlsPanel_ = nullptr;
    QVBoxLayout* controlsLayout_ = nullptr;
    QWidget* focusRow_ = nullptr;
    QHBoxLayout* focusLayout_ = nullptr;
    QLabel* focusLabel_ = nullptr;
    QPushButton* exitButton_ = nullptr;
    QLabel* leftImageLabel_ = nullptr;
    QLabel* rightImageLabel_ = nullptr;
    QTextEdit* infoText_ = nullptr;
    PerformanceInfoWidget* performanceWidget_ = nullptr;
    QSlider* focusSlider_ = nullptr;

    CameraThread* cameraThread_ = nullptr;
    OcrProcessThread* ocrThread_ = nullptr;
    VideoRecorderThread* recorderThread_ = nullptr;
    QTimer* previewTimer_ = nullptr;
    bool cameraActive_ = false;
    bool paused_ = false;
    bool launcherReadyNotified_ = false;
    std::atomic_bool capturePaused_{false};
    std::atomic<quint64> ocrEpoch_{0};

    std::mutex previewMutex_;
    cv::Mat pendingPreviewFrame_;
    quint64 pendingPreviewFrameId_ = 0;
    bool hasPendingPreview_ = false;

    quint64 lastCameraFrameId_ = 0;
    quint64 pausedFrameId_ = 0;
    quint64 lastShownResultFrameId_ = 0;
    bool hasShownResultFrameId_ = false;
    cv::Mat lastFrame_;
    cv::Mat lastRightImage_;
    cv::Mat lastResultThumbnail_;
    OcrResultPtr lastResult_;
    RightTextLayoutCache rightTextLayoutCache_;
    RightTextLayoutCache rightTextLayoutCacheBeforeLast_;
};

struct Args {
    QString videoPath;
    QString modelDir;
    CameraConfig camera;
    SharpnessMode sharpnessMode = SharpnessMode::Medium;
    bool enableSharpness = false;
    int pipelineId = 10;
    int npuDevice = 0;
    bool useOrt = true;
    bool debug = false;
    bool saveVideo = false;
    bool showExitButton = false;
    int recAsyncQueueSize = camocr::kRecAsyncQueueDefault;
};

int parsePositiveInt(const QString& value, const char* optionName)
{
    bool ok = false;
    const int parsed = value.toInt(&ok);
    if (!ok || parsed <= 0) {
        std::cerr << "Invalid " << optionName << ": " << value.toStdString() << std::endl;
        std::exit(2);
    }
    return parsed;
}

int parseNonNegativeInt(const QString& value, const char* optionName)
{
    bool ok = false;
    const int parsed = value.toInt(&ok);
    if (!ok || parsed < 0) {
        std::cerr << "Invalid " << optionName << ": " << value.toStdString() << std::endl;
        std::exit(2);
    }
    return parsed;
}

double parsePositiveDouble(const QString& value, const char* optionName)
{
    bool ok = false;
    const double parsed = value.toDouble(&ok);
    if (!ok || parsed <= 0.0) {
        std::cerr << "Invalid " << optionName << ": " << value.toStdString() << std::endl;
        std::exit(2);
    }
    return parsed;
}

SharpnessMode parseSharpnessMode(const QString& value, const char* optionName)
{
    const QString normalized = value.trimmed().toLower();
    if (normalized == "off" || normalized == "none" || normalized == "0") {
        return SharpnessMode::Off;
    }
    if (normalized == "soft" || normalized == "low" || normalized == "1") {
        return SharpnessMode::Soft;
    }
    if (normalized == "medium" || normalized == "med" || normalized == "2") {
        return SharpnessMode::Medium;
    }
    if (normalized == "strong" || normalized == "high" || normalized == "3") {
        return SharpnessMode::Strong;
    }

    std::cerr << "Invalid " << optionName << ": " << value.toStdString()
              << " (expected off|soft|medium|strong)" << std::endl;
    std::exit(2);
}

void parseResolution(const QString& value, CameraConfig* camera)
{
    const QString normalized = value.toLower();
    const QStringList parts = normalized.split('x', Qt::SkipEmptyParts);
    if (parts.size() != 2) {
        std::cerr << "Invalid --resolution: " << value.toStdString() << " (expected WIDTHxHEIGHT)" << std::endl;
        std::exit(2);
    }
    camera->width = parsePositiveInt(parts[0], "--resolution width");
    camera->height = parsePositiveInt(parts[1], "--resolution height");
}

void printUsage(const QString& program)
{
    std::cout
        << "Usage: " << program.toStdString() << " [OPTIONS]\n"
        << "  -m_dir, --model-dir <DIR>  docTR model repository directory\n"
        << "                              (default: workspace/models/ocr/doctr)\n"
        << "  -p, --pipeline, --pipeline-id <1..10>\n"
        << "                              Detector/recognizer pipeline (default: 10)\n"
        << "  -v, --video <PATH>          Video file input path (default: use camera)\n"
        << "  -c, --camera <N>            Camera index (default: 0)\n"
        << "  -r, --resolution <WxH>      Camera resolution (default: 1920x1080)\n"
        << "      --width <N>             Camera width\n"
        << "      --height <N>            Camera height\n"
        << "      --fps <N>               Camera FPS request (default: 30)\n"
        << "      --npu-device <N>        DXRT NPU device index (default: 0)\n"
        << "      --rec-queue-size <N>    Recognition async queue size, 1.."
        << camocr::kRecAsyncQueueMax << "\n"
        << "      --no-ort                Disable DXRT ORT execution mode\n"
        << "      --debug                 Enable docTR pipeline debug logging\n"
        << "      --enable-sharpness      Enable sharpness filter (default mode: medium)\n"
        << "      --sharpness off|soft|medium|strong\n"
        << "                              Select sharpness mode (default: off)\n"
        << "  -s, --save-video            Save the 1824x1024 wide result as an MP4\n"
        << "      --exit-btn              Accepted for compatibility; Exit is always shown\n"
        << "  -h, --help                  Show this help\n";
}

Args parseArgs(const QStringList& args)
{
    Args parsed;
    for (int i = 1; i < args.size(); ++i) {
        const QString arg = args[i];
        if ((arg == "-m_dir" || arg == "--m_dir" || arg == "--model-dir") && i + 1 < args.size()) {
            parsed.modelDir = args[++i];
        } else if ((arg == "-p" || arg == "--pipeline" || arg == "--pipeline-id") && i + 1 < args.size()) {
            parsed.pipelineId = parsePositiveInt(args[++i], "--pipeline-id");
            if (parsed.pipelineId > 10) {
                std::cerr << "Invalid --pipeline-id: expected 1..10" << std::endl;
                std::exit(2);
            }
        } else if ((arg == "-v" || arg == "--video") && i + 1 < args.size()) {
            parsed.videoPath = args[++i];
        } else if ((arg == "-c" || arg == "--camera" || arg == "--camera-id") && i + 1 < args.size()) {
            parsed.camera.deviceIndex = parseNonNegativeInt(args[++i], "--camera");
        } else if ((arg == "-r" || arg == "--resolution") && i + 1 < args.size()) {
            parseResolution(args[++i], &parsed.camera);
        } else if (arg == "--width" && i + 1 < args.size()) {
            parsed.camera.width = parsePositiveInt(args[++i], "--width");
        } else if (arg == "--height" && i + 1 < args.size()) {
            parsed.camera.height = parsePositiveInt(args[++i], "--height");
        } else if (arg == "--fps" && i + 1 < args.size()) {
            parsed.camera.fps = parsePositiveDouble(args[++i], "--fps");
        } else if (arg == "--npu-device" && i + 1 < args.size()) {
            parsed.npuDevice = parseNonNegativeInt(args[++i], "--npu-device");
        } else if ((arg == "--rec-queue-size" || arg == "--rec-async-queue") && i + 1 < args.size()) {
            parsed.recAsyncQueueSize = parsePositiveInt(args[++i], "--rec-queue-size");
            if (parsed.recAsyncQueueSize > camocr::kRecAsyncQueueMax) {
                std::cerr << "Invalid --rec-queue-size: max is " << camocr::kRecAsyncQueueMax << std::endl;
                std::exit(2);
            }
        } else if (arg == "--enable-sharpness") {
            parsed.enableSharpness = true;
        } else if (arg == "--sharpness") {
            if (i + 1 < args.size() && !args[i + 1].startsWith('-')) {
                parsed.sharpnessMode = parseSharpnessMode(args[++i], "--sharpness");
                parsed.enableSharpness = parsed.sharpnessMode != SharpnessMode::Off;
            } else {
                parsed.enableSharpness = true;
            }
        } else if (arg == "--no-ort") {
            parsed.useOrt = false;
        } else if (arg == "--debug") {
            parsed.debug = true;
        } else if (arg == "-s" || arg == "--save-video") {
            parsed.saveVideo = true;
        } else if (arg == "--hide-preview") {
            continue;
        } else if (arg == "--exit-btn") {
            parsed.showExitButton = true;
        } else if (arg == "-h" || arg == "--help") {
            printUsage(args.value(0));
            std::exit(0);
        } else {
            std::cerr << "Unknown or incomplete option: " << arg.toStdString() << std::endl;
            printUsage(args.value(0));
            std::exit(2);
        }
    }

    return parsed;
}

int main(int argc, char** argv)
{
    QApplication app(argc, argv);
    dxbrand::qt::applyFont(app);
    qRegisterMetaType<cv::Mat>("cv::Mat");
    qRegisterMetaType<OcrResultPtr>("OcrResultPtr");
    app.setStyleSheet(appStyleSheet());

    const Args args = parseArgs(app.arguments());
    if (!args.videoPath.isEmpty() && !QFile::exists(args.videoPath)) {
        std::cerr << "video file not found: " << args.videoPath.toStdString() << std::endl;
        return 2;
    }
    if (!args.modelDir.isEmpty()) {
        const QFileInfo modelDirInfo(args.modelDir);
        if (!modelDirInfo.exists() || !modelDirInfo.isDir()) {
            std::cerr << "model directory not found: "
                      << args.modelDir.toStdString() << std::endl;
            return 2;
        }
    }

    std::cout << "docTR OCR pipeline " << args.pipelineId << " selected." << std::endl;

    const fs::path root = defaultRoot();
    const fs::path assetsDir = root / "assets";
    const fs::path modelDir = args.modelDir.isEmpty()
                                  ? defaultModelsBaseDir(root)
                                  : fs::path(args.modelDir.toStdString());
    camocr::EngineOptions options;
    options.rootDir = root;
    options.assetsDir = assetsDir;
    options.modelDir = modelDir;
    options.configPath = root / "config/models.json";
    options.pipelineId = args.pipelineId;
    options.device = args.npuDevice;
    options.useOrt = args.useOrt;
    options.debug = args.debug;
    options.recAsyncQueueSize = args.recAsyncQueueSize;
    options.maxRecInflight = args.recAsyncQueueSize;
    std::cout << "Assets directory: " << assetsDir.string() << std::endl;
    std::cout << "Model directory: " << fs::absolute(modelDir).string() << std::endl;
    std::cout << "Pipeline config: " << options.configPath.string() << std::endl;
    std::cout << "Input crop size: " << args.camera.cropSize << "x" << args.camera.cropSize << std::endl;
    std::cout << "Sharpness mode: " << sharpnessModeName(args.sharpnessMode)
              << ", enabled: " << (args.enableSharpness ? "yes" : "no") << std::endl;

    std::shared_ptr<camocr::DocTrOcrEngine> engine;
    try {
        engine = std::make_shared<camocr::DocTrOcrEngine>(options);
        const auto& selected = engine->selection();
        std::cout << "Detection model: " << selected.detector << std::endl;
        std::cout << "Recognition model: " << selected.recognizer << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Failed to initialize OCR engine: " << e.what() << std::endl;
        return 1;
    }

    ImageViewerApp viewer(
        engine,
        root,
        args.camera,
        args.videoPath,
        args.sharpnessMode,
        args.enableSharpness,
        args.saveVideo,
        args.showExitButton);
    viewer.showFullScreen();
    QTimer::singleShot(0, &viewer, &ImageViewerApp::startCamera);
    return app.exec();
}

#include "main.moc"
