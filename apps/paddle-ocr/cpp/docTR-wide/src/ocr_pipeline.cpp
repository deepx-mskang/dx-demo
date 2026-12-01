#include "ocr_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#ifdef DOCTR_HAVE_OPENCV_FREETYPE
#include <opencv2/freetype.hpp>
#endif

namespace fs = std::filesystem;

namespace doctr_ocr {
namespace {

constexpr int kDetectionSize = 1024;
constexpr int kRecognitionHeight = 32;
// 32x512 is the widest compiled recognizer. Only crops wider than this capacity
// are split, so the 32x384 and 32x512 models remain useful for long text lines.
constexpr float kWideCropCriticalRatio = 16.0f;
constexpr float kWideCropTargetRatio = 14.0f;
constexpr float kWideCropOverlap = 0.25f;

const std::string kFrenchVocabulary =
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    "°£€¥¢฿àâéèêëîïôùûüçÀÂÉÈÊËÎÏÔÙÛÜÇ";

std::size_t elementCount(const std::vector<int64_t>& shape)
{
    std::size_t count = 1;
    for (const auto dim : shape) {
        if (dim <= 0) throw std::runtime_error("Dynamic or invalid tensor dimension encountered");
        count *= static_cast<std::size_t>(dim);
    }
    return count;
}

std::string escapeJson(const std::string& value)
{
    std::ostringstream out;
    for (const unsigned char ch : value) {
        switch (ch) {
        case '\\': out << "\\\\"; break;
        case '"': out << "\\\""; break;
        case '\n': out << "\\n"; break;
        case '\r': out << "\\r"; break;
        case '\t': out << "\\t"; break;
        default:
            if (ch < 0x20) {
                out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(ch)
                    << std::dec;
            } else {
                out << static_cast<char>(ch);
            }
        }
    }
    return out.str();
}

std::string asciiForDisplay(const std::string& utf8)
{
    std::string display;
    display.reserve(utf8.size());
    for (const unsigned char ch : utf8) {
        if (ch >= 0x20 && ch < 0x7f) display.push_back(static_cast<char>(ch));
        else if (ch >= 0x80 && (display.empty() || display.back() != '?')) display.push_back('?');
    }
    return display;
}

}  // namespace

InflightLimiter::InflightLimiter(int limit) : limit_(std::max(1, limit)) {}

void InflightLimiter::acquire()
{
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [this] { return count_ < limit_; });
    ++count_;
}

void InflightLimiter::release()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        count_ = std::max(0, count_ - 1);
    }
    cv_.notify_one();
}

struct AsyncModel::Job {
    cv::Mat input;
    std::promise<TensorResult> promise;
    InflightLimiter* limiter = nullptr;
};

AsyncModel::AsyncModel(const fs::path& modelPath, int device, int bufferCount, bool useOrt) : path_(modelPath)
{
    if (!fs::is_regular_file(path_)) throw std::runtime_error("Missing DXNN model: " + path_.string());
    dxrt::InferenceOption option;
    option.devices = {device};
    option.bufferCount = std::max(1, bufferCount);
    option.useORT = useOrt;
    engine_ = std::make_unique<dxrt::InferenceEngine>(path_.string(), option);
    engine_->RegisterCallback([this](dxrt::TensorPtrs& outputs, void* userData) {
        return onComplete(outputs, userData);
    });
}

std::future<TensorResult> AsyncModel::submit(cv::Mat input, InflightLimiter& limiter)
{
    if (input.empty() || !input.isContinuous()) {
        throw std::runtime_error("DXNN input must be a non-empty continuous matrix");
    }
    const auto expected = engine_->GetInputSize();
    const auto actual = input.total() * input.elemSize();
    if (actual != expected) {
        throw std::runtime_error(
            "Input byte mismatch for " + path_.filename().string() + ": got " + std::to_string(actual) +
            ", expected " + std::to_string(expected));
    }
    limiter.acquire();
    auto job = std::make_unique<Job>();
    job->input = std::move(input);
    job->limiter = &limiter;
    auto future = job->promise.get_future();
    try {
        engine_->RunAsync(job->input.data, job.get(), nullptr);
        job.release();
    } catch (...) {
        limiter.release();
        throw;
    }
    return future;
}

int AsyncModel::onComplete(dxrt::TensorPtrs& outputs, void* userData)
{
    std::unique_ptr<Job> job(static_cast<Job*>(userData));
    if (!job) return -1;
    try {
        if (outputs.size() != 1 || !outputs.front() || outputs.front()->type() != dxrt::DataType::FLOAT) {
            throw std::runtime_error("Expected one FLOAT32 output from " + path_.filename().string());
        }
        const auto& tensor = outputs.front();
        TensorResult result;
        result.shape = tensor->shape();
        const std::size_t count = elementCount(result.shape);
        if (tensor->size_in_bytes() < count * sizeof(float)) {
            throw std::runtime_error("Output buffer is smaller than its logical tensor shape");
        }
        const auto* data = static_cast<const float*>(tensor->data());
        result.values.assign(data, data + count);
        job->promise.set_value(std::move(result));
    } catch (...) {
        job->promise.set_exception(std::current_exception());
    }
    if (job->limiter != nullptr) job->limiter->release();
    return 0;
}

std::vector<int64_t> AsyncModel::inputShape() const
{
    const auto inputs = engine_->GetInputs();
    if (inputs.size() != 1) throw std::runtime_error("Expected one input tensor in " + path_.string());
    return inputs.front().shape();
}

std::vector<int64_t> AsyncModel::outputShape() const
{
    const auto outputs = engine_->GetOutputs();
    if (outputs.size() != 1) throw std::runtime_error("Expected one output tensor in " + path_.string());
    return outputs.front().shape();
}

fs::path OcrPipeline::resolvePath(const fs::path& root, const fs::path& path)
{
    return path.is_absolute() ? path : root / path;
}

PipelineSelection OcrPipeline::loadSelection(const Options& options)
{
    cv::FileStorage config(options.configPath.string(), cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!config.isOpened()) throw std::runtime_error("Unable to read model config: " + options.configPath.string());
    const std::string key = "pipeline_" + std::to_string(options.pipelineId);
    const cv::FileNode pipeline = config["pipelines"][key];
    if (pipeline.empty() || !pipeline.isSeq() || pipeline.size() != 2) {
        throw std::runtime_error("Unknown or invalid pipeline ID: " + key);
    }
    PipelineSelection selected;
    pipeline[0] >> selected.detector;
    pipeline[1] >> selected.recognizer;
    std::string detectorRelative;
    config["detection_models"][selected.detector] >> detectorRelative;
    if (detectorRelative.empty()) throw std::runtime_error("No detector path configured for " + selected.detector);
    selected.detectorPath = resolvePath(options.repositoryRoot, detectorRelative);
    std::string recognitionRootText;
    config["recognition_root"] >> recognitionRootText;
    const fs::path recognitionRoot = resolvePath(options.repositoryRoot, recognitionRootText);
    for (const auto& node : config["recognition_widths"]) {
        const int width = static_cast<int>(node);
        const std::string stem = selected.recognizer + "_b1_32x" + std::to_string(width);
        selected.recognizerPaths[width] = recognitionRoot / stem / (stem + ".dxnn");
    }
    return selected;
}

OcrPipeline::OcrPipeline(Options options)
    : options_(std::move(options)), selection_(loadSelection(options_)), detLimiter_(options_.detBufferCount),
      recLimiter_(options_.maxRecInflight)
{
    fastDetector_ = selection_.detector.find("fast") != std::string::npos;
    binThreshold_ = options_.binThreshold >= 0.0f ? options_.binThreshold : (fastDetector_ ? 0.1f : 0.3f);
    boxThreshold_ = options_.boxThreshold >= 0.0f ? options_.boxThreshold : 0.1f;
    if (binThreshold_ < 0.0f || binThreshold_ > 1.0f || boxThreshold_ < 0.0f || boxThreshold_ > 1.0f ||
        options_.recognitionThreshold < 0.0f || options_.recognitionThreshold > 1.0f) {
        throw std::runtime_error("All confidence thresholds must be in [0, 1]");
    }
    vocabulary_ = utf8Codepoints(kFrenchVocabulary);
    blankIndex_ = static_cast<int>(vocabulary_.size());
    detector_ = std::make_unique<AsyncModel>(
        selection_.detectorPath, options_.device, options_.detBufferCount, options_.useOrt);
    for (const auto& [width, path] : selection_.recognizerPaths) {
        recognizers_[width] = std::make_unique<AsyncModel>(
            path, options_.device, options_.recBufferCount, options_.useOrt);
    }
    validateModels();
}

void OcrPipeline::validateModels()
{
    if (detector_->inputShape() != std::vector<int64_t>({1, 1024, 1024, 3}) ||
        detector_->outputShape() != std::vector<int64_t>({1, 1, 1024, 1024})) {
        throw std::runtime_error("Detection DXNN tensor shape does not match the required 1024x1024 pipeline");
    }
    for (const auto& [width, model] : recognizers_) {
        const auto output = model->outputShape();
        if (model->inputShape() != std::vector<int64_t>({1, 32, width, 3}) || output.size() != 3 ||
            output[0] != 1 || output[1] != width / 4 || output[2] != static_cast<int64_t>(vocabulary_.size() + 1)) {
            throw std::runtime_error("Recognition tensor mismatch: " + model->path().string());
        }
        std::cout << "[MODEL] rec " << selection_.recognizer << " 32x" << width << " -> [1," << output[1]
                  << ',' << output[2] << "] " << model->path() << '\n';
    }
    std::cout << "[MODEL] det " << selection_.detector << " [1,1024,1024,3] -> [1,1,1024,1024] "
              << selection_.detectorPath << '\n';
}

cv::Mat OcrPipeline::preprocessDetection(const cv::Mat& image, ResizeMetadata& metadata)
{
    if (image.empty() || image.channels() != 3) {
        throw std::runtime_error("Detection input must be a non-empty 3-channel BGR image");
    }
    metadata.originalHeight = image.rows;
    metadata.originalWidth = image.cols;
    metadata.modelHeight = kDetectionSize;
    metadata.modelWidth = kDetectionSize;
    const float scale = std::min(
        static_cast<float>(kDetectionSize) / image.cols, static_cast<float>(kDetectionSize) / image.rows);
    metadata.resizedWidth = std::max(1, static_cast<int>(image.cols * scale));
    metadata.resizedHeight = std::max(1, static_cast<int>(image.rows * scale));
    cv::Mat resized;
    if (image.cols == kDetectionSize && image.rows == kDetectionSize) {
        resized = image;
        metadata.resizedWidth = kDetectionSize;
        metadata.resizedHeight = kDetectionSize;
    } else {
        cv::resize(image, resized, cv::Size(metadata.resizedWidth, metadata.resizedHeight), 0, 0, cv::INTER_LINEAR);
    }
    cv::Mat padded = cv::Mat::zeros(kDetectionSize, kDetectionSize, CV_8UC3);
    resized.copyTo(padded(cv::Rect(0, 0, metadata.resizedWidth, metadata.resizedHeight)));
    cv::cvtColor(padded, padded, cv::COLOR_BGR2RGB);
    return padded.isContinuous() ? padded : padded.clone();
}

float OcrPipeline::polygonScore(const cv::Mat& probability, const std::vector<cv::Point>& contour)
{
    if (contour.empty()) return 0.0f;
    const cv::Rect bounds = cv::boundingRect(contour) & cv::Rect(0, 0, probability.cols, probability.rows);
    if (bounds.empty()) return 0.0f;
    std::vector<cv::Point> local;
    for (const auto& point : contour) local.push_back(point - bounds.tl());
    cv::Mat mask = cv::Mat::zeros(bounds.size(), CV_8U);
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{local}, cv::Scalar(1));
    return static_cast<float>(cv::mean(probability(bounds), mask)[0]);
}

std::vector<cv::Point2f> OcrPipeline::expandedMinAreaBox(
    const std::vector<cv::Point>& contour, float unclipRatio, const cv::Size& bounds)
{
    if (contour.size() < 3) return {};
    const cv::RotatedRect base = cv::minAreaRect(contour);
    const double area = (base.size.width + 1.0) * (base.size.height + 1.0);
    const double perimeter = 2.0 * (base.size.width + base.size.height) + 2.0;
    if (area <= 0.0 || perimeter <= 0.0) return {};
    const int radius = std::max(1, static_cast<int>(std::ceil(area * unclipRatio / perimeter)));
    cv::Rect roi = cv::boundingRect(contour);
    roi.x -= radius + 2;
    roi.y -= radius + 2;
    roi.width += 2 * (radius + 2);
    roi.height += 2 * (radius + 2);
    roi &= cv::Rect(0, 0, bounds.width, bounds.height);
    if (roi.empty()) return {};
    std::vector<cv::Point> local;
    for (const auto& p : contour) local.push_back(p - roi.tl());
    cv::Mat mask = cv::Mat::zeros(roi.size(), CV_8U);
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{local}, cv::Scalar(255));
    cv::dilate(mask, mask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(radius * 2 + 1, radius * 2 + 1)));
    std::vector<std::vector<cv::Point>> expanded;
    cv::findContours(mask, expanded, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (expanded.empty()) return {};
    const auto largest = std::max_element(expanded.begin(), expanded.end(), [](const auto& a, const auto& b) {
        return std::abs(cv::contourArea(a)) < std::abs(cv::contourArea(b));
    });
    std::vector<cv::Point2f> absolute;
    for (const auto& p : *largest) absolute.emplace_back(p.x + roi.x, p.y + roi.y);
    cv::Point2f raw[4];
    cv::minAreaRect(absolute).points(raw);
    return orderPoints(std::vector<cv::Point2f>(raw, raw + 4));
}

std::vector<cv::Point2f> OcrPipeline::orderPoints(const std::vector<cv::Point2f>& points)
{
    if (points.size() != 4) return points;
    std::vector<cv::Point2f> ordered(4);
    ordered[0] = *std::min_element(points.begin(), points.end(), [](const auto& a, const auto& b) {
        return a.x + a.y < b.x + b.y;
    });
    ordered[2] = *std::max_element(points.begin(), points.end(), [](const auto& a, const auto& b) {
        return a.x + a.y < b.x + b.y;
    });
    ordered[1] = *std::min_element(points.begin(), points.end(), [](const auto& a, const auto& b) {
        return a.y - a.x < b.y - b.x;
    });
    ordered[3] = *std::max_element(points.begin(), points.end(), [](const auto& a, const auto& b) {
        return a.y - a.x < b.y - b.x;
    });
    return ordered;
}

std::vector<OcrPipeline::Detection> OcrPipeline::decodeDetection(
    const TensorResult& output, const ResizeMetadata& metadata) const
{
    if (output.shape != std::vector<int64_t>({1, 1, 1024, 1024})) {
        throw std::runtime_error("Unexpected detector output shape");
    }
    cv::Mat logits(kDetectionSize, kDetectionSize, CV_32F, const_cast<float*>(output.values.data()));
    cv::Mat working = logits;
    if (fastDetector_) cv::dilate(logits, working, cv::Mat::ones(3, 3, CV_8U));
    cv::Mat probability(working.size(), CV_32F);
    for (int y = 0; y < working.rows; ++y) {
        const float* source = working.ptr<float>(y);
        float* target = probability.ptr<float>(y);
        for (int x = 0; x < working.cols; ++x) {
            const float value = source[x];
            target[x] = value >= 0.0f ? 1.0f / (1.0f + std::exp(-value))
                                      : std::exp(value) / (1.0f + std::exp(value));
        }
    }
    cv::Mat bitmap;
    cv::compare(probability, binThreshold_, bitmap, cv::CMP_GE);
    cv::morphologyEx(bitmap, bitmap, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bitmap, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.size() > static_cast<std::size_t>(options_.maxCandidates)) {
        contours.resize(static_cast<std::size_t>(options_.maxCandidates));
    }
    std::vector<Detection> detections;
    for (const auto& contour : contours) {
        const cv::Rect rawBounds = cv::boundingRect(contour);
        if (rawBounds.width < 2 || rawBounds.height < 2) continue;
        const float score = polygonScore(probability, contour);
        if (score < boxThreshold_) continue;
        auto polygon = expandedMinAreaBox(contour, fastDetector_ ? 1.0f : 1.5f, probability.size());
        if (polygon.size() != 4 || cv::norm(polygon[2] - polygon[0]) < 2.0) continue;
        for (auto& point : polygon) {
            point.x = std::clamp(point.x, 0.0f, static_cast<float>(metadata.resizedWidth - 1));
            point.y = std::clamp(point.y, 0.0f, static_cast<float>(metadata.resizedHeight - 1));
            point.x *= static_cast<float>(metadata.originalWidth) / metadata.resizedWidth;
            point.y *= static_cast<float>(metadata.originalHeight) / metadata.resizedHeight;
            point.x = std::clamp(point.x, 0.0f, static_cast<float>(metadata.originalWidth - 1));
            point.y = std::clamp(point.y, 0.0f, static_cast<float>(metadata.originalHeight - 1));
        }
        if (std::abs(cv::contourArea(polygon)) >= 1.0) detections.push_back({polygon, score});
    }
    std::sort(detections.begin(), detections.end(), [](const Detection& a, const Detection& b) {
        const float ay = std::min(a.polygon[0].y, a.polygon[1].y);
        const float by = std::min(b.polygon[0].y, b.polygon[1].y);
        if (std::abs(ay - by) > 5.0f) return ay < by;
        return a.polygon[0].x < b.polygon[0].x;
    });
    return detections;
}

cv::Mat OcrPipeline::perspectiveCrop(const cv::Mat& image, const std::vector<cv::Point2f>& polygon)
{
    const auto points = orderPoints(polygon);
    if (points.size() != 4) return {};
    const int width = std::max(1, static_cast<int>(std::round(std::max(
        cv::norm(points[1] - points[0]), cv::norm(points[2] - points[3])))));
    const int height = std::max(1, static_cast<int>(std::round(std::max(
        cv::norm(points[3] - points[0]), cv::norm(points[2] - points[1])))));
    const std::vector<cv::Point2f> destination = {
        {0, 0}, {static_cast<float>(width - 1), 0},
        {static_cast<float>(width - 1), static_cast<float>(height - 1)}, {0, static_cast<float>(height - 1)}};
    cv::Mat crop;
    cv::warpPerspective(image, crop, cv::getPerspectiveTransform(points, destination), cv::Size(width, height),
                        cv::INTER_CUBIC, cv::BORDER_REPLICATE);
    if (crop.rows > crop.cols * 2) cv::rotate(crop, crop, cv::ROTATE_90_COUNTERCLOCKWISE);
    return crop;
}

std::vector<OcrPipeline::CropPart> OcrPipeline::splitWideCrop(const cv::Mat& crop)
{
    if (crop.empty()) return {};
    if (static_cast<float>(crop.cols) / crop.rows <= kWideCropCriticalRatio) return {{crop, 0.0f}};
    const int splitWidth = std::max(1, static_cast<int>(std::ceil(crop.rows * kWideCropTargetRatio)));
    const int overlap = static_cast<int>(std::floor(splitWidth * kWideCropOverlap));
    const int step = std::max(1, splitWidth - overlap);
    std::vector<int> starts;
    for (int start = 0; start + splitWidth <= crop.cols; start += step) starts.push_back(start);
    if (starts.empty() || starts.back() + splitWidth < crop.cols) starts.push_back(crop.cols - splitWidth);
    std::vector<CropPart> parts;
    for (std::size_t i = 0; i < starts.size(); ++i) {
        float actualOverlap = 0.0f;
        if (i > 0) actualOverlap = static_cast<float>(starts[i - 1] + splitWidth - starts[i]) / splitWidth;
        parts.push_back({crop(cv::Rect(starts[i], 0, splitWidth, crop.rows)).clone(), actualOverlap});
    }
    return parts;
}

std::pair<int, cv::Mat> OcrPipeline::preprocessRecognition(const cv::Mat& crop) const
{
    if (crop.empty() || crop.rows <= 0) throw std::runtime_error("Empty recognition crop");
    const int normalizedWidth = std::max(1, static_cast<int>(std::ceil(
        static_cast<double>(crop.cols) * kRecognitionHeight / crop.rows)));
    auto model = recognizers_.lower_bound(normalizedWidth);
    if (model == recognizers_.end()) model = std::prev(recognizers_.end());
    const int targetWidth = model->first;
    const double scale = std::min(
        static_cast<double>(kRecognitionHeight) / crop.rows, static_cast<double>(targetWidth) / crop.cols);
    const int resizedWidth = std::clamp(static_cast<int>(std::round(crop.cols * scale)), 1, targetWidth);
    const int resizedHeight = std::clamp(static_cast<int>(std::round(crop.rows * scale)), 1, kRecognitionHeight);
    cv::Mat resized;
    cv::resize(crop, resized, cv::Size(resizedWidth, resizedHeight), 0, 0,
               scale < 1.0 ? cv::INTER_AREA : cv::INTER_CUBIC);
    cv::Mat padded = cv::Mat::zeros(kRecognitionHeight, targetWidth, CV_8UC3);
    resized.copyTo(padded(cv::Rect(0, 0, resizedWidth, resizedHeight)));
    cv::cvtColor(padded, padded, cv::COLOR_BGR2RGB);
    return {targetWidth, padded.isContinuous() ? padded : padded.clone()};
}

std::pair<std::string, float> OcrPipeline::decodeCtc(const TensorResult& output) const
{
    if (output.shape.size() != 3 || output.shape[0] != 1 || output.shape[2] != blankIndex_ + 1) {
        throw std::runtime_error("Unexpected CRNN output shape");
    }
    const int steps = static_cast<int>(output.shape[1]);
    const int classes = static_cast<int>(output.shape[2]);
    std::string text;
    int previous = -1;
    float sequenceConfidence = 1.0f;
    for (int step = 0; step < steps; ++step) {
        const float* row = output.values.data() + static_cast<std::size_t>(step) * classes;
        const auto bestIt = std::max_element(row, row + classes);
        const int best = static_cast<int>(bestIt - row);
        const float maxLogit = *bestIt;
        double sum = 0.0;
        for (int c = 0; c < classes; ++c) sum += std::exp(static_cast<double>(row[c] - maxLogit));
        sequenceConfidence = std::min(sequenceConfidence, static_cast<float>(1.0 / sum));
        if (best != previous && best != blankIndex_) text += vocabulary_.at(static_cast<std::size_t>(best));
        previous = best;
    }
    return {text, sequenceConfidence};
}

std::vector<std::string> OcrPipeline::utf8Codepoints(const std::string& text)
{
    std::vector<std::string> points;
    for (std::size_t i = 0; i < text.size();) {
        const unsigned char lead = static_cast<unsigned char>(text[i]);
        std::size_t length = 1;
        if ((lead & 0xe0) == 0xc0) length = 2;
        else if ((lead & 0xf0) == 0xe0) length = 3;
        else if ((lead & 0xf8) == 0xf0) length = 4;
        if (i + length > text.size()) throw std::runtime_error("Invalid UTF-8 vocabulary");
        points.emplace_back(text.substr(i, length));
        i += length;
    }
    return points;
}

std::string OcrPipeline::mergeStrings(const std::string& left, const std::string& right, float overlapRatio)
{
    const auto a = utf8Codepoints(left);
    const auto b = utf8Codepoints(right);
    if (a.size() <= 1 || b.size() <= 1) return left + right;
    const std::vector<std::string> ac(a.begin(), a.end() - 1);
    const std::vector<std::string> bc(b.begin() + 1, b.end());
    const std::size_t maximum = std::min(ac.size(), bc.size());
    const int expected = static_cast<int>(std::lround(b.size() * overlapRatio)) - 3;
    int bestLength = 0;
    int bestCost = std::numeric_limits<int>::max();
    for (std::size_t length = 1; length <= maximum; ++length) {
        int distance = 0;
        for (std::size_t i = 0; i < length; ++i) {
            if (ac[ac.size() - length + i] != bc[i]) ++distance;
        }
        const int cost = distance + std::abs(static_cast<int>(length) - 1 - expected);
        if (cost < bestCost) {
            bestCost = cost;
            bestLength = static_cast<int>(length);
        }
    }
    std::string merged;
    for (const auto& token : ac) merged += token;
    for (std::size_t i = static_cast<std::size_t>(std::max(0, bestLength)); i < bc.size(); ++i) merged += bc[i];
    return merged;
}

double OcrPipeline::elapsedMs(const std::chrono::steady_clock::time_point& start)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

OcrResult OcrPipeline::run(const cv::Mat& bgrImage)
{
    if (bgrImage.empty()) throw std::runtime_error("Cannot run OCR on an empty image");
    const auto e2eStart = std::chrono::steady_clock::now();
    OcrResult result;
    ResizeMetadata metadata;
    auto stage = std::chrono::steady_clock::now();
    cv::Mat detectionInput = preprocessDetection(bgrImage, metadata);
    result.timings.detectionPreprocessMs = elapsedMs(stage);
    stage = std::chrono::steady_clock::now();
    TensorResult detectionOutput = detector_->submit(std::move(detectionInput), detLimiter_).get();
    result.timings.detectionInferenceMs = elapsedMs(stage);
    stage = std::chrono::steady_clock::now();
    const auto detections = decodeDetection(detectionOutput, metadata);
    result.timings.detectionPostprocessMs = elapsedMs(stage);

    struct Pending {
        std::size_t item;
        std::size_t part;
        float overlapRatio;
        std::string model;
        std::future<TensorResult> future;
    };
    std::vector<std::vector<DecodedPart>> decoded(detections.size());
    std::vector<Pending> pending;
    stage = std::chrono::steady_clock::now();
    for (std::size_t itemIndex = 0; itemIndex < detections.size(); ++itemIndex) {
        const auto parts = splitWideCrop(perspectiveCrop(bgrImage, detections[itemIndex].polygon));
        decoded[itemIndex].resize(parts.size());
        for (std::size_t partIndex = 0; partIndex < parts.size(); ++partIndex) {
            auto [width, input] = preprocessRecognition(parts[partIndex].image);
            const std::string modelName = selection_.recognizer + "_b1_32x" + std::to_string(width);
            if (options_.debug) {
                std::cout << "[ROUTE] bbox=" << itemIndex << " crop=" << parts[partIndex].image.cols << 'x'
                          << parts[partIndex].image.rows << " model=" << modelName << '\n';
            }
            pending.push_back({itemIndex, partIndex, parts[partIndex].overlapRatio, modelName,
                               recognizers_.at(width)->submit(std::move(input), recLimiter_)});
        }
    }
    result.timings.recognitionCropMs = elapsedMs(stage);
    stage = std::chrono::steady_clock::now();
    for (auto& request : pending) {
        auto [text, confidence] = decodeCtc(request.future.get());
        decoded[request.item][request.part] = {text, confidence, request.model, request.overlapRatio};
    }
    result.timings.recognitionInferenceDecodeMs = elapsedMs(stage);

    for (std::size_t i = 0; i < detections.size(); ++i) {
        OcrItem item;
        item.polygon = detections[i].polygon;
        item.detectionScore = detections[i].score;
        float confidenceSum = 0.0f;
        for (std::size_t part = 0; part < decoded[i].size(); ++part) {
            const auto& value = decoded[i][part];
            item.text = part == 0 ? value.text : mergeStrings(item.text, value.text, value.overlapRatio);
            confidenceSum += value.confidence;
            item.recognitionModels.push_back(value.model);
        }
        if (!decoded[i].empty()) item.recognitionConfidence = confidenceSum / decoded[i].size();
        if (item.recognitionConfidence >= options_.recognitionThreshold) result.items.push_back(std::move(item));
    }
    result.timings.e2eMs = elapsedMs(e2eStart);
    return result;
}

cv::Mat OcrPipeline::render(
    const cv::Mat& bgrImage, const OcrResult& result, int lineWidth, const fs::path& fontPath) const
{
    cv::Mat rendered = bgrImage.clone();
#ifdef DOCTR_HAVE_OPENCV_FREETYPE
    cv::Ptr<cv::freetype::FreeType2> freeType;
    if (!fontPath.empty()) {
        if (!fs::is_regular_file(fontPath)) throw std::runtime_error("Font file does not exist: " + fontPath.string());
        freeType = cv::freetype::createFreeType2();
        freeType->loadFontData(fontPath.string(), 0);
    }
#else
    if (!fontPath.empty()) throw std::runtime_error("This OpenCV build does not provide the freetype module");
#endif
    for (const auto& item : result.items) {
        std::vector<cv::Point> polygon;
        for (const auto& point : item.polygon) polygon.emplace_back(cvRound(point.x), cvRound(point.y));
        cv::polylines(rendered, std::vector<std::vector<cv::Point>>{polygon}, true, cv::Scalar(0, 255, 0),
                      lineWidth, cv::LINE_AA);
        if (!polygon.empty()) {
            const auto anchor = *std::min_element(polygon.begin(), polygon.end(), [](const auto& a, const auto& b) {
                return a.y < b.y;
            });
            const cv::Point origin(std::max(0, anchor.x), std::max(22, anchor.y - 5));
            const std::string confidence = cv::format(" %.2f", item.recognitionConfidence);
#ifdef DOCTR_HAVE_OPENCV_FREETYPE
            if (freeType) {
                freeType->putText(rendered, item.text, origin, 20, cv::Scalar(0, 0, 255), -1,
                                  cv::LINE_AA, true);
                //freeType->putText(rendered, item.text + confidence, origin, 20, cv::Scalar(0, 0, 255), -1,
                //                  cv::LINE_AA, true);
            } else
#endif
            {
                cv::putText(rendered, asciiForDisplay(item.text), origin,
                            cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 255), 1, cv::LINE_AA);
                //cv::putText(rendered, asciiForDisplay(item.text) + confidence, origin,
                //            cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
            }
        }
    }
    return rendered;
}

std::string resultToJson(
    const fs::path& input, const cv::Size& imageSize, const PipelineSelection& selection, const OcrResult& result)
{
    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    out << "{\n  \"input\": \"" << escapeJson(input.string()) << "\",\n"
        << "  \"width\": " << imageSize.width << ",\n  \"height\": " << imageSize.height << ",\n"
        << "  \"detector\": \"" << escapeJson(selection.detector) << "\",\n"
        << "  \"recognizer\": \"" << escapeJson(selection.recognizer) << "\",\n"
        << "  \"timing_ms\": {\n"
        << "    \"detection_preprocess\": " << result.timings.detectionPreprocessMs << ",\n"
        << "    \"detection_inference\": " << result.timings.detectionInferenceMs << ",\n"
        << "    \"detection_postprocess\": " << result.timings.detectionPostprocessMs << ",\n"
        << "    \"recognition_crop_submit\": " << result.timings.recognitionCropMs << ",\n"
        << "    \"recognition_wait_decode\": " << result.timings.recognitionInferenceDecodeMs << ",\n"
        << "    \"e2e\": " << result.timings.e2eMs << "\n  },\n  \"results\": [";
    for (std::size_t i = 0; i < result.items.size(); ++i) {
        const auto& item = result.items[i];
        out << (i == 0 ? "\n" : ",\n") << "    {\n      \"polygon\": [";
        for (std::size_t p = 0; p < item.polygon.size(); ++p) {
            if (p) out << ", ";
            out << '[' << std::lround(item.polygon[p].x) << ", " << std::lround(item.polygon[p].y) << ']';
        }
        out << "],\n      \"detection_score\": " << item.detectionScore
            << ",\n      \"text\": \"" << escapeJson(item.text)
            << "\",\n      \"recognition_confidence\": " << item.recognitionConfidence
            << ",\n      \"recognition_models\": [";
        for (std::size_t m = 0; m < item.recognitionModels.size(); ++m) {
            if (m) out << ", ";
            out << '"' << escapeJson(item.recognitionModels[m]) << '"';
        }
        out << "]\n    }";
    }
    out << (result.items.empty() ? "" : "\n") << "  ]\n}\n";
    return out.str();
}

}  // namespace doctr_ocr
