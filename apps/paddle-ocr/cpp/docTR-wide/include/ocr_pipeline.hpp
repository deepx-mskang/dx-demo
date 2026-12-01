#pragma once

#include <dxrt/dxrt_cxx_api.h>
#include <opencv2/opencv.hpp>

#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace doctr_ocr {

struct Options {
    std::filesystem::path repositoryRoot;
    std::filesystem::path configPath;
    int pipelineId = 10;
    int device = 0;
    int detBufferCount = 2;
    int recBufferCount = 6;
    int maxRecInflight = 6;
    bool useOrt = true;
    float binThreshold = -1.0f;
    float boxThreshold = -1.0f;
    float recognitionThreshold = 0.0f;
    int maxCandidates = 1000;
    bool debug = false;
};

struct StageTimings {
    double detectionPreprocessMs = 0.0;
    double detectionInferenceMs = 0.0;
    double detectionPostprocessMs = 0.0;
    double recognitionCropMs = 0.0;
    double recognitionInferenceDecodeMs = 0.0;
    double renderMs = 0.0;
    double e2eMs = 0.0;
};

struct OcrItem {
    std::vector<cv::Point2f> polygon;
    float detectionScore = 0.0f;
    std::string text;
    float recognitionConfidence = 0.0f;
    std::vector<std::string> recognitionModels;
};

struct OcrResult {
    std::vector<OcrItem> items;
    StageTimings timings;
};

struct PipelineSelection {
    std::string detector;
    std::string recognizer;
    std::filesystem::path detectorPath;
    std::map<int, std::filesystem::path> recognizerPaths;
};

class InflightLimiter {
public:
    explicit InflightLimiter(int limit);
    void acquire();
    void release();

private:
    int limit_;
    int count_ = 0;
    std::mutex mutex_;
    std::condition_variable cv_;
};

struct TensorResult {
    std::vector<int64_t> shape;
    std::vector<float> values;
};

class AsyncModel {
public:
    AsyncModel(const std::filesystem::path& modelPath, int device, int bufferCount, bool useOrt);
    std::future<TensorResult> submit(cv::Mat input, InflightLimiter& limiter);
    std::vector<int64_t> inputShape() const;
    std::vector<int64_t> outputShape() const;
    const std::filesystem::path& path() const { return path_; }

private:
    struct Job;
    int onComplete(dxrt::TensorPtrs& outputs, void* userData);

    std::filesystem::path path_;
    std::unique_ptr<dxrt::InferenceEngine> engine_;
};

class OcrPipeline {
public:
    explicit OcrPipeline(Options options);
    OcrResult run(const cv::Mat& bgrImage);
    cv::Mat render(
        const cv::Mat& bgrImage,
        const OcrResult& result,
        int lineWidth = 2,
        const std::filesystem::path& fontPath = {}) const;
    const PipelineSelection& selection() const { return selection_; }

private:
    struct ResizeMetadata {
        int originalHeight = 0;
        int originalWidth = 0;
        int resizedHeight = 0;
        int resizedWidth = 0;
        int modelHeight = 0;
        int modelWidth = 0;
    };

    struct Detection {
        std::vector<cv::Point2f> polygon;
        float score = 0.0f;
    };

    struct CropPart {
        cv::Mat image;
        float overlapRatio = 0.0f;
    };

    struct DecodedPart {
        std::string text;
        float confidence = 0.0f;
        std::string model;
        float overlapRatio = 0.0f;
    };

    static PipelineSelection loadSelection(const Options& options);
    static std::filesystem::path resolvePath(
        const std::filesystem::path& root, const std::filesystem::path& path);
    void validateModels();

    static cv::Mat preprocessDetection(const cv::Mat& image, ResizeMetadata& metadata);
    std::vector<Detection> decodeDetection(const TensorResult& output, const ResizeMetadata& metadata) const;
    static cv::Mat perspectiveCrop(const cv::Mat& image, const std::vector<cv::Point2f>& polygon);
    static std::vector<CropPart> splitWideCrop(const cv::Mat& crop);
    std::pair<int, cv::Mat> preprocessRecognition(const cv::Mat& crop) const;
    std::pair<std::string, float> decodeCtc(const TensorResult& output) const;
    static std::string mergeStrings(const std::string& left, const std::string& right, float overlapRatio);
    static std::vector<std::string> utf8Codepoints(const std::string& text);

    static std::vector<cv::Point2f> orderPoints(const std::vector<cv::Point2f>& points);
    static float polygonScore(const cv::Mat& probability, const std::vector<cv::Point>& contour);
    static std::vector<cv::Point2f> expandedMinAreaBox(
        const std::vector<cv::Point>& contour, float unclipRatio, const cv::Size& bounds);
    static double elapsedMs(const std::chrono::steady_clock::time_point& start);

    Options options_;
    PipelineSelection selection_;
    std::unique_ptr<AsyncModel> detector_;
    std::map<int, std::unique_ptr<AsyncModel>> recognizers_;
    InflightLimiter detLimiter_;
    InflightLimiter recLimiter_;
    std::vector<std::string> vocabulary_;
    int blankIndex_ = -1;
    bool fastDetector_ = false;
    float binThreshold_ = 0.3f;
    float boxThreshold_ = 0.1f;
};

std::string resultToJson(
    const std::filesystem::path& input,
    const cv::Size& imageSize,
    const PipelineSelection& selection,
    const OcrResult& result);

}  // namespace doctr_ocr
