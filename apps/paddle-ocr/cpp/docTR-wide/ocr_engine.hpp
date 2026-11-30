#pragma once

#include "ocr_pipeline.hpp"

#include <opencv2/opencv.hpp>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace camocr {

struct OcrText {
    int bboxIndex = -1;
    std::vector<cv::Point2f> bbox;
    std::string text;
    double score = 0.0;
};

struct PerfStats {
    double detTimeMs = 0.0;
    double recTimeMs = 0.0;
    double e2eTimeMs = 0.0;
    double cps = 0.0;
    int totalChars = 0;
    int numBoxes = 0;
    int numCrops = 0;
};

struct OcrResult {
    cv::Mat preprocessedImage;
    std::vector<std::vector<cv::Point2f>> boxes;
    std::vector<OcrText> texts;
    PerfStats perf;
};

struct EngineOptions {
    std::filesystem::path rootDir;
    std::filesystem::path assetsDir;
    std::filesystem::path modelDir;
    std::filesystem::path configPath;
    int pipelineId = 10;
    int device = 0;
    int detAsyncQueueSize = 2;
    int recAsyncQueueSize = 6;
    int maxRecInflight = 6;
    bool useOrt = true;
    bool debug = false;
};

inline constexpr int kDetAsyncQueueMax = 4;
inline constexpr int kDetAsyncQueueDefault = 2;
inline constexpr int kRecAsyncQueueMax = 10;
inline constexpr int kRecAsyncQueueDefault = 6;

class DocTrOcrEngine {
public:
    explicit DocTrOcrEngine(const EngineOptions& options);
    OcrResult run(const cv::Mat& bgrImage);
    const doctr_ocr::PipelineSelection& selection() const;

private:
    static int utf8Length(const std::string& text);

    std::unique_ptr<doctr_ocr::OcrPipeline> pipeline_;
};

}  // namespace camocr
