#include "ocr_engine.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace camocr {

DocTrOcrEngine::DocTrOcrEngine(const EngineOptions& options)
{
    if (options.pipelineId < 1 || options.pipelineId > 10) {
        throw std::runtime_error("docTR pipeline ID must be in 1..10");
    }
    doctr_ocr::Options core;
    core.repositoryRoot = options.modelDir;
    core.configPath = options.configPath;
    core.pipelineId = options.pipelineId;
    core.device = options.device;
    core.detBufferCount = options.detAsyncQueueSize;
    core.recBufferCount = options.recAsyncQueueSize;
    core.maxRecInflight = std::min(options.maxRecInflight,
                                  options.recAsyncQueueSize);
    core.useOrt = options.useOrt;
    core.debug = options.debug;
    pipeline_ = std::make_unique<doctr_ocr::OcrPipeline>(std::move(core));
}

int DocTrOcrEngine::utf8Length(const std::string& text)
{
    int count = 0;
    for (const unsigned char byte : text) {
        if ((byte & 0xc0U) != 0x80U) {
            ++count;
        }
    }
    return count;
}

OcrResult DocTrOcrEngine::run(const cv::Mat& bgrImage)
{
    if (bgrImage.empty()) {
        throw std::runtime_error("Cannot run docTR OCR on an empty image");
    }

    const doctr_ocr::OcrResult core = pipeline_->run(bgrImage);
    OcrResult result;
    result.preprocessedImage = bgrImage.clone();
    result.boxes.reserve(core.items.size());
    result.texts.reserve(core.items.size());

    int totalCrops = 0;
    for (std::size_t index = 0; index < core.items.size(); ++index) {
        const doctr_ocr::OcrItem& item = core.items[index];
        result.boxes.push_back(item.polygon);
        result.texts.push_back({static_cast<int>(index), item.polygon,
                                item.text, item.recognitionConfidence});
        result.perf.totalChars += utf8Length(item.text);
        totalCrops += static_cast<int>(item.recognitionModels.size());
    }

    result.perf.detTimeMs = core.timings.detectionPreprocessMs +
                            core.timings.detectionInferenceMs +
                            core.timings.detectionPostprocessMs;
    result.perf.recTimeMs = core.timings.recognitionCropMs +
                            core.timings.recognitionInferenceDecodeMs;
    result.perf.e2eTimeMs = core.timings.e2eMs;
    result.perf.numBoxes = static_cast<int>(core.items.size());
    result.perf.numCrops = totalCrops;
    if (result.perf.e2eTimeMs > 0.0) {
        result.perf.cps = result.perf.totalChars * 1000.0 /
                          result.perf.e2eTimeMs;
    }
    return result;
}

const doctr_ocr::PipelineSelection& DocTrOcrEngine::selection() const
{
    return pipeline_->selection();
}

}  // namespace camocr
