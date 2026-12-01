#include <dxrt/dxrt_cxx_api.h>
#include <opencv2/opencv.hpp>

#include "dx_brand_cv.hpp"
#include "dx_brand_qt.hpp"

#include <QApplication>
#include <QCloseEvent>
#include <QImage>
#include <QKeyEvent>
#include <QMetaObject>
#include <QPainter>
#include <QPushButton>
#include <QResizeEvent>
#include <QThread>
#include <QTimer>
#include <QWidget>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr const char* kWindowTitle = "AUTOWARE - EgoLanes + AutoSpeed";
constexpr int kDefaultQueueSize = 4;
constexpr int kDefaultBufferCount = 6;
constexpr int kDefaultLogInterval = 30;
constexpr int kDefaultOpenCvThreads = 1;
constexpr int kAutoSpeedClasses = 4;
constexpr int kPadValue = 114;
constexpr double kAutoSpeedFillAlpha = 0.14;

const std::array<cv::Scalar, 3> kLaneColorsBgr = {
    cv::Scalar(255, 153, 0),
    cv::Scalar(255, 56, 255),
    cv::Scalar(87, 255, 87),
};

const std::array<cv::Scalar, 4> kAutoSpeedColorsBgr = {
    cv::Scalar(128, 128, 128),
    cv::Scalar(0, 0, 255),
    cv::Scalar(0, 255, 255),
    cv::Scalar(255, 255, 0),
};

fs::path appRoot()
{
#ifdef AUTOWARE_ROOT_DIR
    return AUTOWARE_ROOT_DIR;
#else
    return fs::current_path();
#endif
}

bool fileExists(const fs::path& path)
{
    std::error_code ec;
    return fs::is_regular_file(path, ec);
}

fs::path firstExisting(const std::vector<fs::path>& candidates)
{
    for (const fs::path& candidate : candidates) {
        if (fileExists(candidate)) {
            return candidate.lexically_normal();
        }
        const fs::path rooted = appRoot() / candidate;
        if (fileExists(rooted)) {
            return rooted.lexically_normal();
        }
    }
    return candidates.empty() ? fs::path() : candidates.front();
}

fs::path resolvePath(const fs::path& path)
{
    if (fileExists(path)) {
        return path.lexically_normal();
    }
    const fs::path rooted = appRoot() / path;
    return fileExists(rooted) ? rooted.lexically_normal() : path;
}

void notifyLauncherReady()
{
    const char* readyPath = std::getenv("DX_LAUNCHER_READY_FILE");
    if (!readyPath || *readyPath == '\0') {
        return;
    }
    try {
        const fs::path path(readyPath);
        if (!path.parent_path().empty()) {
            fs::create_directories(path.parent_path());
        }
        std::ofstream output(path, std::ios::trunc);
        output << "ready\n";
    } catch (...) {
    }
}

struct Options {
    fs::path egoLanesModel;
    fs::path autoSpeedModel;
    fs::path videoPath;
    fs::path savePath;
    float laneThreshold = 0.0F;
    float scoreThreshold = 0.6F;
    float iouThreshold = 0.45F;
    int queueSize = kDefaultQueueSize;
    int bufferCount = kDefaultBufferCount;
    int deviceId = 0;
    int maxFrames = 0;
    int logInterval = kDefaultLogInterval;
    int openCvThreads = kDefaultOpenCvThreads;
    bool loop = false;
    bool noDisplay = false;
    bool benchmarkOnly = false;
    bool showExitButton = false;
};

void printUsage(const char* program)
{
    std::cout
        << "Usage: " << program << " [OPTIONS]\n"
        << "      --egolanes-model PATH  EgoLanes DXNN model\n"
        << "      --autospeed-model PATH AutoSpeed DXNN model\n"
        << "  -v, --video PATH           Input video\n"
        << "  -s, --save PATH            Save combined output video\n"
        << "      --lane-thres VALUE     EgoLanes threshold (default: 0)\n"
        << "      --score-thres VALUE    AutoSpeed score threshold (default: 0.6)\n"
        << "      --iou-thres VALUE      AutoSpeed NMS IoU threshold (default: 0.45)\n"
        << "  -q, --queue-size N         Paired async frame queue (default: 4)\n"
        << "      --buffer-count N       DXRT buffer count per model (default: 6)\n"
        << "  -d, --device N             NPU device ID (default: 0)\n"
        << "      --opencv-threads N     OpenCV CPU threads (default: 1)\n"
        << "      --loop                 Loop input video\n"
        << "      --max-frames N         Stop after N frames\n"
        << "      --log-interval N       Log every N completed frames\n"
        << "      --no-display           Disable Qt output\n"
        << "      --benchmark-only       Skip postprocess/render/save\n"
        << "      --exit-btn             Show the top-right exit button\n"
        << "  -h, --help                 Show this help\n";
}

int parseInt(const std::string& text, const char* option, int minimum)
{
    try {
        std::size_t used = 0;
        const int value = std::stoi(text, &used);
        if (used != text.size() || value < minimum) {
            throw std::invalid_argument("range");
        }
        return value;
    } catch (...) {
        throw std::runtime_error(std::string("Invalid ") + option + ": " + text);
    }
}

float parseFloat(const std::string& text, const char* option)
{
    try {
        std::size_t used = 0;
        const float value = std::stof(text, &used);
        if (used != text.size() || !std::isfinite(value)) {
            throw std::invalid_argument("range");
        }
        return value;
    } catch (...) {
        throw std::runtime_error(std::string("Invalid ") + option + ": " + text);
    }
}

bool parseArgs(int argc, char** argv, Options* options)
{
    const fs::path root = appRoot();
    options->egoLanesModel = firstExisting({
        (root / "../../workspace/models/automotive/EgoLanes_qat_bs1.dxnn").lexically_normal(),
        root / "../egolanes/EgoLanes_qat_bs1.dxnn",
    });
    options->autoSpeedModel = firstExisting({
        (root / "../../workspace/models/automotive/autospeed_2_batch1.dxnn").lexically_normal(),
        root / "../autospeed/deepx_code/autospeed_2_batch1.dxnn",
    });
    options->videoPath = firstExisting({root / "../egolanes/yolopv2.mp4"});

    const auto requireValue = [&](int* index, const char* option) -> std::string {
        if (*index + 1 >= argc) {
            throw std::runtime_error(std::string("Missing value for ") + option);
        }
        return argv[++(*index)];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return false;
        } else if (arg == "--egolanes-model") {
            options->egoLanesModel = requireValue(&i, arg.c_str());
        } else if (arg == "--autospeed-model") {
            options->autoSpeedModel = requireValue(&i, arg.c_str());
        } else if (arg == "-v" || arg == "--video") {
            options->videoPath = requireValue(&i, arg.c_str());
        } else if (arg == "-s" || arg == "--save") {
            options->savePath = requireValue(&i, arg.c_str());
        } else if (arg == "--lane-thres") {
            options->laneThreshold = parseFloat(requireValue(&i, arg.c_str()), arg.c_str());
        } else if (arg == "--score-thres") {
            options->scoreThreshold = parseFloat(requireValue(&i, arg.c_str()), arg.c_str());
        } else if (arg == "--iou-thres") {
            options->iouThreshold = parseFloat(requireValue(&i, arg.c_str()), arg.c_str());
        } else if (arg == "-q" || arg == "--queue-size") {
            options->queueSize = parseInt(requireValue(&i, arg.c_str()), arg.c_str(), 1);
        } else if (arg == "--buffer-count") {
            options->bufferCount = parseInt(requireValue(&i, arg.c_str()), arg.c_str(), 2);
        } else if (arg == "-d" || arg == "--device") {
            options->deviceId = parseInt(requireValue(&i, arg.c_str()), arg.c_str(), 0);
        } else if (arg == "--opencv-threads") {
            options->openCvThreads = parseInt(requireValue(&i, arg.c_str()), arg.c_str(), 1);
        } else if (arg == "--max-frames") {
            options->maxFrames = parseInt(requireValue(&i, arg.c_str()), arg.c_str(), 1);
        } else if (arg == "--log-interval") {
            options->logInterval = parseInt(requireValue(&i, arg.c_str()), arg.c_str(), 0);
        } else if (arg == "--loop") {
            options->loop = true;
        } else if (arg == "--no-display") {
            options->noDisplay = true;
        } else if (arg == "--benchmark-only") {
            options->benchmarkOnly = true;
        } else if (arg == "--exit-btn") {
            options->showExitButton = true;
        } else {
            throw std::runtime_error("Unknown option: " + arg);
        }
    }

    options->egoLanesModel = resolvePath(options->egoLanesModel);
    options->autoSpeedModel = resolvePath(options->autoSpeedModel);
    options->videoPath = resolvePath(options->videoPath);
    if (!options->savePath.empty() && options->savePath.extension().empty()) {
        options->savePath += ".avi";
    }
    if (options->scoreThreshold < 0.0F || options->scoreThreshold > 1.0F ||
        options->iouThreshold < 0.0F || options->iouThreshold > 1.0F) {
        throw std::runtime_error("AutoSpeed thresholds must be between 0 and 1");
    }
    if (options->queueSize > 16 || options->bufferCount > 64 || options->openCvThreads > 4) {
        throw std::runtime_error("queue-size <= 16, buffer-count <= 64, opencv-threads <= 4 required");
    }
    return true;
}

std::size_t elementCount(const std::vector<int64_t>& shape)
{
    std::size_t count = 1;
    for (const int64_t dim : shape) {
        if (dim <= 0) {
            throw std::runtime_error("Dynamic or invalid tensor shape is unsupported");
        }
        count *= static_cast<std::size_t>(dim);
    }
    return count;
}

void printTensorInfo(const char* model, const char* kind, const dxrt::Tensors& tensors)
{
    std::cout << model << " " << kind << " count=" << tensors.size() << std::endl;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        std::cout << "  #" << i << " type=" << tensors[i].type() << " shape=[";
        const auto& shape = tensors[i].shape();
        for (std::size_t j = 0; j < shape.size(); ++j) {
            std::cout << (j == 0 ? "" : ",") << shape[j];
        }
        std::cout << "]" << std::endl;
    }
}

struct InputInfo {
    int width = 0;
    int height = 0;
    bool nhwc = true;
    dxrt::DataType type = dxrt::DataType::NONE_TYPE;
    std::size_t elements = 0;
};

InputInfo inspectInput(dxrt::InferenceEngine& engine, const char* model)
{
    const dxrt::Tensors inputs = engine.GetInputs();
    if (inputs.empty()) {
        throw std::runtime_error(std::string(model) + " has no input tensor");
    }
    const auto& tensor = inputs.front();
    const auto& shape = tensor.shape();
    if (shape.size() != 4 || shape[0] != 1) {
        throw std::runtime_error(std::string(model) + " expects a batch-1 rank-4 input");
    }

    InputInfo info;
    info.type = tensor.type();
    info.elements = elementCount(shape);
    if (shape[3] == 3) {
        info.nhwc = true;
        info.height = static_cast<int>(shape[1]);
        info.width = static_cast<int>(shape[2]);
    } else if (shape[1] == 3) {
        info.nhwc = false;
        info.height = static_cast<int>(shape[2]);
        info.width = static_cast<int>(shape[3]);
    } else {
        throw std::runtime_error(std::string(model) + " input RGB axis was not found");
    }
    if (info.type != dxrt::DataType::UINT8 && info.type != dxrt::DataType::FLOAT) {
        throw std::runtime_error(std::string(model) + " supports only UINT8/FLOAT input");
    }
    return info;
}

void packRgb(
    const cv::Mat& rgb,
    const InputInfo& info,
    std::vector<std::uint8_t>* u8,
    std::vector<float>* fp32,
    void** pointer)
{
    const int plane = info.width * info.height;
    if (info.type == dxrt::DataType::UINT8) {
        u8->resize(info.elements);
        if (info.nhwc) {
            cv::Mat destination(info.height, info.width, CV_8UC3, u8->data());
            rgb.copyTo(destination);
        } else {
            for (int y = 0; y < info.height; ++y) {
                const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);
                for (int x = 0; x < info.width; ++x) {
                    for (int c = 0; c < 3; ++c) {
                        (*u8)[static_cast<std::size_t>(c * plane + y * info.width + x)] = row[x][c];
                    }
                }
            }
        }
        *pointer = u8->data();
        return;
    }

    fp32->resize(info.elements);
    if (info.nhwc) {
        cv::Mat destination(info.height, info.width, CV_32FC3, fp32->data());
        rgb.convertTo(destination, CV_32FC3, 1.0 / 255.0);
    } else {
        for (int y = 0; y < info.height; ++y) {
            const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);
            for (int x = 0; x < info.width; ++x) {
                for (int c = 0; c < 3; ++c) {
                    (*fp32)[static_cast<std::size_t>(c * plane + y * info.width + x)] =
                        row[x][c] / 255.0F;
                }
            }
        }
    }
    *pointer = fp32->data();
}

struct ModelInput {
    std::vector<std::uint8_t> u8;
    std::vector<float> fp32;
    void* pointer = nullptr;
};

void prepareEgoLanesInput(const cv::Mat& frame, const InputInfo& info, ModelInput* input)
{
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(info.width, info.height), 0.0, 0.0, cv::INTER_LINEAR);
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    packRgb(rgb, info, &input->u8, &input->fp32, &input->pointer);
}

struct LetterboxContext {
    int originalWidth = 0;
    int originalHeight = 0;
    float scale = 1.0F;
    int padX = 0;
    int padY = 0;
};

void prepareAutoSpeedInput(
    const cv::Mat& frame,
    const InputInfo& info,
    ModelInput* input,
    LetterboxContext* context)
{
    const float scale = std::min(
        static_cast<float>(info.width) / frame.cols,
        static_cast<float>(info.height) / frame.rows);
    const int resizedWidth = std::max(1, static_cast<int>(frame.cols * scale));
    const int resizedHeight = std::max(1, static_cast<int>(frame.rows * scale));
    const int padX = (info.width - resizedWidth) / 2;
    const int padY = (info.height - resizedHeight) / 2;

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(resizedWidth, resizedHeight), 0.0, 0.0, cv::INTER_LINEAR);
    cv::Mat canvas(info.height, info.width, CV_8UC3, cv::Scalar(kPadValue, kPadValue, kPadValue));
    cv::Mat destination = canvas(cv::Rect(padX, padY, resizedWidth, resizedHeight));
    cv::cvtColor(resized, destination, cv::COLOR_BGR2RGB);
    packRgb(canvas, info, &input->u8, &input->fp32, &input->pointer);
    *context = {frame.cols, frame.rows, scale, padX, padY};
}

struct LaneOutputView {
    const float* data = nullptr;
    int channels = 0;
    int height = 0;
    int width = 0;
    bool nchw = true;
};

LaneOutputView inspectLaneOutput(dxrt::Tensor* tensor)
{
    if (!tensor || !tensor->data() || tensor->type() != dxrt::DataType::FLOAT) {
        throw std::runtime_error("Invalid EgoLanes output tensor");
    }
    const auto& shape = tensor->shape();
    if (shape.size() != 4 || shape[0] != 1) {
        throw std::runtime_error("Expected EgoLanes output [1,C,H,W] or [1,H,W,C]");
    }
    LaneOutputView view;
    view.data = static_cast<const float*>(tensor->data());
    if (shape[1] > 0 && shape[1] <= 4) {
        view.nchw = true;
        view.channels = static_cast<int>(shape[1]);
        view.height = static_cast<int>(shape[2]);
        view.width = static_cast<int>(shape[3]);
    } else if (shape[3] > 0 && shape[3] <= 4) {
        view.nchw = false;
        view.height = static_cast<int>(shape[1]);
        view.width = static_cast<int>(shape[2]);
        view.channels = static_cast<int>(shape[3]);
    } else {
        throw std::runtime_error("EgoLanes class axis was not found");
    }
    return view;
}

struct RenderScratch {
    cv::Mat smallOverlay;
    cv::Mat mask;
    cv::Mat laneOverlay;
    cv::Mat autoTint;
    cv::Mat hudTint;
    cv::Mat legend;
    cv::Size legendFrameSize;
};

void renderEgoLanes(
    const cv::Mat& frame,
    dxrt::Tensor* tensor,
    float threshold,
    cv::Mat* rendered,
    RenderScratch* scratch)
{
    const LaneOutputView view = inspectLaneOutput(tensor);
    scratch->smallOverlay.create(view.height, view.width, CV_8UC3);
    scratch->smallOverlay.setTo(cv::Scalar(0, 0, 0));
    scratch->mask.create(view.height, view.width, CV_8UC1);

    for (int channel = 0; channel < std::min(3, view.channels); ++channel) {
        if (view.nchw) {
            const std::size_t offset = static_cast<std::size_t>(channel) * view.height * view.width;
            const cv::Mat values(
                view.height, view.width, CV_32F, const_cast<float*>(view.data + offset));
            cv::compare(values, threshold, scratch->mask, cv::CMP_GT);
        } else {
            const cv::Mat values(
                view.height,
                view.width,
                CV_MAKETYPE(CV_32F, view.channels),
                const_cast<float*>(view.data));
            cv::extractChannel(values, scratch->mask, channel);
            cv::compare(scratch->mask, threshold, scratch->mask, cv::CMP_GT);
        }
        scratch->smallOverlay.setTo(kLaneColorsBgr[static_cast<std::size_t>(channel)], scratch->mask);
    }

    scratch->laneOverlay.create(frame.size(), CV_8UC3);
    cv::resize(
        scratch->smallOverlay,
        scratch->laneOverlay,
        frame.size(),
        0.0,
        0.0,
        cv::INTER_NEAREST);
    cv::addWeighted(frame, 1.0, scratch->laneOverlay, 0.55, 0.0, *rendered);
}

struct AutoOutputView {
    const float* data = nullptr;
    int candidates = 0;
    int channels = 0;
    bool channelsFirst = true;
};

AutoOutputView inspectAutoOutput(dxrt::Tensor* tensor)
{
    if (!tensor || !tensor->data() || tensor->type() != dxrt::DataType::FLOAT) {
        throw std::runtime_error("Invalid AutoSpeed output tensor");
    }
    std::vector<int64_t> shape = tensor->shape();
    if (shape.size() == 3 && shape[0] == 1) {
        shape.erase(shape.begin());
    }
    if (shape.size() != 2) {
        throw std::runtime_error("Expected AutoSpeed output [1,C,N] or [1,N,C]");
    }
    AutoOutputView view;
    view.data = static_cast<const float*>(tensor->data());
    if (shape[0] == 4 + kAutoSpeedClasses || shape[0] < shape[1]) {
        view.channelsFirst = true;
        view.channels = static_cast<int>(shape[0]);
        view.candidates = static_cast<int>(shape[1]);
    } else {
        view.channelsFirst = false;
        view.candidates = static_cast<int>(shape[0]);
        view.channels = static_cast<int>(shape[1]);
    }
    if (view.channels < 4 + kAutoSpeedClasses) {
        throw std::runtime_error("AutoSpeed output has too few channels");
    }
    return view;
}

float autoValue(const AutoOutputView& view, int candidate, int channel)
{
    return view.channelsFirst
               ? view.data[static_cast<std::size_t>(channel) * view.candidates + candidate]
               : view.data[static_cast<std::size_t>(candidate) * view.channels + channel];
}

float sigmoid(float value)
{
    if (value >= 0.0F) {
        const float z = std::exp(-value);
        return 1.0F / (1.0F + z);
    }
    const float z = std::exp(value);
    return z / (1.0F + z);
}

struct Detection {
    float x1 = 0.0F;
    float y1 = 0.0F;
    float x2 = 0.0F;
    float y2 = 0.0F;
    float score = 0.0F;
    int classId = 0;
};

float intersectionOverUnion(const Detection& a, const Detection& b)
{
    const float width = std::max(0.0F, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float height = std::max(0.0F, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float intersection = width * height;
    const float areaA = std::max(0.0F, a.x2 - a.x1) * std::max(0.0F, a.y2 - a.y1);
    const float areaB = std::max(0.0F, b.x2 - b.x1) * std::max(0.0F, b.y2 - b.y1);
    return intersection / (areaA + areaB - intersection + 1e-9F);
}

std::vector<Detection> decodeAutoSpeed(
    dxrt::Tensor* tensor,
    const LetterboxContext& context,
    float scoreThreshold,
    float iouThreshold)
{
    const AutoOutputView output = inspectAutoOutput(tensor);
    std::vector<Detection> candidates;
    candidates.reserve(static_cast<std::size_t>(output.candidates / 8));

    for (int index = 0; index < output.candidates; ++index) {
        float bestScore = -std::numeric_limits<float>::infinity();
        int bestClass = 0;
        for (int classId = 0; classId < kAutoSpeedClasses; ++classId) {
            const float score = sigmoid(autoValue(output, index, 4 + classId));
            if (score > bestScore) {
                bestScore = score;
                bestClass = classId;
            }
        }
        if (!(bestScore > scoreThreshold)) {
            continue;
        }
        const float centerX = autoValue(output, index, 0);
        const float centerY = autoValue(output, index, 1);
        const float width = autoValue(output, index, 2);
        const float height = autoValue(output, index, 3);
        candidates.push_back({
            centerX - width * 0.5F,
            centerY - height * 0.5F,
            centerX + width * 0.5F,
            centerY + height * 0.5F,
            bestScore,
            bestClass,
        });
    }

    std::sort(candidates.begin(), candidates.end(), [](const Detection& a, const Detection& b) {
        return a.score > b.score;
    });
    std::vector<Detection> kept;
    kept.reserve(candidates.size());
    for (const Detection& candidate : candidates) {
        bool suppressed = false;
        for (const Detection& selected : kept) {
            if (intersectionOverUnion(candidate, selected) > iouThreshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(candidate);
        }
    }

    for (Detection& detection : kept) {
        detection.x1 = std::clamp(
            (detection.x1 - context.padX) / context.scale,
            0.0F,
            static_cast<float>(context.originalWidth));
        detection.x2 = std::clamp(
            (detection.x2 - context.padX) / context.scale,
            0.0F,
            static_cast<float>(context.originalWidth));
        detection.y1 = std::clamp(
            (detection.y1 - context.padY) / context.scale,
            0.0F,
            static_cast<float>(context.originalHeight));
        detection.y2 = std::clamp(
            (detection.y2 - context.padY) / context.scale,
            0.0F,
            static_cast<float>(context.originalHeight));
    }
    return kept;
}

struct RenderedDetection {
    cv::Rect box;
    int classId = 0;
};

void drawAutoSpeed(
    cv::Mat& frame,
    const std::vector<Detection>& detections,
    RenderScratch* scratch)
{
    if (detections.empty()) {
        return;
    }
    scratch->autoTint.create(frame.size(), frame.type());
    std::vector<RenderedDetection> rendered;
    rendered.reserve(detections.size());

    for (const Detection& detection : detections) {
        const int classId = detection.classId >= 0 && detection.classId < 4
                                ? detection.classId
                                : 0;
        const int left = std::clamp(static_cast<int>(std::floor(detection.x1)), 0, frame.cols);
        const int top = std::clamp(static_cast<int>(std::floor(detection.y1)), 0, frame.rows);
        const int right = std::clamp(static_cast<int>(std::ceil(detection.x2)), 0, frame.cols);
        const int bottom = std::clamp(static_cast<int>(std::ceil(detection.y2)), 0, frame.rows);
        if (right <= left || bottom <= top) {
            continue;
        }

        const cv::Rect box(left, top, right - left, bottom - top);
        const cv::Scalar color = kAutoSpeedColorsBgr[static_cast<std::size_t>(classId)];
        cv::Mat target = frame(box);
        cv::Mat tint = scratch->autoTint(box);
        tint.setTo(color);
        cv::addWeighted(
            target,
            1.0 - kAutoSpeedFillAlpha,
            tint,
            kAutoSpeedFillAlpha,
            0.0,
            target);
        cv::rectangle(frame, box, color, 1, cv::LINE_8);
        rendered.push_back({box, classId});
    }

    constexpr int padX = 4;
    constexpr int padY = 2;
    for (const int classId : {2, 1}) {
        for (const RenderedDetection& detection : rendered) {
            if (detection.classId != classId) {
                continue;
            }
            const char* label = classId == 1 ? "In Path" : "Cut In/Out";
            const double scaleX = static_cast<double>(detection.box.width) / 220.0;
            const double scaleY = static_cast<double>(detection.box.height) / 100.0;
            const double fontScale = std::clamp(std::min(scaleX, scaleY) * 0.65, 0.30, 0.75);
            const int textPx = static_cast<int>(std::lround(fontScale * 30.0));   // Pretendard, ~Hershey size
            int baseline = 0;
            const cv::Size text = dxbrand::textSize(label, textPx, dxbrand::Weight::Medium, &baseline);
            const int width = std::min(text.width + padX * 2, frame.cols);
            const int height = text.height + padY * 2;
            const int x = std::clamp(detection.box.x, 0, std::max(0, frame.cols - width));
            const int y = std::max(0, detection.box.y - height);
            const cv::Scalar color = kAutoSpeedColorsBgr[static_cast<std::size_t>(classId)];
            cv::rectangle(frame, cv::Rect(x, y, width, height), color, cv::FILLED, cv::LINE_8);
            dxbrand::drawText(
                frame,
                label,
                cv::Point(x + padX, y + padY + text.height),
                textPx,
                dxbrand::Weight::Medium,
                classId == 1 ? cv::Scalar(255, 255, 255) : cv::Scalar(20, 20, 20));
        }
    }
}

void blendPanel(cv::Mat& frame, const cv::Rect& requested, const cv::Scalar& color, RenderScratch* scratch)
{
    const cv::Rect panel = requested & cv::Rect(0, 0, frame.cols, frame.rows);
    if (panel.empty()) {
        return;
    }
    scratch->hudTint.create(frame.size(), frame.type());
    cv::Mat tint = scratch->hudTint(panel);
    tint.setTo(color);
    cv::Mat target = frame(panel);
    cv::addWeighted(target, 0.34, tint, 0.66, 0.0, target);
}

void drawHud(cv::Mat& frame, double fps, bool showExitButton, RenderScratch* scratch)
{
    if (frame.empty()) {
        return;
    }
    const double titleScale = std::clamp(frame.cols / 1700.0, 0.56, 0.82);
    const int titlePx = static_cast<int>(std::lround(titleScale * 30.0));   // Pretendard, ~Hershey size
    int baseline = 0;
    const cv::Size titleSize = dxbrand::textSize(kWindowTitle, titlePx, dxbrand::Weight::Bold, &baseline);
    // the official white DEEPX wordmark before the title: as tall as the capitals (>= 16 px),
    // with >= 0.5x its height of clear space around it
    const int logoH = std::max(16, titleSize.height);
    const int logoW = dxbrand::logoWidth(logoH);
    const int padX = std::max(16, logoH * 3 / 4);
    const int logoGap = logoW > 0 ? logoH : 0;
    const int titleW = padX + logoW + logoGap + titleSize.width + padX;
    const int titleH = std::max(titleSize.height + 22, logoH * 2 + 4);
    const int titleX = std::max(10, (frame.cols - titleW) / 2);
    const cv::Rect titlePanel(titleX, 12, std::min(titleW, frame.cols - titleX), titleH);
    blendPanel(frame, titlePanel, cv::Scalar(16, 20, 25), scratch);
    cv::rectangle(frame, titlePanel, cv::Scalar(85, 104, 122), 1, cv::LINE_8);
    cv::rectangle(
        frame,
        cv::Rect(titlePanel.x, titlePanel.y + titlePanel.height - 3, titlePanel.width, 3),
        dxbrand::cv_color::kBlue,   // #2949FF title rule
        cv::FILLED);
    if (logoW > 0) {
        dxbrand::drawLogo(frame, cv::Point(titlePanel.x + padX, titlePanel.y + (titleH - logoH) / 2), logoH);
    }
    dxbrand::drawText(
        frame,
        kWindowTitle,
        cv::Point(titlePanel.x + padX + logoW + logoGap, titlePanel.y + (titleH + titleSize.height) / 2),
        titlePx,
        dxbrand::Weight::Bold,
        cv::Scalar(244, 247, 250));

    constexpr int valuePx = 20;   // was Hershey SIMPLEX 0.68
    constexpr int panelW = 174;
    constexpr int panelH = 46;
    const int rightReserved = showExitButton ? 66 : 16;
    const int panelX = std::max(8, frame.cols - panelW - rightReserved);
    const cv::Rect fpsPanel(panelX, 12, std::min(panelW, frame.cols - panelX), panelH);
    blendPanel(frame, fpsPanel, cv::Scalar(16, 20, 25), scratch);
    cv::rectangle(frame, fpsPanel, cv::Scalar(85, 104, 122), 1, cv::LINE_8);
    cv::rectangle(
        frame,
        cv::Rect(fpsPanel.x, fpsPanel.y, 4, fpsPanel.height),
        dxbrand::cv_color::kYellow,   // #FBCD06
        cv::FILLED);

    std::ostringstream value;
    value << "FPS: " << std::fixed << std::setprecision(1) << fps;
    int valueBaseline = 0;
    const cv::Size valueSize = dxbrand::textSize(value.str(), valuePx, dxbrand::Weight::SemiBold, &valueBaseline);
    dxbrand::drawText(
        frame,
        value.str(),
        cv::Point(
            fpsPanel.x + (fpsPanel.width - valueSize.width) / 2,
            fpsPanel.y + (fpsPanel.height + valueSize.height) / 2),
        valuePx,
        dxbrand::Weight::SemiBold,
        cv::Scalar(245, 248, 250));
}

void buildLegend(const cv::Size& frameSize, RenderScratch* scratch)
{
    const double uiScale = std::clamp(frameSize.width / 1280.0, 0.75, 1.5);
    const int panelWidth = static_cast<int>(299 * uiScale);
    const int panelHeight = static_cast<int>(252 * uiScale);
    scratch->legend.create(panelHeight, panelWidth, CV_8UC3);
    scratch->legend.setTo(cv::Scalar(16, 20, 25));
    scratch->legendFrameSize = frameSize;

    // Pretendard sizes matching the old Hershey SIMPLEX scales (px ~ 30 * scale)
    const int modelPx = static_cast<int>(std::lround(0.56 * uiScale * 30.0));
    const int descriptionPx = static_cast<int>(std::lround(0.36 * uiScale * 30.0));
    const int itemPx = static_cast<int>(std::lround(0.42 * uiScale * 30.0));
    const int left = static_cast<int>(18 * uiScale);
    const int dotX = left + static_cast<int>(4 * uiScale);
    const int colorX = left + static_cast<int>(18 * uiScale);
    const int itemDescriptionX = left + static_cast<int>(102 * uiScale);
    const int dotRadius = std::max(3, static_cast<int>(4 * uiScale));
    const cv::Scalar modelColor(238, 244, 248);
    const cv::Scalar modelDescriptionColor(154, 176, 190);
    const cv::Scalar itemDescriptionColor(198, 210, 218);

    cv::rectangle(
        scratch->legend,
        cv::Rect(0, 0, panelWidth, panelHeight),
        cv::Scalar(85, 104, 122),
        1,
        cv::LINE_8);

    const auto drawModelHeader = [&](const char* title,
                                     const char* description,
                                     int titleY,
                                     int descriptionY,
                                     const cv::Scalar& accent) {
        const int barWidth = std::max(3, static_cast<int>(4 * uiScale));
        const int barTop = titleY - static_cast<int>(17 * uiScale);
        const int barHeight = static_cast<int>(29 * uiScale);
        cv::rectangle(
            scratch->legend,
            cv::Rect(static_cast<int>(8 * uiScale), barTop, barWidth, barHeight),
            accent,
            cv::FILLED);
        dxbrand::drawText(scratch->legend, title, cv::Point(left, titleY), modelPx,
                          dxbrand::Weight::Bold, modelColor);
        dxbrand::drawText(scratch->legend, description, cv::Point(left, descriptionY), descriptionPx,
                          dxbrand::Weight::Regular, modelDescriptionColor);
    };

    const auto drawItem = [&](int y,
                              const char* colorName,
                              const char* description,
                              const cv::Scalar& color) {
        cv::circle(
            scratch->legend,
            cv::Point(dotX, y - static_cast<int>(4 * uiScale)),
            dotRadius,
            color,
            cv::FILLED,
            cv::LINE_AA);
        dxbrand::drawText(scratch->legend, colorName, cv::Point(colorX, y), itemPx,
                          dxbrand::Weight::SemiBold, color);
        dxbrand::drawText(scratch->legend, description, cv::Point(itemDescriptionX, y), itemPx,
                          dxbrand::Weight::Regular, itemDescriptionColor);
    };

    drawModelHeader(
        "EgoLanes",
        "Driving path & nearby lane detection",
        static_cast<int>(25 * uiScale),
        static_cast<int>(44 * uiScale),
        kLaneColorsBgr[0]);
    drawItem(static_cast<int>(68 * uiScale), "BLUE", "Ego Path - Left", kLaneColorsBgr[0]);
    drawItem(static_cast<int>(90 * uiScale), "PINK", "Ego Path - Right", kLaneColorsBgr[1]);
    drawItem(static_cast<int>(112 * uiScale), "GREEN", "Nearby Lanes", kLaneColorsBgr[2]);

    const int separatorY = static_cast<int>(126 * uiScale);
    cv::line(
        scratch->legend,
        cv::Point(left, separatorY),
        cv::Point(panelWidth - left, separatorY),
        cv::Scalar(61, 75, 86),
        1,
        cv::LINE_8);

    drawModelHeader(
        "AutoSpeed",
        "Path-aware traffic detection",
        static_cast<int>(151 * uiScale),
        static_cast<int>(170 * uiScale),
        kAutoSpeedColorsBgr[2]);
    drawItem(static_cast<int>(194 * uiScale), "RED", "In Path", kAutoSpeedColorsBgr[1]);
    drawItem(static_cast<int>(216 * uiScale), "YELLOW", "Cut In/Out", kAutoSpeedColorsBgr[2]);
    drawItem(static_cast<int>(238 * uiScale), "CYAN", "Other Lane", kAutoSpeedColorsBgr[3]);
}

void drawLegend(cv::Mat& frame, RenderScratch* scratch)
{
    if (scratch->legend.empty() || scratch->legendFrameSize != frame.size()) {
        buildLegend(frame.size(), scratch);
    }
    constexpr int margin = 16;
    const int x = margin;
    const int y = std::max(0, frame.rows - scratch->legend.rows - margin);
    const cv::Rect targetRect(x, y, scratch->legend.cols, scratch->legend.rows);
    cv::Mat target = frame(targetRect);
    cv::addWeighted(target, 0.24, scratch->legend, 0.76, 0.0, target);
}

class FrameMailbox {
public:
    QImage acquire(int width, int height)
    {
        QImage image;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!reusable_.empty()) {
                image = std::move(reusable_.back());
                reusable_.pop_back();
            }
        }
        if (image.size() != QSize(width, height) || image.format() != QImage::Format_BGR888) {
            image = QImage(width, height, QImage::Format_BGR888);
        }
        if (image.isNull()) {
            throw std::bad_alloc();
        }
        return image;
    }

    void publish(QImage image)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (hasFrame_ && !latest_.isNull()) {
            reusable_.push_back(std::move(latest_));
        }
        latest_ = std::move(image);
        hasFrame_ = true;
    }

    bool takeLatest(QImage* displayed)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!hasFrame_) {
            return false;
        }
        if (!displayed->isNull()) {
            reusable_.push_back(std::move(*displayed));
        }
        *displayed = std::move(latest_);
        hasFrame_ = false;
        return true;
    }

private:
    std::mutex mutex_;
    QImage latest_;
    std::vector<QImage> reusable_;
    bool hasFrame_ = false;
};

class AutowareWindow : public QWidget {
public:
    explicit AutowareWindow(
        FrameMailbox* mailbox,
        bool showExitButton,
        QWidget* parent = nullptr)
        : QWidget(parent), mailbox_(mailbox)
    {
        setWindowTitle(kWindowTitle);
        setWindowFlags(Qt::Window | Qt::FramelessWindowHint);
        setAttribute(Qt::WA_OpaquePaintEvent, true);
        setFocusPolicy(Qt::StrongFocus);

        if (showExitButton) {
            exitButton_ = new QPushButton("X", this);
            exitButton_->setFixedSize(38, 38);
            exitButton_->setFocusPolicy(Qt::NoFocus);
            exitButton_->setCursor(Qt::PointingHandCursor);
            exitButton_->setStyleSheet(R"(
                QPushButton {
                    color: rgba(255, 255, 255, 225);
                    background-color: rgba(14, 18, 22, 190);
                    border: 1px solid rgba(255, 255, 255, 65);
                    border-radius: 6px;
                    font-size: 17px;
                    font-weight: 600;
                }
                QPushButton:hover { background-color: rgba(219, 15, 113, 230); }
                QPushButton:pressed { background-color: rgba(130, 12, 74, 240); }
            )");
            connect(exitButton_, &QPushButton::clicked, this, &QWidget::close);
        }

        auto* timer = new QTimer(this);
        timer->setTimerType(Qt::PreciseTimer);
        timer->setInterval(16);
        connect(timer, &QTimer::timeout, this, [this] {
            if (mailbox_ && mailbox_->takeLatest(&frame_)) {
                if (!launcherNotified_) {
                    notifyLauncherReady();
                    launcherNotified_ = true;
                }
                update();
            }
        });
        timer->start();
    }

    void setStopCallback(std::function<void()> callback)
    {
        stopCallback_ = std::move(callback);
    }

protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter painter(this);
        painter.fillRect(rect(), Qt::black);
        if (!frame_.isNull()) {
            const QSize fitted = frame_.size().scaled(size(), Qt::KeepAspectRatio);
            const QRect target(
                (width() - fitted.width()) / 2,
                (height() - fitted.height()) / 2,
                fitted.width(),
                fitted.height());
            painter.drawImage(target, frame_);
        }
    }

    void resizeEvent(QResizeEvent* event) override
    {
        QWidget::resizeEvent(event);
        if (exitButton_) {
            exitButton_->move(width() - exitButton_->width() - 16, 16);
            exitButton_->raise();
        }
    }

    void keyPressEvent(QKeyEvent* event) override
    {
        if (event->key() == Qt::Key_Escape || event->key() == Qt::Key_Q) {
            close();
            return;
        }
        QWidget::keyPressEvent(event);
    }

    void closeEvent(QCloseEvent* event) override
    {
        if (stopCallback_) {
            stopCallback_();
        }
        QWidget::closeEvent(event);
    }

private:
    FrameMailbox* mailbox_ = nullptr;
    QPushButton* exitButton_ = nullptr;
    QImage frame_;
    std::function<void()> stopCallback_;
    bool launcherNotified_ = false;
};

struct PairedJob {
    int frameIndex = 0;
    int egoJobId = -1;
    int autoJobId = -1;
    cv::Mat frame;
    ModelInput egoInput;
    ModelInput autoInput;
    LetterboxContext letterbox;
    std::chrono::steady_clock::time_point egoSubmittedAt;
    std::chrono::steady_clock::time_point autoSubmittedAt;
};

class AutowareWorker : public QThread {
public:
    AutowareWorker(Options options, FrameMailbox* mailbox, QObject* parent = nullptr)
        : QThread(parent), options_(std::move(options)), mailbox_(mailbox)
    {
    }

    void requestStop()
    {
        stopRequested_.store(true, std::memory_order_relaxed);
    }

    void setFinishedCallback(std::function<void()> callback)
    {
        finishedCallback_ = std::move(callback);
    }

    bool failed() const
    {
        return failed_.load(std::memory_order_relaxed);
    }

protected:
    void run() override
    {
        try {
            runPipeline();
        } catch (const std::exception& error) {
            failed_.store(true, std::memory_order_relaxed);
            std::cerr << "AUTOWARE error: " << error.what() << std::endl;
        }
        if (finishedCallback_) {
            finishedCallback_();
        }
    }

private:
    cv::VideoWriter createWriter(double fps, const cv::Size& size)
    {
        cv::VideoWriter writer;
        if (options_.savePath.empty() || options_.benchmarkOnly) {
            return writer;
        }
        if (!options_.savePath.parent_path().empty()) {
            std::error_code ec;
            fs::create_directories(options_.savePath.parent_path(), ec);
        }
        const std::string extension = options_.savePath.extension().string();
        const int codec = extension == ".mp4" || extension == ".MP4"
                              ? cv::VideoWriter::fourcc('m', 'p', '4', 'v')
                              : cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
        writer.open(options_.savePath.string(), codec, fps, size);
        if (!writer.isOpened()) {
            throw std::runtime_error("Cannot create output video: " + options_.savePath.string());
        }
        return writer;
    }

    void runPipeline()
    {
        if (!fileExists(options_.egoLanesModel)) {
            throw std::runtime_error("EgoLanes model not found: " + options_.egoLanesModel.string());
        }
        if (!fileExists(options_.autoSpeedModel)) {
            throw std::runtime_error("AutoSpeed model not found: " + options_.autoSpeedModel.string());
        }
        if (!fileExists(options_.videoPath)) {
            throw std::runtime_error("Video not found: " + options_.videoPath.string());
        }

        cv::setNumThreads(options_.openCvThreads);

        dxrt::InferenceOption egoOption;
        egoOption.bufferCount = options_.bufferCount;
        egoOption.boundOption = dxrt::InferenceOption::BOUND_OPTION::NPU_ALL;
        egoOption.devices = {options_.deviceId};
        egoOption.useORT = false;

        dxrt::InferenceOption autoOption = egoOption;
        autoOption.useORT = true;

        dxrt::InferenceEngine egoEngine(options_.egoLanesModel.string(), egoOption);
        dxrt::InferenceEngine autoEngine(options_.autoSpeedModel.string(), autoOption);
        printTensorInfo("EgoLanes", "inputs", egoEngine.GetInputs());
        printTensorInfo("EgoLanes", "outputs", egoEngine.GetOutputs());
        printTensorInfo("AutoSpeed", "inputs", autoEngine.GetInputs());
        printTensorInfo("AutoSpeed", "outputs", autoEngine.GetOutputs());
        const InputInfo egoInputInfo = inspectInput(egoEngine, "EgoLanes");
        const InputInfo autoInputInfo = inspectInput(autoEngine, "AutoSpeed");

        cv::VideoCapture capture(options_.videoPath.string());
        if (!capture.isOpened()) {
            throw std::runtime_error("Cannot open video: " + options_.videoPath.string());
        }
        const int sourceWidth = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH));
        const int sourceHeight = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT));
        double sourceFps = capture.get(cv::CAP_PROP_FPS);
        if (!(sourceFps > 0.0)) {
            sourceFps = 30.0;
        }
        cv::VideoWriter writer = createWriter(sourceFps, cv::Size(sourceWidth, sourceHeight));

        std::cout << "EgoLanes: " << options_.egoLanesModel << std::endl;
        std::cout << "AutoSpeed: " << options_.autoSpeedModel << std::endl;
        std::cout << "Video: " << options_.videoPath << " " << sourceWidth << "x" << sourceHeight
                  << " @ " << sourceFps << " FPS" << std::endl;
        std::cout << "Dual async queue=" << options_.queueSize
                  << " buffers/model=" << options_.bufferCount
                  << " OpenCV_threads=" << options_.openCvThreads << std::endl;

        const auto startedAt = std::chrono::steady_clock::now();
        std::deque<PairedJob> jobs;
        int nextFrameIndex = 0;
        int completedFrames = 0;
        bool sourceEnded = false;
        double egoLatencyTotal = 0.0;
        double autoLatencyTotal = 0.0;
        double postTotal = 0.0;
        RenderScratch scratch;
        cv::Mat headlessFrame;

        const auto readFrame = [&]() -> cv::Mat {
            cv::Mat frame;
            if (capture.read(frame) && !frame.empty()) {
                return frame;
            }
            if (!options_.loop || stopRequested_.load(std::memory_order_relaxed)) {
                return {};
            }
            capture.set(cv::CAP_PROP_POS_FRAMES, 0);
            return capture.read(frame) && !frame.empty() ? frame : cv::Mat();
        };

        const auto submitOne = [&]() -> bool {
            if (options_.maxFrames > 0 && nextFrameIndex >= options_.maxFrames) {
                sourceEnded = true;
                return false;
            }
            cv::Mat frame = readFrame();
            if (frame.empty()) {
                sourceEnded = true;
                return false;
            }

            jobs.emplace_back();
            PairedJob& job = jobs.back();
            job.frameIndex = nextFrameIndex++;
            job.frame = std::move(frame);
            prepareEgoLanesInput(job.frame, egoInputInfo, &job.egoInput);
            prepareAutoSpeedInput(job.frame, autoInputInfo, &job.autoInput, &job.letterbox);

            // Alternate submission order per frame to avoid favoring either
            // model when both share the same NPU device.
            if ((job.frameIndex & 1) == 0) {
                job.egoSubmittedAt = std::chrono::steady_clock::now();
                job.egoJobId = egoEngine.RunAsync(job.egoInput.pointer, nullptr, nullptr);
                job.autoSubmittedAt = std::chrono::steady_clock::now();
                job.autoJobId = autoEngine.RunAsync(job.autoInput.pointer, nullptr, nullptr);
            } else {
                job.autoSubmittedAt = std::chrono::steady_clock::now();
                job.autoJobId = autoEngine.RunAsync(job.autoInput.pointer, nullptr, nullptr);
                job.egoSubmittedAt = std::chrono::steady_clock::now();
                job.egoJobId = egoEngine.RunAsync(job.egoInput.pointer, nullptr, nullptr);
            }
            return true;
        };

        while (!stopRequested_.load(std::memory_order_relaxed)) {
            while (!sourceEnded && static_cast<int>(jobs.size()) < options_.queueSize &&
                   !stopRequested_.load(std::memory_order_relaxed)) {
                submitOne();
            }
            if (jobs.empty()) {
                break;
            }

            PairedJob job = std::move(jobs.front());
            jobs.pop_front();
            dxrt::TensorPtrs egoOutputs = egoEngine.Wait(job.egoJobId);
            const auto egoDoneAt = std::chrono::steady_clock::now();
            dxrt::TensorPtrs autoOutputs = autoEngine.Wait(job.autoJobId);
            const auto autoDoneAt = std::chrono::steady_clock::now();
            ++completedFrames;

            const double egoLatency = std::chrono::duration<double, std::milli>(
                                          egoDoneAt - job.egoSubmittedAt)
                                          .count();
            const double autoLatency = std::chrono::duration<double, std::milli>(
                                           autoDoneAt - job.autoSubmittedAt)
                                           .count();
            egoLatencyTotal += egoLatency;
            autoLatencyTotal += autoLatency;
            const double egoElapsed = std::chrono::duration<double>(egoDoneAt - startedAt).count();
            const double autoElapsed = std::chrono::duration<double>(autoDoneAt - startedAt).count();
            const double egoFps = egoElapsed > 0.0 ? completedFrames / egoElapsed : 0.0;
            const double autoFps = autoElapsed > 0.0 ? completedFrames / autoElapsed : 0.0;

            while (!sourceEnded && static_cast<int>(jobs.size()) < options_.queueSize &&
                   !stopRequested_.load(std::memory_order_relaxed)) {
                submitOne();
            }

            double postMs = 0.0;
            std::size_t detections = 0;
            if (!options_.benchmarkOnly) {
                if (egoOutputs.empty() || autoOutputs.empty()) {
                    throw std::runtime_error("A model returned no output tensor");
                }
                const auto postStartedAt = std::chrono::steady_clock::now();
                QImage displayBuffer;
                cv::Mat rendered;
                if (!options_.noDisplay && mailbox_) {
                    displayBuffer = mailbox_->acquire(job.frame.cols, job.frame.rows);
                    rendered = cv::Mat(
                        job.frame.rows,
                        job.frame.cols,
                        CV_8UC3,
                        displayBuffer.bits(),
                        static_cast<std::size_t>(displayBuffer.bytesPerLine()));
                } else {
                    headlessFrame.create(job.frame.size(), CV_8UC3);
                    rendered = headlessFrame;
                }

                renderEgoLanes(
                    job.frame,
                    egoOutputs.front().get(),
                    options_.laneThreshold,
                    &rendered,
                    &scratch);
                const std::vector<Detection> decoded = decodeAutoSpeed(
                    autoOutputs.front().get(),
                    job.letterbox,
                    options_.scoreThreshold,
                    options_.iouThreshold);
                detections = decoded.size();
                drawAutoSpeed(rendered, decoded, &scratch);
                drawLegend(rendered, &scratch);
                drawHud(rendered, autoFps, options_.showExitButton, &scratch);
                postMs = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - postStartedAt)
                             .count();
                postTotal += postMs;

                if (writer.isOpened()) {
                    writer.write(rendered);
                }
                if (!options_.noDisplay && mailbox_) {
                    mailbox_->publish(std::move(displayBuffer));
                }
            }

            if (options_.logInterval > 0 && completedFrames % options_.logInterval == 0) {
                std::cout << "frame " << completedFrames
                          << ": EgoLanes=" << std::fixed << std::setprecision(2) << egoFps
                          << " FPS/" << egoLatency << " ms"
                          << " AutoSpeed=" << autoFps << " FPS/" << autoLatency << " ms"
                          << " post=" << postMs << " ms avg=" << postTotal / completedFrames
                          << " det=" << detections
                          << " paired_in_flight=" << jobs.size() << "/" << options_.queueSize
                          << std::endl;
            }
        }

        while (!jobs.empty()) {
            try {
                egoEngine.Wait(jobs.front().egoJobId);
            } catch (...) {
            }
            try {
                autoEngine.Wait(jobs.front().autoJobId);
            } catch (...) {
            }
            jobs.pop_front();
        }
        writer.release();
        capture.release();

        const double elapsed = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - startedAt)
                                   .count();
        std::cout << "Done. paired_frames=" << completedFrames
                  << " throughput=" << (elapsed > 0.0 ? completedFrames / elapsed : 0.0)
                  << " FPS EgoLanes_latency_avg="
                  << (completedFrames > 0 ? egoLatencyTotal / completedFrames : 0.0)
                  << " ms AutoSpeed_latency_avg="
                  << (completedFrames > 0 ? autoLatencyTotal / completedFrames : 0.0)
                  << " ms elapsed=" << elapsed << " s" << std::endl;
    }

    Options options_;
    FrameMailbox* mailbox_ = nullptr;
    std::atomic_bool stopRequested_{false};
    std::atomic_bool failed_{false};
    std::function<void()> finishedCallback_;
};

}  // namespace

int main(int argc, char** argv)
{
    Options options;
    try {
        if (!parseArgs(argc, argv, &options)) {
            return 0;
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        printUsage(argv[0]);
        return 2;
    }

    if (options.benchmarkOnly) {
        options.noDisplay = true;
    }

    FrameMailbox mailbox;
    if (options.noDisplay) {
        AutowareWorker worker(options, &mailbox);
        worker.start();
        worker.wait();
        return worker.failed() ? 1 : 0;
    }

    QApplication application(argc, argv);
    dxbrand::qt::applyFont(application);   // Pretendard
    application.setApplicationName("AUTOWARE Demo");
    application.setQuitOnLastWindowClosed(true);

    AutowareWindow window(&mailbox, options.showExitButton);
    AutowareWorker worker(options, &mailbox);
    window.setStopCallback([&worker] { worker.requestStop(); });
    worker.setFinishedCallback([&application] {
        QMetaObject::invokeMethod(&application, "quit", Qt::QueuedConnection);
    });

    window.showFullScreen();
    worker.start();
    const int result = application.exec();
    worker.requestStop();
    worker.wait();
    return worker.failed() ? 1 : result;
}
