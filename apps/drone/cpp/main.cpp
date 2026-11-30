#include <dxrt/dxrt_cxx_api.h>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include "dx_brand_qt.hpp"

#include <QApplication>
#include <QCoreApplication>
#include <QImage>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QMetaObject>
#include <QPainter>
#include <QRegion>
#include <QResizeEvent>
#include <QTimer>
#include <QWidget>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kTemplateSize = 112;
constexpr int kSearchSize = 224;
constexpr float kTemplateFactor = 2.0f;
constexpr float kSearchFactor = 3.5f;
constexpr int kDefaultUpdateInterval = 10;
constexpr float kTemplateUpdateThreshold = 0.9f;
constexpr float kMaxScoreDecay = 1.0f;
constexpr float kDefaultTrackLowScore = 0.3f;
constexpr float kDefaultTrackHighScore = 0.95f;
constexpr float kDefaultRecoverySearchFactor = 4.5f;
constexpr float kRecoverySearchFactorStep = 0.25f;
constexpr float kMediumConfidenceMaxCenterShift = 2.0f;
constexpr float kMediumConfidenceMinScale = 0.5f;
constexpr float kMediumConfidenceMaxScale = 2.0f;
constexpr float kMaxBBoxOccupancy = 0.50f;
constexpr float kMaxAppearanceDistance = 0.42f;
constexpr int kAppearanceSignatureGrid = 16;
constexpr int kMaxLowConfidenceFrames = 1000;
constexpr float kClipMargin = 10.0f;
constexpr int kExitButtonWidth = 32;
constexpr int kExitButtonHeight = 28;
constexpr int kExitButtonMargin = 14;
constexpr int kTemplatePopupDurationMs = 2500;
// camera mode asked for when --width / --height are not given (and the first fallback size)
constexpr int kDefaultCameraWidth = 1280;
constexpr int kDefaultCameraHeight = 720;
constexpr double kCameraFps = 30.0;
// MixFormerV2's preprocessing (lib/test/tracker/tracker_utils.py): RGB / 255, then the ImageNet
// mean and standard deviation. The DXNN model starts with the patch-embedding Conv, so the
// normalization is not inside it; the app does it (--input-norm none for a model that has it).
constexpr std::array<float, 3> kInputMean{0.485f, 0.456f, 0.406f};
constexpr std::array<float, 3> kInputStd{0.229f, 0.224f, 0.225f};

// a model-input value back to 0..1 (for previews and colour signatures)
inline float tensor_to_unit(float value, int channel, bool normalized)
{
    return normalized ? value * kInputStd[static_cast<std::size_t>(channel)] +
                            kInputMean[static_cast<std::size_t>(channel)]
                      : value;
}

void notify_launcher_ready()
{
    const char* path = std::getenv("DX_LAUNCHER_READY_FILE");
    if (path == nullptr || *path == '\0') {
        return;
    }
    std::ofstream ready(path, std::ios::trunc);
    if (ready) {
        ready << "ready\n";
    }
}

enum class Backend {
    Onnx,
    Dxnn,
};

struct AppOptions {
    Backend backend = Backend::Onnx;
    std::string backend_name = "onnx";
    std::string model_path = "mixformer_sim.onnx";
    std::string video_path = "video1.mp4";
    bool use_camera = false;
    int camera_index = 0;
    int camera_width = 0;
    int camera_height = 0;
    bool full_screen = false;
    bool show_exit_button = false;
    bool loop = false;
    bool auto_chick = false;
    bool debug = false;
    std::string track_log_path;   // --track-log: one CSV line per tracked frame
    bool normalize_input = true;  // --input-norm imagenet (default) | none
    bool perf = false;            // --perf: print the time of each stage every 150 frames
    float track_low_score = kDefaultTrackLowScore;
    float track_high_score = kDefaultTrackHighScore;
    float recovery_search_factor = kDefaultRecoverySearchFactor;
};

struct TensorOutput {
    std::vector<int64_t> shape;
    std::vector<float> values;
};

struct CropTensor {
    std::vector<float> tensor;
    float resize_factor = 1.0f;
};

struct InputView {
    const float* data = nullptr;
    std::size_t count = 0;
    std::array<int64_t, 4> shape{};
};

struct TemplateUpdatePreview {
    QImage image;
    int update_frame = 0;
    int source_frame = -1;
    float score = -1.0f;
    bool uses_initial_template = false;
};

struct ColorSignature {
    std::array<float, 3> mean{};
    std::array<float, 3> stdev{};
    int samples = 0;
    bool valid = false;
};

struct DriftGuardResult {
    bool raw_range = false;
    bool large_frame_box = false;
    bool appearance_checked = false;
    bool appearance_mismatch = false;
    float bbox_occupancy = -1.0f;
    float appearance_distance = -1.0f;

    bool suspicious() const
    {
        return raw_range || large_frame_box || appearance_mismatch;
    }
};

std::string to_lower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

std::string backend_label(Backend backend)
{
    return backend == Backend::Dxnn ? "DXNN" : "ONNX";
}

std::uint64_t element_count(const std::vector<int64_t>& shape)
{
    if (shape.empty()) {
        return 0;
    }
    std::uint64_t count = 1;
    for (const auto dim : shape) {
        if (dim <= 0) {
            continue;
        }
        count *= static_cast<std::uint64_t>(dim);
    }
    return count;
}

float sigmoid(float x)
{
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

void print_usage(const char* argv0)
{
    std::cout
        << "Usage: " << argv0 << " --model <PATH> [OPTIONS]\n"
        << "      --backend onnx|dxnn    Inference backend (default: dxnn)\n"
        << "      --model <PATH>         Path to model file (required)\n"
        << "      --video <PATH>         Video file input path\n"
        << "      --camera [INDEX]       Use camera input (default index: 0)\n"
        << "      --width <N>            Camera width (default 1280, MJPG); requires --camera\n"
        << "      --height <N>           Camera height (default 720, MJPG); requires --camera\n"
        << "      --full-screen          Show the GUI in fullscreen mode\n"
        << "      --exit-btn             Show a clickable exit button at the top-right\n"
        << "      --loop                 Loop video input\n"
        << "      --auto-chick           Auto-start with the chick ROI preset for drone-test.mp4\n"
        << "      --debug                Print tracking debug logs\n"
        << "      --track-log <PATH>     Write frame,score,x,y,w,h per tracked frame (CSV)\n"
        << "      --perf                 Print decode / track / display times every 150 frames\n"
        << "      --input-norm imagenet|none\n"
        << "                             Model input: ImageNet mean/std (default) or RGB/255 only\n"
        << "      --track-low-score <F>  Low confidence threshold, 0..1\n"
        << "      --track-high-score <F> High confidence threshold, 0..1\n"
        << "      --recovery-search-factor <F>\n"
        << "                             Max recovery search factor\n"
        << "  -h, --help                 Show this help\n";
}

std::string require_arg_value(int& index, int argc, char** argv)
{
    if (index + 1 >= argc) {
        throw std::runtime_error(std::string("missing value for ") + argv[index]);
    }
    ++index;
    return argv[index];
}

float require_float_arg(int& index, int argc, char** argv)
{
    const std::string value = require_arg_value(index, argc, argv);
    std::size_t parsed = 0;
    const float result = std::stof(value, &parsed);
    if (parsed != value.size() || !std::isfinite(result)) {
        throw std::runtime_error(std::string("invalid numeric value for ") + argv[index - 1] + ": " + value);
    }
    return result;
}

int require_int_arg(int& index, int argc, char** argv)
{
    const std::string value = require_arg_value(index, argc, argv);
    std::size_t parsed = 0;
    const int result = std::stoi(value, &parsed);
    if (parsed != value.size()) {
        throw std::runtime_error(std::string("invalid integer value for ") +
                                 argv[index - 1] + ": " + value);
    }
    return result;
}

AppOptions parse_args(int argc, char** argv)
{
    AppOptions options;
    bool video_requested = false;
    bool camera_requested = false;
    bool width_requested = false;
    bool height_requested = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        }
        if (arg == "--backend") {
            options.backend_name = to_lower(require_arg_value(i, argc, argv));
            if (options.backend_name == "onnx") {
                options.backend = Backend::Onnx;
            } else if (options.backend_name == "dxnn") {
                options.backend = Backend::Dxnn;
            } else {
                throw std::runtime_error("unsupported backend: " + options.backend_name);
            }
        } else if (arg == "--model") {
            options.model_path = require_arg_value(i, argc, argv);
        } else if (arg == "--video") {
            options.video_path = require_arg_value(i, argc, argv);
            video_requested = true;
        } else if (arg == "--camera") {
            options.use_camera = true;
            camera_requested = true;
            if (i + 1 < argc && std::string(argv[i + 1]).front() != '-') {
                options.camera_index = require_int_arg(i, argc, argv);
            }
        } else if (arg == "--width") {
            options.camera_width = require_int_arg(i, argc, argv);
            width_requested = true;
        } else if (arg == "--height") {
            options.camera_height = require_int_arg(i, argc, argv);
            height_requested = true;
        } else if (arg == "--full-screen" || arg == "--full_screen") {
            options.full_screen = true;
        } else if (arg == "--exit-btn") {
            options.show_exit_button = true;
        } else if (arg == "--loop") {
            options.loop = true;
        } else if (arg == "--auto-chick") {
            options.auto_chick = true;
        } else if (arg == "--debug") {
            options.debug = true;
        } else if (arg == "--perf") {
            options.perf = true;
        } else if (arg == "--input-norm") {
            const std::string norm = to_lower(require_arg_value(i, argc, argv));
            if (norm != "imagenet" && norm != "none") {
                throw std::runtime_error("--input-norm must be imagenet or none");
            }
            options.normalize_input = norm == "imagenet";
        } else if (arg == "--track-log") {
            options.track_log_path = require_arg_value(i, argc, argv);
        } else if (arg == "--track-low-score") {
            options.track_low_score = require_float_arg(i, argc, argv);
        } else if (arg == "--track-high-score") {
            options.track_high_score = require_float_arg(i, argc, argv);
        } else if (arg == "--recovery-search-factor") {
            options.recovery_search_factor = require_float_arg(i, argc, argv);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }

    if (video_requested && camera_requested) {
        throw std::runtime_error("--video and --camera cannot be used together");
    }
    if (options.auto_chick && options.use_camera) {
        throw std::runtime_error("--auto-chick is a video ROI preset and cannot be used with --camera");
    }
    if (options.camera_index < 0) {
        throw std::runtime_error("camera index must be non-negative");
    }
    if ((width_requested && options.camera_width <= 0) ||
        (height_requested && options.camera_height <= 0)) {
        throw std::runtime_error("camera width and height must be positive");
    }
    if (!options.use_camera &&
        (options.camera_width > 0 || options.camera_height > 0)) {
        throw std::runtime_error("--width and --height require --camera");
    }
    if (options.track_low_score < 0.0f ||
        options.track_low_score >= options.track_high_score ||
        options.track_high_score > 1.0f) {
        throw std::runtime_error("tracking score thresholds must satisfy 0 <= low < high <= 1");
    }
    if (options.recovery_search_factor < kSearchFactor) {
        throw std::runtime_error("recovery search factor must be at least the default search factor");
    }
    return options;
}

cv::Rect2f chick_roi_for_frame(const cv::Size& size)
{
    // The chick in the first frame of workspace/videos/drone/drone-test.mp4.
    // Scale image coordinates so resized copies use the same target region.
    const float scale_x = static_cast<float>(size.width) / 1920.0f;
    const float scale_y = static_cast<float>(size.height) / 1080.0f;
    const cv::Rect2f roi(300.0f * scale_x, 550.0f * scale_y,
                         175.0f * scale_x, 275.0f * scale_y);
    if (roi.width < 2.0f || roi.height < 2.0f) {
        throw std::runtime_error("video frame is too small for the chick ROI preset");
    }
    return roi;
}

QImage template_tensor_to_qimage(const std::vector<float>& tensor, bool normalized)
{
    const int plane_size = kTemplateSize * kTemplateSize;
    if (tensor.size() != static_cast<std::size_t>(3 * plane_size)) {
        return {};
    }

    QImage image(kTemplateSize, kTemplateSize, QImage::Format_RGB888);
    for (int y = 0; y < kTemplateSize; ++y) {
        auto* row = image.scanLine(y);
        for (int x = 0; x < kTemplateSize; ++x) {
            const int offset = y * kTemplateSize + x;
            for (int c = 0; c < 3; ++c) {
                const float value = std::clamp(
                    tensor_to_unit(tensor[static_cast<std::size_t>(c * plane_size + offset)], c, normalized),
                    0.0f,
                    1.0f);
                row[3 * x + c] = static_cast<unsigned char>(std::lround(value * 255.0f));
            }
        }
    }
    return image;
}

QString template_preview_description(const TemplateUpdatePreview& preview)
{
    const int frame = preview.source_frame >= 0 ? preview.source_frame : 0;
    const QString score = preview.score >= 0.0f && std::isfinite(preview.score)
                              ? QString::number(preview.score, 'f', 3)
                              : "-";
    return QString("Frame %1 | Score %2").arg(frame).arg(score);
}

cv::Rect2f normalized_rect(const cv::Point2f& a, const cv::Point2f& b)
{
    const float x1 = std::min(a.x, b.x);
    const float y1 = std::min(a.y, b.y);
    const float x2 = std::max(a.x, b.x);
    const float y2 = std::max(a.y, b.y);
    return cv::Rect2f(x1, y1, x2 - x1, y2 - y1);
}

class MixFormerV2Tracker {
public:
    MixFormerV2Tracker(const std::string& model_path,
                       Backend backend,
                       float track_low_score,
                       float track_high_score,
                       float recovery_search_factor,
                       bool normalize_input,
                       bool debug)
        : backend_(backend),
          normalize_input_(normalize_input),
          track_low_score_(track_low_score),
          track_high_score_(track_high_score),
          recovery_search_factor_(recovery_search_factor),
          debug_(debug),
          ort_env_(ORT_LOGGING_LEVEL_WARNING, "mixformer_v2")
    {
        if (backend_ == Backend::Onnx) {
            init_onnx(model_path);
        } else {
            init_dxnn(model_path);
        }
        std::cout << "[Info] Confidence-aware tracking: low=" << track_low_score_
                  << ", high=" << track_high_score_
                  << ", max recovery search factor=" << recovery_search_factor_
                  << ", input=" << (normalize_input_ ? "ImageNet mean/std" : "RGB/255")
                  << std::endl;
    }

    void init(const cv::Mat& image, const cv::Rect2f& init_bbox)
    {
        state_ = init_bbox;
        frame_id_ = 0;
        max_pred_score_ = -1.0f;
        last_pred_score_ = -1.0f;
        online_max_template_frame_id_ = -1;
        low_confidence_frames_ = 0;
        last_image_width_ = image.cols;
        last_image_height_ = image.rows;
        online_max_template_box_ = state_;
        last_prediction_anomalous_ = false;
        online_max_template_anomalous_ = false;

        template_tensor_ = sample_target(image, state_, kTemplateFactor, kTemplateSize).tensor;
        initial_template_signature_ = tensor_region_signature(
            template_tensor_,
            kTemplateSize,
            centered_target_rect_in_tensor(state_, kTemplateFactor, kTemplateSize),
            normalize_input_);
        online_template_tensor_ = template_tensor_;
        online_max_template_tensor_ = template_tensor_;
        pending_template_preview_ = {
            template_tensor_to_qimage(template_tensor_, normalize_input_), 0, 0, -1.0f, true};

        if (debug_) {
            std::cout << "[Debug][Init] frame_size=" << image.cols << 'x' << image.rows
                      << " bbox=";
            print_box(std::cout, state_);
            std::cout << " low=" << track_low_score_
                      << " high=" << track_high_score_
                      << " template_threshold=" << kTemplateUpdateThreshold
                      << " template_interval=" << kDefaultUpdateInterval << std::endl;
        }
    }

    TemplateUpdatePreview take_template_update_preview()
    {
        TemplateUpdatePreview preview = std::move(pending_template_preview_);
        pending_template_preview_ = {};
        return preview;
    }

    float last_pred_score() const
    {
        return last_pred_score_;
    }

    cv::Rect update(const cv::Mat& image)
    {
        ++frame_id_;

        const float search_factor = current_search_factor();
        const CropTensor search_crop = sample_target(image, state_, search_factor, kSearchSize);
        const std::vector<TensorOutput> outputs = run(search_crop.tensor);

        std::array<float, 4> pred_box{};
        if (!find_pred_box(outputs, pred_box)) {
            throw std::runtime_error("could not find Bounding Box output with last dimension 4");
        }
        const float pred_score = find_pred_score(outputs);
        const std::array<float, 4> raw_pred_box = pred_box;
        const cv::Rect2f previous_state = state_;

        for (float& value : pred_box) {
            value = value * static_cast<float>(kSearchSize) / search_crop.resize_factor;
        }

        const bool valid_prediction = is_valid_pred_box(pred_box);
        cv::Rect2f mapped_candidate{};
        cv::Rect2f clipped_candidate{};
        if (valid_prediction) {
            mapped_candidate = map_box_back(pred_box, search_crop.resize_factor);
            clipped_candidate = clip_box(mapped_candidate,
                                         image.rows,
                                         image.cols,
                                         kClipMargin);
        }

        const char* decision = "hold-invalid";
        DriftGuardResult drift_guard;
        last_pred_score_ = valid_prediction ? pred_score : -1.0f;
        if (!valid_prediction || (pred_score >= 0.0f && pred_score < track_low_score_)) {
            decision = valid_prediction ? "hold-low" : "hold-invalid";
            enter_low_confidence(pred_score, valid_prediction);
        } else {
            drift_guard = evaluate_drift_guard(raw_pred_box,
                                                clipped_candidate,
                                                image,
                                                search_crop.tensor);
            if (drift_guard.suspicious()) {
                decision = "hold-drift";
                enter_drift_guard(pred_score, drift_guard);
            } else {
                cv::Rect2f candidate = clipped_candidate;
                if (pred_score >= 0.0f && pred_score < track_high_score_) {
                    decision = "accept-medium";
                    candidate = stabilize_medium_confidence_box(candidate, pred_score);
                    candidate = clip_box(candidate, image.rows, image.cols, kClipMargin);
                    low_confidence_frames_ = std::max(0, low_confidence_frames_ - 1);
                } else {
                    decision = pred_score >= track_high_score_ ? "accept-high" : "accept-no-score";
                    if (low_confidence_frames_ > 0) {
                        std::cout << "[Info] Tracking confidence recovered at frame " << frame_id_
                                  << " (score=" << pred_score << ")" << std::endl;
                    }
                    low_confidence_frames_ = 0;
                }
                state_ = candidate;
            }
        }

        const bool debug_anomaly = debug_log_prediction(image,
                                                        raw_pred_box,
                                                        pred_box,
                                                        previous_state,
                                                        mapped_candidate,
                                                        clipped_candidate,
                                                        pred_score,
                                                        search_factor,
                                                        decision,
                                                        valid_prediction,
                                                        drift_guard);
        last_prediction_anomalous_ = drift_guard.suspicious() || debug_anomaly;

        update_online_template(image,
                               valid_prediction && !drift_guard.suspicious() ? pred_score : -1.0f,
                               drift_guard.suspicious());

        return cv::Rect(static_cast<int>(state_.x),
                        static_cast<int>(state_.y),
                        static_cast<int>(state_.width),
                        static_cast<int>(state_.height));
    }

private:
    static void print_box(std::ostream& output, const cv::Rect2f& box)
    {
        output << '[' << box.x << ',' << box.y << ',' << box.width << ',' << box.height << ']';
    }

    static void print_box(std::ostream& output, const std::array<float, 4>& box)
    {
        output << '[' << box[0] << ',' << box[1] << ',' << box[2] << ',' << box[3] << ']';
    }

    static cv::Rect clipped_tensor_rect(float cx,
                                        float cy,
                                        float width,
                                        float height,
                                        int tensor_size)
    {
        const int x1 = static_cast<int>(std::floor(cx - 0.5f * width));
        const int y1 = static_cast<int>(std::floor(cy - 0.5f * height));
        const int x2 = static_cast<int>(std::ceil(cx + 0.5f * width));
        const int y2 = static_cast<int>(std::ceil(cy + 0.5f * height));
        const int left = std::clamp(x1, 0, tensor_size);
        const int top = std::clamp(y1, 0, tensor_size);
        const int right = std::clamp(x2, 0, tensor_size);
        const int bottom = std::clamp(y2, 0, tensor_size);
        return cv::Rect(left, top, std::max(0, right - left), std::max(0, bottom - top));
    }

    static cv::Rect centered_target_rect_in_tensor(const cv::Rect2f& target_box,
                                                   float sample_factor,
                                                   int tensor_size)
    {
        const int crop_size = static_cast<int>(
            std::ceil(std::sqrt(target_box.width * target_box.height) * sample_factor));
        if (crop_size <= 0) {
            return {};
        }
        const float resize_factor = static_cast<float>(tensor_size) / crop_size;
        return clipped_tensor_rect(0.5f * tensor_size,
                                   0.5f * tensor_size,
                                   target_box.width * resize_factor,
                                   target_box.height * resize_factor,
                                   tensor_size);
    }

    static cv::Rect normalized_box_rect_in_tensor(const std::array<float, 4>& box,
                                                  int tensor_size)
    {
        return clipped_tensor_rect(box[0] * tensor_size,
                                   box[1] * tensor_size,
                                   box[2] * tensor_size,
                                   box[3] * tensor_size,
                                   tensor_size);
    }

    // computed on 0..1 colours, whatever the model input is
    static ColorSignature tensor_region_signature(const std::vector<float>& tensor,
                                                  int tensor_size,
                                                  const cv::Rect& region,
                                                  bool normalized)
    {
        ColorSignature signature;
        const int plane_size = tensor_size * tensor_size;
        if (tensor.size() != static_cast<std::size_t>(3 * plane_size) ||
            region.width <= 1 || region.height <= 1) {
            return signature;
        }

        const cv::Rect bounds(0, 0, tensor_size, tensor_size);
        const cv::Rect clipped = region & bounds;
        if (clipped.width <= 1 || clipped.height <= 1) {
            return signature;
        }

        const int step_x = std::max(1, (clipped.width + kAppearanceSignatureGrid - 1) /
                                           kAppearanceSignatureGrid);
        const int step_y = std::max(1, (clipped.height + kAppearanceSignatureGrid - 1) /
                                           kAppearanceSignatureGrid);

        std::array<double, 3> sum{};
        std::array<double, 3> sum_sq{};
        int samples = 0;
        for (int y = clipped.y; y < clipped.y + clipped.height; y += step_y) {
            for (int x = clipped.x; x < clipped.x + clipped.width; x += step_x) {
                const int offset = y * tensor_size + x;
                for (int c = 0; c < 3; ++c) {
                    const float value = tensor_to_unit(
                        tensor[static_cast<std::size_t>(c * plane_size + offset)], c, normalized);
                    sum[c] += value;
                    sum_sq[c] += static_cast<double>(value) * value;
                }
                ++samples;
            }
        }

        if (samples <= 0) {
            return signature;
        }
        signature.samples = samples;
        signature.valid = true;
        for (int c = 0; c < 3; ++c) {
            const double mean = sum[c] / samples;
            const double variance = std::max(0.0, sum_sq[c] / samples - mean * mean);
            signature.mean[c] = static_cast<float>(mean);
            signature.stdev[c] = static_cast<float>(std::sqrt(variance));
        }
        return signature;
    }

    static std::array<float, 3> normalized_chroma(const ColorSignature& signature)
    {
        const float total = signature.mean[0] + signature.mean[1] + signature.mean[2];
        if (total <= 1.0e-6f) {
            return {0.0f, 0.0f, 0.0f};
        }
        return {signature.mean[0] / total,
                signature.mean[1] / total,
                signature.mean[2] / total};
    }

    static float vector_distance(const std::array<float, 3>& a,
                                 const std::array<float, 3>& b)
    {
        float total = 0.0f;
        for (int c = 0; c < 3; ++c) {
            const float diff = a[c] - b[c];
            total += diff * diff;
        }
        return std::sqrt(total);
    }

    static float appearance_distance(const ColorSignature& initial,
                                     const ColorSignature& candidate)
    {
        if (!initial.valid || !candidate.valid) {
            return std::numeric_limits<float>::infinity();
        }
        const float mean_distance = vector_distance(initial.mean, candidate.mean);
        const float chroma_distance = vector_distance(normalized_chroma(initial),
                                                      normalized_chroma(candidate));
        const float texture_distance = vector_distance(initial.stdev, candidate.stdev);
        return mean_distance + 0.6f * chroma_distance + 0.25f * texture_distance;
    }

    static bool is_raw_range_suspicious(const std::array<float, 4>& raw_pred_box)
    {
        return raw_pred_box[0] < -0.25f || raw_pred_box[0] > 1.25f ||
               raw_pred_box[1] < -0.25f || raw_pred_box[1] > 1.25f ||
               raw_pred_box[2] <= 0.0f || raw_pred_box[2] > 1.5f ||
               raw_pred_box[3] <= 0.0f || raw_pred_box[3] > 1.5f;
    }

    static std::string guard_reasons(const DriftGuardResult& guard)
    {
        std::string reasons;
        const auto append = [&reasons](const char* reason) {
            if (!reasons.empty()) {
                reasons += ',';
            }
            reasons += reason;
        };
        if (guard.raw_range) {
            append("raw-range");
        }
        if (guard.large_frame_box) {
            append("large-frame-box");
        }
        if (guard.appearance_mismatch) {
            append("appearance-mismatch");
        }
        return reasons;
    }

    DriftGuardResult evaluate_drift_guard(const std::array<float, 4>& raw_pred_box,
                                          const cv::Rect2f& clipped_candidate,
                                          const cv::Mat& image,
                                          const std::vector<float>& search_tensor) const
    {
        DriftGuardResult guard;
        guard.raw_range = is_raw_range_suspicious(raw_pred_box);

        const float frame_area = static_cast<float>(image.cols) * image.rows;
        if (frame_area > 0.0f) {
            guard.bbox_occupancy = clipped_candidate.width * clipped_candidate.height / frame_area;
            guard.large_frame_box = guard.bbox_occupancy > kMaxBBoxOccupancy;
        }

        if (guard.raw_range || guard.large_frame_box || !initial_template_signature_.valid) {
            return guard;
        }

        const cv::Rect candidate_region = normalized_box_rect_in_tensor(raw_pred_box, kSearchSize);
        const ColorSignature candidate_signature =
            tensor_region_signature(search_tensor, kSearchSize, candidate_region, normalize_input_);
        guard.appearance_checked = true;
        guard.appearance_distance =
            appearance_distance(initial_template_signature_, candidate_signature);
        guard.appearance_mismatch =
            !candidate_signature.valid || guard.appearance_distance > kMaxAppearanceDistance;
        return guard;
    }

    bool debug_log_prediction(const cv::Mat& image,
                              const std::array<float, 4>& raw_pred_box,
                              const std::array<float, 4>& scaled_pred_box,
                              const cv::Rect2f& previous_state,
                              const cv::Rect2f& mapped_candidate,
                              const cv::Rect2f& clipped_candidate,
                              float pred_score,
                              float search_factor,
                              const char* decision,
                              bool valid_prediction,
                              const DriftGuardResult& drift_guard)
    {
        if (!debug_) {
            return false;
        }

        std::vector<std::string> flags;
        const bool frame_size_changed =
            image.cols != last_image_width_ || image.rows != last_image_height_;
        if (frame_size_changed) {
            flags.emplace_back("frame-size-change");
        }
        last_image_width_ = image.cols;
        last_image_height_ = image.rows;

        if (!std::isfinite(pred_score)) {
            flags.emplace_back("non-finite-score");
        } else if (pred_score < 0.0f) {
            flags.emplace_back("missing-score");
        }
        if (!valid_prediction) {
            flags.emplace_back("invalid-box");
        }

        float width_ratio = -1.0f;
        float height_ratio = -1.0f;
        float area_ratio = -1.0f;
        float center_shift = -1.0f;
        float occupancy = -1.0f;
        if (valid_prediction && previous_state.width > 0.0f && previous_state.height > 0.0f) {
            width_ratio = mapped_candidate.width / previous_state.width;
            height_ratio = mapped_candidate.height / previous_state.height;
            const float previous_area = previous_state.width * previous_state.height;
            const float mapped_area = mapped_candidate.width * mapped_candidate.height;
            area_ratio = mapped_area / previous_area;

            const float previous_cx = previous_state.x + 0.5f * previous_state.width;
            const float previous_cy = previous_state.y + 0.5f * previous_state.height;
            const float candidate_cx = mapped_candidate.x + 0.5f * mapped_candidate.width;
            const float candidate_cy = mapped_candidate.y + 0.5f * mapped_candidate.height;
            center_shift = std::hypot(candidate_cx - previous_cx, candidate_cy - previous_cy) /
                           std::max(previous_state.width, previous_state.height);

            const float frame_area = static_cast<float>(image.cols) * image.rows;
            occupancy = clipped_candidate.width * clipped_candidate.height / frame_area;

            if (width_ratio < 0.5f || width_ratio > 2.0f ||
                height_ratio < 0.5f || height_ratio > 2.0f) {
                flags.emplace_back("scale-jump");
            }
            if (area_ratio < (1.0f / 3.0f) || area_ratio > 3.0f) {
                flags.emplace_back("area-jump");
            }
            if (center_shift > 2.0f) {
                flags.emplace_back("center-jump");
            }

            const float previous_occupancy = previous_area / frame_area;
            if (occupancy > 0.5f && previous_occupancy <= 0.5f) {
                flags.emplace_back("large-frame-box");
            }
        }

        const bool raw_range_suspicious = valid_prediction &&
            is_raw_range_suspicious(raw_pred_box);
        if (raw_range_suspicious) {
            flags.emplace_back("raw-range");
        }
        if (drift_guard.large_frame_box &&
            std::find(flags.begin(), flags.end(), "large-frame-box") == flags.end()) {
            flags.emplace_back("large-frame-box");
        }
        if (drift_guard.appearance_mismatch) {
            flags.emplace_back("appearance-mismatch");
        }

        if (flags.empty()) {
            return false;
        }

        std::cout << "[Debug][Anomaly] frame=" << frame_id_ << " flags=";
        for (std::size_t i = 0; i < flags.size(); ++i) {
            if (i > 0) {
                std::cout << ',';
            }
            std::cout << flags[i];
        }
        std::cout << " score=" << pred_score
                  << " decision=" << decision
                  << " search=" << search_factor
                  << " frame_size=" << image.cols << 'x' << image.rows
                  << " raw=";
        print_box(std::cout, raw_pred_box);
        std::cout << " scaled=";
        print_box(std::cout, scaled_pred_box);
        std::cout << " prev=";
        print_box(std::cout, previous_state);
        std::cout << " mapped=";
        print_box(std::cout, mapped_candidate);
        std::cout << " clipped=";
        print_box(std::cout, clipped_candidate);
        std::cout << " final=";
        print_box(std::cout, state_);
        std::cout << " ratios=[w:" << width_ratio
                  << ",h:" << height_ratio
                  << ",area:" << area_ratio
                  << ",shift:" << center_shift
                  << ",occupancy:" << occupancy
                  << ",guard_occupancy:" << drift_guard.bbox_occupancy
                  << ",appearance:" << drift_guard.appearance_distance << "]" << std::endl;
        return true;
    }

    void init_onnx(const std::string& model_path)
    {
        std::cout << "[Info] Loading ONNX model from: " << model_path << std::endl;

        ort_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        const auto providers = Ort::GetAvailableProviders();
        const bool has_cuda = std::find(providers.begin(), providers.end(),
                                        "CUDAExecutionProvider") != providers.end();
        if (has_cuda) {
            try {
                OrtCUDAProviderOptions cuda_options{};
                ort_options_.AppendExecutionProvider_CUDA(cuda_options);
                std::cout << "[Info] ONNX Runtime provider: CUDAExecutionProvider" << std::endl;
            } catch (const Ort::Exception& e) {
                std::cout << "[Warn] CUDAExecutionProvider failed; using CPUExecutionProvider: "
                          << e.what() << std::endl;
            }
        } else {
            std::cout << "[Info] ONNX Runtime provider: CPUExecutionProvider" << std::endl;
        }

        ort_session_ = std::make_unique<Ort::Session>(ort_env_, model_path.c_str(), ort_options_);

        Ort::AllocatorWithDefaultOptions allocator;
        const std::size_t input_count = ort_session_->GetInputCount();
        const std::size_t output_count = ort_session_->GetOutputCount();

        for (std::size_t i = 0; i < input_count; ++i) {
            auto name = ort_session_->GetInputNameAllocated(i, allocator);
            ort_input_names_.emplace_back(name.get());
        }
        for (std::size_t i = 0; i < output_count; ++i) {
            auto name = ort_session_->GetOutputNameAllocated(i, allocator);
            ort_output_names_.emplace_back(name.get());
        }
        refresh_ort_name_ptrs();

        if (ort_input_names_.size() < 3) {
            throw std::runtime_error("ONNX model must have template, online_template, and search inputs");
        }
    }

    void init_dxnn(const std::string& model_path)
    {
        std::cout << "[Info] Loading DXNN model for DEEPX NPU from: " << model_path << std::endl;
        dx_engine_ = std::make_unique<dxrt::InferenceEngine>(model_path);

        dx_input_names_ = dx_engine_->GetInputTensorNames();
        std::cout << "[Info] DXNN input order:";
        for (const auto& name : dx_input_names_) {
            std::cout << ' ' << name;
        }
        std::cout << std::endl;

        if (dx_input_names_.size() < 3) {
            throw std::runtime_error("DXNN model must have template, online_template, and search inputs");
        }
    }

    void refresh_ort_name_ptrs()
    {
        ort_input_name_ptrs_.clear();
        ort_output_name_ptrs_.clear();
        for (const auto& name : ort_input_names_) {
            ort_input_name_ptrs_.push_back(name.c_str());
        }
        for (const auto& name : ort_output_names_) {
            ort_output_name_ptrs_.push_back(name.c_str());
        }
    }

    CropTensor sample_target(const cv::Mat& image,
                             const cv::Rect2f& target_box,
                             float search_area_factor,
                             int output_size) const
    {
        if (image.empty()) {
            throw std::runtime_error("empty image");
        }
        if (target_box.width <= 0.0f || target_box.height <= 0.0f) {
            throw std::runtime_error("too small bounding box");
        }

        const int crop_size = static_cast<int>(
            std::ceil(std::sqrt(target_box.width * target_box.height) * search_area_factor));
        if (crop_size < 1) {
            throw std::runtime_error("too small bounding box");
        }

        const int x1 = static_cast<int>(
            std::round(target_box.x + 0.5f * target_box.width - 0.5f * crop_size));
        const int y1 = static_cast<int>(
            std::round(target_box.y + 0.5f * target_box.height - 0.5f * crop_size));
        const int x2 = x1 + crop_size;
        const int y2 = y1 + crop_size;

        const int pad_left = std::max(0, -x1);
        const int pad_top = std::max(0, -y1);
        const int pad_right = std::max(0, x2 - image.cols + 1);
        const int pad_bottom = std::max(0, y2 - image.rows + 1);

        const int crop_x1 = x1 + pad_left;
        const int crop_y1 = y1 + pad_top;
        const int crop_x2 = x2 - pad_right;
        const int crop_y2 = y2 - pad_bottom;

        const int roi_x = std::clamp(crop_x1, 0, image.cols);
        const int roi_y = std::clamp(crop_y1, 0, image.rows);
        const int roi_right = std::clamp(crop_x2, 0, image.cols);
        const int roi_bottom = std::clamp(crop_y2, 0, image.rows);

        const cv::Rect roi(roi_x, roi_y, roi_right - roi_x, roi_bottom - roi_y);
        if (roi.width <= 0 || roi.height <= 0) {
            throw std::runtime_error("empty crop");
        }

        cv::Mat cropped = image(roi);
        cv::Mat padded;
        cv::copyMakeBorder(cropped,
                           padded,
                           pad_top,
                           pad_bottom,
                           pad_left,
                           pad_right,
                           cv::BORDER_CONSTANT,
                           cv::Scalar(0, 0, 0));

        cv::Mat resized;
        cv::resize(padded, resized, cv::Size(output_size, output_size));
        cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
        resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);
        if (normalize_input_) {   // as the reference: (x / 255 - mean) / std, after the zero padding
            cv::subtract(resized, cv::Scalar(kInputMean[0], kInputMean[1], kInputMean[2]), resized);
            cv::divide(resized, cv::Scalar(kInputStd[0], kInputStd[1], kInputStd[2]), resized);
        }

        const int plane_size = output_size * output_size;
        std::vector<float> tensor(static_cast<std::size_t>(3 * plane_size));

        for (int y = 0; y < output_size; ++y) {
            const auto* row = resized.ptr<cv::Vec3f>(y);
            for (int x = 0; x < output_size; ++x) {
                const int offset = y * output_size + x;
                for (int c = 0; c < 3; ++c) {
                    tensor[static_cast<std::size_t>(c * plane_size + offset)] = row[x][c];
                }
            }
        }

        return {std::move(tensor), static_cast<float>(output_size) / crop_size};
    }

    cv::Rect2f map_box_back(const std::array<float, 4>& pred_box, float resize_factor) const
    {
        const float cx_prev = state_.x + 0.5f * state_.width;
        const float cy_prev = state_.y + 0.5f * state_.height;
        const float half_side = 0.5f * static_cast<float>(kSearchSize) / resize_factor;

        const float cx_real = pred_box[0] + (cx_prev - half_side);
        const float cy_real = pred_box[1] + (cy_prev - half_side);
        return cv::Rect2f(cx_real - 0.5f * pred_box[2],
                          cy_real - 0.5f * pred_box[3],
                          pred_box[2],
                          pred_box[3]);
    }

    cv::Rect2f clip_box(const cv::Rect2f& box, int image_h, int image_w, float margin) const
    {
        float x1 = box.x;
        float y1 = box.y;
        float x2 = box.x + box.width;
        float y2 = box.y + box.height;

        x1 = std::min(std::max(0.0f, x1), static_cast<float>(image_w) - margin);
        x2 = std::min(std::max(margin, x2), static_cast<float>(image_w));
        y1 = std::min(std::max(0.0f, y1), static_cast<float>(image_h) - margin);
        y2 = std::min(std::max(margin, y2), static_cast<float>(image_h));

        return cv::Rect2f(x1,
                          y1,
                          std::max(margin, x2 - x1),
                          std::max(margin, y2 - y1));
    }

    float current_search_factor() const
    {
        const float expanded = kSearchFactor +
                               kRecoverySearchFactorStep * static_cast<float>(low_confidence_frames_);
        return std::min(expanded, recovery_search_factor_);
    }

    bool is_valid_pred_box(const std::array<float, 4>& box) const
    {
        return std::all_of(box.begin(), box.end(), [](float value) {
                   return std::isfinite(value);
               }) &&
               box[2] > 0.0f && box[3] > 0.0f;
    }

    void enter_low_confidence(float pred_score, bool valid_prediction)
    {
        low_confidence_frames_ = std::min(low_confidence_frames_ + 1, kMaxLowConfidenceFrames);
        if (low_confidence_frames_ == 1 || low_confidence_frames_ % 30 == 0) {
            std::cout << "[Warn] Holding last reliable box at frame " << frame_id_;
            if (valid_prediction) {
                std::cout << " (score=" << pred_score << ')';
            } else {
                std::cout << " (invalid box output)";
            }
            std::cout << "; recovery search factor=" << current_search_factor() << std::endl;
        }
    }

    void enter_drift_guard(float pred_score, const DriftGuardResult& guard)
    {
        low_confidence_frames_ = std::min(low_confidence_frames_ + 1, kMaxLowConfidenceFrames);
        if (low_confidence_frames_ == 1 || low_confidence_frames_ % 30 == 0 || debug_) {
            std::cout << "[Warn] Drift guard rejected candidate at frame " << frame_id_
                      << " reasons=" << guard_reasons(guard)
                      << " score=" << pred_score
                      << " occupancy=" << guard.bbox_occupancy
                      << " appearance_distance=" << guard.appearance_distance
                      << "; using initial online template" << std::endl;
        }
    }

    cv::Rect2f stabilize_medium_confidence_box(const cv::Rect2f& candidate,
                                                float pred_score) const
    {
        const float blend = std::clamp(
            (pred_score - track_low_score_) / (track_high_score_ - track_low_score_),
            0.0f,
            1.0f);

        const float previous_cx = state_.x + 0.5f * state_.width;
        const float previous_cy = state_.y + 0.5f * state_.height;
        float candidate_cx = candidate.x + 0.5f * candidate.width;
        float candidate_cy = candidate.y + 0.5f * candidate.height;

        float dx = candidate_cx - previous_cx;
        float dy = candidate_cy - previous_cy;
        const float distance = std::hypot(dx, dy);
        const float max_shift = kMediumConfidenceMaxCenterShift *
                                std::max(state_.width, state_.height);
        if (distance > max_shift && distance > 0.0f) {
            const float scale = max_shift / distance;
            dx *= scale;
            dy *= scale;
            candidate_cx = previous_cx + dx;
            candidate_cy = previous_cy + dy;
        }

        const float limited_width = std::clamp(candidate.width,
                                               state_.width * kMediumConfidenceMinScale,
                                               state_.width * kMediumConfidenceMaxScale);
        const float limited_height = std::clamp(candidate.height,
                                                state_.height * kMediumConfidenceMinScale,
                                                state_.height * kMediumConfidenceMaxScale);

        const float cx = previous_cx + blend * (candidate_cx - previous_cx);
        const float cy = previous_cy + blend * (candidate_cy - previous_cy);
        const float width = state_.width + blend * (limited_width - state_.width);
        const float height = state_.height + blend * (limited_height - state_.height);

        return cv::Rect2f(cx - 0.5f * width,
                          cy - 0.5f * height,
                          width,
                          height);
    }

    void use_initial_online_template()
    {
        online_template_tensor_ = template_tensor_;
        online_max_template_tensor_ = template_tensor_;
        max_pred_score_ = -1.0f;
        online_max_template_frame_id_ = -1;
        online_max_template_box_ = state_;
        online_max_template_anomalous_ = false;
    }

    void update_online_template(const cv::Mat& image,
                                float pred_score,
                                bool force_initial_template)
    {
        if (force_initial_template) {
            use_initial_online_template();
            return;
        }

        if (pred_score >= 0.0f) {
            max_pred_score_ *= kMaxScoreDecay;
            if (pred_score > kTemplateUpdateThreshold && pred_score > max_pred_score_) {
                online_max_template_tensor_ =
                    sample_target(image, state_, kTemplateFactor, kTemplateSize).tensor;
                max_pred_score_ = pred_score;
                online_max_template_frame_id_ = frame_id_;
                online_max_template_box_ = state_;
                online_max_template_anomalous_ = last_prediction_anomalous_;
            }
        }

        if (frame_id_ > 0 && frame_id_ % kDefaultUpdateInterval == 0) {
            const float frame_area = static_cast<float>(image.cols) * image.rows;
            const float template_occupancy = frame_area > 0.0f
                ? online_max_template_box_.width * online_max_template_box_.height / frame_area
                : 0.0f;
            if (debug_ && online_max_template_frame_id_ >= 0 &&
                (online_max_template_anomalous_ || template_occupancy > 0.5f)) {
                std::cout << "[Debug][TemplateAnomaly] update_frame=" << frame_id_
                          << " source_frame=" << online_max_template_frame_id_
                          << " score=" << max_pred_score_ << " bbox=";
                print_box(std::cout, online_max_template_box_);
                std::cout << " occupancy=" << template_occupancy
                          << " source_anomaly=" << online_max_template_anomalous_ << std::endl;
            }
            online_template_tensor_ = online_max_template_tensor_;
            pending_template_preview_ = {
                template_tensor_to_qimage(online_template_tensor_, normalize_input_),
                frame_id_,
                online_max_template_frame_id_,
                max_pred_score_,
                online_max_template_frame_id_ < 0};

            max_pred_score_ = -1.0f;
            online_max_template_frame_id_ = -1;
            online_max_template_tensor_ = template_tensor_;
            online_max_template_box_ = state_;
            online_max_template_anomalous_ = false;
        }
    }

    InputView input_for_name(const std::string& name,
                             std::size_t index,
                             const std::vector<float>& search_tensor) const
    {
        const std::string lower = to_lower(name);
        const bool is_online = lower.find("online") != std::string::npos;
        const bool is_search = lower.find("search") != std::string::npos;
        const bool is_template = lower.find("template") != std::string::npos;

        if (is_online) {
            return {online_template_tensor_.data(),
                    online_template_tensor_.size(),
                    {1, 3, kTemplateSize, kTemplateSize}};
        }
        if (is_search) {
            return {search_tensor.data(),
                    search_tensor.size(),
                    {1, 3, kSearchSize, kSearchSize}};
        }
        if (is_template) {
            return {template_tensor_.data(),
                    template_tensor_.size(),
                    {1, 3, kTemplateSize, kTemplateSize}};
        }

        if (index == 0) {
            return {template_tensor_.data(),
                    template_tensor_.size(),
                    {1, 3, kTemplateSize, kTemplateSize}};
        }
        if (index == 1) {
            return {online_template_tensor_.data(),
                    online_template_tensor_.size(),
                    {1, 3, kTemplateSize, kTemplateSize}};
        }
        return {search_tensor.data(), search_tensor.size(), {1, 3, kSearchSize, kSearchSize}};
    }

    std::vector<TensorOutput> run(const std::vector<float>& search_tensor)
    {
        return backend_ == Backend::Onnx ? run_onnx(search_tensor) : run_dxnn(search_tensor);
    }

    std::vector<TensorOutput> run_onnx(const std::vector<float>& search_tensor)
    {
        if (!ort_session_) {
            throw std::runtime_error("ONNX Runtime session is not initialized");
        }

        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> input_values;
        input_values.reserve(ort_input_names_.size());

        for (std::size_t i = 0; i < ort_input_names_.size(); ++i) {
            const InputView input = input_for_name(ort_input_names_[i], i, search_tensor);
            input_values.emplace_back(Ort::Value::CreateTensor<float>(
                memory_info,
                const_cast<float*>(input.data),
                input.count,
                input.shape.data(),
                input.shape.size()));
        }

        Ort::RunOptions run_options;
        std::vector<Ort::Value> ort_outputs = ort_session_->Run(
            run_options,
            ort_input_name_ptrs_.data(),
            input_values.data(),
            input_values.size(),
            ort_output_name_ptrs_.data(),
            ort_output_name_ptrs_.size());

        std::vector<TensorOutput> outputs;
        outputs.reserve(ort_outputs.size());
        for (auto& output : ort_outputs) {
            if (!output.IsTensor()) {
                continue;
            }
            auto info = output.GetTensorTypeAndShapeInfo();
            const std::vector<int64_t> shape = info.GetShape();
            const std::size_t count = info.GetElementCount();
            const float* data = output.GetTensorData<float>();
            outputs.push_back({shape, std::vector<float>(data, data + count)});
        }
        return outputs;
    }

    std::vector<TensorOutput> run_dxnn(const std::vector<float>& search_tensor)
    {
        if (!dx_engine_) {
            throw std::runtime_error("DXRT InferenceEngine is not initialized");
        }

        dxrt::TensorPtrs tensors;
        if (!dx_input_names_.empty()) {
            std::map<std::string, void*> input_map;
            for (std::size_t i = 0; i < dx_input_names_.size(); ++i) {
                const InputView input = input_for_name(dx_input_names_[i], i, search_tensor);
                input_map[dx_input_names_[i]] = const_cast<float*>(input.data);
            }
            tensors = dx_engine_->RunMultiInput(input_map);
        } else {
            std::vector<void*> inputs = {
                template_tensor_.data(),
                online_template_tensor_.data(),
                const_cast<float*>(search_tensor.data()),
            };
            tensors = dx_engine_->RunMultiInput(inputs);
        }

        std::vector<TensorOutput> outputs;
        outputs.reserve(tensors.size());
        for (const auto& tensor : tensors) {
            if (!tensor || tensor->type() != dxrt::DataType::FLOAT) {
                continue;
            }
            const std::vector<int64_t> shape = tensor->shape();
            const auto count = static_cast<std::size_t>(element_count(shape));
            const float* data = static_cast<const float*>(tensor->data());
            outputs.push_back({shape, std::vector<float>(data, data + count)});
        }
        return outputs;
    }

    bool find_pred_box(const std::vector<TensorOutput>& outputs, std::array<float, 4>& box) const
    {
        for (const auto& output : outputs) {
            const bool shape_matches = !output.shape.empty() && output.shape.back() == 4;
            if ((shape_matches || output.values.size() == 4) && output.values.size() >= 4) {
                const std::size_t box_count = output.values.size() / 4;
                if (box_count == 0) {
                    continue;
                }
                box = {0.0f, 0.0f, 0.0f, 0.0f};
                for (std::size_t i = 0; i < box_count; ++i) {
                    for (std::size_t j = 0; j < box.size(); ++j) {
                        box[j] += output.values[i * 4 + j];
                    }
                }
                for (float& value : box) {
                    value /= static_cast<float>(box_count);
                }
                return true;
            }
        }
        return false;
    }

    float find_pred_score(const std::vector<TensorOutput>& outputs) const
    {
        for (const auto& output : outputs) {
            const bool is_box_output = !output.shape.empty() && output.shape.back() == 4;
            if (!is_box_output && output.values.size() == 1) {
                return sigmoid(output.values.front());
            }
        }
        return -1.0f;
    }

    Backend backend_ = Backend::Onnx;
    bool normalize_input_ = true;
    cv::Rect2f state_{0.0f, 0.0f, 0.0f, 0.0f};
    int frame_id_ = 0;
    float max_pred_score_ = -1.0f;
    float last_pred_score_ = -1.0f;
    int online_max_template_frame_id_ = -1;
    int low_confidence_frames_ = 0;
    float track_low_score_ = kDefaultTrackLowScore;
    float track_high_score_ = kDefaultTrackHighScore;
    float recovery_search_factor_ = kDefaultRecoverySearchFactor;
    bool debug_ = false;
    int last_image_width_ = 0;
    int last_image_height_ = 0;
    cv::Rect2f online_max_template_box_{};
    bool last_prediction_anomalous_ = false;
    bool online_max_template_anomalous_ = false;
    ColorSignature initial_template_signature_;
    std::vector<float> template_tensor_;
    std::vector<float> online_template_tensor_;
    std::vector<float> online_max_template_tensor_;
    TemplateUpdatePreview pending_template_preview_;

    Ort::Env ort_env_;
    Ort::SessionOptions ort_options_;
    std::unique_ptr<Ort::Session> ort_session_;
    std::vector<std::string> ort_input_names_;
    std::vector<std::string> ort_output_names_;
    std::vector<const char*> ort_input_name_ptrs_;
    std::vector<const char*> ort_output_name_ptrs_;

    std::unique_ptr<dxrt::InferenceEngine> dx_engine_;
    std::vector<std::string> dx_input_names_;
};

// ---------------------------------------------------------------------------------------------
// The frame pipeline: three stages that overlap, one tracker that never races.
//
//   decode thread   reads the input into a small queue (a video waits for room, so no frame is
//                   ever skipped; a camera keeps only the newest frames, so the picture stays live)
//   track thread    the only code that touches MixFormerV2Tracker: frames strictly in order, one
//                   inference at a time, so each search region still comes from the previous
//                   frame's box and the results are the same as running everything in one thread
//   GUI thread      takes the newest result (frame + its box together) and draws it; a result it
//                   had no time to draw is replaced, which only skips a picture, never a tracking step
//
// A video is paced to its own frame rate. Start, loop restart and end travel through the queue
// in order with the frames, so the tracker is re-initialized exactly between the right frames.
// ---------------------------------------------------------------------------------------------

struct SourceItem {
    cv::Mat frame;
    bool restart = false;   // the first frame of a new loop: initialize the tracker on it
    bool end = false;       // the input is over
};

class FrameQueue {
public:
    FrameQueue(std::size_t capacity, bool keep_latest)
        : capacity_(std::max<std::size_t>(1, capacity)), keep_latest_(keep_latest)
    {
    }

    // false once stopped
    bool push(SourceItem item)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (keep_latest_) {
            while (!stopped_ && items_.size() >= capacity_) {
                items_.pop_front();   // a camera: drop the oldest frame, never block
            }
        } else {
            room_.wait(lock, [this] { return stopped_ || items_.size() < capacity_; });
        }
        if (stopped_) {
            return false;
        }
        items_.push_back(std::move(item));
        ready_.notify_one();
        return true;
    }

    // false once stopped
    bool pop(SourceItem& item)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return stopped_ || !items_.empty(); });
        if (stopped_) {
            return false;
        }
        item = std::move(items_.front());
        items_.pop_front();
        room_.notify_one();
        return true;
    }

    void stop()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
        ready_.notify_all();
        room_.notify_all();
    }

private:
    const std::size_t capacity_;
    const bool keep_latest_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::condition_variable room_;
    std::deque<SourceItem> items_;
    bool stopped_ = false;
};

// what the track thread hands the GUI: a frame and the box found on that frame, together
struct TrackResult {
    cv::Mat frame;
    cv::Rect2f bbox{};
    float score = -1.0f;
    double fps = 0.0;
    TemplateUpdatePreview preview;
    bool restarted = false;
    bool finished = false;
    std::string error;
};

class TrackingPipeline {
public:
    using Notify = std::function<void()>;

    TrackingPipeline(MixFormerV2Tracker& tracker,
                     cv::VideoCapture& capture,
                     const AppOptions& options,
                     double source_fps,
                     Notify notify)
        : tracker_(tracker),
          capture_(capture),
          options_(options),
          frame_interval_(std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(1.0 / source_fps))),
          queue_(options.use_camera ? 2 : 4, options.use_camera),
          notify_(std::move(notify))
    {
        if (!options_.track_log_path.empty()) {
            track_log_.open(options_.track_log_path, std::ios::trunc);
            if (!track_log_) {
                throw std::runtime_error("cannot write track log: " + options_.track_log_path);
            }
        }
    }

    ~TrackingPipeline()
    {
        stop();
    }

    // initialize on this frame and box, then follow the frames that come after it
    void start(const cv::Mat& first_frame, const cv::Rect2f& roi)
    {
        if (started_) {
            return;
        }
        started_ = true;
        roi_ = roi;
        first_frame_ = first_frame.clone();
        decode_thread_ = std::thread([this] { decode_loop(); });
        track_thread_ = std::thread([this] { track_loop(); });
    }

    void stop()
    {
        stopping_ = true;
        queue_.stop();
        if (decode_thread_.joinable()) {
            decode_thread_.join();
        }
        if (track_thread_.joinable()) {
            track_thread_.join();
        }
    }

    // the newest result, or false when there is none since the last call
    bool take(TrackResult& result)
    {
        std::lock_guard<std::mutex> lock(result_mutex_);
        notified_ = false;
        if (!has_result_) {
            return false;
        }
        result = std::move(latest_);
        latest_ = {};
        has_result_ = false;
        return true;
    }

    void add_display_time(double ms)
    {
        std::lock_guard<std::mutex> lock(perf_mutex_);
        display_ms_ += ms;
        ++display_count_;
    }

private:
    using Clock = std::chrono::steady_clock;

    static double elapsed_ms(Clock::time_point from)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
    }

    // ---- decode thread: the only user of the capture once tracking runs ----
    void decode_loop()
    {
        try {
            while (!stopping_) {
                SourceItem item;
                const auto t0 = Clock::now();
                if (!capture_.read(item.frame) || item.frame.empty()) {
                    if (options_.use_camera) {
                        throw std::runtime_error("cannot read frame from camera " +
                                                 std::to_string(options_.camera_index));
                    }
                    if (!options_.loop) {
                        item = {};
                        item.end = true;
                        queue_.push(std::move(item));
                        return;
                    }
                    item = {};
                    item.restart = true;
                    if (!read_first_frame(item.frame)) {
                        throw std::runtime_error("cannot restart video loop: " + options_.video_path);
                    }
                }
                decode_ms_ = decode_ms_ + elapsed_ms(t0);
                if (!queue_.push(std::move(item))) {
                    return;
                }
            }
        } catch (const std::exception& e) {
            publish_error(e.what());
            queue_.stop();
        }
    }

    bool read_first_frame(cv::Mat& frame)
    {
        capture_.set(cv::CAP_PROP_POS_FRAMES, 0);
        if (capture_.read(frame) && !frame.empty()) {
            return true;
        }
        capture_.release();
        return capture_.open(options_.video_path) && capture_.read(frame) && !frame.empty();
    }

    // ---- track thread: the only user of the tracker ----
    void track_loop()
    {
        try {
            initialize(first_frame_, false);
            first_frame_.release();
            auto due = Clock::now();
            SourceItem item;
            while (queue_.pop(item)) {
                if (item.end) {
                    TrackResult result;
                    result.finished = true;
                    publish(std::move(result));
                    return;
                }
                if (item.restart) {
                    std::cout << "[Loop] Restarted video from the first frame." << std::endl;
                    initialize(item.frame, true);
                    due = Clock::now();
                    continue;
                }
                if (!options_.use_camera) {   // a video plays at its own speed, not faster
                    due += frame_interval_;
                    const auto now = Clock::now();
                    if (due > now) {
                        std::this_thread::sleep_until(due);
                    } else if (now - due > frame_interval_) {
                        due = now;   // behind: carry on from here rather than rush to catch up
                    }
                }

                const auto t0 = Clock::now();
                const cv::Rect bbox = tracker_.update(item.frame);
                const double track_ms = elapsed_ms(t0);
                ++tracked_frames_;
                const float score = tracker_.last_pred_score();
                if (track_log_) {
                    track_log_ << tracked_frames_ << ',' << score << ',' << bbox.x << ',' << bbox.y << ','
                               << bbox.width << ',' << bbox.height << '\n';
                    track_log_.flush();
                }
                update_fps();

                TrackResult result;
                result.frame = std::move(item.frame);
                result.bbox = cv::Rect2f(static_cast<float>(bbox.x), static_cast<float>(bbox.y),
                                         static_cast<float>(bbox.width), static_cast<float>(bbox.height));
                result.score = score;
                result.fps = fps_;
                result.preview = tracker_.take_template_update_preview();
                publish(std::move(result));
                report_perf(track_ms);
            }
        } catch (const std::exception& e) {
            publish_error(e.what());
            queue_.stop();
        }
    }

    void initialize(const cv::Mat& frame, bool restarted)
    {
        tracker_.init(frame, roi_);
        tracked_frames_ = 0;
        fps_ = 0.0;
        last_frame_time_ = Clock::now();
        TrackResult result;
        result.frame = frame;
        result.bbox = roi_;
        result.restarted = restarted;
        result.preview = tracker_.take_template_update_preview();
        publish(std::move(result));
    }

    void update_fps()
    {
        const auto now = Clock::now();
        const double seconds = std::chrono::duration<double>(now - last_frame_time_).count();
        last_frame_time_ = now;
        if (seconds > 0.0) {
            const double instant = 1.0 / seconds;
            fps_ = fps_ <= 0.0 ? instant : fps_ * 0.88 + instant * 0.12;
        }
    }

    void report_perf(double track_ms)
    {
        if (!options_.perf) {
            return;
        }
        track_ms_sum_ += track_ms;
        if (++perf_frames_ < 150) {
            return;
        }
        double display_ms = 0.0;
        int display_count = 0;
        {
            std::lock_guard<std::mutex> lock(perf_mutex_);
            display_ms = display_ms_;
            display_count = display_count_;
            display_ms_ = 0.0;
            display_count_ = 0;
        }
        const double decode_ms = decode_ms_.exchange(0.0);
        std::cout << "[Perf] per frame: decode " << decode_ms / perf_frames_ << " ms, track "
                  << track_ms_sum_ / perf_frames_ << " ms, display "
                  << (display_count > 0 ? display_ms / display_count : 0.0) << " ms ("
                  << display_count << " of " << perf_frames_ << " frames drawn), tracking "
                  << fps_ << " fps" << std::endl;
        perf_frames_ = 0;
        track_ms_sum_ = 0.0;
    }

    // the newest result replaces one the GUI has not taken yet, keeping what must not be lost
    void publish(TrackResult result)
    {
        bool notify = false;
        {
            std::lock_guard<std::mutex> lock(result_mutex_);
            if (has_result_) {
                if (result.preview.image.isNull() && !latest_.preview.image.isNull()) {
                    result.preview = std::move(latest_.preview);
                }
                result.restarted = result.restarted || latest_.restarted;
                if (result.error.empty()) {
                    result.error = std::move(latest_.error);
                }
            }
            latest_ = std::move(result);
            has_result_ = true;
            notify = !notified_;
            notified_ = true;
        }
        if (notify) {
            notify_();
        }
    }

    void publish_error(const std::string& message)
    {
        TrackResult result;
        result.error = message.empty() ? "error" : message;
        publish(std::move(result));
    }

    MixFormerV2Tracker& tracker_;
    cv::VideoCapture& capture_;
    const AppOptions& options_;
    const Clock::duration frame_interval_;
    FrameQueue queue_;
    Notify notify_;
    std::ofstream track_log_;

    std::thread decode_thread_;
    std::thread track_thread_;
    std::atomic<bool> stopping_{false};
    bool started_ = false;
    cv::Rect2f roi_{};
    cv::Mat first_frame_;

    // track thread only
    int tracked_frames_ = 0;
    double fps_ = 0.0;
    Clock::time_point last_frame_time_ = Clock::now();
    int perf_frames_ = 0;
    double track_ms_sum_ = 0.0;

    std::atomic<double> decode_ms_{0.0};
    std::mutex perf_mutex_;
    double display_ms_ = 0.0;
    int display_count_ = 0;

    std::mutex result_mutex_;
    TrackResult latest_;
    bool has_result_ = false;
    bool notified_ = false;
};

class TemplatePreviewWindow : public QWidget {
public:
    explicit TemplatePreviewWindow(QWidget* parent = nullptr)
        : QWidget(parent, Qt::Window)
    {
        setWindowTitle("Online Target Template");
        setMinimumSize(280, 320);
        resize(360, 400);
    }

    void show_preview(TemplateUpdatePreview preview)
    {
        if (preview.image.isNull()) {
            return;
        }

        image_ = std::move(preview.image);
        description_ = template_preview_description(preview);

        show();
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter painter(this);
        painter.fillRect(rect(), QColor(18, 20, 24));

        const QRect text_rect = rect().adjusted(12, 10, -12, 0);
        painter.setPen(QColor(225, 230, 236));
        painter.drawText(text_rect, Qt::AlignHCenter | Qt::AlignTop, description_);

        if (image_.isNull()) {
            return;
        }

        QRect image_area = rect().adjusted(12, 42, -12, -12);
        QSize draw_size = image_.size();
        draw_size.scale(image_area.size(), Qt::KeepAspectRatio);
        const QRect draw_rect(image_area.center().x() - draw_size.width() / 2,
                              image_area.center().y() - draw_size.height() / 2,
                              draw_size.width(),
                              draw_size.height());
        painter.drawImage(draw_rect, image_);
    }

private:
    QImage image_;
    QString description_;
};

class TrackingWindow : public QWidget {
public:
    TrackingWindow(AppOptions options, std::unique_ptr<MixFormerV2Tracker> tracker)
        : options_(std::move(options)),
          tracker_(std::move(tracker)),
          template_preview_window_(this)
    {
        setWindowTitle(QString("MixFormerV2 Tracking (%1)").arg(QString::fromStdString(backend_label(options_.backend))));
        setFocusPolicy(Qt::StrongFocus);
        setMouseTracking(true);
        // paintEvent covers every pixel itself (the picture and the bars beside it): Qt need not
        // clear the whole window first on every frame
        setAttribute(Qt::WA_OpaquePaintEvent);
        setAttribute(Qt::WA_NoSystemBackground);
        setMinimumSize(640, 360);

        open_input();

        double fps = cap_.get(cv::CAP_PROP_FPS);
        if (!std::isfinite(fps) || fps <= 1.0) {
            fps = 30.0;
        }

        if (!cap_.read(current_frame_) || current_frame_.empty()) {
            throw std::runtime_error("cannot read first frame from " + input_description());
        }
        frame_size_ = QSize(current_frame_.cols, current_frame_.rows);
        update_banner_fonts();   // again on every resize, once the real window size is known

        // results arrive from the track thread; the GUI thread picks them up
        pipeline_ = std::make_unique<TrackingPipeline>(*tracker_, cap_, options_, fps, [this]() {
            QMetaObject::invokeMethod(this, [this]() { take_results(); }, Qt::QueuedConnection);
        });

        template_popup_timer_.setSingleShot(true);
        connect(&template_popup_timer_, &QTimer::timeout, this, [this]() {
            template_popup_visible_ = false;
            update();
        });

        if (options_.auto_chick) {
            selected_roi_ = chick_roi_for_frame(current_frame_.size());
            std::cout << "[Auto ROI] Chick preset: x=" << selected_roi_.x
                      << " y=" << selected_roi_.y << " width=" << selected_roi_.width
                      << " height=" << selected_roi_.height << std::endl;
            start_tracking();
        } else {
            std::cout << "[" << backend_label(options_.backend)
                      << " Mode] Drag to select the object to track; tracking starts on release."
                      << std::endl;
        }
    }

    ~TrackingWindow() override
    {
        pipeline_.reset();   // stop and join the threads before the tracker and the capture go
    }

protected:
    void paintEvent(QPaintEvent*) override
    {
        const auto t0 = std::chrono::steady_clock::now();
        QPainter painter(this);
        const QRectF image_rect = image_draw_rect();
        if (frame_size_.isEmpty()) {
            painter.fillRect(rect(), QColor(8, 10, 12));
            return;
        }
        // only the bars beside the picture are cleared, not the whole window under it
        const QRegion bars = QRegion(rect()) - QRegion(image_rect.toAlignedRect());
        for (const QRect& bar : bars) {
            painter.fillRect(bar, QColor(8, 10, 12));
        }
        ensure_display_image();
        if (display_image_.size() == image_rect.size().toSize()) {
            painter.drawImage(image_rect.topLeft(), display_image_);   // already at screen size: a copy
        } else {
            painter.drawImage(image_rect, display_image_);
        }
        painter.setRenderHint(QPainter::Antialiasing, true);

        draw_tracking_overlay(painter, image_rect);
        draw_selection_overlay(painter, image_rect);
        draw_hud(painter, image_rect);
        draw_selection_banner(painter, image_rect);
        draw_template_popup(painter);
        draw_exit_button(painter);
        if (!launcher_ready_notified_) {
            notify_launcher_ready();
            launcher_ready_notified_ = true;
        }
        if (prepared_ms_ >= 0.0) {   // a new frame was drawn: its preparation is part of this paint
            pipeline_->add_display_time(
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            prepared_ms_ = -1.0;
        }
    }

    void resizeEvent(QResizeEvent* event) override
    {
        display_image_ = {};   // made again at the new size on the next paint
        update_banner_fonts();
        QWidget::resizeEvent(event);
    }

    void mousePressEvent(QMouseEvent* event) override
    {
        if (options_.show_exit_button &&
            event->button() == Qt::LeftButton &&
            exit_button_rect().contains(event->pos())) {
            QCoreApplication::quit();
            return;
        }

        if (mode_ != Mode::Selecting || event->button() != Qt::LeftButton) {
            QWidget::mousePressEvent(event);
            return;
        }

        cv::Point2f image_point;
        if (!widget_to_image(event->pos(), image_point)) {
            return;
        }
        dragging_ = true;
        selection_too_small_ = false;
        drag_start_ = image_point;
        drag_current_ = image_point;
        selected_roi_ = {};
        update();
    }

    void mouseMoveEvent(QMouseEvent* event) override
    {
        if (mode_ == Mode::Selecting && dragging_) {
            widget_to_image_clamped(event->pos(), drag_current_);
            selected_roi_ = normalized_rect(drag_start_, drag_current_);
            update();
            return;
        }
        QWidget::mouseMoveEvent(event);
    }

    void mouseReleaseEvent(QMouseEvent* event) override
    {
        if (mode_ == Mode::Selecting && dragging_ && event->button() == Qt::LeftButton) {
            widget_to_image_clamped(event->pos(), drag_current_);
            selected_roi_ = normalized_rect(drag_start_, drag_current_);
            dragging_ = false;
            start_tracking();
            return;
        }
        QWidget::mouseReleaseEvent(event);
    }

    void keyPressEvent(QKeyEvent* event) override
    {
        if (event->key() == Qt::Key_Escape || event->key() == Qt::Key_Q) {
            QCoreApplication::quit();
            return;
        }
        if (event->key() == Qt::Key_F) {
            isFullScreen() ? showNormal() : showFullScreen();
            return;
        }
        QWidget::keyPressEvent(event);
    }

private:
    enum class Mode {
        Selecting,
        Tracking,
        Finished,
        Error,
    };

    static std::string fourcc_text(int fourcc)
    {
        std::string text(4, ' ');
        for (int i = 0; i < 4; ++i) {
            const unsigned char ch = static_cast<unsigned char>((fourcc >> (8 * i)) & 0xff);
            text[static_cast<std::size_t>(i)] = std::isprint(ch) ? static_cast<char>(ch) : '?';
        }
        return text;
    }

    std::string input_description() const
    {
        if (options_.use_camera) {
            return "camera " + std::to_string(options_.camera_index);
        }
        return "video: " + options_.video_path;
    }

    void open_input()
    {
        cap_.release();
        if (!options_.use_camera) {
            if (!cap_.open(options_.video_path)) {
                throw std::runtime_error("cannot open video: " + options_.video_path);
            }
            return;
        }

        // V4L2 directly, as hand-landmark-pose.cpp does. OpenCV's default backend on this board is
        // GStreamer, whose wrapper ignores FOURCC / size requests ("unhandled property"), so the UVC
        // camera stayed in its power-on mode: raw YUYV 2560x1440 at 2 fps.
        if (!cap_.open(options_.camera_index, cv::CAP_V4L2)) {
            std::cerr << "[Warn] V4L2 could not open camera " << options_.camera_index
                      << "; trying OpenCV's default backend." << std::endl;
            if (!cap_.open(options_.camera_index)) {
                throw std::runtime_error("cannot open camera: " +
                                         std::to_string(options_.camera_index));
            }
        }

        const int mjpg = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
        // Without --width/--height ask for 720p too: the camera's own default (2560x1440) is far
        // more than the 224x224 tracker needs and costs decode time on every frame.
        const int want_width = options_.camera_width > 0 ? options_.camera_width : kDefaultCameraWidth;
        const int want_height = options_.camera_height > 0 ? options_.camera_height : kDefaultCameraHeight;

        // Fallback order when the camera refuses a size: the request, then 720p, then VGA (both
        // offered in MJPG at 30 fps by common UVC cameras). If none is taken exactly, ask for the
        // request once more and keep the nearest mode the driver picks.
        std::vector<cv::Size> candidates{{want_width, want_height}};
        for (const cv::Size& fallback : {cv::Size(kDefaultCameraWidth, kDefaultCameraHeight), cv::Size(640, 480)}) {
            if (std::find(candidates.begin(), candidates.end(), fallback) == candidates.end()) {
                candidates.push_back(fallback);
            }
        }
        bool exact = false;
        for (const cv::Size& size : candidates) {
            exact = request_camera_mode(mjpg, size);
            if (exact) {
                if (size != candidates.front()) {
                    std::cerr << "[Warn] Camera refused " << want_width << 'x' << want_height
                              << "; fell back to " << size.width << 'x' << size.height << '.' << std::endl;
                }
                break;
            }
        }
        if (!exact) {
            request_camera_mode(mjpg, candidates.front());
        }

        const int actual_fourcc = static_cast<int>(std::lround(cap_.get(cv::CAP_PROP_FOURCC)));
        const int actual_width = static_cast<int>(std::lround(cap_.get(cv::CAP_PROP_FRAME_WIDTH)));
        const int actual_height = static_cast<int>(std::lround(cap_.get(cv::CAP_PROP_FRAME_HEIGHT)));
        const double actual_fps = cap_.get(cv::CAP_PROP_FPS);
        std::cout << "[Camera] index=" << options_.camera_index
                  << " backend=" << cap_.getBackendName()
                  << " format=" << fourcc_text(actual_fourcc)
                  << " resolution=" << actual_width << 'x' << actual_height
                  << " fps=" << actual_fps << std::endl;

        if (actual_fourcc != mjpg) {
            std::cerr << "[Warn] Camera is not reporting MJPG after configuration"
                      << " (actual=" << fourcc_text(actual_fourcc) << ")." << std::endl;
        }
        if (actual_width != want_width || actual_height != want_height) {
            std::cerr << "[Warn] Camera adjusted the requested resolution "
                      << want_width << 'x' << want_height << " to "
                      << actual_width << 'x' << actual_height << '.' << std::endl;
        }
        if (actual_fps > 0.0 && actual_fps < kCameraFps * 0.5) {
            std::cerr << "[Warn] Camera runs at only " << actual_fps
                      << " fps; tracking will be limited to that." << std::endl;
        }
    }

    // MJPG before the size: in raw YUYV this camera offers 720p at 10 fps at most, so the size has
    // to be negotiated in the compressed format to get 30 fps. True when the size was taken exactly.
    bool request_camera_mode(int fourcc, const cv::Size& size)
    {
        if (!cap_.set(cv::CAP_PROP_FOURCC, static_cast<double>(fourcc))) {
            std::cerr << "[Warn] Camera backend rejected the MJPG format request." << std::endl;
        }
        cap_.set(cv::CAP_PROP_FRAME_WIDTH, size.width);
        cap_.set(cv::CAP_PROP_FRAME_HEIGHT, size.height);
        cap_.set(cv::CAP_PROP_FPS, kCameraFps);
        return static_cast<int>(std::lround(cap_.get(cv::CAP_PROP_FRAME_WIDTH))) == size.width &&
               static_cast<int>(std::lround(cap_.get(cv::CAP_PROP_FRAME_HEIGHT))) == size.height;
    }

    QRectF exit_button_rect() const
    {
        const int x = std::max(0, width() - kExitButtonWidth - kExitButtonMargin);
        return QRectF(x, kExitButtonMargin, kExitButtonWidth, kExitButtonHeight);
    }

    void draw_exit_button(QPainter& painter) const
    {
        if (!options_.show_exit_button) {
            return;
        }

        const QRectF button_rect = exit_button_rect();
        painter.save();
        painter.setRenderHint(QPainter::Antialiasing, true);
        painter.setPen(QPen(QColor(60, 60, 60), 1));
        painter.setBrush(QColor(48, 45, 45, 230));
        painter.drawRoundedRect(button_rect, 6, 6);

        painter.setFont(exit_font_);
        painter.setPen(QColor(204, 204, 204));
        painter.drawText(button_rect, Qt::AlignCenter, "X");
        painter.restore();
    }

    // the frame scaled to the widget once per frame, in the screen's own pixel format, so that
    // painting is a plain copy: no scaling and no format conversion inside paintEvent
    void ensure_display_image()
    {
        if (!display_image_.isNull() || current_frame_.empty()) {
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const QSize target = image_draw_rect().size().toSize();
        if (target.isEmpty()) {
            return;
        }
        if (target.width() == current_frame_.cols && target.height() == current_frame_.rows) {
            cv::cvtColor(current_frame_, display_mat_, cv::COLOR_BGR2BGRA);
        } else {
            cv::resize(current_frame_, display_scaled_, cv::Size(target.width(), target.height()), 0, 0,
                       cv::INTER_LINEAR);
            cv::cvtColor(display_scaled_, display_mat_, cv::COLOR_BGR2BGRA);
        }
        // BGRA bytes are QImage::Format_RGB32 on this little-endian board; no copy
        display_image_ = QImage(display_mat_.data, display_mat_.cols, display_mat_.rows,
                                static_cast<int>(display_mat_.step), QImage::Format_RGB32);
        prepared_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    QRectF image_draw_rect() const
    {
        QSize target_size = frame_size_;
        target_size.scale(size(), Qt::KeepAspectRatio);
        const QPointF top_left((width() - target_size.width()) * 0.5,
                               (height() - target_size.height()) * 0.5);
        return QRectF(top_left, QSizeF(target_size));
    }

    bool widget_to_image(const QPoint& widget_point, cv::Point2f& image_point) const
    {
        const QRectF image_rect = image_draw_rect();
        if (!image_rect.contains(widget_point)) {
            return false;
        }
        widget_to_image_clamped(widget_point, image_point);
        return true;
    }

    void widget_to_image_clamped(const QPoint& widget_point, cv::Point2f& image_point) const
    {
        const QRectF image_rect = image_draw_rect();
        const double x = std::clamp(static_cast<double>(widget_point.x()), image_rect.left(), image_rect.right());
        const double y = std::clamp(static_cast<double>(widget_point.y()), image_rect.top(), image_rect.bottom());
        const double sx = frame_size_.width() / image_rect.width();
        const double sy = frame_size_.height() / image_rect.height();
        image_point.x = static_cast<float>((x - image_rect.left()) * sx);
        image_point.y = static_cast<float>((y - image_rect.top()) * sy);
    }

    QRectF image_to_widget_rect(const cv::Rect2f& image_rect, const QRectF& draw_rect) const
    {
        const double sx = draw_rect.width() / frame_size_.width();
        const double sy = draw_rect.height() / frame_size_.height();
        return QRectF(draw_rect.left() + image_rect.x * sx,
                      draw_rect.top() + image_rect.y * sy,
                      image_rect.width * sx,
                      image_rect.height * sy);
    }

    void draw_tracking_overlay(QPainter& painter, const QRectF& draw_rect) const
    {
        if (mode_ != Mode::Tracking && mode_ != Mode::Finished) {
            return;
        }
        if (latest_bbox_.width <= 0 || latest_bbox_.height <= 0) {
            return;
        }

        painter.save();
        const QRectF bbox_rect = image_to_widget_rect(latest_bbox_, draw_rect);
        painter.setPen(QPen(QColor(38, 230, 118), 3));
        painter.setBrush(Qt::NoBrush);
        painter.drawRect(bbox_rect);

        const float score = latest_score_;
        if (score >= 0.0f && std::isfinite(score)) {
            QColor accent(255, 91, 91);
            if (score >= options_.track_high_score) {
                accent = QColor(38, 230, 118);
            } else if (score >= options_.track_low_score) {
                accent = QColor(255, 190, 72);
            }

            const QString score_text = QString::number(score, 'f', 3);
            painter.setFont(score_font_);

            const QFontMetrics metrics(score_font_);
            const qreal pill_width = std::max<qreal>(58.0, metrics.horizontalAdvance(score_text) + 22.0);
            constexpr qreal pill_height = 30.0;
            qreal pill_x = bbox_rect.center().x() - pill_width * 0.5;
            pill_x = std::clamp(pill_x,
                                draw_rect.left() + 4.0,
                                draw_rect.right() - pill_width - 4.0);
            const qreal pill_y = std::max(draw_rect.top() + 4.0,
                                          bbox_rect.top() - pill_height - 7.0);
            const QRectF pill_rect(pill_x, pill_y, pill_width, pill_height);

            painter.setPen(Qt::NoPen);
            painter.setBrush(QColor(0, 0, 0, 105));
            painter.drawRoundedRect(pill_rect.translated(0.0, 3.0), 9.0, 9.0);
            painter.setPen(QPen(accent, 1.5));
            painter.setBrush(QColor(13, 17, 20, 225));
            painter.drawRoundedRect(pill_rect, 9.0, 9.0);
            painter.setPen(QColor(245, 245, 245));
            painter.drawText(pill_rect, Qt::AlignCenter, score_text);
        }
        painter.restore();
    }

    void draw_template_popup(QPainter& painter) const
    {
        if (!options_.full_screen || !template_popup_visible_ ||
            fullscreen_template_image_.isNull()) {
            return;
        }

        painter.save();
        painter.setRenderHint(QPainter::Antialiasing, true);
        painter.setRenderHint(QPainter::SmoothPixmapTransform, true);

        const int popup_width = std::clamp(width() / 6, 200, 280);
        const int popup_height = popup_width + 54;
        constexpr int margin = 24;
        const QRectF panel(width() - popup_width - margin,
                           height() - popup_height - margin,
                           popup_width,
                           popup_height);

        painter.setPen(Qt::NoPen);
        painter.setBrush(QColor(0, 0, 0, 120));
        painter.drawRoundedRect(panel.translated(0.0, 5.0), 14.0, 14.0);
        QColor popup_border = dxbrand::qt::kMint;
        popup_border.setAlpha(210);
        painter.setPen(QPen(popup_border, 1.5));
        painter.setBrush(QColor(13, 17, 20, 225));
        painter.drawRoundedRect(panel, 14.0, 14.0);

        painter.setFont(caption_font_);
        painter.setPen(QColor(230, 230, 230));
        painter.drawText(panel.adjusted(10, 8, -10, -popup_width - 8),
                         Qt::AlignCenter | Qt::TextWordWrap,
                         fullscreen_template_description_);

        const QRectF image_rect = panel.adjusted(12, 42, -12, -12);
        QSizeF image_size = fullscreen_template_image_.size();
        image_size.scale(image_rect.size(), Qt::KeepAspectRatio);
        const QRectF target_rect(image_rect.center().x() - image_size.width() * 0.5,
                                 image_rect.center().y() - image_size.height() * 0.5,
                                 image_size.width(),
                                 image_size.height());
        painter.setPen(QPen(QColor(255, 255, 255, 45), 1.0));
        painter.setBrush(Qt::NoBrush);
        painter.drawRoundedRect(target_rect.adjusted(-1, -1, 1, 1), 5.0, 5.0);
        painter.drawImage(target_rect, fullscreen_template_image_);
        painter.restore();
    }

    void draw_selection_overlay(QPainter& painter, const QRectF& draw_rect) const
    {
        if (mode_ != Mode::Selecting) {
            return;
        }

        cv::Rect2f roi = selected_roi_;
        if (dragging_) {
            roi = normalized_rect(drag_start_, drag_current_);
        }
        if (roi.width <= 0.0f || roi.height <= 0.0f) {
            return;
        }

        QColor selection_fill = dxbrand::qt::kYellow;
        selection_fill.setAlpha(42);
        painter.setPen(QPen(dxbrand::qt::kYellow, 2));
        painter.setBrush(selection_fill);
        painter.drawRect(image_to_widget_rect(roi, draw_rect));
    }

    QRectF hud_panel_rect(const QRectF& draw_rect) const
    {
        // the DEEPX wordmark on a row of its own above the title, with half its height clear
        const qreal logo_row = hud_logo_.isNull() ? 0.0 : hud_logo_.height() + kHudLogoGap;
        return QRectF(draw_rect.left() + 16.0, draw_rect.top() + 14.0, 360.0, 72.0 + logo_row);
    }

    void draw_hud(QPainter& painter, const QRectF& draw_rect) const
    {
        const qreal logo_row = hud_logo_.isNull() ? 0.0 : hud_logo_.height() + kHudLogoGap;
        const QRectF panel = hud_panel_rect(draw_rect);
        painter.setPen(Qt::NoPen);
        painter.setBrush(QColor(0, 0, 0, 150));
        painter.drawRoundedRect(panel, 8, 8);
        if (!hud_logo_.isNull()) {
            // whole pixels: drawn 1:1, never resampled
            painter.drawImage(QPointF(std::round(panel.left() + 14.0), std::round(panel.top() + kHudLogoGap)),
                              hud_logo_);
        }
        const QRectF text_panel = panel.adjusted(0, logo_row, 0, 0);

        painter.setFont(hud_title_font_);
        painter.setPen(QColor(250, 250, 250));
        painter.drawText(text_panel.adjusted(14, 10, -12, -36),
                         Qt::AlignLeft | Qt::AlignVCenter,
                         QString("MixFormerV2 (%1)").arg(QString::fromStdString(backend_label(options_.backend))));

        painter.setFont(hud_status_font_);
        painter.setPen(QColor(200, 200, 200));

        QString status;
        switch (mode_) {
        case Mode::Selecting:
            status = "Waiting for a target";   // the instruction itself is the banner
            break;
        case Mode::Tracking:
            status = QString("Tracking  |  %1 FPS").arg(display_fps_, 0, 'f', 1);
            break;
        case Mode::Finished:
            status = "Finished";
            break;
        case Mode::Error:
            status = status_text_;
            break;
        }
        painter.drawText(text_panel.adjusted(14, 34, -12, -10), Qt::AlignLeft | Qt::AlignVCenter, status);
    }

    // ---- the "drag a box" instruction for visitors (manual ROI mode, i.e. without --auto-chick) ----
    // The 14 px HUD line was unreadable from a few metres on a 2560x1440 booth screen, so the
    // instruction is a brand-blue banner centred near the top of the picture (the targets in
    // drone-test.mp4 sit in the middle and lower half). Sizes are given for a 1080-px-high picture
    // and scaled with the picture height: 1.33x at 1440p.
    static constexpr qreal kBannerTitlePx = 44.0;
    static constexpr qreal kBannerSubtitlePx = 24.0;

    static QString banner_title() { return "Drag a box over the target to start tracking"; }
    static QString banner_hint() { return "Click and hold, drag around the object, then let go"; }
    static QString banner_retry_hint() { return "Box too small: hold the button and drag a larger box around the target"; }
    QString banner_subtitle() const { return selection_too_small_ ? banner_retry_hint() : banner_hint(); }

    // The banner layout at scale s: icon square, paddings and text block, in widget pixels.
    struct BannerLayout {
        qreal icon = 0, pad_x = 0, pad_y = 0, gap = 0, line_gap = 0, width = 0, height = 0;
    };
    BannerLayout banner_layout(qreal s, const QFont& title_font, const QFont& subtitle_font) const
    {
        BannerLayout l;
        l.icon = 64.0 * s;
        l.pad_x = 40.0 * s;
        l.pad_y = 24.0 * s;
        l.gap = 30.0 * s;
        l.line_gap = 8.0 * s;
        const QFontMetricsF title_metrics(title_font);
        const QFontMetricsF subtitle_metrics(subtitle_font);
        // both subtitles measured, so the banner keeps one width when the hint changes
        const qreal text_width = std::max({title_metrics.horizontalAdvance(banner_title()),
                                           subtitle_metrics.horizontalAdvance(banner_hint()),
                                           subtitle_metrics.horizontalAdvance(banner_retry_hint())});
        const qreal text_height = title_metrics.height() + l.line_gap + subtitle_metrics.height();
        l.width = 2.0 * l.pad_x + l.icon + l.gap + text_width;
        l.height = 2.0 * l.pad_y + std::max(l.icon, text_height);
        return l;
    }

    // Fonts are made here (on resize), not on every paint.
    void update_banner_fonts()
    {
        const QRectF draw_rect = image_draw_rect();
        if (draw_rect.isEmpty()) {
            return;
        }
        qreal s = std::clamp(draw_rect.height() / 1080.0, 0.5, 3.0);
        for (int attempt = 0; attempt < 2; ++attempt) {
            banner_title_font_ = dxbrand::qt::font(std::max(12, static_cast<int>(std::lround(kBannerTitlePx * s))),
                                                   QFont::ExtraBold);
            banner_subtitle_font_ = dxbrand::qt::font(std::max(10, static_cast<int>(std::lround(kBannerSubtitlePx * s))),
                                                      QFont::Medium);
            const qreal max_width = draw_rect.width() * 0.94;   // narrow windows: shrink to fit
            const qreal width = banner_layout(s, banner_title_font_, banner_subtitle_font_).width;
            if (width <= max_width) {
                break;
            }
            s *= max_width / width;
        }
        banner_scale_ = s;
    }

    void draw_selection_banner(QPainter& painter, const QRectF& draw_rect) const
    {
        // only while waiting for a target; hidden during the drag so it never covers the box
        if (mode_ != Mode::Selecting || dragging_) {
            return;
        }
        const qreal s = banner_scale_;
        const BannerLayout l = banner_layout(s, banner_title_font_, banner_subtitle_font_);

        qreal top = draw_rect.top() + draw_rect.height() * 0.05;
        const qreal left = draw_rect.center().x() - l.width * 0.5;
        const QRectF hud = hud_panel_rect(draw_rect);
        if (left < hud.right() + 12.0) {   // a narrow window: keep clear of the HUD panel
            top = std::max(top, hud.bottom() + 12.0);
        }
        const QRectF banner(left, top, l.width, l.height);
        const qreal radius = 18.0 * s;

        painter.save();
        painter.setRenderHint(QPainter::Antialiasing, true);

        painter.setPen(Qt::NoPen);
        painter.setBrush(QColor(0, 0, 0, 120));
        painter.drawRoundedRect(banner.translated(0.0, 6.0 * s), radius, radius);
        QColor fill = dxbrand::qt::kBlue;   // brand primary #2949FF
        fill.setAlpha(236);
        QColor border = dxbrand::qt::kBlueLight;
        border.setAlpha(150);
        painter.setPen(QPen(border, std::max(1.0, 1.5 * s)));
        painter.setBrush(fill);
        painter.drawRoundedRect(banner, radius, radius);

        // icon: a dashed box in the selection colour with a pointer at its corner, the gesture itself
        const QRectF icon(banner.left() + l.pad_x, banner.center().y() - l.icon * 0.5, l.icon, l.icon);
        const QRectF box = icon.adjusted(0.0, 0.0, -l.icon * 0.22, -l.icon * 0.22);
        QPen dash(dxbrand::qt::kYellow, std::max(2.0, 4.0 * s));
        dash.setDashPattern({2.0, 1.5});
        painter.setPen(dash);
        painter.setBrush(QColor(251, 205, 6, 50));
        painter.drawRoundedRect(box, 4.0 * s, 4.0 * s);
        const qreal u = l.icon / 64.0;   // the pointer is drawn on a 64-unit grid
        const QPointF tip = box.bottomRight() - QPointF(6.0 * u, 6.0 * u);
        const QPolygonF pointer({tip,
                                 tip + QPointF(0.0, 26.0 * u),
                                 tip + QPointF(7.0 * u, 20.0 * u),
                                 tip + QPointF(12.0 * u, 30.0 * u),
                                 tip + QPointF(17.0 * u, 28.0 * u),
                                 tip + QPointF(12.0 * u, 18.0 * u),
                                 tip + QPointF(20.0 * u, 18.0 * u)});
        painter.setPen(QPen(QColor(20, 24, 40), std::max(1.0, 2.0 * u), Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        painter.setBrush(Qt::white);
        painter.drawPolygon(pointer);

        const QFontMetricsF title_metrics(banner_title_font_);
        const QFontMetricsF subtitle_metrics(banner_subtitle_font_);
        const qreal text_left = icon.right() + l.gap;
        const qreal text_height = title_metrics.height() + l.line_gap + subtitle_metrics.height();
        const qreal text_top = banner.center().y() - text_height * 0.5;
        painter.setFont(banner_title_font_);
        painter.setPen(Qt::white);
        painter.drawText(QPointF(text_left, text_top + title_metrics.ascent()), banner_title());
        painter.setFont(banner_subtitle_font_);
        // retry hint in the caution yellow; the normal line in the brand's light tint for text on blue
        painter.setPen(selection_too_small_ ? dxbrand::qt::kYellow : dxbrand::qt::kBlueLight);
        painter.drawText(QPointF(text_left, text_top + title_metrics.height() + l.line_gap + subtitle_metrics.ascent()),
                         banner_subtitle());
        painter.restore();
    }

    void start_tracking()
    {
        if (selected_roi_.width < 2.0f || selected_roi_.height < 2.0f) {
            std::cout << "Invalid bounding box. Select a larger target region." << std::endl;
            selection_too_small_ = true;
            update();
            return;
        }

        latest_bbox_ = selected_roi_;
        latest_score_ = -1.0f;
        mode_ = Mode::Tracking;
        pipeline_->start(current_frame_, selected_roi_);
        update();
    }

    // the newest result of the track thread: its frame and the box found on it
    void take_results()
    {
        TrackResult result;
        if (!pipeline_->take(result)) {
            return;
        }
        if (!result.error.empty()) {
            mode_ = Mode::Error;
            status_text_ = QString::fromStdString(result.error);
            std::cerr << "Error: " << result.error << std::endl;
        }
        if (!result.preview.image.isNull()) {
            show_template_preview(std::move(result.preview));
        }
        if (!result.frame.empty()) {
            current_frame_ = std::move(result.frame);
            display_image_ = {};
            latest_bbox_ = result.bbox;
            latest_score_ = result.score;
            display_fps_ = result.restarted ? 0.0 : result.fps;
        }
        if (result.finished && mode_ == Mode::Tracking) {
            mode_ = Mode::Finished;
        }
        update();
    }

    void show_template_preview(TemplateUpdatePreview preview)
    {
        if (preview.image.isNull()) {
            return;
        }

        if (options_.full_screen) {
            fullscreen_template_description_ = template_preview_description(preview);
            fullscreen_template_image_ = std::move(preview.image);
            template_popup_visible_ = true;
            template_popup_timer_.start(kTemplatePopupDurationMs);
            update();
            return;
        }

        template_preview_window_.show_preview(std::move(preview));
    }

    AppOptions options_;
    std::unique_ptr<MixFormerV2Tracker> tracker_;
    TemplatePreviewWindow template_preview_window_;
    cv::VideoCapture cap_;
    // declared after the tracker and the capture it uses, so it is destroyed (joined) first
    std::unique_ptr<TrackingPipeline> pipeline_;
    cv::Mat current_frame_;       // the frame on screen
    QSize frame_size_;            // its size: the coordinates of boxes and the mouse
    cv::Mat display_scaled_;
    cv::Mat display_mat_;         // the pixels of display_image_
    QImage display_image_;        // current_frame_ at the size it is drawn, Format_RGB32
    double prepared_ms_ = -1.0;
    float latest_score_ = -1.0f;
    QTimer template_popup_timer_;
    QImage fullscreen_template_image_;
    QString fullscreen_template_description_;

    Mode mode_ = Mode::Selecting;
    bool dragging_ = false;
    bool launcher_ready_notified_ = false;
    bool template_popup_visible_ = false;
    cv::Point2f drag_start_{0.0f, 0.0f};
    cv::Point2f drag_current_{0.0f, 0.0f};
    cv::Rect2f selected_roi_{};
    cv::Rect2f latest_bbox_{};
    QString status_text_;
    double display_fps_ = 0.0;
    bool selection_too_small_ = false;   // the last drag was rejected: the banner says why
    qreal banner_scale_ = 1.0;
    QFont banner_title_font_;
    QFont banner_subtitle_font_;

    // DEEPX brand: Pretendard fonts and the white wordmark, made once (not on every paint)
    static constexpr int kHudLogoHeight = 20;
    static constexpr qreal kHudLogoGap = 12.0;   // >= 0.5x the logo height
    const QFont hud_title_font_ = dxbrand::qt::font(20, QFont::ExtraBold);
    const QFont hud_status_font_ = dxbrand::qt::font(14, QFont::Normal);
    const QFont score_font_ = dxbrand::qt::font(16, QFont::DemiBold);
    const QFont caption_font_ = dxbrand::qt::font(12, QFont::DemiBold);
    const QFont exit_font_ = dxbrand::qt::font(13, QFont::Bold);
    const QImage hud_logo_ =
        dxbrand::qt::logo(kHudLogoHeight).convertToFormat(QImage::Format_ARGB32_Premultiplied);
};

}  // namespace

int main(int argc, char** argv)
{
    try {
        AppOptions options = parse_args(argc, argv);
        const bool full_screen = options.full_screen;

        if (!fs::exists(options.model_path)) {
            throw std::runtime_error("model file not found: " + options.model_path);
        }

        QApplication app(argc, argv);
        dxbrand::qt::applyFont(app);

        auto tracker = std::make_unique<MixFormerV2Tracker>(options.model_path,
                                                            options.backend,
                                                            options.track_low_score,
                                                            options.track_high_score,
                                                            options.recovery_search_factor,
                                                            options.normalize_input,
                                                            options.debug);
        TrackingWindow window(std::move(options), std::move(tracker));

        if (full_screen) {
            window.showFullScreen();
        } else {
            window.resize(1280, 720);
            window.show();
        }

        return app.exec();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        print_usage(argv[0]);
        return 1;
    }
}
