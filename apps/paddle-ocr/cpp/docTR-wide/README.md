# docTR Wide OCR Qt5 Demo

This Qt5 C++ application preserves the docTR OCR pipeline and asynchronous
processing architecture in a layout designed for a 1920x1080 display.

The interface contains:

- A 1024x1024 camera preview with detection boxes on the left
- An 800x800 reconstructed OCR result in the upper-right area
- Sharpness, Pause/Resume, end-to-end FPS, autofocus, and Exit controls in the
  lower-right area
- A 1824x48 title bar showing the selected detector and recognizer
- A centered 1824x1072 content area

Unused screen space is filled with the same background color as the original
docTR application.

## Requirements

- A C++17 compiler
- CMake 3.14 or newer
- OpenCV with video I/O support
- Qt5 Widgets
- DX-RT and a compatible DEEPX NPU

The required models are stored under `workspace/models/ocr/doctr` in the
repository package.

## Build

From the repository root:

```bash
./ocr/docTR-wide/build.sh
```

To perform a clean build:

```bash
./ocr/docTR-wide/build.sh --clean
```

The executable is created at
`ocr/docTR-wide/build/doctr_wide_ocr_demo`.

## Run with a Camera

The recommended repository-level script requests a 1920x1080 MJPEG camera
stream at 15 FPS and enables the sharpness filter:

```bash
./scripts/run_ocr_docTR.sh
```

The camera is `/dev/video0` by default. To change the camera for all repository
launch scripts, edit `DX_DEMO_CAMERA_DEVICE` in `config/demo.env`.

When the executable is run directly, its camera defaults are 1920x1080, 30 FPS,
and MJPEG. The application center-crops a 1024x1024 region without resizing and
uses it for both the preview and OCR input.

```bash
./ocr/docTR-wide/build/doctr_wide_ocr_demo \
    --pipeline 1 \
    --camera 0
```

If `--pipeline` or `--pipeline-id` is omitted, pipeline 10 is used.

## Run with a Video

Use the packaged sample video:

```bash
./scripts/run_ocr_docTR_video.sh
```

Or specify a video directly:

```bash
./ocr/docTR-wide/build/doctr_wide_ocr_demo \
    --pipeline 4 \
    --video input.mp4
```

Videos at least 1024x1024 are center-cropped to 1024x1024. Smaller inputs are
center-cropped to a square and resized. For video input, OCR boxes are shown
only when a 64x64 thumbnail comparison indicates that the OCR result and the
current preview represent the same scene. This comparison is not applied to
camera input.

## Controls and Recording

Pause stops capture updates and prevents new OCR requests while preserving the
current preview and result. An inference already running on the NPU is allowed
to finish and is discarded. Resume continues from the paused input position.

Add `-s` or `--save-video` to save a combined 1824x1024 MP4 in the local
`captures/` directory. Encoding runs in a separate thread.

```bash
./ocr/docTR-wide/build/doctr_wide_ocr_demo \
    --pipeline 1 \
    --camera 0 \
    --save-video
```

Use `--model-dir DIR` to load models from a different directory.

## Pipelines

| ID | Detector | Recognizer |
|---:|---|---|
| 1 | `fast_tiny` | `crnn_mobilenet_v3_small` |
| 2 | `fast_tiny` | `crnn_mobilenet_v3_large` |
| 3 | `fast_tiny` | `crnn_vgg16_bn` |
| 4 | `db_resnet34` | `crnn_mobilenet_v3_small` |
| 5 | `db_resnet34` | `crnn_mobilenet_v3_large` |
| 6 | `db_resnet34` | `crnn_vgg16_bn` |
| 7 | `db_mobilenet_v3_large` | `crnn_mobilenet_v3_small` |
| 8 | `db_mobilenet_v3_large` | `crnn_mobilenet_v3_large` |
| 9 | `db_mobilenet_v3_large` | `crnn_vgg16_bn` |
| 10 (default) | `db_resnet50` | `crnn_vgg16_bn` |

Display all command-line options with:

```bash
./ocr/docTR-wide/build/doctr_wide_ocr_demo --help
```
