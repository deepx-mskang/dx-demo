<div align="center">

# dx-demos

[English](../README.md) | [简体中文](README_zh-CN.md) | [繁體中文](README_zh-TW.md) | [日本語](README_ja.md) | **한국어**

</div>

> [!IMPORTANT]
> **고지 사항 (Disclaimer)**
>
> 본 저장소의 모든 코드 및 자료는 **개인이 제작·관리하는 비공식 프로젝트**이며, **주식회사 딥엑스(DEEPX)의 공식 제품·자료·릴리스가 아닙니다.**
> 본 저장소는 데모 및 참고 목적으로만 **"있는 그대로(AS-IS)"** 제공되며, **프로덕션(상용) 환경에서의 사용을 의도하지 않습니다.** 작성자 및 DEEPX는 본 저장소에 대해 **어떠한 보증도 제공하지 않으며, 유지·보수, 버그 수정, 업데이트 및 기술 지원에 대한 책임과 의무가 없습니다.** 사용에 따른 모든 위험과 책임은 사용자 본인에게 있습니다.
> 포함된 서드파티 모델, 가중치 및 참조 오픈소스 프로젝트는 각 원본 라이선스를 따릅니다. 공식 SDK·문서·지원은 [developer.deepx.ai](https://developer.deepx.ai/)를 참고하세요.

**DEEPX NPU 런타임(DXRT)** 기반의 온디바이스 AI 데모 모음입니다. **C++** 및 **Python** 백엔드를 모두 지원하며 객체 검출, 포즈 추정, 시맨틱 세그멘테이션, 단안 깊이 추정, OCR, 3D LiDAR 검출, 자율주행, 제로샷 CLIP, 시각적 객체 추적, 인터랙티브 포즈 미니게임, 오프라인 Model Zoo, 실시간 CPU/NPU 성능 모니터링을 포함합니다.

**지원 환경:** Ubuntu 20.04 / 22.04 / 24.04, Debian 12 / 13 (`x86_64`, `aarch64`)
**권장 여유 디스크 공간:** 최초 설치 시 약 25 GB (`.cache/` 삭제 후 약 17 GB)

> **⚠️ 디스플레이 해상도:** 데모 화면은 **1920 × 1080** 고정 캔버스 기준으로 그려집니다. 데모 실행 전 모니터 해상도를 `1920x1080`으로 설정하세요. 다른 해상도(예: `2560x1440`)에서는 풀스크린 레이아웃이 어긋나거나 화면 일부가 잘려 보일 수 있습니다.
>
> ```bash
> xrandr                                     # 출력 이름과 지원 해상도 확인
> xrandr --output HDMI-2 --mode 1920x1080    # 출력 이름은 위에서 확인한 값으로
> ```

---

## Repository 구조

데모는 모두 `apps/` 아래에 있고, 저장소 루트에는 공용 설치·빌드·설정 스크립트가 있습니다.

| 경로 | 설명 |
|------|------|
| `build.sh` | 최상위 빌드 스크립트 (Python 환경 + OCR Web + DX AI Studio 확인 + 모든 C++ 데모) |
| `setup_env.sh` | 공용 Python 가상환경 `.venv` 생성, `requirements.txt` 및 `dx_engine` 휠 설치, 바탕화면 런처 아이콘 생성 |
| `setup_assets.sh` | `.dxnn` 모델·테스트 비디오 다운로드 (`workspace/` 생성, `demo_assets_v2.tar.gz`) |
| `setup_ai_studio.sh` | DX AI Studio용 `DEEPX-AI/dx-all-suite` (`main` 브랜치) 자동 클론·업데이트 |
| `clean_all.sh` | C++ 빌드 산출물 정리 (`build/`, `bin/`, `cmake-build-*`, `workspace/` 및 `.venv/` 유지) |
| `config.sh` | 카메라(`DX_CAMERA_IDX` / `DX_CAMERA_DEV`), 브라우저, OCR API 공통 설정 |
| `launcher/` | **PySide6 (Qt 6 / QML)** 기반 통합 런처 (5×3 그리드, 5개 언어, C++/Python 전환, 바탕화면·자동실행 스크립트) |
| `scripts/` | 런처 및 각 데모 실행·종료 스크립트 |
| `workspace/` | 데모 모델·비디오 (`setup_assets.sh`로 생성, git 미포함) |
| `apps/ai-codes/` | *AI Codes. DEEPX Runs.* — YOLO26 Pose 인터랙티브 미니게임 키오스크 (스쿼트, 스트레칭, 풍선 터뜨리기) |
| `apps/automotive/` | 자율주행 데모 — Autoware (EgoLanes + AutoSpeed), PIDNet, YOLOPv2, SFA3D (3D LiDAR) |
| `apps/clip-single/` | 제로샷 CLIP 카메라/비디오-텍스트 매칭 (C++ / Qt5 & Python) |
| `apps/depth/` | Depth Anything v2 비동기 단안 깊이 추정 (C++ & Python) |
| `apps/drone/` | MixFormerV2 인터랙티브 시각적 객체 추적 (비디오 & 카메라, C++ & Python) |
| `apps/hand-landmark/` | 실시간 손 랜드마크 및 전신 포즈 추정 (C++ / Qt5 & Python) |
| `apps/paddle-ocr/` | 실시간 PaddleOCR v6 및 docTR 와이드 스크린 카메라 OCR 데모 (C++ & Python) |
| `apps/paddle-ocr-web/` | PP-OCRv5 Web 문서 OCR 데모 (Gradio UI + FastAPI NPU/CPU 서버, 최상위 `build.sh`가 환경 구성) |
| `apps/yolo26/` | YOLO26 4-in-1 동시 검출 / 포즈 / 세그멘테이션 / 깊이 추정 (C++ & Python) |
| `apps/yolo-multi/` | 36채널 실시간 멀티 스트림 YOLOv5s 객체 검출 (C++ & Python) |
| `apps/model-zoo/` | 오프라인 DEEPX Model Zoo 정적 HTML 뷰어 및 업데이트 스크립트 |
| `apps/perf-monitor/` | 실시간 CPU / NPU 사용률·온도 오버레이 모니터 (Python GUI) |

각 C++ 데모 폴더에는 `CMakeLists.txt`와 `build.sh`가 있어 개별 디렉터리에서도 바로 빌드할 수 있습니다.

---

## 사전 요구 사항

### 1. 시스템 패키지 (Ubuntu / Debian)

아래 명령으로 대부분의 C++ 및 Python 데모에 필요한 패키지를 한 번에 설치할 수 있습니다.

```bash
sudo apt update
sudo apt install -y \
    build-essential \
    cmake \
    make \
    pkg-config \
    libopencv-dev \
    qtbase5-dev \
    libssl-dev \
    zlib1g-dev \
    libx11-dev \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    libv4l-dev \
    v4l-utils \
    libcurl4-openssl-dev \
    libxcb-cursor0 \
    libegl1 \
    python3-venv \
    python3-pip \
    git \
    git-lfs \
    curl \
    wget
```

| 패키지 | 용도 |
|--------|------|
| `build-essential`, `cmake`, `make`, `pkg-config` | C++ 빌드 도구 (CMake 3.14 이상 필요) |
| `libopencv-dev` | OpenCV (대부분의 비전 데모) |
| `qtbase5-dev` | Qt5 Widgets GUI (C++ 카메라·뷰어 데모) |
| `libssl-dev` | OpenSSL |
| `zlib1g-dev` | ZLIB (`clip-single`) |
| `libx11-dev` | X11 풀스크린 (`depth`, 선택 사항) |
| `libgstreamer1.0-dev`, `libgstreamer-plugins-base1.0-dev` | GStreamer (`yolo-multi`) |
| `libv4l-dev`, `v4l-utils` | USB 카메라 입력 및 장치 확인 |
| `libcurl4-openssl-dev`, `curl`, `wget` | 모델·에셋·Model Zoo 다운로드 스크립트 |
| `libxcb-cursor0`, `libegl1` | Qt 6 / PySide6 GUI 런타임 라이브러리 (`launcher/`) |
| `python3-venv`, `python3-pip` | 공용 Python `.venv` 가상환경 |
| `git`, `git-lfs` | 서브 프로젝트 클론 및 OCR Web 예제 에셋 다운로드 |

> `aarch64` / ARM64 보드에서는 `python3-pyqt5`도 함께 설치하세요 (`setup_env.sh`가 `--system-site-packages`로 `.venv`를 생성해 PyQt5 소스 빌드를 생략합니다).

OpenCV 코덱·GUI 빌드 의존성이 부족할 경우 아래 패키지를 추가로 설치하세요.

```bash
sudo apt install -y \
    libjpeg-dev \
    libtiff5-dev \
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libxvidcore-dev \
    libavutil-dev \
    libtbb-dev \
    libeigen3-dev \
    libx264-dev \
    libgtk2.0-dev
```

### 2. DEEPX Runtime (DXRT)

대부분의 데모는 DEEPX NPU 런타임 라이브러리 **DXRT**가 필요합니다. DXRT는 표준 Ubuntu/Debian apt로 제공되지 않으며, [developer.deepx.ai](https://developer.deepx.ai/)의 공식 SDK 설치 가이드에 따라 별도로 설치해야 합니다(`libdxrt-bin` deb 패키지 또는 `dx-all-suite` 설치).

### 3. ONNX Runtime (`clip-single` & `drone` C++)

`clip-single`(CLIP 텍스트 인코더)과 `drone`(C++ ONNX 백엔드 지원)은 **ONNX Runtime**이 추가로 필요합니다. 시스템에 설치되어 있지 않다면 [ONNX Runtime 릴리스](https://github.com/microsoft/onnxruntime/releases)에서 아키텍처에 맞는 Linux 패키지(`x86_64` 또는 `aarch64`)를 받아 설치한 뒤, 빌드 시 루트 경로를 지정합니다.

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release \
    -DONNXRUNTIME_ROOT=/path/to/onnxruntime
```

### 4. DEEPX NPU 하드웨어

`.dxnn` 모델을 실제로 추론하려면 DEEPX DX-M1 NPU가 장착된 보드와 드라이버(`/dev/dxrt0`)가 필요합니다. C++ 빌드만 검증할 때는 DXRT 헤더·라이브러리만 있으면 됩니다.

---

## 데모 에셋

`.dxnn` 모델과 테스트 비디오는 용량이 커서 git에 포함되지 않습니다. 저장소 루트에서 `setup_assets.sh`를 실행하면 [demo_assets_v2.tar.gz](https://cs.deepx.ai/_deepx_fae_archive/demo_application/demo_assets_v2.tar.gz)를 내려받아 `workspace/`에 압축을 풉니다. 기존 버전의 `workspace/`가 있는 경우에도 `workspace/.assets_version`을 비교해 자동으로 `v2`로 업데이트합니다.

```bash
./setup_assets.sh
```

압축 해제 후 디렉터리 구조:

```text
workspace/
├── models/    # *.dxnn 모델
└── videos/    # 테스트 영상
```

| 옵션 / 환경 변수 | 설명 |
|------------------|------|
| `--force` | 기존 `workspace/`가 `v2`여도 다시 다운로드·압축 해제 |
| `--help` | 사용법 출력 |
| `DX_DEMOS_ASSETS_URL` | 다운로드 URL 변경 (기본: `https://cs.deepx.ai/_deepx_fae_archive/demo_application/demo_assets_v2.tar.gz`) |

`workspace/`가 이미 최신 상태이면 스크립트는 다운로드를 건너뜁니다. 다운로드 파일은 `.cache/demo_assets_v2.tar.gz`에 캐시됩니다(`curl` 또는 `wget` 필요). 압축 해제 완료 후 `.cache/`를 삭제하면 약 5 GB의 용량을 확보할 수 있습니다.

데모 실행 전에 에셋을 먼저 받아 두세요.

---

## Model Zoo 업데이트

`apps/model-zoo/` 데모는 미리 받아 둔 독립 정적 HTML 페이지를 브라우저로 열어 **100% 오프라인**으로 동작합니다(531개 모델 내장). 최신 페이지로 갱신하려면 아래를 실행하세요.

```bash
./apps/model-zoo/update_modelzoo.sh
```

기본적으로 [developer.deepx.ai/modelzoo/](https://developer.deepx.ai/modelzoo/)에 임베드된 단독 HTML 페이지를 내려받아 `apps/model-zoo/DX_ModelZoo_<YYYYMMDD>.html`로 저장하고 `DX_ModelZoo_latest.html` 심볼릭 링크를 원자적으로 교체합니다(런처의 **Model Zoo → Start**가 이 링크를 엽니다). 다운로드가 실패하면 기존 HTML과 링크를 그대로 유지합니다.

| 환경 변수 | 설명 |
|-----------|------|
| `DX_MODELZOO_URL` | 직접 다운로드할 HTML URL 지정 (기본: `https://developer.deepx.ai/modelzoo/`의 iframe 소스) |

`curl` 또는 `wget`이 필요합니다.

---

## DX AI Studio 설치 (`dx-all-suite`)

런처의 **DX AI Studio** 카드는 `DEEPX-AI/dx-all-suite` 저장소의 `dx-ai-studio/launcher.sh`를 실행합니다(`$AI_STUDIO_DIR` → `$DX_ALL_SUITE_DIR/dx-ai-studio` → `~/dx-all-suite/dx-ai-studio` → `~/m1/dx-all-suite/dx-ai-studio` 순으로 탐색).

이미 SDK가 설치돼 있으면 기존 경로를 그대로 사용하며 건드리지 않습니다. `dx-all-suite` 없이 DXRT 패키지만 설치된 환경에서는 아래 스크립트로 `main` 브랜치를 받을 수 있습니다(`./build.sh` 실행 시에도 자동으로 확인하며, 런처에서 카드를 눌렀을 때 미설치 상태면 다운로드 확인 창이 뜹니다):

```bash
./setup_ai_studio.sh
```

| 옵션 / 환경 변수 | 설명 |
|------------------|------|
| `--dir <PATH>` / `DX_ALL_SUITE_DIR` | 클론 대상 경로 (기본: `~/dx-all-suite`) |
| `--branch <NAME>` / `DX_ALL_SUITE_BRANCH` | 클론 브랜치 (기본: `main`) |
| `--update` | 기존 clean 상태의 `dx-all-suite` 저장소 및 서브모듈을 fast-forward 최신화 |
| `--full-history` | `--depth 1` 대신 전체 커밋 히스토리 클론 |

---

## 카메라 설정

모든 카메라 기반 데모(Python, C++, JSON 설정 앱)는 저장소 루트의 [`config.sh`](../config.sh)를 공통으로 사용합니다. 런처 상단 헤더의 카메라 드롭다운에서도 실시간으로 전환할 수 있습니다.

`/dev/video0`이 아닌 다른 카메라(예: `/dev/video1` 또는 외장 USB 웹캠)를 사용하는 경우 `config.sh`에서 `DX_CAMERA_IDX`만 수정하세요:

```bash
# dx-demos/config.sh
export DX_CAMERA_IDX="1"  # 사용할 카메라 인덱스로 변경
export DX_CAMERA_DEV="/dev/video${DX_CAMERA_IDX}"
```

- **`DX_CAMERA_IDX`**: 주로 Python/OpenCV 백엔드에서 사용합니다(예: `0`, `1`).
- **`DX_CAMERA_DEV`**: C++/V4L2/GStreamer 백엔드에서 사용합니다(예: `/dev/video0`). `DX_CAMERA_IDX`에서 자동 생성되므로 보통 **`DX_CAMERA_IDX`만 변경**하면 됩니다.

이 파일 하나만 바꾸면 C++ 재컴파일이나 Python 스크립트 수정 없이 모든 런처 스크립트와 데모에 자동 적용됩니다.

---

## 빌드

### 최상위 빌드 (권장)

저장소 루트의 `build.sh` 하나로 Python 환경과 모든 C++ 데모를 한 번에 준비합니다.

```bash
./build.sh
```

수행 순서:

1. **Python 환경** — `setup_env.sh`로 공용 `.venv`를 만들고 아키텍처(`x86_64` / `aarch64`)에 맞는 `requirements.txt`와 `dx_engine` 휠을 설치한 뒤 바탕화면 런처 아이콘(`dx-launcher.desktop`)을 생성합니다.
2. **OCR Web 환경** — `apps/paddle-ocr-web/build.sh`로 Gradio UI·FastAPI OCR 서버 저장소를 clone하고 전용 venv 구성, LFS 예제 및 NPU 모델 다운로드를 진행합니다.
3. **DX AI Studio 확인** — `setup_ai_studio.sh`로 `dx-all-suite` 존재 여부를 확인하고, 없으면 `~/dx-all-suite`에 `main` 브랜치를 shallow clone합니다.
4. **C++ 데모** — `apps/**/cpp/**/build.sh`를 모두 찾아 순서대로 빌드하고, 마지막에 성공/실패 요약을 출력합니다.

| 옵션 | 설명 |
|------|------|
| `--clean` | 각 C++ 데모를 클린 빌드하고 OCR Web venv도 새로 만듭니다 |
| `--lang cpp` | C++ 데모만 빌드 (Python·OCR Web·AI Studio 환경 구성 생략) |
| `--lang python` | Python·OCR Web·AI Studio 환경만 구성 (C++ 빌드 생략) |
| `--lang all` | 기본값. 둘 다 수행 |
| `--no-ocr-web` | OCR Web 환경 구성만 건너뜁니다 |
| `--no-ai-studio` | DX AI Studio(`dx-all-suite`) 자동 클론 단계를 건너뜁니다 |

> **OCR Web 환경 구성은 오래 걸립니다.** 저장소 2개 clone + venv 2개 + `paddlepaddle` 설치라 네트워크 상태를 탑니다. 이미 구성돼 있으면 각 단계를 건너뛰므로 재실행은 빠릅니다. 실패하더라도 C++ 빌드는 계속 진행되고 마지막에 실패로 보고되며, `apps/paddle-ocr-web/python/build.sh`로 따로 재시도할 수 있습니다. 이 데모가 필요 없다면 `--no-ocr-web`을 쓰세요.

빌드 산출물을 지우려면 `./clean_all.sh`를 실행합니다. `workspace/`, 에셋, `.venv/`는 남깁니다.

### 개별 데모 빌드

각 C++ 데모 디렉터리에서 `build.sh`를 실행합니다.

```bash
cd apps/depth/cpp          # 예시: depth 데모
./build.sh
```

클린 빌드:

```bash
./build.sh --clean
```

각 데모 `build.sh` 동작:

1. `build/` 디렉터리 생성
2. `build/` 안에서 `cmake .. -DCMAKE_BUILD_TYPE=Release` 실행
3. `make -j$(nproc)`로 병렬 빌드

빌드 결과 바이너리는 각 데모의 `build/` 폴더에 생성됩니다. 단독 실행 방법은 해당 폴더의 `README.md`를 참고하세요.

### 빌드 대상 위치

| 경로 | 데모 |
|------|------|
| `apps/automotive/cpp/autoware/` | Autoware (EgoLanes + AutoSpeed) |
| `apps/automotive/cpp/pidnet/` | PIDNet 세그멘테이션 |
| `apps/automotive/cpp/sfa3d/` | SFA3D 3D LiDAR 검출 |
| `apps/automotive/cpp/yolopv2/` | YOLOPv2 멀티태스크 주행 |
| `apps/clip-single/cpp/` | CLIP 카메라/비디오-텍스트 매칭 |
| `apps/depth/cpp/` | Depth Anything v2 |
| `apps/drone/cpp/` | MixFormerV2 시각적 객체 추적 |
| `apps/hand-landmark/cpp/` | 손 랜드마크 및 포즈 추정 |
| `apps/paddle-ocr/cpp/` | PaddleOCR v6 카메라 데모 |
| `apps/paddle-ocr/cpp/docTR-wide/` | docTR 와이드 스크린 OCR 데모 |
| `apps/yolo-multi/cpp/` | 36채널 멀티 스트림 YOLO |
| `apps/yolo26/cpp/yolo26s_3/` | YOLO26 4-in-1 (검출 / 포즈 / 세그멘테이션 / 깊이) |
| `apps/yolo26/cpp/yolo26s_all/` | YOLO26 전체 모델 |

`apps/paddle-ocr-web/`, `apps/ai-codes/`, `apps/perf-monitor/`, `apps/model-zoo/`는 Python 또는 정적 앱이라 C++ 빌드 대상이 아닙니다(`apps/paddle-ocr-web/`은 최상위 `build.sh`의 Python 단계에서 구성).

---

## 실행 (런처)

저장소에 포함된 **PySide6 (Qt 6 / QML)** 통합 런처를 터미널 또는 `setup_env.sh`가 생성한 바탕화면 아이콘으로 실행할 수 있습니다.

```bash
./launcher/run.sh          # 또는 ./scripts/run_launcher.sh
```

`config.sh`의 카메라 설정을 읽고, 실행 중인 데모를 모두 정리한 뒤 `.venv`로 런처를 띄웁니다.

- **백엔드 선택**: 각 카드 버튼은 상단 헤더에서 고른 백엔드(**C++** / **Python**, 기본값 `C++`)로 실행됩니다.
- **5개 언어 지원**: English, 한국어, 日本語, 简体中文, 繁體中文 실시간 전환.
- **바탕화면 바로가기**: `./launcher/install-desktop-shortcut.sh` (제거: `--remove`)
- **로그인 자동 실행 (부스/키오스크 모드)**: `./launcher/install-autostart.sh --fullscreen` (제거: `--remove`)

자세한 설정은 [`launcher/README.md`](../launcher/README.md)를 참고하세요.

---

## 문제 해결

**CMake가 DXRT를 찾지 못하는 경우**

```bash
cmake .. -DDXRT_INSTALLED_DIR=/path/to/dxrt
```

**Qt5를 찾지 못하는 경우**

```bash
sudo apt install -y qtbase5-dev
```

**카메라가 열리지 않는 경우**

```bash
sudo apt install -y v4l-utils
v4l2-ctl --list-devices    # 장치 확인
```

확인 후 [`config.sh`](../config.sh)의 `DX_CAMERA_IDX`를 설정하세요(또는 런처 상단 헤더에서 선택).

**`apps/automotive/cpp/sfa3d` 빌드 실패**

SFA3D는 `DXRT_ROOT` CMake 변수로 DXRT 경로를 지정해야 할 수 있습니다.

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release -DDXRT_ROOT=/path/to/dx_rt
```

**성능 모니터링 데모에서 NPU 값이 `—`로만 보이는 경우**

NPU 사용률·온도는 `dxtop`과 같은 소스를 `dx_engine` 파이썬 바인딩으로 읽습니다. 바인딩이 없거나 DXRT 데몬이 응답하지 않으면 값이 비어 보입니다.

```bash
dxrt-cli -s                                        # 장치·펌웨어 응답 확인
./setup_env.sh                                     # .venv에 dx_engine·psutil 설치
.venv/bin/python -c "import dx_engine, psutil"     # 임포트 확인
```

이 데모는 C++ 구현이 없어 런처의 **Backend 선택과 무관하게** 항상 Python GUI 모니터로 실행됩니다.

**OCR Web 데모가 시작되지 않거나 예제 썸네일이 깨지는 경우**

환경 구성이 끝나지 않았거나 `git-lfs` 에셋이 받아지지 않았을 수 있습니다. 아래로 다시 구성하세요(이미 된 단계는 건너뛰며, `scripts/run_ocr_web.sh` 실행 시에도 LFS 예제와 NPU 모델을 자동 복구합니다).

```bash
./apps/paddle-ocr-web/python/build.sh
```

**데모 에셋이 없는 경우**

```bash
./setup_assets.sh
```

`workspace/models/` 또는 `workspace/videos/`가 없으면 데모 실행 시 모델·비디오를 찾지 못할 수 있습니다. 다시 받으려면 `./setup_assets.sh --force`를 사용하세요.

---

## 라이선스 및 모델

각 데모의 `.dxnn` 모델 파일, 서드파티 라이브러리 및 참조 오픈소스 프로젝트(YOLO, Depth Anything v2, PaddleOCR, docTR, CLIP, MixFormerV2, PIDNet, YOLOPv2, SFA3D, Autoware 등)는 해당 서브 프로젝트의 라이선스를 따릅니다. 상용 배포 전 각 폴더의 `README`와 DEEPX SDK 이용 약관을 확인하세요.
