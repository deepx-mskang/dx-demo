<div align="center">

# dx-demos

[English](../README.md) | **简体中文** | [繁體中文](README_zh-TW.md) | [日本語](README_ja.md) | [한국어](README_ko.md)

</div>

> [!IMPORTANT]
> **免责声明 (Disclaimer)**
>
> 本仓库为**个人维护的非官方项目**，**并非** **DEEPX Co., Ltd.** 的官方产品、发布版本或正式资料。
> 本仓库仅以**“按原样 (AS-IS)”**提供，仅用于演示和参考，**不适用于生产环境**。作者及 DEEPX 不提供任何形式的明示或暗示担保，亦不承担任何**维护、缺陷修复、更新或技术支持义务与责任**。使用本仓库所产生的一切风险均由使用者自行承担。
> 所有第三方模型、权重及引用的开源项目均遵循其各自原始许可证。如需官方 SDK、文档与技术支持，请访问 [developer.deepx.ai](https://developer.deepx.ai/)。

基于 **DEEPX NPU 运行时 (DXRT)** 的端侧 AI 演示合集，同时提供 **C++** 与 **Python** 后端，涵盖目标检测、姿态估计、语义分割、单目深度估计、OCR、3D LiDAR 检测、自动驾驶、零样本 CLIP、视觉目标跟踪、交互式姿态小游戏、离线 Model Zoo 以及实时 CPU/NPU 性能监控。

**支持平台：** Ubuntu 20.04 / 22.04 / 24.04，Debian 12 / 13（`x86_64`、`aarch64`）
**建议可用磁盘空间：** 首次安装约 25 GB（删除 `.cache/` 后约 17 GB）

> **⚠️ 显示分辨率：** 演示画面基于固定 **1920 × 1080** 画布绘制。运行演示前请将显示器分辨率设置为 `1920x1080`；在其他分辨率（如 `2560x1440`）下，全屏布局可能会错位或被裁剪。
>
> ```bash
> xrandr                                     # 查看显示输出名称与支持分辨率
> xrandr --output HDMI-2 --mode 1920x1080    # 将 HDMI-2 替换为实际输出名称
> ```

---

## 仓库结构

所有演示应用均位于 `apps/` 目录下，仓库根目录存放通用安装、构建和配置脚本。

| 路径 | 说明 |
|------|------|
| `build.sh` | 顶层构建脚本（Python 环境 + OCR Web + DX AI Studio 检查 + 所有 C++ 演示） |
| `setup_env.sh` | 创建共享 `.venv`，安装 `requirements.txt` 与 `dx_engine` wheel，并生成桌面启动器图标 |
| `setup_assets.sh` | 下载 `.dxnn` 模型与示例视频并解压至 `workspace/`（`demo_assets_v2.tar.gz`） |
| `setup_ai_studio.sh` | 为 DX AI Studio 自动克隆/更新 `DEEPX-AI/dx-all-suite`（`main` 分支） |
| `clean_all.sh` | 清理 C++ 构建产物（`build/`、`bin/`、`cmake-build-*`），保留 `workspace/` 和 `.venv/` |
| `config.sh` | 摄像头（`DX_CAMERA_IDX` / `DX_CAMERA_DEV`）、浏览器与 OCR API 集中配置文件 |
| `launcher/` | **PySide6 (Qt 6 / QML)** 统一启动器（5×3 网格、5 种语言、C++/Python 切换、桌面图标与开机自启脚本） |
| `scripts/` | 启动器及各演示的启动与停止脚本 |
| `workspace/` | 由 `setup_assets.sh` 生成的模型与测试视频（不纳入 git） |
| `apps/ai-codes/` | *AI Codes. DEEPX Runs.* — 基于 YOLO26 Pose 的交互式体感小游戏（深蹲、伸展、戳气球） |
| `apps/automotive/` | 自动驾驶演示 — Autoware（EgoLanes + AutoSpeed）、PIDNet、YOLOPv2 与 SFA3D（3D LiDAR） |
| `apps/clip-single/` | 零样本 CLIP 摄像头/视频文本匹配（C++ / Qt5 & Python） |
| `apps/depth/` | Depth Anything v2 异步单目深度估计（C++ & Python） |
| `apps/drone/` | MixFormerV2 交互式视觉目标跟踪（视频与摄像头，C++ & Python） |
| `apps/hand-landmark/` | 实时手部关键点与全身姿态估计（C++ / Qt5 & Python） |
| `apps/paddle-ocr/` | 实时 PaddleOCR v6 与 docTR 宽屏摄像头 OCR 演示（C++ & Python） |
| `apps/paddle-ocr-web/` | PP-OCRv5 Web 文档 OCR 演示（Gradio UI + FastAPI NPU/CPU 服务，由顶层 `build.sh` 配置） |
| `apps/yolo26/` | YOLO26 四合一并行检测 / 姿态 / 分割 / 深度（C++ & Python） |
| `apps/yolo-multi/` | 36 路实时多通道 YOLOv5s 目标检测（C++ & Python） |
| `apps/model-zoo/` | 离线 DEEPX Model Zoo 静态 HTML 浏览器与更新脚本 |
| `apps/perf-monitor/` | 实时 CPU / NPU 利用率与温度监控悬浮窗（Python GUI） |

每个 C++ 演示目录均包含 `CMakeLists.txt` 与 `build.sh`，也可在对应目录下单独构建。

---

## 环境要求

### 1. 系统依赖包（Ubuntu / Debian）

使用以下命令一次性安装大多数 C++ 与 Python 演示所需的系统包：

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

| 软件包 | 用途 |
|--------|------|
| `build-essential`, `cmake`, `make`, `pkg-config` | C++ 编译工具链（需 CMake 3.14 及以上） |
| `libopencv-dev` | OpenCV（大多数视觉演示） |
| `qtbase5-dev` | Qt5 Widgets GUI（C++ 摄像头与预览演示） |
| `libssl-dev` | OpenSSL |
| `zlib1g-dev` | ZLIB（`clip-single`） |
| `libx11-dev` | X11 全屏支持（`depth`，可选） |
| `libgstreamer1.0-dev`, `libgstreamer-plugins-base1.0-dev` | GStreamer（`yolo-multi`） |
| `libv4l-dev`, `v4l-utils` | USB 摄像头采集与设备查看 |
| `libcurl4-openssl-dev`, `curl`, `wget` | 模型资源与 Model Zoo 下载脚本 |
| `libxcb-cursor0`, `libegl1` | Qt 6 / PySide6 图形界面运行库（`launcher/`） |
| `python3-venv`, `python3-pip` | 共享 Python `.venv` 虚拟环境 |
| `git`, `git-lfs` | 子项目克隆及 OCR Web 示例资源拉取 |

> 在 `aarch64` / ARM64 开发板上请同时安装 `python3-pyqt5`（`setup_env.sh` 会通过 `--system-site-packages` 创建 `.venv`，避免从源码编译 PyQt5）。

如果遇到 OpenCV 编解码或 GUI 构建依赖缺失，请额外安装以下软件包：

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

大多数演示依赖 **DEEPX NPU 运行时 (DXRT)**。DXRT 不通过标准 Ubuntu/Debian apt 源分发，请按照 [developer.deepx.ai](https://developer.deepx.ai/) 的官方 SDK 安装指南单独安装（`libdxrt-bin` deb 包或通过 `dx-all-suite` 编译安装）。

### 3. ONNX Runtime（`clip-single` 与 `drone` C++）

`clip-single`（CLIP 文本编码器）与 `drone`（C++ ONNX 后端支持）额外依赖 **ONNX Runtime**。若系统未安装，请从 [ONNX Runtime Releases](https://github.com/microsoft/onnxruntime/releases) 下载对应架构（`x86_64` 或 `aarch64`）的 Linux 包，并在 CMake 中指定路径：

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release \
    -DONNXRUNTIME_ROOT=/path/to/onnxruntime
```

### 4. DEEPX NPU 硬件

实际运行 `.dxnn` 推理需要配备 DEEPX DX-M1 NPU 及内核驱动（`/dev/dxrt0`）的设备。如果仅验证 C++ 编译，具备 DXRT 头文件与库文件即可。

---

## 演示资源下载

`.dxnn` 模型和测试视频体积较大，未提交至 git。请在仓库根目录运行 `setup_assets.sh`，自动下载 [demo_assets_v2.tar.gz](https://cs.deepx.ai/_deepx_fae_archive/demo_application/demo_assets_v2.tar.gz) 并解压到 `workspace/`。若已存在旧版 `workspace/`，脚本会检查 `workspace/.assets_version` 并自动升级至 `v2`。

```bash
./setup_assets.sh
```

解压后的目录结构：

```text
workspace/
├── models/    # *.dxnn 模型文件
└── videos/    # 测试视频
```

| 参数 / 环境变量 | 说明 |
|-----------------|------|
| `--force` | 即使 `workspace/` 已为 `v2`，仍强制重新下载并解压 |
| `--help` | 显示帮助信息 |
| `DX_DEMOS_ASSETS_URL` | 覆盖下载地址（默认：`https://cs.deepx.ai/_deepx_fae_archive/demo_application/demo_assets_v2.tar.gz`） |

如果 `workspace/` 已是最新版本，脚本会自动跳过下载。压缩包缓存在 `.cache/demo_assets_v2.tar.gz`（需要 `curl` 或 `wget`）。解压成功后可删除 `.cache/` 释放约 5 GB 空间。

运行演示前请务必先下载资源文件。

---

## 离线 Model Zoo 更新

`apps/model-zoo/` 通过浏览器打开预下载的独立静态 HTML 页面，支持 **100% 离线浏览**（内嵌 531 个模型）。如需更新到最新版本：

```bash
./apps/model-zoo/update_modelzoo.sh
```

默认会从 [developer.deepx.ai/modelzoo/](https://developer.deepx.ai/modelzoo/) 提取内嵌独立 HTML 页面，保存为 `apps/model-zoo/DX_ModelZoo_<YYYYMMDD>.html`，并原子更新 `DX_ModelZoo_latest.html` 软链接（启动器中的 **Model Zoo → Start** 即打开此链接）。若下载失败，原有 HTML 与链接保持不变。

| 环境变量 | 说明 |
|----------|------|
| `DX_MODELZOO_URL` | 指定直接下载的 HTML URL（默认：`https://developer.deepx.ai/modelzoo/` 中的 iframe 地址） |

需要 `curl` 或 `wget`。

---

## DX AI Studio 安装（`dx-all-suite`）

启动器中的 **DX AI Studio** 卡片会运行 `DEEPX-AI/dx-all-suite` 仓库中的 `dx-ai-studio/launcher.sh`（按顺序查找：`$AI_STUDIO_DIR` → `$DX_ALL_SUITE_DIR/dx-ai-studio` → `~/dx-all-suite/dx-ai-studio` → `~/m1/dx-all-suite/dx-ai-studio`）。

若机器上已安装 `dx-all-suite`，将直接使用现有目录且不做修改。在仅安装了 DXRT 软件包的环境中，可运行以下命令克隆 `main` 分支（`./build.sh` 也会自动检查；在启动器点击 **DX AI Studio** 卡片时若未安装会弹出下载确认窗口）：

```bash
./setup_ai_studio.sh
```

| 参数 / 环境变量 | 说明 |
|-----------------|------|
| `--dir <PATH>` / `DX_ALL_SUITE_DIR` | 克隆目标目录（默认：`~/dx-all-suite`） |
| `--branch <NAME>` / `DX_ALL_SUITE_BRANCH` | 克隆分支（默认：`main`） |
| `--update` | 对已有的干净 `dx-all-suite` 仓库及子模块执行 fast-forward 更新 |
| `--full-history` | 克隆完整提交历史（替代默认 `--depth 1` 浅克隆） |

---

## 摄像头配置

所有摄像头演示（Python、C++ 及 JSON 配置应用）均共享仓库根目录下的 [`config.sh`](../config.sh)，也可在启动器顶部栏实时切换摄像头。

如果使用的不是 `/dev/video0`（例如 `/dev/video1` 或外接 USB 摄像头），只需修改 `config.sh` 中的 `DX_CAMERA_IDX`：

```bash
# dx-demos/config.sh
export DX_CAMERA_IDX="1"  # 修改为目标摄像头编号
export DX_CAMERA_DEV="/dev/video${DX_CAMERA_IDX}"
```

- **`DX_CAMERA_IDX`**：主要由 Python/OpenCV 后端使用（例如 `0`、`1`）。
- **`DX_CAMERA_DEV`**：由 C++/V4L2/GStreamer 后端使用（例如 `/dev/video0`），由 `DX_CAMERA_IDX` 自动拼接生成，通常**只需修改 `DX_CAMERA_IDX`**。

修改这一个文件后，所有启动脚本与演示都会自动使用新的摄像头设备，无需重新编译 C++ 或修改 Python 脚本。

---

## 构建指南

### 顶层一键构建（推荐）

在仓库根目录执行 `build.sh`，一次性准备 Python 环境并构建所有 C++ 演示：

```bash
./build.sh
```

执行顺序：

1. **Python 环境** — 执行 `setup_env.sh`，创建共享 `.venv`，按架构（`x86_64` / `aarch64`）安装 `requirements.txt` 与 `dx_engine` wheel，并生成桌面启动器图标（`dx-launcher.desktop`）。
2. **OCR Web 环境** — 执行 `apps/paddle-ocr-web/build.sh`，克隆 Gradio UI 与 FastAPI OCR 服务仓库、构建各自 venv、拉取 LFS 示例并下载 NPU 模型。
3. **DX AI Studio 检查** — 执行 `setup_ai_studio.sh`，若缺少 `dx-all-suite`，则浅克隆 `main` 分支到 `~/dx-all-suite`。
4. **C++ 演示** — 自动发现并依次构建所有 `apps/**/cpp/**/build.sh`，最后输出成功/失败汇总报告。

| 参数 | 说明 |
|------|------|
| `--clean` | 清理并重新构建所有 C++ 演示，同时重建 OCR Web venv |
| `--lang cpp` | 仅构建 C++ 演示（跳过 Python、OCR Web 与 AI Studio 配置） |
| `--lang python` | 仅配置 Python、OCR Web 与 AI Studio（跳过 C++ 构建） |
| `--lang all` | 默认值，全部执行 |
| `--no-ocr-web` | 跳过 OCR Web 环境配置 |
| `--no-ai-studio` | 跳过自动克隆 `dx-all-suite` |

> **OCR Web 环境配置耗时较长。** 该步骤需要克隆 2 个仓库、创建 2 个虚拟环境并安装 `paddlepaddle`，耗时取决于网络状况。重复运行时会自动跳过已完成的步骤，速度很快。即便 OCR Web 失败，C++ 构建仍会继续执行并在末尾汇总报错；之后可单独执行 `apps/paddle-ocr-web/python/build.sh` 重试，或使用 `--no-ocr-web` 跳过。

如需清除 C++ 构建产物，请运行 `./clean_all.sh`（会保留 `workspace/`、资源文件和 `.venv/`）。

### 单个演示构建

进入任意 C++ 演示目录执行 `build.sh`：

```bash
cd apps/depth/cpp          # 示例：depth 演示
./build.sh
```

清理重编：

```bash
./build.sh --clean
```

每个演示的 `build.sh` 会依次执行：

1. 创建 `build/` 目录
2. 在 `build/` 中运行 `cmake .. -DCMAKE_BUILD_TYPE=Release`
3. 使用 `make -j$(nproc)` 并行编译

生成的可执行文件位于各演示的 `build/` 目录中，单独运行方式请参考各子目录内的 `README.md`。

### C++ 构建目标一览

| 路径 | 演示 |
|------|------|
| `apps/automotive/cpp/autoware/` | Autoware（EgoLanes + AutoSpeed） |
| `apps/automotive/cpp/pidnet/` | PIDNet 语义分割 |
| `apps/automotive/cpp/sfa3d/` | SFA3D 3D LiDAR 目标检测 |
| `apps/automotive/cpp/yolopv2/` | YOLOPv2 多任务自动驾驶 |
| `apps/clip-single/cpp/` | CLIP 摄像头/视频文本匹配 |
| `apps/depth/cpp/` | Depth Anything v2 |
| `apps/drone/cpp/` | MixFormerV2 视觉目标跟踪 |
| `apps/hand-landmark/cpp/` | 手部关键点与姿态估计 |
| `apps/paddle-ocr/cpp/` | PaddleOCR v6 摄像头演示 |
| `apps/paddle-ocr/cpp/docTR-wide/` | docTR 宽屏 OCR 演示 |
| `apps/yolo-multi/cpp/` | 36 路多通道 YOLO |
| `apps/yolo26/cpp/yolo26s_3/` | YOLO26 四合一（检测 / 姿态 / 分割 / 深度） |
| `apps/yolo26/cpp/yolo26s_all/` | YOLO26 全模型套件 |

`apps/paddle-ocr-web/`、`apps/ai-codes/`、`apps/perf-monitor/` 与 `apps/model-zoo/` 为 Python 或静态应用，不属于 C++ 构建目标（`apps/paddle-ocr-web/` 在顶层 `build.sh` 的 Python 阶段配置）。

---

## 运行启动器

可通过终端或 `setup_env.sh` 自动生成的桌面图标启动 **PySide6 (Qt 6 / QML)** 统一启动器：

```bash
./launcher/run.sh          # 或 ./scripts/run_launcher.sh
```

脚本会读取 `config.sh` 中的摄像头设置，清理残留的演示进程，并使用 `.venv` 启动图形界面。

- **后端切换**：各卡片均按顶部栏选定的后端（**C++** / **Python**，默认 `C++`）启动。
- **5 种语言**：实时切换 English、한국어、日本語、简体中文、繁體中文。
- **桌面快捷方式**：`./launcher/install-desktop-shortcut.sh`（卸载：`--remove`）
- **开机自启（展位 / Kiosk 模式）**：`./launcher/install-autostart.sh --fullscreen`（卸载：`--remove`）

详细配置请参阅 [`launcher/README.md`](../launcher/README.md)。

---

## 常见问题排查

**CMake 找不到 DXRT**

```bash
cmake .. -DDXRT_INSTALLED_DIR=/path/to/dxrt
```

**找不到 Qt5**

```bash
sudo apt install -y qtbase5-dev
```

**无法打开摄像头**

```bash
sudo apt install -y v4l-utils
v4l2-ctl --list-devices    # 查看已连接的视频设备
```

随后在 [`config.sh`](../config.sh) 中设置 `DX_CAMERA_IDX`（或在启动器顶部栏直接选择摄像头）。

**`apps/automotive/cpp/sfa3d` 编译失败**

SFA3D 可能需要通过 `DXRT_ROOT` 指定 DXRT 路径：

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release -DDXRT_ROOT=/path/to/dx_rt
```

**性能监控演示中 NPU 数值显示为 `—`**

NPU 利用率与温度通过 `dx_engine` Python 绑定从与 `dxtop` 相同的数据源读取。如果缺少绑定或 DXRT 守护进程无响应，相关数值会显示为空：

```bash
dxrt-cli -s                                        # 检查设备与固件响应
./setup_env.sh                                     # 在 .venv 中安装 dx_engine 与 psutil
.venv/bin/python -c "import dx_engine, psutil"     # 验证模块导入
```

该演示没有 C++ 实现，因此**无论启动器顶部后端选择 C++ 还是 Python**，都会以 Python GUI 监控窗口启动。

**OCR Web 演示无法启动或示例缩略图破损**

可能是环境配置未完成或未拉取 `git-lfs` 示例资源。请重新运行配置脚本（已完成步骤会自动跳过；`scripts/run_ocr_web.sh` 启动时也会自动修复 LFS 示例与 NPU 模型）：

```bash
./apps/paddle-ocr-web/python/build.sh
```

**缺少演示资源**

```bash
./setup_assets.sh
```

如果缺少 `workspace/models/` 或 `workspace/videos/`，运行演示时会找不到模型或测试视频。如需强制重新下载与解压，请使用 `./setup_assets.sh --force`。

---

## 许可证与第三方模型

所有 `.dxnn` 模型文件、第三方库及引用的开源项目（YOLO、Depth Anything v2、PaddleOCR、docTR、CLIP、MixFormerV2、PIDNet、YOLOPv2、SFA3D、Autoware 等）均遵循其各自子项目的原始许可证。进行任何商业部署前，请务必查阅各目录的 `README` 以及 DEEPX SDK 使用条款。
