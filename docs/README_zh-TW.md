<div align="center">

# dx-demos

[English](../README.md) | [简体中文](README_zh-CN.md) | **繁體中文** | [日本語](README_ja.md) | [한국어](README_ko.md)

</div>

> [!IMPORTANT]
> **免責聲明 (Disclaimer)**
>
> 本儲存庫為**個人維護的非官方專案**，**並非** **DEEPX Co., Ltd.** 的官方產品、發行版本或正式資料。
> 本儲存庫僅以**「依現況 (AS-IS)」**提供，僅供展示與參考用途，**不適用於生產環境**。作者及 DEEPX 不提供任何形式之明示或默示保證，亦不承擔任何**維護、錯誤修正、更新或技術支援義務與責任**。使用本儲存庫所產生之一切風險概由使用者自行承擔。
> 所有第三方模型、權重及引用之開源專案皆受其各自原始授權條款約束。如需官方 SDK、文件與技術支援，請造訪 [developer.deepx.ai](https://developer.deepx.ai/)。

基於 **DEEPX NPU 執行階段 (DXRT)** 的端側 AI 展示合集，同時提供 **C++** 與 **Python** 後端，涵蓋物件偵測、姿態估計、語意分割、單目深度估計、OCR、3D LiDAR 偵測、自動駕駛、零樣本 CLIP、視覺物件追蹤、互動式姿態小遊戲、離線 Model Zoo 以及即時 CPU/NPU 效能監控。

**支援平台：** Ubuntu 20.04 / 22.04 / 24.04，Debian 12 / 13（`x86_64`、`aarch64`）
**建議可用磁碟空間：** 初次安裝約 25 GB（刪除 `.cache/` 後約 17 GB）

> **⚠️ 顯示解析度：** 展示畫面依據固定 **1920 × 1080** 畫布繪製。執行展示前請先將螢幕解析度設為 `1920x1080`；在其他解析度（例如 `2560x1440`）下，全螢幕版面可能會偏移或遭到裁切。
>
> ```bash
> xrandr                                     # 查看顯示輸出名稱與支援解析度
> xrandr --output HDMI-2 --mode 1920x1080    # 請將 HDMI-2 替換為實際輸出名稱
> ```

---

## 儲存庫結構

所有展示應用程式皆位於 `apps/` 目錄下，儲存庫根目錄則存放共用安裝、建置與設定腳本。

| 路徑 | 說明 |
|------|------|
| `build.sh` | 頂層建置腳本（Python 環境 + OCR Web + DX AI Studio 檢查 + 所有 C++ 展示） |
| `setup_env.sh` | 建立共用 `.venv`，安裝 `requirements.txt` 與 `dx_engine` wheel，並建立桌面啟動器圖示 |
| `setup_assets.sh` | 下載 `.dxnn` 模型與測試影片並解壓至 `workspace/`（`demo_assets_v2.tar.gz`） |
| `setup_ai_studio.sh` | 為 DX AI Studio 自動複製/更新 `DEEPX-AI/dx-all-suite`（`main` 分支） |
| `clean_all.sh` | 清除 C++ 建置產物（`build/`、`bin/`、`cmake-build-*`），保留 `workspace/` 與 `.venv/` |
| `config.sh` | 攝影機（`DX_CAMERA_IDX` / `DX_CAMERA_DEV`）、瀏覽器與 OCR API 集中設定檔 |
| `launcher/` | **PySide6 (Qt 6 / QML)** 整合啟動器（5×3 格狀介面、5 種語言、C++/Python 切換、桌面捷徑與開機自啟腳本） |
| `scripts/` | 啟動器及各項展示的啟動與停止腳本 |
| `workspace/` | 由 `setup_assets.sh` 產生的模型與測試影片（不納入 git） |
| `apps/ai-codes/` | *AI Codes. DEEPX Runs.* — 基於 YOLO26 Pose 的互動式體感小遊戲（深蹲、伸展、戳氣球） |
| `apps/automotive/` | 自動駕駛展示 — Autoware（EgoLanes + AutoSpeed）、PIDNet、YOLOPv2 與 SFA3D（3D LiDAR） |
| `apps/clip-single/` | 零樣本 CLIP 攝影機/影片文字比對（C++ / Qt5 & Python） |
| `apps/depth/` | Depth Anything v2 非同步單目深度估計（C++ & Python） |
| `apps/drone/` | MixFormerV2 互動式視覺物件追蹤（影片與攝影機，C++ & Python） |
| `apps/hand-landmark/` | 即時手部關鍵點與全身姿態估計（C++ / Qt5 & Python） |
| `apps/paddle-ocr/` | 即時 PaddleOCR v6 與 docTR 寬螢幕攝影機 OCR 展示（C++ & Python） |
| `apps/paddle-ocr-web/` | PP-OCRv5 Web 文件 OCR 展示（Gradio UI + FastAPI NPU/CPU 伺服器，由頂層 `build.sh` 設定） |
| `apps/yolo26/` | YOLO26 四合一同步偵測 / 姿態 / 分割 / 深度（C++ & Python） |
| `apps/yolo-multi/` | 36 路即時多通道 YOLOv5s 物件偵測（C++ & Python） |
| `apps/model-zoo/` | 離線 DEEPX Model Zoo 靜態 HTML 檢視器與更新腳本 |
| `apps/perf-monitor/` | 即時 CPU / NPU 使用率與溫度監控覆疊視窗（Python GUI） |

每個 C++ 展示資料夾內皆附有 `CMakeLists.txt` 與 `build.sh`，亦可直接於個別資料夾內建置。

---

## 事前準備

### 1. 系統套件（Ubuntu / Debian）

使用以下指令一次安裝大多數 C++ 與 Python 展示所需的系統套件：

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

| 套件 | 用途 |
|------|------|
| `build-essential`, `cmake`, `make`, `pkg-config` | C++ 建置工具鏈（需 CMake 3.14 以上） |
| `libopencv-dev` | OpenCV（多數視覺展示） |
| `qtbase5-dev` | Qt5 Widgets GUI（C++ 攝影機與檢視器展示） |
| `libssl-dev` | OpenSSL |
| `zlib1g-dev` | ZLIB（`clip-single`） |
| `libx11-dev` | X11 全螢幕支援（`depth`，選用） |
| `libgstreamer1.0-dev`, `libgstreamer-plugins-base1.0-dev` | GStreamer（`yolo-multi`） |
| `libv4l-dev`, `v4l-utils` | USB 攝影機擷取與裝置查詢 |
| `libcurl4-openssl-dev`, `curl`, `wget` | 模型資源與 Model Zoo 下載腳本 |
| `libxcb-cursor0`, `libegl1` | Qt 6 / PySide6 圖形介面執行函式庫（`launcher/`） |
| `python3-venv`, `python3-pip` | 共用 Python `.venv` 虛擬環境 |
| `git`, `git-lfs` | 子專案複製與 OCR Web 範例資源拉取 |

> 在 `aarch64` / ARM64 開發板上請同時安裝 `python3-pyqt5`（`setup_env.sh` 會透過 `--system-site-packages` 建立 `.venv`，避免從原始碼編譯 PyQt5）。

若遇到 OpenCV 編解碼或 GUI 建置相依套件不足，請額外安裝以下套件：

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

大多數展示需要 **DEEPX NPU 執行階段 (DXRT)**。DXRT 不透過標準 Ubuntu/Debian apt 來源提供，請依照 [developer.deepx.ai](https://developer.deepx.ai/) 的官方 SDK 指南另行安裝（`libdxrt-bin` deb 套件或從 `dx-all-suite` 安裝）。

### 3. ONNX Runtime（`clip-single` 與 `drone` C++）

`clip-single`（CLIP 文字編碼器）與 `drone`（C++ ONNX 後端支援）額外需要 **ONNX Runtime**。若系統尚未安裝，請從 [ONNX Runtime Releases](https://github.com/microsoft/onnxruntime/releases) 下載對應架構（`x86_64` 或 `aarch64`）的 Linux 套件，並在 CMake 中指定路徑：

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release \
    -DONNXRUNTIME_ROOT=/path/to/onnxruntime
```

### 4. DEEPX NPU 硬體

實際執行 `.dxnn` 推論需要配備 DEEPX DX-M1 NPU 與核心驅動程式（`/dev/dxrt0`）的裝置。若僅驗證 C++ 編譯，具備 DXRT 標頭檔與函式庫即可。

---

## 展示資源下載

`.dxnn` 模型與測試影片檔案較大，未納入 git 追蹤。請在儲存庫根目錄執行 `setup_assets.sh`，自動下載 [demo_assets_v2.tar.gz](https://cs.deepx.ai/_deepx_fae_archive/demo_application/demo_assets_v2.tar.gz) 並解壓至 `workspace/`。若已有舊版 `workspace/`，腳本會比對 `workspace/.assets_version` 並自動升級至 `v2`。

```bash
./setup_assets.sh
```

解壓後的目錄結構：

```text
workspace/
├── models/    # *.dxnn 模型檔案
└── videos/    # 測試影片
```

| 選項 / 環境變數 | 說明 |
|-----------------|------|
| `--force` | 即使 `workspace/` 已為 `v2`，仍強制重新下載並解壓 |
| `--help` | 顯示使用說明 |
| `DX_DEMOS_ASSETS_URL` | 覆寫下載網址（預設：`https://cs.deepx.ai/_deepx_fae_archive/demo_application/demo_assets_v2.tar.gz`） |

若 `workspace/` 已是最新版本，腳本會自動略過下載。壓縮檔會快取於 `.cache/demo_assets_v2.tar.gz`（需要 `curl` 或 `wget`）。解壓完成後可刪除 `.cache/` 以釋放約 5 GB 磁碟空間。

執行展示前請務必先下載資源檔案。

---

## 離線 Model Zoo 更新

`apps/model-zoo/` 透過瀏覽器開啟預先下載的獨立靜態 HTML 頁面，支援 **100% 離線檢視**（內嵌 531 個模型）。如需更新至最新版本：

```bash
./apps/model-zoo/update_modelzoo.sh
```

預設會從 [developer.deepx.ai/modelzoo/](https://developer.deepx.ai/modelzoo/) 擷取內嵌的獨立 HTML 頁面，存為 `apps/model-zoo/DX_ModelZoo_<YYYYMMDD>.html`，並以原子方式更新 `DX_ModelZoo_latest.html` 符號連結（啟動器中的 **Model Zoo → Start** 即開啟此連結）。若下載失敗，既有 HTML 檔案與連結將維持原狀。

| 環境變數 | 說明 |
|----------|------|
| `DX_MODELZOO_URL` | 指定直接下載的 HTML 網址（預設：`https://developer.deepx.ai/modelzoo/` 的 iframe 來源） |

需要 `curl` 或 `wget`。

---

## DX AI Studio 安裝（`dx-all-suite`）

啟動器的 **DX AI Studio** 卡片會執行 `DEEPX-AI/dx-all-suite` 儲存庫內的 `dx-ai-studio/launcher.sh`（依序搜尋：`$AI_STUDIO_DIR` → `$DX_ALL_SUITE_DIR/dx-ai-studio` → `~/dx-all-suite/dx-ai-studio` → `~/m1/dx-all-suite/dx-ai-studio`）。

若主機已安裝 `dx-all-suite`，將直接沿用既有目錄且不作更動。在僅安裝 DXRT 套件的環境下，可執行以下腳本複製 `main` 分支（`./build.sh` 亦會自動檢查；在啟動器點擊 **DX AI Studio** 卡片時若尚未安裝，會跳出下載確認視窗）：

```bash
./setup_ai_studio.sh
```

| 選項 / 環境變數 | 說明 |
|-----------------|------|
| `--dir <PATH>` / `DX_ALL_SUITE_DIR` | 複製目標目錄（預設：`~/dx-all-suite`） |
| `--branch <NAME>` / `DX_ALL_SUITE_BRANCH` | 複製分支（預設：`main`） |
| `--update` | 對既有乾淨狀態的 `dx-all-suite` 儲存庫與子模組執行 fast-forward 更新 |
| `--full-history` | 複製完整提交紀錄（取代預設 `--depth 1` 淺層複製） |

---

## 攝影機設定

所有攝影機展示（Python、C++ 與 JSON 設定應用）均共用儲存庫根目錄的 [`config.sh`](../config.sh)，亦可於啟動器頂部工具列即時切換攝影機。

若您使用的並非 `/dev/video0`（例如 `/dev/video1` 或外接 USB 攝影機），只需更新 `config.sh` 中的 `DX_CAMERA_IDX`：

```bash
# dx-demos/config.sh
export DX_CAMERA_IDX="1"  # 改為目標攝影機編號
export DX_CAMERA_DEV="/dev/video${DX_CAMERA_IDX}"
```

- **`DX_CAMERA_IDX`**：主要由 Python/OpenCV 後端使用（例如 `0`、`1`）。
- **`DX_CAMERA_DEV`**：由 C++/V4L2/GStreamer 後端使用（例如 `/dev/video0`），由 `DX_CAMERA_IDX` 自動組合產生，一般**只需修改 `DX_CAMERA_IDX`**。

修改此單一檔案後，所有啟動腳本與展示皆會自動套用指定攝影機，無需重新編譯 C++ 或修改 Python 腳本。

---

## 建置指南

### 頂層一次建置（建議）

於儲存庫根目錄執行 `build.sh`，一次完成 Python 環境建置與所有 C++ 展示編譯：

```bash
./build.sh
```

執行步驟：

1. **Python 環境** — 執行 `setup_env.sh` 建立共用 `.venv`，依架構（`x86_64` / `aarch64`）安裝 `requirements.txt` 與 `dx_engine` wheel，並建立桌面啟動器捷徑（`dx-launcher.desktop`）。
2. **OCR Web 環境** — 執行 `apps/paddle-ocr-web/build.sh` 複製 Gradio UI 與 FastAPI OCR 伺服器儲存庫、建立專用 venv、拉取 LFS 範例並下載 NPU 模型。
3. **DX AI Studio 檢查** — 執行 `setup_ai_studio.sh` 檢查 `dx-all-suite`，若不存在則淺層複製 `main` 分支至 `~/dx-all-suite`。
4. **C++ 展示** — 自動搜尋並依序建置所有 `apps/**/cpp/**/build.sh`，最後輸出成功/失敗摘要。

| 選項 | 說明 |
|------|------|
| `--clean` | 清除並重新建置所有 C++ 展示，同時重建 OCR Web venv |
| `--lang cpp` | 僅建置 C++ 展示（略過 Python、OCR Web 與 AI Studio 設定） |
| `--lang python` | 僅設定 Python、OCR Web 與 AI Studio（略過 C++ 建置） |
| `--lang all` | 預設值，兩者皆執行 |
| `--no-ocr-web` | 略過 OCR Web 環境設定 |
| `--no-ai-studio` | 略過自動複製 `dx-all-suite` |

> **OCR Web 環境設定需花費較長時間。** 此步驟會複製 2 個儲存庫、建立 2 個虛擬環境並安裝 `paddlepaddle`，速度受網路狀況影響。重複執行時會自動略過已完成步驟而相當快速。即使 OCR Web 失敗，C++ 建置仍會繼續並在最後回報失敗；事後可執行 `apps/paddle-ocr-web/python/build.sh` 單獨重試，或使用 `--no-ocr-web` 略過。

如需清除 C++ 建置產物，請執行 `./clean_all.sh`（會保留 `workspace/`、資源檔案與 `.venv/`）。

### 單一展示建置

進入任一 C++ 展示目錄並執行 `build.sh`：

```bash
cd apps/depth/cpp          # 範例：depth 展示
./build.sh
```

清除重編：

```bash
./build.sh --clean
```

各展示 `build.sh` 執行流程：

1. 建立 `build/` 目錄
2. 於 `build/` 內執行 `cmake .. -DCMAKE_BUILD_TYPE=Release`
3. 以 `make -j$(nproc)` 平行編譯

編譯產出的執行檔位於各展示的 `build/` 目錄，單獨執行方式請參閱各子目錄內的 `README.md`。

### C++ 建置目標一覽

| 路徑 | 展示 |
|------|------|
| `apps/automotive/cpp/autoware/` | Autoware（EgoLanes + AutoSpeed） |
| `apps/automotive/cpp/pidnet/` | PIDNet 語意分割 |
| `apps/automotive/cpp/sfa3d/` | SFA3D 3D LiDAR 物件偵測 |
| `apps/automotive/cpp/yolopv2/` | YOLOPv2 多任務自動駕駛 |
| `apps/clip-single/cpp/` | CLIP 攝影機/影片文字比對 |
| `apps/depth/cpp/` | Depth Anything v2 |
| `apps/drone/cpp/` | MixFormerV2 視覺物件追蹤 |
| `apps/hand-landmark/cpp/` | 手部關鍵點與姿態估計 |
| `apps/paddle-ocr/cpp/` | PaddleOCR v6 攝影機展示 |
| `apps/paddle-ocr/cpp/docTR-wide/` | docTR 寬螢幕 OCR 展示 |
| `apps/yolo-multi/cpp/` | 36 路多通道 YOLO |
| `apps/yolo26/cpp/yolo26s_3/` | YOLO26 四合一（偵測 / 姿態 / 分割 / 深度） |
| `apps/yolo26/cpp/yolo26s_all/` | YOLO26 完整模型套件 |

`apps/paddle-ocr-web/`、`apps/ai-codes/`、`apps/perf-monitor/` 與 `apps/model-zoo/` 屬於 Python 或靜態應用，不在 C++ 建置目標中（`apps/paddle-ocr-web/` 由頂層 `build.sh` 的 Python 階段完成設定）。

---

## 執行啟動器

可透過終端機或 `setup_env.sh` 建立的桌面圖示啟動 **PySide6 (Qt 6 / QML)** 整合啟動器：

```bash
./launcher/run.sh          # 或 ./scripts/run_launcher.sh
```

腳本會讀取 `config.sh` 的攝影機設定、清理執行中的舊展示程序，並使用 `.venv` 啟動圖形介面。

- **後端選擇**：各卡片會依據頂部工具列所選後端（**C++** / **Python**，預設 `C++`）啟動。
- **5 種語言**：即時切換 English、한국어、日本語、简体中文、繁體中文。
- **桌面捷徑**：`./launcher/install-desktop-shortcut.sh`（移除：`--remove`）
- **登入自動啟動（展場 / Kiosk 模式）**：`./launcher/install-autostart.sh --fullscreen`（移除：`--remove`）

詳細設定請參閱 [`launcher/README.md`](../launcher/README.md)。

---

## 疑難排解

**CMake 找不到 DXRT**

```bash
cmake .. -DDXRT_INSTALLED_DIR=/path/to/dxrt
```

**找不到 Qt5**

```bash
sudo apt install -y qtbase5-dev
```

**無法開啟攝影機**

```bash
sudo apt install -y v4l-utils
v4l2-ctl --list-devices    # 列出已連線的視訊裝置
```

接著於 [`config.sh`](../config.sh) 中設定 `DX_CAMERA_IDX`（或於啟動器頂部工具列選擇攝影機）。

**`apps/automotive/cpp/sfa3d` 建置失敗**

SFA3D 可能需要透過 `DXRT_ROOT` 指定 DXRT 路徑：

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release -DDXRT_ROOT=/path/to/dx_rt
```

**效能監控展示中 NPU 數值顯示為 `—`**

NPU 使用率與溫度透過 `dx_engine` Python 繫結讀取與 `dxtop` 相同的資料來源。若缺少繫結或 DXRT 常駐程式未回應，該欄位會顯示為空：

```bash
dxrt-cli -s                                        # 檢查裝置與韌體回應
./setup_env.sh                                     # 於 .venv 安裝 dx_engine 與 psutil
.venv/bin/python -c "import dx_engine, psutil"     # 確認模組可正常匯入
```

此展示無 C++ 實作，因此**無論啟動器頂部後端選擇為何**，一律以 Python GUI 監控視窗啟動。

**OCR Web 展示無法啟動或範例縮圖損毀**

可能是環境設定尚未完成或 `git-lfs` 範例資源未拉取。請重新執行設定腳本（已完成步驟會自動略過；`scripts/run_ocr_web.sh` 啟動時亦會自動修復 LFS 範例與 NPU 模型）：

```bash
./apps/paddle-ocr-web/python/build.sh
```

**缺少展示資源**

```bash
./setup_assets.sh
```

若缺少 `workspace/models/` 或 `workspace/videos/`，執行展示時會找不到模型或影片。如需強制重新下載並解壓，請使用 `./setup_assets.sh --force`。

---

## 授權條款與第三方模型

所有 `.dxnn` 模型檔案、第三方函式庫及引用之開源專案（YOLO、Depth Anything v2、PaddleOCR、docTR、CLIP、MixFormerV2、PIDNet、YOLOPv2、SFA3D、Autoware 等）均遵循各自子專案之原始授權條款。進行任何商業部署前，請確認各資料夾的 `README` 與 DEEPX SDK 使用條款。
