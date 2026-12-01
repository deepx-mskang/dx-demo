<div align="center">

# dx-demos

[English](../README.md) | [简体中文](README_zh-CN.md) | [繁體中文](README_zh-TW.md) | **日本語** | [한국어](README_ko.md)

</div>

> [!IMPORTANT]
> **免責事項 (Disclaimer)**
>
> 本リポジトリは**個人が作成・管理する非公式プロジェクト**であり、**DEEPX Co., Ltd.** の公式製品・リリース・公式資料では**ありません**。
> 本リポジトリはデモンストレーションおよび参考用途のみを目的として**「現状のまま (AS-IS)」**提供されており、**本番環境での使用を想定していません**。作成者および DEEPX はいかなる保証も行わず、**保守・不具合修正・アップデート・技術サポートに関する一切の責任および義務を負いません**。本リポジトリの利用に伴うすべてのリスクは利用者ご自身の責任となります。
> サードパーティ製モデル・重み・参照オープンソースプロジェクトには各元のライセンスが適用されます。公式 SDK・ドキュメント・サポートについては [developer.deepx.ai](https://developer.deepx.ai/) をご参照ください。

**DEEPX NPU Runtime (DXRT)** を活用したオンデバイス AI デモ集です。**C++** および **Python** 両方のバックエンドに対応し、物体検出、姿勢推定、セマンティックセグメンテーション、単眼深度推定、OCR、3D LiDAR 検出、自動運転、ゼロショット CLIP、ビジュアルトラッキング、インタラクティブ姿勢ミニゲーム、オフライン Model Zoo、リアルタイム CPU/NPU パフォーマンス監視を収録しています。

**対応環境:** Ubuntu 20.04 / 22.04 / 24.04、Debian 12 / 13（`x86_64`、`aarch64`）
**推奨空きディスク容量:** 初回セットアップ時 約 25 GB（`.cache/` 削除後 約 17 GB）

> **⚠️ ディスプレイ解像度:** 各デモ画面は固定 **1920 × 1080** キャンバスを基準に描画されます。デモ実行前にモニター解像度を `1920x1080` に設定してください。異なる解像度（例：`2560x1440`）ではフルスクリーンレイアウトが崩れたり一部が切れたりする場合があります。
>
> ```bash
> xrandr                                     # 出力名と対応解像度を確認
> xrandr --output HDMI-2 --mode 1920x1080    # HDMI-2 は確認した出力名に置換
> ```

---

## リポジトリ構成

すべてのデモアプリは `apps/` 配下に配置され、リポジトリルートに共通のセットアップ・ビルド・設定スクリプトがあります。

| パス | 説明 |
|------|------|
| `build.sh` | 最上位ビルドスクリプト（Python 環境 + OCR Web + DX AI Studio 確認 + 全 C++ デモ） |
| `setup_env.sh` | 共通 `.venv` 作成、`requirements.txt`・`dx_engine` wheel 導入、デスクトップランチャーアイコン作成 |
| `setup_assets.sh` | `.dxnn` モデルとサンプル動画をダウンロードし `workspace/` に展開（`demo_assets_v2.tar.gz`） |
| `setup_ai_studio.sh` | DX AI Studio 用の `DEEPX-AI/dx-all-suite`（`main` ブランチ）を自動クローン・更新 |
| `clean_all.sh` | C++ ビルド生成物（`build/`、`bin/`、`cmake-build-*`）を削除（`workspace/`・`.venv/` は保持） |
| `config.sh` | カメラ（`DX_CAMERA_IDX` / `DX_CAMERA_DEV`）・ブラウザ・OCR API の共通設定 |
| `launcher/` | **PySide6 (Qt 6 / QML)** 統合ランチャー（5×3 グリッド、5 言語、C++/Python 切替、デスクトップ＆自動起動スクリプト） |
| `scripts/` | ランチャーおよび各デモの起動・終了スクリプト |
| `workspace/` | `setup_assets.sh` により生成されるモデル・テスト動画（git 管理外） |
| `apps/ai-codes/` | *AI Codes. DEEPX Runs.* — YOLO26 Pose インタラクティブミニゲーム（スクワット、ストレッチ、バルーンポップ） |
| `apps/automotive/` | 自動運転デモ — Autoware（EgoLanes + AutoSpeed）、PIDNet、YOLOPv2、SFA3D（3D LiDAR） |
| `apps/clip-single/` | ゼロショット CLIP カメラ/動画テキストマッチング（C++ / Qt5 & Python） |
| `apps/depth/` | Depth Anything v2 非同期単眼深度推定（C++ & Python） |
| `apps/drone/` | MixFormerV2 インタラクティブビジュアルトラッキング（動画＆カメラ、C++ & Python） |
| `apps/hand-landmark/` | リアルタイムハンドランドマーク＆全身姿勢推定（C++ / Qt5 & Python） |
| `apps/paddle-ocr/` | リアルタイム PaddleOCR v6 ＆ docTR ワイド画面カメラ OCR デモ（C++ & Python） |
| `apps/paddle-ocr-web/` | PP-OCRv5 Web ドキュメント OCR デモ（Gradio UI + FastAPI NPU/CPU サーバー、最上位 `build.sh` で構築） |
| `apps/yolo26/` | YOLO26 4-in-1 同時検出 / 姿勢 / セグメンテーション / 深度（C++ & Python） |
| `apps/yolo-multi/` | 36 チャンネルリアルタイムマルチストリーム YOLOv5s 物体検出（C++ & Python） |
| `apps/model-zoo/` | オフライン DEEPX Model Zoo 静的 HTML ビューア＆更新スクリプト |
| `apps/perf-monitor/` | リアルタイム CPU / NPU 使用率・温度オーバーレイモニター（Python GUI） |

各 C++ デモディレクトリには `CMakeLists.txt` と `build.sh` が含まれており、個別ディレクトリから直接ビルドすることもできます。

---

## 前提条件

### 1. システムパッケージ（Ubuntu / Debian）

以下のコマンドで、ほとんどの C++ および Python デモに必要なシステムパッケージを一括インストールできます。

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

| パッケージ | 用途 |
|------------|------|
| `build-essential`, `cmake`, `make`, `pkg-config` | C++ ビルドツール（CMake 3.14 以上が必要） |
| `libopencv-dev` | OpenCV（大半のビジョンデモ） |
| `qtbase5-dev` | Qt5 Widgets GUI（C++ カメラ・ビューアデモ） |
| `libssl-dev` | OpenSSL |
| `zlib1g-dev` | ZLIB（`clip-single`） |
| `libx11-dev` | X11 フルスクリーン対応（`depth`、任意） |
| `libgstreamer1.0-dev`, `libgstreamer-plugins-base1.0-dev` | GStreamer（`yolo-multi`） |
| `libv4l-dev`, `v4l-utils` | USB カメラ入力およびデバイス一覧確認 |
| `libcurl4-openssl-dev`, `curl`, `wget` | モデル・アセット・Model Zoo ダウンロードスクリプト |
| `libxcb-cursor0`, `libegl1` | Qt 6 / PySide6 GUI ランタイムライブラリ（`launcher/`） |
| `python3-venv`, `python3-pip` | 共通 Python `.venv` 仮想環境 |
| `git`, `git-lfs` | サブプロジェクト取得および OCR Web サンプルアセット取得 |

> `aarch64` / ARM64 ボードでは `python3-pyqt5` も併せてインストールしてください（`setup_env.sh` は `--system-site-packages` 付きで `.venv` を作成し、PyQt5 のソースビルドを回避します）。

OpenCV のコーデック／GUI ビルド依存関係が不足する場合は、以下のパッケージを追加インストールしてください。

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

多くのデモには **DEEPX NPU Runtime (DXRT)** が必要です。DXRT は標準の Ubuntu/Debian apt リポジトリからは提供されないため、[developer.deepx.ai](https://developer.deepx.ai/) の公式 SDK ガイドに従って別途インストールしてください（`libdxrt-bin` deb パッケージまたは `dx-all-suite` から導入）。

### 3. ONNX Runtime（`clip-single`・`drone` C++）

`clip-single`（CLIP テキストエンコーダ）および `drone`（C++ ONNX バックエンド対応）には **ONNX Runtime** が追加で必要です。未インストールの場合は [ONNX Runtime Releases](https://github.com/microsoft/onnxruntime/releases) から Linux 用パッケージ（`x86_64` または `aarch64`）を取得し、CMake 実行時にパスを指定してください。

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release \
    -DONNXRUNTIME_ROOT=/path/to/onnxruntime
```

### 4. DEEPX NPU ハードウェア

`.dxnn` モデルの推論実行には DEEPX DX-M1 NPU とカーネルドライバ（`/dev/dxrt0`）が必要です。ビルド検証のみであれば DXRT のヘッダとライブラリがあれば十分です。

---

## デモアセット

`.dxnn` モデルとサンプル動画はサイズが大きいため git に含まれていません。リポジトリルートで `setup_assets.sh` を実行すると、[demo_assets_v2.tar.gz](https://cs.deepx.ai/_deepx_fae_archive/demo_application/demo_assets_v2.tar.gz) をダウンロードして `workspace/` に展開します。旧バージョンの `workspace/` がある場合も `workspace/.assets_version` を確認し、自動的に `v2` へアップグレードします。

```bash
./setup_assets.sh
```

展開後のディレクトリ構成：

```text
workspace/
├── models/    # *.dxnn モデル
└── videos/    # テスト動画
```

| オプション / 環境変数 | 説明 |
|-----------------------|------|
| `--force` | `workspace/` が既に `v2` でも再ダウンロード・再展開 |
| `--help` | ヘルプを表示 |
| `DX_DEMOS_ASSETS_URL` | ダウンロード URL を上書き（既定：`https://cs.deepx.ai/_deepx_fae_archive/demo_application/demo_assets_v2.tar.gz`） |

`workspace/` が既に最新の場合はダウンロードをスキップします。アーカイブは `.cache/demo_assets_v2.tar.gz` にキャッシュされます（`curl` または `wget` が必要）。展開完了後は `.cache/` を削除して約 5 GB の空き容量を確保できます。

デモを実行する前に、まずアセットをダウンロードしてください。

---

## オフライン Model Zoo 更新

`apps/model-zoo/` は事前取得したスタンドアロン静的 HTML をブラウザで開くため、**100% オフライン**（531 モデル内蔵）で動作します。最新版へ更新するには以下を実行してください。

```bash
./apps/model-zoo/update_modelzoo.sh
```

既定では [developer.deepx.ai/modelzoo/](https://developer.deepx.ai/modelzoo/) に埋め込まれた単独 HTML をダウンロードし、`apps/model-zoo/DX_ModelZoo_<YYYYMMDD>.html` として保存したうえで、`DX_ModelZoo_latest.html` シンボリックリンクをアトミックに更新します（ランチャーの **Model Zoo → Start** がこのリンクを開きます）。ダウンロードに失敗した場合、既存の HTML とリンクはそのまま維持されます。

| 環境変数 | 説明 |
|----------|------|
| `DX_MODELZOO_URL` | 直接ダウンロードする HTML URL を指定（既定：`https://developer.deepx.ai/modelzoo/` の iframe ソース） |

`curl` または `wget` が必要です。

---

## DX AI Studio セットアップ（`dx-all-suite`）

ランチャーの **DX AI Studio** カードは、`DEEPX-AI/dx-all-suite` リポジトリ内の `dx-ai-studio/launcher.sh` を起動します（探索順：`$AI_STUDIO_DIR` → `$DX_ALL_SUITE_DIR/dx-ai-studio` → `~/dx-all-suite/dx-ai-studio` → `~/m1/dx-all-suite/dx-ai-studio`）。

既に `dx-all-suite` が導入済みの環境では既存パスをそのまま利用し、変更しません。DXRT パッケージのみ導入された環境では以下のスクリプトで `main` ブランチを取得できます（`./build.sh` でも自動チェックされ、ランチャーでカードをクリックした際に未導入であればダウンロード確認ダイアログが表示されます）：

```bash
./setup_ai_studio.sh
```

| オプション / 環境変数 | 説明 |
|-----------------------|------|
| `--dir <PATH>` / `DX_ALL_SUITE_DIR` | クローン先ディレクトリ（既定：`~/dx-all-suite`） |
| `--branch <NAME>` / `DX_ALL_SUITE_BRANCH` | クローン対象ブランチ（既定：`main`） |
| `--update` | 既存のクリーンな `dx-all-suite` リポジトリおよびサブモジュールを fast-forward 更新 |
| `--full-history` | 既定の `--depth 1` 浅いクローンではなく全履歴をクローン |

---

## カメラ設定

すべてのカメラデモ（Python、C++、JSON 設定アプリ）はリポジトリルートの [`config.sh`](../config.sh) を共有しています。ランチャー上部ヘッダーのカメラ選択メニューからリアルタイムに切り替えも可能です。

`/dev/video0` 以外のカメラ（例：`/dev/video1` や外付け USB ウェブカメラ）を使用する場合は、`config.sh` の `DX_CAMERA_IDX` を変更してください。

```bash
# dx-demos/config.sh
export DX_CAMERA_IDX="1"  # 使用するカメラ番号に変更
export DX_CAMERA_DEV="/dev/video${DX_CAMERA_IDX}"
```

- **`DX_CAMERA_IDX`**：主に Python/OpenCV バックエンドで使用（例：`0`、`1`）。
- **`DX_CAMERA_DEV`**：C++/V4L2/GStreamer バックエンドで使用（例：`/dev/video0`）。`DX_CAMERA_IDX` から自動生成されるため、通常は **`DX_CAMERA_IDX` のみを変更**すれば十分です。

この 1 ファイルを変更するだけで、C++ の再ビルドや Python スクリプトの編集なしにすべてのランチャースクリプトとデモへ反映されます。

---

## ビルド

### 最上位ビルド（推奨）

リポジトリルートの `build.sh` 1 つで、Python 環境の構築と全 C++ デモのビルドをまとめて実行できます。

```bash
./build.sh
```

実行ステップ：

1. **Python 環境** — `setup_env.sh` で共通 `.venv` を作成し、アーキテクチャ（`x86_64` / `aarch64`）に応じて `requirements.txt` と `dx_engine` wheel を導入、さらにデスクトップショートカット（`dx-launcher.desktop`）を作成します。
2. **OCR Web 環境** — `apps/paddle-ocr-web/build.sh` で Gradio UI と FastAPI OCR サーバーをクローンし、専用 venv 構築・LFS サンプル取得・NPU モデルダウンロードを行います。
3. **DX AI Studio 確認** — `setup_ai_studio.sh` で `dx-all-suite` の有無を確認し、未導入の場合は `~/dx-all-suite` に `main` ブランチを浅くクローンします。
4. **C++ デモ** — すべての `apps/**/cpp/**/build.sh` を検出して順次ビルドし、最後に成功/失敗サマリーを表示します。

| オプション | 説明 |
|------------|------|
| `--clean` | 全 C++ デモをクリーンリビルドし、OCR Web の venv も再作成 |
| `--lang cpp` | C++ デモのみビルド（Python・OCR Web・AI Studio をスキップ） |
| `--lang python` | Python・OCR Web・AI Studio のみセットアップ（C++ ビルドをスキップ） |
| `--lang all` | 既定値（両方実行） |
| `--no-ocr-web` | OCR Web 環境構築をスキップ |
| `--no-ai-studio` | `dx-all-suite` 自動クローンをスキップ |

> **OCR Web 環境の構築には時間がかかります。** リポジトリ 2 件のクローン＋venv 2 個の作成＋`paddlepaddle` のインストールを行うため、回線速度に大きく依存します。完了済みの手順は再実行時にスキップされるため 2 回目以降は高速です。万が一 OCR Web が失敗しても C++ ビルドは継続され最後に失敗として報告されます。後から `apps/paddle-ocr-web/python/build.sh` で個別再試行でき、不要な場合は `--no-ocr-web` でスキップできます。

C++ ビルド生成物を削除するには `./clean_all.sh` を実行します（`workspace/`・アセット・`.venv/` は保持されます）。

### 個別デモのビルド

各 C++ デモディレクトリ内で `build.sh` を実行します。

```bash
cd apps/depth/cpp          # 例：depth デモ
./build.sh
```

クリーンビルド：

```bash
./build.sh --clean
```

各デモの `build.sh` の動作：

1. `build/` ディレクトリを作成
2. `build/` 内で `cmake .. -DCMAKE_BUILD_TYPE=Release` を実行
3. `make -j$(nproc)` で並列ビルド

生成されたバイナリは各デモの `build/` フォルダに配置されます。単体での実行方法は各フォルダ内の `README.md` を参照してください。

### C++ ビルド対象一覧

| パス | デモ |
|------|------|
| `apps/automotive/cpp/autoware/` | Autoware（EgoLanes + AutoSpeed） |
| `apps/automotive/cpp/pidnet/` | PIDNet セマンティックセグメンテーション |
| `apps/automotive/cpp/sfa3d/` | SFA3D 3D LiDAR 物体検出 |
| `apps/automotive/cpp/yolopv2/` | YOLOPv2 マルチタスク自動運転 |
| `apps/clip-single/cpp/` | CLIP カメラ/動画テキストマッチング |
| `apps/depth/cpp/` | Depth Anything v2 |
| `apps/drone/cpp/` | MixFormerV2 ビジュアルトラッキング |
| `apps/hand-landmark/cpp/` | ハンドランドマーク＆姿勢推定 |
| `apps/paddle-ocr/cpp/` | PaddleOCR v6 カメラデモ |
| `apps/paddle-ocr/cpp/docTR-wide/` | docTR ワイド画面 OCR デモ |
| `apps/yolo-multi/cpp/` | 36 チャンネルマルチストリーム YOLO |
| `apps/yolo26/cpp/yolo26s_3/` | YOLO26 4-in-1（検出 / 姿勢 / 分割 / 深度） |
| `apps/yolo26/cpp/yolo26s_all/` | YOLO26 全モデルスイート |

`apps/paddle-ocr-web/`、`apps/ai-codes/`、`apps/perf-monitor/`、`apps/model-zoo/` は Python または静的アプリのため C++ ビルド対象外です（`apps/paddle-ocr-web/` は最上位 `build.sh` の Python ステップで構築されます）。

---

## ランチャーの実行

ターミナルまたは `setup_env.sh` が作成したデスクトップアイコンから **PySide6 (Qt 6 / QML)** 統合ランチャーを起動できます。

```bash
./launcher/run.sh          # または ./scripts/run_launcher.sh
```

`config.sh` のカメラ設定を読み込み、実行中のデモプロセスを終了したうえで `.venv` を使用してランチャーを起動します。

- **バックエンド選択**：各カードは上部ヘッダーで選択したバックエンド（**C++** / **Python**、既定 `C++`）で起動します。
- **5 言語切替**：English、한국어、日本語、简体中文、繁體中文をリアルタイムに切り替え可能。
- **デスクトップショートカット**：`./launcher/install-desktop-shortcut.sh`（削除：`--remove`）
- **ログイン自動起動（展示・キオスクモード）**：`./launcher/install-autostart.sh --fullscreen`（削除：`--remove`）

詳細は [`launcher/README.md`](../launcher/README.md) を参照してください。

---

## トラブルシューティング

**CMake が DXRT を見つけられない場合**

```bash
cmake .. -DDXRT_INSTALLED_DIR=/path/to/dxrt
```

**Qt5 が見つからない場合**

```bash
sudo apt install -y qtbase5-dev
```

**カメラが開けない場合**

```bash
sudo apt install -y v4l-utils
v4l2-ctl --list-devices    # 接続中のビデオデバイスを確認
```

確認後、[`config.sh`](../config.sh) の `DX_CAMERA_IDX` を設定してください（ランチャー上部ヘッダーからも選択可能）。

**`apps/automotive/cpp/sfa3d` のビルドが失敗する場合**

SFA3D では `DXRT_ROOT` CMake 変数で DXRT パスを指定する必要がある場合があります。

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release -DDXRT_ROOT=/path/to/dx_rt
```

**パフォーマンスモニターで NPU 値が `—` と表示される場合**

NPU 使用率・温度は `dxtop` と同じデータソースを `dx_engine` Python バインディング経由で取得しています。バインディングが未導入、または DXRT デーモンが応答しない場合は空欄になります。

```bash
dxrt-cli -s                                        # デバイスおよびファームウェア応答確認
./setup_env.sh                                     # .venv へ dx_engine・psutil を導入
.venv/bin/python -c "import dx_engine, psutil"     # インポート確認
```

このデモには C++ 実装がないため、ランチャーの **Backend 選択にかかわらず** 常に Python GUI モニターとして起動します。

**OCR Web デモが起動しない、またはサンプルサムネイルが破損している場合**

環境構築が未完了、または `git-lfs` サンプルが取得できていない可能性があります。以下で再構築してください（完了済みステップはスキップされます。また `scripts/run_ocr_web.sh` は起動時に LFS サンプルと NPU モデルを自動修復します）：

```bash
./apps/paddle-ocr-web/python/build.sh
```

**デモアセットが不足している場合**

```bash
./setup_assets.sh
```

`workspace/models/` または `workspace/videos/` がないと実行時にモデル・動画が見つかりません。再取得・再展開するには `./setup_assets.sh --force` を実行してください。

---

## ライセンスおよびサードパーティ製モデル

各デモの `.dxnn` モデルファイル、サードパーティ製ライブラリ、および参照オープンソースプロジェクト（YOLO、Depth Anything v2、PaddleOCR、docTR、CLIP、MixFormerV2、PIDNet、YOLOPv2、SFA3D、Autoware など）は、それぞれのサブプロジェクトのライセンスに従います。商用利用の前には各ディレクトリの `README` および DEEPX SDK 利用規約をご確認ください。
