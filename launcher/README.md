# Launcher

PySide6 (Qt 6 / QML) 기반 DEEPX AI Demo Launcher입니다. `launcher/config/demos.json`으로 데모 카드, 그리드, 다국어 문구, 실행·종료 스크립트를 선언적으로 관리하며, `launcher/qml/`의 Qt Quick UI로 화면을 렌더링합니다.

## Directory Layout

```text
dx-demo/
├── launcher/
│   ├── main.py              PySide6 런처 엔트리포인트 및 백엔드(설정, 레지스트리, 프로세스 관리, 이미지 프로바이더)
│   ├── run.sh               단일 인스턴스 보장 런처 실행 래퍼
│   ├── install-autostart.sh 로그인 자동 실행 등록/해제 (`--fullscreen`, `--remove`)
│   ├── scripts/
│   │   └── close-browser.sh 프로필 경로 기반 키오스크 브라우저 종료
│   ├── config/
│   │   └── demos.json       데모 목록, 5×3 보드 배치(15개 카드), 5개 언어 문구, 실행·종료 스크립트
│   ├── qml/                 Qt Quick UI (Main, Header, DemoCard, ActionPill, ErrorPanel, LoadingPanel, Theme.js, Strings.js)
│   ├── res/                 DEEPX 로고 및 DX-M1 배지 리소스
│   └── assets/
│       ├── demo-*.png       데모 카드 썸네일
│       ├── coming-soon.png  빈 슬롯 배경
│       └── fonts/           Pretendard, Noto Sans CJK
└── scripts/
    ├── run_launcher.sh
    └── ...
```

## Requirements

- Python 3
- `PySide6` (`requirements.txt`에 포함, `.venv`에 자동 설치됨)

## Run

저장소 루트에서 실행:

```bash
./scripts/run_launcher.sh
./scripts/run_launcher.sh --fullscreen
./scripts/run_launcher.sh --language ko --backend cpp
```

또는 가상환경의 Python으로 직접 실행:

```bash
.venv/bin/python launcher/main.py
.venv/bin/python launcher/main.py --windowed --language ko --backend python
.venv/bin/python launcher/main.py --config /path/to/demos.json
```

### 주요 옵션

| 옵션 | 설명 |
|---|---|
| `--fullscreen` / `--windowed` | 전체화면 또는 창 모드로 시작 (생략 시 마지막 모드 유지) |
| `--language <en\|ko\|ja\|zh\|zh-TW>` | 시작 언어 지정 |
| `--backend <cpp\|python>` | 기본 백엔드 지정 (`DX_BACKEND` 환경변수로 전달) |
| `--config <demos.json>` | 별도의 데모 목록 JSON 지정 |
| `--bake-thumbs <WxH,...>` | 지정 창 크기용 썸네일 캐시를 미리 생성 후 종료 |

### 단축키

- `F11`: 전체화면 전환
- `Esc`: 전체화면에서 창 모드로 복귀
- `Ctrl+Shift+S`: 모든 NPU 데모 중지 (`stopAll`)
- `Ctrl+Q`: 런처 종료

## Configuration (`config/demos.json`)

런처는 다음 순서로 설정 파일을 찾습니다.

1. `--config <파일>`
2. 환경변수 `DX_LAUNCHER_CONFIG`
3. `~/.config/DEEPX/dx-demo/demos.json`
4. `launcher/config/demos.json`

주요 기능:

- **`grid`**: `columns` × `rows` 보드 크기 (기본 `5 × 3`, 15개 카드)
- **`roots`**: `${DX_DEMOS}` 등의 경로 변수 (환경변수로 재정의 가능, 기본값 `..`)
- **`items[]`**: `id`, `slot`, `category` (`vision` / `genai` / `tool` / `hybrid`), `image`, `title`, `desc`, `stop`, `npu`, `actions[]`
- **URL 지원**: `actions[].run`이 `http://` 또는 `https://`로 시작하면 기본 브라우저로 바로 엽니다.

## Environment & Process Lifecycle

버튼을 클릭하면 런처는 스크립트를 `setsid` 새 세션으로 실행하고 로그를 `~/logs/launcher/<item>-<action>.log`에 기록합니다. 실행 시 다음 인자와 환경변수가 전달됩니다.

- `--language <en|ko|ja|zh>` (`passLanguage: false`이면 생략)
- `DX_BACKEND`: 헤더에서 선택한 백엔드 (`cpp` 또는 `python`)
- `DX_LAUNCHER_LANGUAGE`: `en`, `ko`, `ja`, `zh`
- `DX_LAUNCHER_LOCALE`: `en`, `ko`, `ja`, `zh`, `zh-TW`
- `DX_LAUNCHER_READY_FILE`: 앱 준비 완료 신호용 임시 파일 경로 (파일 수정 또는 쓰기로 즉시 `실행 중` 전환)
- `DX_LAUNCHER_MIC`: ALSA 마이크 장치 (선택된 경우)

NPU를 사용하는 데모(`"npu": true`, 기본값)는 한 번에 하나만 실행되며, 다른 NPU 데모를 시작하면 기존 데모를 먼저 중지한 뒤 실행합니다. `"npu": false`인 카드(Model Zoo, Chatbot, Performance Monitoring)는 다른 데모와 함께 실행할 수 있습니다.
