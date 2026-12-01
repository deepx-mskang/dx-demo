# AI Codes. DEEPX Runs. — Howto

이 문서는 두 가지를 설명합니다.
1. **Balloon Pop 게임을 dx-agent-dev로 다시 만드는 방법**: 영문 프롬프트, 스킬을 불러오는 방법, 세션 녹화 방법
2. **이 키오스크 데모의 구조와 운영 방법**: 영상 교체, 새 앱 추가, 문제 해결

This document covers two things:
1. **How to rebuild the Balloon Pop game with dx-agent-dev**: the English prompt, how the skills are loaded, and how to record the session.
2. **How this kiosk demo is put together and run**: swapping videos, adding apps, troubleshooting.

> **알아두실 점 / Note**
> - 스쿼트와 스트레칭 앱은 dx-agent-dev 쇼케이스의 결과물을 **그대로** 복사했습니다(`dx-all-suite/dx-agent-dev-showcase/`).
> - `apps/balloon`은 Claude(Claude Code, Opus 5.5)가 이 보드에서 아래 프롬프트의 요구사항대로 직접 만든 게임입니다. dx-agent-dev 하네스(스킬 순서와 세션 디렉터리)를 거쳐 만든 것은 **아니므로**, 아래 방법으로 직접 재현하면 파일 구성은 달라질 수 있습니다.
>
> - The squat and stretching apps are the dx-agent-dev showcase outputs, copied **as-is**.
> - `apps/balloon` was written by Claude (Claude Code, Opus 5.5) on this board to the requirements of the prompt below. It did **not** go through the dx-agent-dev harness (skill sequence, session directory), so a real reproduction will produce a different file layout.

---

## 1. Balloon Pop을 dx-agent-dev로 재현하기 / Reproducing Balloon Pop with dx-agent-dev

### 1.1 준비물 / Prerequisites

| 항목 / Item | 내용 / Details |
|---|---|
| PC | 쇼케이스 공식 지원 환경은 **x86-64 Linux + DX-M1**입니다. 이 RK3588 보드(aarch64)에서도 앱은 돌아가지만, 에이전트 빌드는 PC에서 하는 것을 권장합니다. / The showcases officially target **x86-64 Linux + DX-M1**. The apps also run on this RK3588 board (aarch64), but building with the agent on a PC is recommended. |
| DEEPX SDK | `dx-all-suite`와 서브모듈(`dx-runtime`, `dx-compiler`). DX-RT가 설치되어 있고 Python에서 `import dx_engine`이 되어야 합니다. / `dx-all-suite` with its submodules; DX-RT installed and `import dx_engine` working in Python. |
| 모델 / Model | `yolo26n-pose.dxnn`: `dx-runtime/dx_app/setup.sh`가 `dx-runtime/dx_app/assets/models/`에 받습니다. 이 보드에는 `~/dx-demos/workspace/models/yolo/yolo26-n-pose_640x640.dxnn`이 있습니다. / Fetched by `dx-runtime/dx_app/setup.sh`; on this board it is the file above. |
| AI 코딩 에이전트 / AI coding agent | **Claude Code** 권장. `CLAUDE.md`의 권장 모델은 Claude Sonnet 4.6+ / Opus 4.6+입니다. Cursor, Copilot, OpenCode, Codex도 지원합니다. / **Claude Code** recommended (`CLAUDE.md` asks for Sonnet 4.6+ / Opus 4.6+); Cursor, Copilot, OpenCode and Codex are supported too. |
| 검증용 영상 / Validation video | 팔을 움직이는 사람이 나오는 영상. 쇼케이스의 `mini-game-stretching-coach/sample/stretching_demo.mp4`를 그대로 씁니다. / A clip of a person moving their arms; the showcase's `stretching_demo.mp4` is used. |

```bash
# 1) SDK 받기 / get the SDK (with submodules)
git clone --recurse-submodules https://github.com/DEEPX-AI/dx-all-suite.git
cd dx-all-suite

# 2) Claude Code 설치·로그인 / install and sign in to Claude Code
curl -fsSL https://claude.ai/install.sh | bash      # or: npm install -g @anthropic-ai/claude-code
claude --version
```

### 1.2 스킬은 어떻게 불러오나요? / How are the skills loaded?

**한국어**
- dx-agent-dev는 별도로 설치하는 프로그램이 아닙니다. 저장소 안에 들어 있는 **지시문과 스킬 파일의 묶음**입니다.
- **반드시 `dx-all-suite` 루트에서 `claude`를 실행하세요.** 그러면 다음이 자동으로 적용됩니다.
  - `CLAUDE.md`(진입 규칙, 권장 모델 확인, 라우팅 표)가 대화마다 자동으로 읽힙니다.
  - `.claude/skills/` 아래의 스킬이 `/스킬이름`으로 쓸 수 있게 등록됩니다. 앱 빌드에 쓰이는 핵심 순서는 다음과 같습니다.
    1. `dx-skill-router`: 요청을 분석해 어떤 스킬과 경로로 갈지 정함
    2. `dx-agent-brainstorm`: 요구사항과 설계를 정리함
    3. `dx-swe-writing-plans`: 구현 계획을 작성함
    4. `dx-agent-tdd`: 테스트를 먼저 쓰고 파일 단위로 구현하며 검증함
    5. `dx-agent-verify`: 실행 증거로 완료를 확인함
  - `.claude/agents/*.md`의 에이전트(`dx-suite-builder`, `dx-suite-validator`)도 쓸 수 있습니다.
- 다른 폴더(예: `dx-runtime/` 안)에서 실행하면 그 폴더의 `.claude/`만 보입니다. 서브모듈은 git 경계라서 루트 규칙이 적용되지 않습니다. 쇼케이스의 프롬프트 경로(`dx-agent-dev-showcase/...`)도 **루트 기준**입니다.
- **프롬프트만 그대로 붙여 넣어도 됩니다.** `CLAUDE.md`가 먼저 `dx-skill-router`를 부르게 되어 있습니다. 확실하게 하고 싶으면 프롬프트 맨 앞에 `/dx-skill-router `를 붙이세요.
- 진행 중에는 `[DX-AGENT-DEV: START]` … `[DX-AGENT-DEV: DONE]` 표시가 나오고, 결과물은 별도 세션 디렉터리에 만들어집니다. 기존 소스는 건드리지 않습니다.

**English**
- dx-agent-dev is not a program you install. It is a set of **instructions and skill files that live in the repository**.
- **Always start `claude` from the `dx-all-suite` root.** That gives you:
  - `CLAUDE.md` (entry rules, model pre-flight, routing table), loaded on every conversation.
  - The skills under `.claude/skills/`, available as `/skill-name`. The app-building chain is:
    1. `dx-skill-router`: picks the route and the skills
    2. `dx-agent-brainstorm`: settles requirements and design
    3. `dx-swe-writing-plans`: writes the implementation plan
    4. `dx-agent-tdd`: tests first, then builds and checks file by file
    5. `dx-agent-verify`: proves completion with run evidence
  - The agents in `.claude/agents/*.md` (`dx-suite-builder`, `dx-suite-validator`).
- Started anywhere else (e.g. inside `dx-runtime/`), Claude Code only sees that folder's `.claude/`. Submodules are separate git roots, so the root rules do not apply there. The prompt's paths (`dx-agent-dev-showcase/...`) are relative to the **root** too.
- **Pasting the prompt as-is is enough**: `CLAUDE.md` makes the agent call `dx-skill-router` first. To be explicit, start the prompt with `/dx-skill-router `.
- The session is marked `[DX-AGENT-DEV: START]` … `[DX-AGENT-DEV: DONE]`, and the output goes to its own session directory; existing sources are never modified.

### 1.3 실행하기 / Running it

**A. 대화형 (처음 써 보는 분께 권장) / Interactive (recommended the first time)**

```bash
cd dx-all-suite
claude                       # 모델 선택: /model  →  Opus 또는 Sonnet (4.6 이상)
```
그다음 1.4의 프롬프트를 그대로 붙여 넣고 Enter를 누르세요. 에이전트가 질문하면(brainstorm 단계) 답해 주면 됩니다. 처음에는 파일 쓰기와 명령 실행마다 허용 여부를 묻는데, 내용을 확인하고 허용하면 됩니다.
Paste the prompt from 1.4 and press Enter. Answer if the agent asks questions (the brainstorm step). It asks for permission before writing files or running commands; review and allow.

**B. 무인(headless) 실행 — 쇼케이스 녹화 방식 / Headless — how the showcases were recorded**

```bash
cd dx-all-suite
claude -p "$(cat balloon_prompt.txt)" \
  --model opus \
  --permission-mode bypassPermissions \
  --output-format stream-json --verbose \
  > balloon-session.jsonl
```
- `-p`는 한 번 실행하고 끝나는 모드입니다. 쇼케이스는 이 방식(`claude -p`, `bypassPermissions`)으로 사람 개입 없이 만들어졌습니다.
- `bypassPermissions`는 모든 명령을 묻지 않고 실행하므로, **전용 PC, VM 또는 컨테이너에서만** 쓰세요.
- 세션 기록은 `balloon-session.jsonl`과 `~/.claude/projects/<경로>/<세션ID>.jsonl`에 남습니다. 쇼케이스의 `claude-code-session.md`처럼 사람이 읽는 형식으로 바꾸려면 `.claude/skills/dx-agent-showcase-build`를 참고하세요.

- `-p` runs once and exits. The showcases were built this way (`claude -p`, `bypassPermissions`), with no human input.
- `bypassPermissions` runs every command without asking: use it **only on a dedicated PC, VM or container**.
- The transcript ends up in `balloon-session.jsonl` and in `~/.claude/projects/<path>/<session-id>.jsonl`. To turn it into a readable page like the showcases' `claude-code-session.md`, see `.claude/skills/dx-agent-showcase-build`.

예상 소요 / Expect: 쇼케이스 기준 10~20분. 실행할 때마다 달라집니다. / about 10–20 min by the showcase figures; it varies from run to run.

### 1.4 프롬프트 (영문, 그대로 복사) / The prompt (English, copy verbatim)

`balloon_prompt.txt`로 저장하거나 대화창에 그대로 붙여 넣으세요. 키오스크 화면에 보이는 프롬프트도 이것과 같습니다(`demos.json`).
Save it as `balloon_prompt.txt` or paste it directly. The kiosk shows the same text (`demos.json`).

```text
Using the yolo26n-pose model on the DEEPX NPU, build an arcade-style "Balloon Pop" party game for a live camera. Balloons float up from the bottom of the mirrored camera view; players pop them by touching them with their hands (yolo26n-pose has no finger keypoints, so estimate each fingertip by extending the wrist along the elbow-to-wrist direction). Everyone in front of the camera plays at once, with one shared score.

Balloon types: normal, small and fast (more points), gold (bonus points), clock (+3 seconds) and bomb (minus points, screen shake). Quick consecutive pops build a combo multiplier.

The game has 3 stages. Each stage is a timed balloon wave followed by a BOSS balloon with hit points that moves around the screen and must be hit many times (rate-limit hits per hand). Every stage is harder than the last: balloons spawn faster, rise faster and are smaller, there are more bombs, and the boss has more HP; from stage 2 the boss summons minion balloons, and in stage 3 it also teleports. Use randomness for spawn position, size, speed, type and the boss path.

Start when a player raises a hand above the shoulder. Show a STAGE intro, BOSS!, BOSS DEFEATED / BOSS ESCAPED, and a final score + rank screen, then return to the start screen. Overlay an arcade HUD (STAGE n/3, score, time bar, combo, boss HP bar) in the DEEPX brand colors. Run full screen with Q / ESC to quit; support --camera <id> and --video <file>. Keep the game rules in a module with no camera / NPU dependency and cover them with unit tests. Implement and validate it using the provided demo video at dx-agent-dev-showcase/mini-game-stretching-coach/sample/stretching_demo.mp4 (a person moving their arms), and when run on a video file, save an annotated output video so the result can be reviewed.
```

**프롬프트를 고칠 때 팁 / Tips for editing the prompt**

| 바꾸고 싶은 것 / To change | 이렇게 쓰세요 / Write |
|---|---|
| 스테이지 길이 / stage length | `Each stage's balloon wave lasts 20 seconds and the boss stays up to 12 seconds.` |
| 화면 해상도 / render size | `Render at 1280x720 and scale to the screen.` |
| 손가락 대신 손목 / wrists only | 첫 문단의 괄호 부분을 `players pop them with their wrists`로 바꾸세요. / replace the parenthesis with `players pop them with their wrists`. |
| 다른 검증 영상 / another validation clip | 마지막 문장의 경로를 바꾸세요(루트 기준 경로). / change the path in the last sentence (relative to the suite root). |

### 1.5 키오스크용 작업 영상 녹화 / Recording the build for the kiosk

**한국어**
1. 에이전트를 돌리는 동안 화면을 녹화합니다. 1.3의 A(대화형) 방식이 화면에 보기 좋습니다.
   - Linux: `ffmpeg -f x11grab -framerate 30 -video_size 1920x1080 -i :0 -c:v libx264 -crf 23 -preset veryfast build.mp4`
   - Windows/Mac: OBS Studio 등
2. 보통 10~20분 분량이라, 3~5배속 타임랩스로 줄이는 것을 권장합니다.
   - `ffmpeg -i build.mp4 -vf "setpts=PTS/4,scale=1920:-2" -an -c:v libx264 -crf 23 -movflags +faststart balloon-build.mp4`
3. 만든 파일로 `~/dx-demos/ai-codes/media/balloon-build.mp4`를 덮어쓰세요. 파일 이름을 바꾸고 싶으면 `demos.json`의 `build_video`를 고치면 됩니다.
   - 스쿼트와 스트레칭도 같은 방법으로 `squat-build.mp4`, `stretch-build.mp4`를 교체할 수 있습니다. 지금 들어 있는 것은 쇼케이스의 짧은 타임랩스 GIF를 mp4로 변환한 임시 영상이고, 풍선 게임 칸에는 PaddleOCR 빌드 영상을 임시로 넣어 두었습니다.

**English**
1. Record the screen while the agent works. The interactive mode (1.3 A) looks best on screen.
   - Linux: the `x11grab` command above
   - Windows/Mac: OBS Studio or similar
2. A build takes 10–20 min, so speed it up 3–5x (the `setpts` command above).
3. Overwrite `~/dx-demos/ai-codes/media/balloon-build.mp4`, or point `build_video` in `demos.json` at another file.
   - The squat and stretch videos are swapped the same way. The ones there now are placeholders: the showcases' short GIF timelapses converted to mp4, and the PaddleOCR build video in the balloon slot.

### 1.6 새로 만든 앱을 키오스크에 넣기 / Putting a newly built app into the kiosk

1. 에이전트가 만든 앱 폴더를 `~/dx-demos/ai-codes/apps/<이름>/`으로 복사합니다. / Copy the app folder the agent built to `~/dx-demos/ai-codes/apps/<name>/`.
2. `demos.json`에서 그 데모의 `run`을 고칩니다. / Edit that demo's `run` in `demos.json`:
   - 에이전트가 만든 코드를 고치지 않고 전체화면으로 띄우려면 `kiosk_run.py`를 거치게 하세요(스쿼트·스트레칭과 같은 방식). / To run it full screen without touching the generated code, go through `kiosk_run.py`, like squat and stretch:
     `["{python}", "kiosk_run.py", "apps/<name>", "<entry>.py", "--model", "{model}", "--camera", "{camera}", "--display"]`
   - `{python}`, `{model}`, `{camera}`는 서버가 채워 넣습니다. 각각 `.venv`의 파이썬, `AI_CODES_MODEL`, `AI_CODES_CAMERA`입니다. / The server fills in `{python}` (the `.venv` Python), `{model}` (`AI_CODES_MODEL`) and `{camera}` (`AI_CODES_CAMERA`).
3. `prompt`, `build`, `model` 값은 세션 기록(README의 session metrics 표)에서 옮겨 적습니다. / Copy `prompt`, `build` and `model` from the session metrics.

---

## 2. 이 데모의 구조 / How this demo is built

```
~/dx-demos/ai-codes/
├── run.sh / stop.sh       런처가 부르는 시작·종료 스크립트 / start & stop (called by the launcher)
├── server.py              페이지 서버(:8771, 파이썬 표준 라이브러리) — 데모 목록, 앱 실행·종료 / page server: catalog, start/stop the app
├── static/index.html      키오스크 화면: 프롬프트 3개 → 프롬프트 상세 + 작업 영상 → 데모 실행 / the kiosk page
├── demos.json             세 데모의 제목, 프롬프트, 영상, 실행 명령 / the three demos
├── kiosk_run.py           에이전트가 만든 앱을 코드 수정 없이 전체화면으로 실행하는 래퍼 / full-screen wrapper
├── home_button.py         게임 화면의 '처음으로' 버튼 / the in-game Back to start button
├── media/                 작업 영상(*-build.mp4), 카드 이미지(*-card.jpg, 세로 이미지) / build videos, card images (portrait)
├── apps/squat, apps/stretch   쇼케이스 원본 / showcase apps, unchanged
├── apps/balloon           Balloon Pop (game_logic.py · render.py · pose_npu.py · balloon_pop.py · tests)
├── requirements.txt      파이썬 패키지 목록(pip) / the Python packages (pip); dx_engine comes from DX-RT
└── .venv                  python3 -m venv --system-site-packages + dx_engine 3.5.0
```

**화면 흐름 / Flow**
1. **홈**: 프롬프트 카드 3개가 나옵니다. 카드 전체에 세로 이미지(`demos.json`의 `card`)가 깔리고, 왼쪽 위에 분류 태그(`category`), 아래쪽 반투명 박스에 프롬프트가 보입니다. 화면 오른쪽 위의 단계 표시(1 프롬프트 선택 › 2 만드는 과정 보기 › 3 결과물 체험)는 지금 단계만 밝게 표시됩니다.
2. **카드 선택**: 왼쪽에 프롬프트가 타이핑되듯 나타나고, 에이전트, 모델, 빌드 시간, 스킬 순서도 함께 보입니다. 오른쪽에서는 에이전트 작업 영상이 재생됩니다.
3. **데모 실행**: 만든 앱이 카메라로 전체화면 실행됩니다. 게임 화면 오른쪽 아래의 **처음으로** 버튼(클릭·터치, 또는 H 키)을 누르면 바로 처음 화면으로, Q나 ESC를 누르면 프롬프트 화면으로 돌아옵니다.
4. **처음으로**: 홈 화면으로 돌아갑니다.

1. **Home**: three prompt cards, each a full portrait image (`card` in `demos.json`) with a category tag (`category`) and the prompt in a frosted box. The step indicator at the top right (1 Pick › 2 Watch › 3 Play) lights the current step.
2. **Pick a card**: the prompt types itself out on the left, with agent, model, build time and skill chain; the build video plays on the right.
3. **Run the demo**: the built app starts full screen on the camera. The **Back to start** button at its bottom right (click / touch, or the H key) goes straight to the start screen; Q or ESC comes back to the prompt page.
4. **Back to start**: returns to the home screen.

**키 / Keys**
- 페이지에서 Q나 ESC를 누르면 데모 전체가 종료됩니다. 게임이 떠 있는 동안 페이지가 키를 받으면(게임 창이 포커스를 받지 못한 경우) 게임만 종료됩니다.
- 게임 안의 처음으로 버튼은 `home_button.py`가 그립니다. 풍선 게임은 직접 그리고, 스쿼트·스트레칭은 `kiosk_run.py`가 원본 코드를 고치지 않고 매 프레임에 얹습니다. 누르면 앱이 자기 ESC 경로로 종료되고, 서버가 표시 파일(`~/logs/ai-codes/home.flag`)을 보고 페이지를 처음 화면으로 돌립니다.
- Backspace는 "처음으로"와 같습니다.
- Q / ESC on the page ends the whole demo. If the page gets the key while a game is up (the game window did not get focus), only the game ends.
- The in-game Back to start button is drawn by `home_button.py`: by the balloon game itself, and by `kiosk_run.py` on every frame of the squat / stretch apps without touching their code. Pressing it makes the app quit through its own ESC path; the server sees the flag file (`~/logs/ai-codes/home.flag`) and the page returns to the start screen.
- Backspace = back to start.

**실행 / Running**
```bash
~/dx-demos/ai-codes/run.sh                 # 서버 + 전체화면 키오스크 / server + kiosk
NO_BROWSER=1 ~/dx-demos/ai-codes/run.sh    # 서버만: http://127.0.0.1:8771 / server only
~/dx-demos/ai-codes/stop.sh
AI_CODES_CAMERA=1 ~/dx-demos/ai-codes/run.sh   # 다른 카메라 / another camera
```
- 런처에서는 4행 2열 카드의 Start와 Stop으로 씁니다(`~/dx-launcher/config/demos.json`의 `ai-codes`).
- 로그는 `~/logs/ai-codes/`에 남습니다(`server.log`, `<데모>.log`).
- In the launcher: the row 4, column 2 card's Start / Stop (`ai-codes` in `~/dx-launcher/config/demos.json`).
- Logs: `~/logs/ai-codes/` (`server.log`, `<demo>.log`).

**Balloon Pop 단독 실행 / Balloon Pop on its own**
```bash
cd ~/dx-demos/ai-codes/apps/balloon
./run.sh                                   # 카메라 0, 전체화면 / camera 0, full screen
./run.sh --windowed --seed 7               # 창 모드, 고정 랜덤 / windowed, fixed seed
./run.sh --video ../stretch/sample/stretching_demo.mp4 --no-display --frames 900 --autostart --save out.mp4
../../.venv/bin/python -m pytest -q        # 규칙 테스트 14개 / 14 rule tests
```
- **스테이지 구성**: 풍선 웨이브 20초에 보스가 최대 12~14초 이어지고, 이것이 3스테이지입니다. 조정은 `game_logic.STAGES`에서 합니다(시간, 생성 간격, 속도, 크기, 폭탄·골드·시계 확률, 보스 HP).
- **점수**: 일반 10, 작은 풍선 20, 골드 50, 시계 +3초, 폭탄 −30, 보스 타격 15, 보스 격파 200×스테이지입니다. 연속으로 터뜨리면 콤보로 최대 ×3이 붙습니다.
- **Stages**: a 20 s balloon wave, a 1.6 s BOSS! warning (tape bands, red edge pulse, boss HP; no new balloons, the boss clock waits), then a boss for up to 12–14 s, three times. Tune them in `game_logic.STAGES` (time, spawn rate, speed, size, bomb/gold/clock odds, boss HP).
- **Points**: normal 10, small 20, gold 50, clock +3 s, bomb −30, boss hit 15, boss defeat 200 × stage; quick pops combo up to ×3.

**이 보드에서 측정한 속도 / Measured on this board** (2560×1440 전체화면 / full screen, 가상 디스플레이 / virtual display)

| 앱 / App | 화면 fps / Screen fps | 비고 / Notes |
|---|---|---|
| Balloon Pop | ~17 (화면 없이 / headless 28) | NPU 비동기 / async NPU; 1280×720으로 렌더 후 확대 / rendered at 1280×720, scaled up |
| Squat / Stretch | ~11 | 쇼케이스 원본의 동기 파이프라인 / the showcase's own sync pipeline |

**문제 해결 / Troubleshooting**
- **카메라가 15fps로 떨어짐 / Camera stuck at 15 fps**: V4L2에서 `CAP_PROP_BUFFERSIZE=1`을 쓰면 UVC 카메라가 15fps로 떨어집니다. 풍선 게임은 이 설정을 쓰지 않고, `kiosk_run.py`는 스쿼트·스트레칭 앱이 요청하는 이 설정을 무시합니다. / `CAP_PROP_BUFFERSIZE=1` on V4L2 halves a UVC camera to 15 fps. The balloon game does not set it, and `kiosk_run.py` ignores it for squat/stretch.
- **8fps 이하로 느림 / Very slow (≤ 8 fps)**: 카메라가 기본값인 2560×1440으로 열린 경우입니다. `kiosk_run.py`가 1280×720 MJPG로 엽니다. `AI_CODES_CAM_W`, `AI_CODES_CAM_H`로 바꿀 수 있습니다. / The camera opened at its 2560×1440 default; `kiosk_run.py` opens it at 1280×720 MJPG (`AI_CODES_CAM_W` / `AI_CODES_CAM_H`).
- **게임이 바로 꺼짐 / Game closes at once**: 창 관리자가 없는 화면에서는 OpenCV(GTK)가 창을 "보이지 않음"으로 보고합니다. 두 앱 모두 이 경우를 처리해 두었습니다. / Without a window manager OpenCV (GTK) reports the window as not visible; both paths handle it.
- **"The demo could not start"**: `~/logs/ai-codes/<데모>.log`를 확인하세요. 모델 경로(`AI_CODES_MODEL`)나 카메라 번호(`AI_CODES_CAMERA`) 문제인 경우가 많습니다. / Check `~/logs/ai-codes/<demo>.log`; usually the model path (`AI_CODES_MODEL`) or the camera (`AI_CODES_CAMERA`).
