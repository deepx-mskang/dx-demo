# DEEPX brand kit for the demos

From the DEEPX Brand Identity Guideline (`~/brand.pdf`). Shared by every demo under `~/dx-demos`
and `~/dx-llm`.

## Files

| File | Use |
|---|---|
| `deepx-logo-white.png` / `.svg` | The official wordmark, white: on dark backgrounds (all demo UIs) |
| `deepx-logo-blue.png` | #2949FF wordmark: on light backgrounds |
| `deepx-logo-black.png` | Black wordmark: on light backgrounds |
| `dx_brand_cv.hpp` | OpenCV: brand colours (BGR), Pretendard text (`drawText`, `textSize`), `drawLogo` |
| `dx_brand_qt.hpp` | Qt5: brand colours (QColor), `applyFont(app)`, `font(px, weight)`, `logo(height)` |

Pretendard is installed for the user in `~/.local/share/fonts/Pretendard` (Regular, Medium,
SemiBold, Bold, ExtraBold). Web pages can serve it from there or from
`~/dx-launcher/assets/fonts/`.

## Logo rules

- Only the official artwork: never type "DEEPX" in a font as a logo.
- Never stretch it (scale by height, keep the aspect ratio), crop it, recolour it partly, or add a
  glow, shadow, outline or reflection.
- Use the white logo on dark backgrounds and the blue or black logo on light ones.
- Keep it at least 16 px tall on screen, with at least 0.5x its height of clear space around it.

## Colours

| Role | Colour | BGR (OpenCV) |
|---|---|---|
| Primary / accent (buttons, title rules, active state) | `#2949FF` | (255, 73, 41) |
| Accent dark (pressed, hover on light) | `#1332A5` | (165, 50, 19) |
| Highlight / secondary accent | `#00D7F4` | (244, 215, 0) |
| Light tint (text on dark accents) | `#B1F7FC` | (252, 247, 177) |
| Violet accent | `#C500F3` / mid `#C76FDD` / light `#E1C3F4` | |
| OK / success / healthy | `#00B878` (bright `#00F5A0`, light `#80FACF`) | (120, 184, 0) / (160, 245, 0) |
| Warning / attention | `#FF7300` | (0, 115, 255) |
| Caution / highlight yellow | `#FBCD06` | (6, 205, 251) |
| Error / alarm / stop | `#DB0F71` (dark `#820C4A`) | (113, 15, 219) |
| Brand black (dark end of the main gradient) | `#04081D` | (29, 8, 4) |

Gradients:
- Main: `#04081D → #2546FA`.
- Bright 1: `#B308F4 → #2946FF`.
- Bright 2: `#DF2465 → #FAC908`.
- Bright 3: `#E2027D → #C306D6`.
- Bright 4: `#059F25 → #2549FA`.

Neutral greys, black and white for surfaces and body text stay as they are. Per-class colours
of detections, masks and keypoints are data and stay as they are.

## Type

Pretendard for Korean and English. Use ExtraBold for headlines and titles, Regular for body
text, and Medium to Bold in between. Japanese and Chinese fall back to Noto Sans CJK.

Notation:
- The brand is always "DEEPX", never "DeepX".
- In Korean it is "딥엑스".
- The product is "DX-M1".
