# motion25d

Local multi-layer **2.5D parallax & depth video compositor** optimized for Apple Silicon (MPS) with graceful CPU fallback.

Turns a single still image into a cinematic 2.5D video clip by separating foreground, clean-plate background, depth map, optional near framing props, and atmospheric layers—all locally with SHA-256 layer caching.

## Pipeline

```
Still Image
  ├─(optional)─▶ Real-ESRGAN 2x pre-upscale
  ├─▶ BiRefNet foreground matting (rembg ONNX)
  ├─▶ LaMa background clean-plate inpainting
  ├─▶ Depth Anything V2 depth estimation (MPS / CPU)
  └─▶ Multi-plane 3D camera compositor (MPS / CPU) ─▶ FFmpeg MP4
```

## Features

- **12 Camera Presets:** `dolly_in`, `dolly_out`, `orbit_right`, `orbit_left`, `float_25d`, `dramatic_push`, `rail_dolly_in`, `scroll_pan_right`, `scroll_pan_left`, `rack_focus_reveal`, `whip_push`, `tension_breathe`
- **4 Layouts:** `standard`, `contain`, `magazine_cutout`, `vertical_popout`
- **6 Atmospheres:** `none`, `ink_dust`, `ink_mist`, `ink_rain`, `rain`, `warm_bokeh`
- **Extras:** Rack-focus DOF, seamless looping (`--seamless`), damped impact micro-shake (`--impact-at`), editorial Z-mid background typography (`--bg-text`), monochrome ink-wash mode (`--monochrome-ink`), and SHA-256 layer caching (`--precache`).

## Installation

Requires **Python 3.10+** and **FFmpeg** (`brew install ffmpeg` on macOS).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Render a single image to 2.5D video

```bash
python motion25d.py \
  --input photo.jpg \
  --output clip.mp4 \
  --duration 4.0 \
  --width 1920 --height 1080 --fps 30 \
  --preset orbit_right \
  --atmosphere warm_bokeh \
  --layout standard
```

### Vertical 9:16 popout with seamless loop

```bash
python motion25d.py \
  --input portrait.jpg \
  --output short.mp4 \
  --width 1080 --height 1920 \
  --preset float_25d \
  --layout vertical_popout \
  --seamless
```

### Pre-cache layers for a batch of images

```bash
python motion25d.py --precache img1.jpg img2.jpg img3.jpg --width 1920 --height 1080
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MOTION25D_DEPTH_MODEL` | `depth-anything/Depth-Anything-V2-Small-hf` | Hugging Face depth model ID (`Small` is Apache-2.0; `Large` is optional non-commercial CC-BY-NC) |
| `MOTION25D_CACHE_DIR` | `~/.cache/motion25d` | Directory for SHA-256 cached layers |
| `MOTION25D_FONT` | System CJK/Sans font | Custom `.ttf`/`.ttc` font path for `--bg-text` |
| `MOTION25D_REALESRGAN_BIN` | Auto-detected from `PATH` | Optional `realesrgan-ncnn-vulkan` binary for 2x pre-upscale |
| `MOTION25D_REALESRGAN_MODELS` | `<bin_dir>/models` | Optional Real-ESRGAN models directory |
| `MOTION25D_V2_CPU` | `0` | Set to `1` to force CPU compositing instead of MPS |

## Model Licenses

This repository contains code only (MIT License). Third-party models are downloaded automatically at runtime under their respective licenses:

- **Depth Anything V2 Small (default):** Apache-2.0
- **Depth Anything V2 Large (optional via env var):** CC-BY-NC-4.0 (non-commercial use only)
- **BiRefNet (`rembg`):** MIT
- **LaMa (`simple-lama-inpainting`):** Apache-2.0

---

## 한국어 요약

정지 사진 1장을 로컬에서 **전경 누끼(BiRefNet) + 배경 복원(LaMa) + 깊이 추정(Depth Anything V2) + 3D 멀티레이어 카메라 합성**으로 입체 2.5D 영상(MP4)으로 바꿔주는 도구입니다. Apple Silicon(MPS) 가속과 SHA-256 레이어 캐싱을 지원하며, 기본 깊이 모델은 상업적 사용이 가능한 Apache-2.0(`Depth-Anything-V2-Small`)으로 설정되어 있습니다.

## License

MIT License — see [LICENSE](LICENSE).
