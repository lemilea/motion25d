"""Local Multi-Layer 2.5D Parallax & Depth Compositor (Apple Silicon MPS + CPU).

Turns a single still image into a 2.5D parallax video using multi-plane separation:
  1. Optional Real-ESRGAN 2x pre-upscale for sub-2K sources
  2. BiRefNet foreground matting (rembg ONNX CPU)
  3. LaMa background clean-plate inpainting (CPU, feathered only onto dilated mask)
  4. Depth Anything V2 on Apple Silicon MPS (defaults to Apache-2.0 Small; Large optional)
  5. 3D multi-plane camera compositor with Z-mid ink mist, editorial typography, bokeh,
     bottom-edge subject grounding, rack-focus DOF, damped impact micro-shake, and
     layouts (`standard`, `contain`, `magazine_cutout`, `vertical_popout`).

Results are SHA-256 cached in `~/.cache/motion25d` (override via `MOTION25D_CACHE_DIR`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG = os.environ.get("MOTION25D_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = os.environ.get("MOTION25D_FFPROBE") or shutil.which("ffprobe") or "ffprobe"
V2_PYTHON = os.environ.get("MOTION25D_PYTHON", sys.executable)
LAYER_CACHE_DIR = Path(os.environ.get("MOTION25D_CACHE_DIR", str(Path.home() / ".cache" / "motion25d")))
_REALESRGAN_ENV = os.environ.get("MOTION25D_REALESRGAN_BIN") or shutil.which("realesrgan-ncnn-vulkan") or ""
REALESRGAN_BIN = Path(_REALESRGAN_ENV) if _REALESRGAN_ENV else None
REALESRGAN_MODELS = (
    Path(os.environ["MOTION25D_REALESRGAN_MODELS"])
    if os.environ.get("MOTION25D_REALESRGAN_MODELS")
    else (REALESRGAN_BIN.parent / "models" if REALESRGAN_BIN else None)
)
DEPTH_MODEL_ID = os.environ.get("MOTION25D_DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Small-hf")
DEPTH_SMALL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
FONT_CUSTOM = os.environ.get("MOTION25D_FONT", "")
FONT_SYSTEM_CANDIDATES = (
    ("/System/Library/Fonts/AppleSDGothicNeo.ttc", 6),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
)

PRESETS = (
    "dolly_in",
    "dolly_out",
    "orbit_right",
    "orbit_left",
    "float_25d",
    "dramatic_push",
    "rail_dolly_in",
    "scroll_pan_right",
    "scroll_pan_left",
    "rack_focus_reveal",
    "whip_push",
    "tension_breathe",
)
ATMOSPHERES = ("none", "ink_dust", "ink_mist", "ink_rain", "rain", "warm_bokeh")
LAYOUTS = ("standard", "contain", "magazine_cutout", "vertical_popout")

_DEPTH_CACHE: dict[str, tuple[Any, Any, str]] = {}
_REMBG_SESS: Any = None
_LAMA_MODEL: Any = None


def has_v2_deps() -> bool:
    """Return True if the current interpreter has rembg, simple-lama-inpainting, torch, and transformers."""
    try:
        import rembg  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
        from simple_lama_inpainting import SimpleLama  # noqa: F401
        return True
    except Exception:
        return False


def _even(v: int) -> int:
    return max(2, (int(v) // 2) * 2)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def _fit_cover(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    sh, sw = rgb.shape[:2]
    scale = max(w / sw, h / sh)
    nw, nh = max(w, int(round(sw * scale))), max(h, int(round(sh * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    x0 = (nw - w) // 2
    y0 = (nh - h) // 2
    return resized[y0 : y0 + h, x0 : x0 + w]


def _desaturate_ink_wash(rgb: np.ndarray, sat: float = 0.14) -> np.ndarray:
    """Lock an RGB frame to low-saturation sumi-e ink-wash / hanji paper tones."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None]
    out = gray * (1.0 - sat) + rgb.astype(np.float32) * sat
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_hanji_paper_canvas(
    w: int,
    h: int,
    base_rgb: tuple[int, int, int] = (234, 229, 217),
    seed: int = 20261127,
) -> np.ndarray:
    """Generate warm #EAE5D9 hanji paper canvas with +/-3 fiber texture and <=4.5% edge shading."""
    rng = np.random.default_rng(seed)
    grain = rng.uniform(-2.0, 2.0, (h, w, 1)).astype(np.float32)
    h_fibers = rng.uniform(-1.2, 1.2, (h, max(4, w // 16), 1)).astype(np.float32)
    h_fibers = cv2.resize(h_fibers, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = (xx ** 2 + yy ** 2) * 0.5
    edge_shade = 1.0 - 0.040 * np.clip((r2 - 0.35) / 0.65, 0.0, 1.0)
    base = np.array(base_rgb, dtype=np.float32).reshape(1, 1, 3)
    arr = base * edge_shade[..., None] + grain + h_fibers
    return np.clip(arr, 0, 255).astype(np.uint8)


def _blurred_backdrop(rgb: np.ndarray, w: int, h: int, darken: float = 0.72) -> np.ndarray:
    bg = _fit_cover(rgb, w, h)
    bg = cv2.GaussianBlur(bg, (0, 0), 28.0)
    return np.clip(bg.astype(np.float32) * darken, 0, 255).astype(np.uint8)


def _upscale_2x(img_path: Path, src_rgb: np.ndarray, min_long_side: int) -> tuple[np.ndarray, bool]:
    sh, sw = src_rgb.shape[:2]
    if max(sw, sh) >= min_long_side or REALESRGAN_BIN is None or not REALESRGAN_BIN.is_file():
        return src_rgb, False
    try:
        with tempfile.TemporaryDirectory() as td:
            in_tmp = Path(td) / "in.png"
            out_tmp = Path(td) / "out.png"
            Image.fromarray(src_rgb).save(in_tmp, "PNG")
            cmd = [
                str(REALESRGAN_BIN),
                "-i", str(in_tmp),
                "-o", str(out_tmp),
                "-n", "realesr-animevideov3",
                "-s", "2",
            ]
            if REALESRGAN_MODELS is not None and REALESRGAN_MODELS.is_dir():
                cmd += ["-m", str(REALESRGAN_MODELS)]
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
            if out_tmp.is_file() and out_tmp.stat().st_size > 0:
                return np.array(Image.open(out_tmp).convert("RGB")), True
    except Exception as exc:
        print(f"[motion25d_v2] Real-ESRGAN skipped: {exc}", file=sys.stderr, flush=True)
    return src_rgb, False


def _heuristic_depth(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    vert = 0.52 * (ys ** 1.15)
    center = 0.28 * np.exp(-((xs / 0.65) ** 2 + ((ys - 0.56) / 0.45) ** 2))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), max(5.0, min(w, h) * 0.03))
    if edge.max() > 1e-6:
        edge /= edge.max()
    depth = cv2.GaussianBlur(vert + center + 0.22 * edge, (0, 0), max(7.0, min(w, h) * 0.028))
    lo, hi = float(np.percentile(depth, 2)), float(np.percentile(depth, 98))
    if hi - lo < 1e-5:
        return np.full((h, w), 0.5, dtype=np.float32)
    return np.clip((depth - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _estimate_depth(rgb: np.ndarray) -> tuple[np.ndarray, str]:
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    h, w = rgb.shape[:2]
    for model_id in (DEPTH_MODEL_ID, DEPTH_SMALL_ID):
        try:
            if model_id not in _DEPTH_CACHE:
                proc = AutoImageProcessor.from_pretrained(model_id)
                model = AutoModelForDepthEstimation.from_pretrained(model_id)
                dev = "mps" if torch.backends.mps.is_available() else "cpu"
                try:
                    model = model.to(dev).eval()
                except Exception:
                    dev = "cpu"
                    model = model.to(dev).eval()
                _DEPTH_CACHE[model_id] = (proc, model, dev)
            proc, model, dev = _DEPTH_CACHE[model_id]

            pil_img = Image.fromarray(rgb)
            max_side = 770 if "Large" in model_id else 518
            iw, ih = pil_img.size
            if max(iw, ih) > max_side:
                sc = max_side / max(iw, ih)
                pil_img = pil_img.resize((max(28, int(iw * sc)), max(28, int(ih * sc))), Image.Resampling.BILINEAR)

            inputs = proc(images=pil_img, return_tensors="pt").to(dev)
            with torch.inference_mode():
                pred = model(**inputs).predicted_depth
                if dev == "mps":
                    torch.mps.synchronize()
            arr = pred.squeeze().detach().cpu().numpy().astype(np.float32)
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_CUBIC)
            lo, hi = float(np.percentile(arr, 1.5)), float(np.percentile(arr, 98.5))
            if hi - lo < 1e-5:
                return _heuristic_depth(rgb), "heuristic_flat"
            norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
            # Edge-preserving smoothing keeps character/pillar silhouettes crisp.
            norm = cv2.bilateralFilter(norm, d=7, sigmaColor=0.14, sigmaSpace=7)
            if float(norm.std()) < 0.09:
                norm = np.clip(0.65 * norm + 0.35 * _heuristic_depth(rgb), 0.0, 1.0).astype(np.float32)
            tag = ("dav2_large_" if "Large" in model_id else "dav2_small_") + dev
            return norm, tag
        except Exception as exc:
            print(f"[motion25d_v2] depth model {model_id} fallback: {exc}", file=sys.stderr, flush=True)
    return _heuristic_depth(rgb), "heuristic"


def _birefnet_mask(rgb: np.ndarray) -> np.ndarray:
    global _REMBG_SESS
    import rembg

    if _REMBG_SESS is None:
        _REMBG_SESS = rembg.new_session("birefnet-general", providers=["CPUExecutionProvider"])
    mask_pil = rembg.remove(Image.fromarray(rgb), session=_REMBG_SESS, only_mask=True)
    alpha = np.array(mask_pil, dtype=np.float32) / 255.0
    if alpha.ndim == 3:
        alpha = alpha[..., 0]
    if alpha.shape[:2] != rgb.shape[:2]:
        alpha = cv2.resize(alpha, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Remove tiny isolated specks (< 0.2% area) while preserving valid multi-part props.
    bin_m = (alpha > 0.45).astype(np.uint8)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    min_area = max(64, int(rgb.shape[0] * rgb.shape[1] * 0.002))
    keep = np.zeros_like(bin_m, dtype=np.float32)
    for k in range(1, n_lbl):
        if stats[k, cv2.CC_STAT_AREA] >= min_area:
            keep[lbl == k] = 1.0
    if keep.sum() > 0:
        keep_soft = cv2.GaussianBlur(keep, (5, 5), 0)
        alpha = np.minimum(alpha, np.clip(keep_soft * 1.25, 0.0, 1.0))
    return np.clip(cv2.GaussianBlur(alpha, (3, 3), 0.7), 0.0, 1.0).astype(np.float32)


def _lama_inpaint(rgb: np.ndarray, mask_bin: np.ndarray, monochrome_ink: bool) -> np.ndarray:
    global _LAMA_MODEL
    import torch
    from simple_lama_inpainting import SimpleLama

    h, w = rgb.shape[:2]
    if float(mask_bin.mean()) < 1e-4:
        return rgb.copy()
    if _LAMA_MODEL is None:
        _LAMA_MODEL = SimpleLama(device=torch.device("cpu"))

    k = max(11, int(min(w, h) * 0.016) | 1)
    dil = cv2.dilate((mask_bin > 0.45).astype(np.uint8) * 255, np.ones((k, k), np.uint8), iterations=1)

    scale = min(1.0, 1024.0 / max(w, h))
    lw = max(64, (int(round(w * scale)) // 8) * 8)
    lh = max(64, (int(round(h * scale)) // 8) * 8)
    im_s = Image.fromarray(rgb).resize((lw, lh), Image.Resampling.LANCZOS)
    m_s = cv2.resize(dil, (lw, lh), interpolation=cv2.INTER_NEAREST)
    inpainted_s = np.array(_LAMA_MODEL(im_s, Image.fromarray(m_s)).convert("RGB"))
    inpainted = cv2.resize(inpainted_s, (w, h), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)

    if monochrome_ink:
        gray_src = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        paper_px = rgb[(dil == 0) & (gray_src > 205)]
        paper_rgb = np.median(paper_px, axis=0) if len(paper_px) > 100 else np.array([238.0, 234.0, 224.0], dtype=np.float32)
        paper_lum = float(0.299 * paper_rgb[0] + 0.587 * paper_rgb[1] + 0.114 * paper_rgb[2])
        tint = paper_rgb.astype(np.float32) / max(32.0, paper_lum)
        inp_lum = 0.299 * inpainted[..., 0] + 0.587 * inpainted[..., 1] + 0.114 * inpainted[..., 2]
        inpainted = np.clip(inp_lum[..., None] * tint[None, None, :], 0.0, 255.0)

    # Feather ONLY the inpainted area back onto the crisp 2K original image.
    fk = max(9, int(min(w, h) * 0.012) | 1)
    blend = cv2.GaussianBlur((dil > 0).astype(np.float32), (fk, fk), 0)[..., None]
    out = rgb.astype(np.float32) * (1.0 - blend) + inpainted * blend
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _extract_near_framing(rgb: np.ndarray, depth: np.ndarray, hero_mask: np.ndarray) -> np.ndarray | None:
    """Detect optional close framing props (pillars/eaves) distinct from the hero cutout."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = max(15, int(min(w, h) * 0.02) | 1)
    hero_dil = cv2.dilate((hero_mask > 0.35).astype(np.uint8), np.ones((k, k), np.uint8), iterations=1)
    thr = max(0.74, float(np.percentile(depth, 87)))
    cand = ((depth >= thr) & (hero_dil == 0) & (gray < 205)).astype(np.uint8)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    min_area = int(h * w * 0.02)
    near = np.zeros((h, w), dtype=np.float32)
    for idx in range(1, n_lbl):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            near[lbl == idx] = 1.0
    if float(near.mean()) < 0.025 or float(near.mean()) > 0.32:
        return None
    fk = max(7, int(min(w, h) * 0.008) | 1)
    return cv2.GaussianBlur(near, (fk, fk), 0).astype(np.float32)


def decompose_layers(
    input_path: str | Path,
    *,
    target_w: int,
    target_h: int,
    layout: str = "standard",
    upscale: bool = True,
    monochrome_ink: bool = False,
) -> dict[str, Any]:
    """Decompose an image into cached multi-plane assets (base, bg_clean, fg_alpha, near_alpha, depth)."""
    in_path = Path(input_path).resolve()
    src_rgb = np.array(Image.open(in_path).convert("RGB"))
    sh, sw = src_rgb.shape[:2]
    src_ar = sw / max(1, sh)
    out_ar = target_w / max(1, target_h)

    # Full-aspect decomposition enables instant cache sharing across 16:9 drama & 9:16 popout shorts.
    crop_for_standard = layout == "standard" and abs(src_ar - out_ar) > 0.25
    if crop_for_standard:
        mode_tag = f"cover_{_even(int(target_w * 1.22))}x{_even(int(target_h * 1.22))}"
    else:
        mode_tag = "full"
    mono_tag = "mono" if monochrome_ink else "rgb"
    up_tag = "up" if upscale else "raw"
    sha = _sha256_file(in_path)
    cdir = LAYER_CACHE_DIR / f"{sha}_{mode_tag}_{mono_tag}_{up_tag}"
    meta_p = cdir / "meta.json"

    if meta_p.is_file() and (cdir / "base.png").is_file() and (cdir / "bg_clean.png").is_file() and (cdir / "depth.npy").is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        base_cached = np.array(Image.open(cdir / "base.png").convert("RGB"))
        bg_cached = np.array(Image.open(cdir / "bg_clean.png").convert("RGB"))
        if monochrome_ink:
            base_cached = _desaturate_ink_wash(base_cached, 0.14)
            bg_cached = _desaturate_ink_wash(bg_cached, 0.14)
        out = {
            "meta": meta,
            "base_rgb": base_cached,
            "bg_clean": bg_cached,
            "depth": np.load(cdir / "depth.npy").astype(np.float32),
            "fg_alpha": np.array(Image.open(cdir / "fg_alpha.png").convert("L"), dtype=np.float32) / 255.0 if (cdir / "fg_alpha.png").is_file() else None,
            "near_alpha": np.array(Image.open(cdir / "near_alpha.png").convert("L"), dtype=np.float32) / 255.0 if (cdir / "near_alpha.png").is_file() else None,
            "cache_hit": True,
        }
        return out

    cdir.mkdir(parents=True, exist_ok=True)
    min_long = max(int(max(target_w, target_h) * 1.15), 1440)
    work_src, upscaled = _upscale_2x(in_path, src_rgb, min_long) if upscale else (src_rgb, False)

    if crop_for_standard:
        ww, wh = _even(int(round(target_w * 1.22))), _even(int(round(target_h * 1.22)))
        work_rgb = _fit_cover(work_src, ww, wh)
    else:
        # Preserve entire frame at >= 1.22x typical stage resolution (capped cleanly at 2560px long side).
        desired_long = min(2560, max(max(work_src.shape[:2]), int(round(max(target_w, target_h) * 1.22))))
        uh, uw = work_src.shape[:2]
        if max(uw, uh) != desired_long:
            sc = desired_long / max(uw, uh)
            ww, wh = _even(int(round(uw * sc))), _even(int(round(uh * sc)))
            work_rgb = cv2.resize(work_src, (ww, wh), interpolation=cv2.INTER_LANCZOS4)
        else:
            ww, wh = _even(uw), _even(uh)
            work_rgb = work_src[:wh, :ww]

    if monochrome_ink:
        work_rgb = _desaturate_ink_wash(work_rgb, 0.14)

    depth, depth_backend = _estimate_depth(work_rgb)
    raw_fg = _birefnet_mask(work_rgb)
    fg_ratio = float((raw_fg > 0.5).mean())

    fg_alpha: np.ndarray | None = None
    near_alpha: np.ndarray | None = None
    if 0.04 <= fg_ratio <= 0.72:
        layer_mode = "subject"
        fg_alpha = raw_fg
        bg_clean = _lama_inpaint(work_rgb, fg_alpha, monochrome_ink=monochrome_ink)
        near_alpha = _extract_near_framing(work_rgb, depth, fg_alpha)
    else:
        layer_mode = "strata"
        # Soft 3-strata depth decomposition for landscapes, footprints, or top-down ink objects.
        mid_alpha = np.clip((depth - 0.38) / 0.18, 0.0, 1.0).astype(np.float32)
        near_alpha = np.clip((depth - 0.66) / 0.16, 0.0, 1.0).astype(np.float32)
        inpaint_mask = near_alpha if float((mid_alpha > 0.5).mean()) > 0.62 else mid_alpha
        bg_clean = _lama_inpaint(work_rgb, inpaint_mask, monochrome_ink=monochrome_ink)
        fg_alpha = mid_alpha

    Image.fromarray(work_rgb).save(cdir / "base.png", "PNG")
    Image.fromarray(bg_clean).save(cdir / "bg_clean.png", "PNG")
    np.save(cdir / "depth.npy", depth.astype(np.float16))
    if fg_alpha is not None:
        Image.fromarray(np.clip(fg_alpha * 255.0, 0, 255).astype(np.uint8)).save(cdir / "fg_alpha.png", "PNG")
    if near_alpha is not None:
        Image.fromarray(np.clip(near_alpha * 255.0, 0, 255).astype(np.uint8)).save(cdir / "near_alpha.png", "PNG")

    meta = {
        "sha256": sha,
        "work_w": int(work_rgb.shape[1]),
        "work_h": int(work_rgb.shape[0]),
        "upscaled": upscaled,
        "layer_mode": layer_mode,
        "fg_ratio": round(fg_ratio, 4),
        "has_near_plane": near_alpha is not None,
        "depth_backend": depth_backend,
        "monochrome_ink": monochrome_ink,
    }
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {
        "meta": meta,
        "base_rgb": work_rgb,
        "bg_clean": bg_clean,
        "depth": depth,
        "fg_alpha": fg_alpha,
        "near_alpha": near_alpha,
        "cache_hit": False,
    }


def _make_mist_tile(size: int = 512, seed: int = 42, warm_ink: bool = True) -> np.ndarray:
    """Create a seamless multi-octave sumi-e ink-mist noise tile in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    for freq, amp in ((4, 0.50), (8, 0.28), (16, 0.14), (32, 0.08)):
        grid = rng.uniform(0.0, 1.0, (freq, freq)).astype(np.float32)
        tiled = np.tile(grid, (3, 3))
        up = cv2.resize(tiled, (size * 3, size * 3), interpolation=cv2.INTER_CUBIC)
        acc += amp * up[size : 2 * size, size : 2 * size]
    acc = np.clip((acc - 0.36) / 0.56, 0.0, 1.0)
    return (acc ** 1.35).astype(np.float32)


def _sample_paper_rgb(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    px = rgb[gray > 205]
    if len(px) > 100:
        return np.median(px, axis=0).astype(np.uint8)
    return np.array([236, 231, 220], dtype=np.uint8)


def _load_ko_font(size: int) -> ImageFont.FreeTypeFont:
    candidates: list[tuple[str, int]] = []
    if FONT_CUSTOM:
        candidates.append((FONT_CUSTOM, 0))
    candidates.extend(FONT_SYSTEM_CANDIDATES)
    for path, idx in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass
    return ImageFont.load_default()


def _render_bg_text_layer(text: str, w: int, h: int, top_band_h: int, *, center_y: int | None = None) -> np.ndarray | None:
    txt = " ".join(str(text or "").split()).strip()
    if not txt:
        return None
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    max_w = int(w * 0.88)
    max_h = max(56, top_band_h - 44) if center_y is not None else h
    font_sz = max(64, int(w * 0.175))
    f = _load_ko_font(font_sz)
    stroke_w = max(2, font_sz // 28)
    while font_sz > 48:
        bb = d.textbbox((0, 0), txt, font=f, stroke_width=stroke_w)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        if bw <= max_w and (center_y is None or bh + 10 <= max_h):
            break
        font_sz -= 6
        f = _load_ko_font(font_sz)
        stroke_w = max(2, font_sz // 28)
    bb = d.textbbox((0, 0), txt, font=f, stroke_width=stroke_w)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    x = (w - tw) * 0.5 - bb[0]
    if center_y is not None:
        raw_y = center_y - (bb[1] + th * 0.5)
        max_y = max(16 - bb[1], top_band_h - 22 - bb[3] - 6)
        y = max(16 - bb[1], min(raw_y, max_y))
    else:
        y = max(16, int(top_band_h * 0.56) - int(font_sz * 0.55))
    d.text((x + 4, y + 6), txt, font=f, fill=(14, 12, 22, 175))
    d.text((x, y), txt, font=f, fill=(255, 240, 194, 232), stroke_width=stroke_w, stroke_fill=(30, 24, 42, 210))
    return np.array(img, dtype=np.uint8)


def _init_particles(kind: str, w: int, h: int, seed: int) -> list[dict[str, float]]:
    if kind in ("none",):
        return []
    rng = np.random.default_rng(seed)
    items: list[dict[str, float]] = []
    if kind in ("ink_dust", "ink_mist"):
        count = 42 if kind == "ink_mist" else 34
        for _ in range(count):
            items.append({
                "x": float(rng.uniform(0, w)),
                "y": float(rng.uniform(0, h)),
                "vx": float(rng.uniform(8.0, 26.0)),
                "vy": float(rng.uniform(-24.0, -7.0)),
                "r": float(rng.uniform(1.6, 4.4)),
                "alpha": float(rng.uniform(0.12, 0.30)),
                "phase": float(rng.uniform(0, 2 * math.pi)),
                "tone": float(rng.uniform(18, 62)),
            })
    elif kind in ("rain", "ink_rain"):
        for _ in range(68):
            items.append({
                "x": float(rng.uniform(0, w)),
                "y": float(rng.uniform(0, h)),
                "vx": float(rng.uniform(-55.0, -28.0)),
                "vy": float(rng.uniform(480.0, 760.0)),
                "len": float(rng.uniform(22.0, 52.0)),
                "alpha": float(rng.uniform(0.14, 0.32)),
                "phase": float(rng.uniform(0, 2 * math.pi)),
                "tier": float(rng.choice([0.65, 1.15])),
            })
    elif kind == "warm_bokeh":
        for _ in range(22):
            items.append({
                "x": float(rng.uniform(0, w)),
                "y": float(rng.uniform(0, h)),
                "vx": float(rng.uniform(-12.0, 12.0)),
                "vy": float(rng.uniform(-16.0, -5.0)),
                "r": float(rng.uniform(min(w, h) * 0.015, min(w, h) * 0.048)),
                "alpha": float(rng.uniform(0.06, 0.15)),
                "phase": float(rng.uniform(0, 2 * math.pi)),
            })
    return items


def _draw_particles(
    canvas: np.ndarray,
    kind: str,
    particles: list[dict[str, float]],
    t_sec: float,
    duration: float,
    seamless: bool,
    cam_dx: float,
    cam_dy: float,
) -> np.ndarray:
    """Fast ROI-only particle overlay on uint8 RGB frame (no full-frame float32 allocation)."""
    if not particles or kind == "none":
        return canvas
    h, w = canvas.shape[:2]
    out = canvas
    rain_layer = np.zeros((h, w), dtype=np.uint8) if kind in ("rain", "ink_rain") else None

    for p in particles:
        if seamless:
            cyc_x = round((p["vx"] * duration) / w) * w / max(duration, 0.1)
            cyc_y = round((p["vy"] * duration) / h) * h / max(duration, 0.1)
            x = (p["x"] + cyc_x * t_sec - cam_dx * 0.4) % w
            y = (p["y"] + cyc_y * t_sec - cam_dy * 0.4) % h
            pulse = 0.75 + 0.25 * math.sin(2 * math.pi * t_sec / max(duration, 0.1) + p["phase"])
        else:
            x = (p["x"] + p["vx"] * t_sec - cam_dx * 0.7) % w
            y = (p["y"] + p["vy"] * t_sec - cam_dy * 0.7) % h
            pulse = 0.75 + 0.25 * math.sin(t_sec * 1.9 + p["phase"])
        a = p["alpha"] * pulse

        if kind in ("ink_dust", "ink_mist"):
            r = max(1, int(round(p["r"])))
            ix, iy = int(x), int(y)
            x0, x1 = max(0, ix - r - 1), min(w, ix + r + 2)
            y0, y1 = max(0, iy - r - 1), min(h, iy + r + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            m = (np.clip(1.0 - np.sqrt((xx - ix) ** 2 + (yy - iy) ** 2) / (r + 0.6), 0.0, 1.0)[..., None] * a).astype(np.float32)
            roi = out[y0:y1, x0:x1].astype(np.float32)
            out[y0:y1, x0:x1] = np.clip(roi * (1.0 - m) + p["tone"] * m, 0, 255).astype(np.uint8)
        elif rain_layer is not None:
            tier = p.get("tier", 1.0)
            x1_pt, y1_pt = int(x), int(y)
            x2_pt = int(x - p["len"] * tier * 0.13)
            y2_pt = int(y + p["len"] * tier)
            val = int(max(12, min(255, a * 255 * tier)))
            cv2.line(rain_layer, (x1_pt, y1_pt), (x2_pt, y2_pt), val, 1, cv2.LINE_AA)
        elif kind == "warm_bokeh":
            r = max(4, int(round(p["r"])))
            ix, iy = int(x), int(y)
            x0, x1 = max(0, ix - r - 1), min(w, ix + r + 2)
            y0, y1 = max(0, iy - r - 1), min(h, iy + r + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            m = (np.clip(1.0 - ((xx - ix) ** 2 + (yy - iy) ** 2) / (r * r), 0.0, 1.0)[..., None] * a).astype(np.float32)
            warm = np.array([255.0, 214.0, 145.0], dtype=np.float32)
            roi = out[y0:y1, x0:x1].astype(np.float32)
            out[y0:y1, x0:x1] = np.clip(roi * (1.0 - m) + warm * m, 0, 255).astype(np.uint8)

    if rain_layer is not None:
        ys, xs = np.nonzero(rain_layer)
        if len(ys) > 0:
            rm = (rain_layer[ys, xs].astype(np.float32) / 255.0)[:, None]
            rain_col = np.array([58.0, 56.0, 52.0], dtype=np.float32) if kind == "ink_rain" else np.array([224.0, 232.0, 244.0], dtype=np.float32)
            px = out[ys, xs].astype(np.float32)
            out[ys, xs] = np.clip(px * (1.0 - rm) + rain_col * rm, 0, 255).astype(np.uint8)

    return out


def _camera_v2(
    preset: str,
    i: int,
    n_frames: int,
    fps: int,
    strength: float,
    shift_px: float,
    seamless: bool,
    impact_at: float | None,
) -> tuple[float, float, float, float, float, float, float]:
    """Return (zoom, dx, dy, blur_bg_scale, blur_fg_scale, shake_x, shake_y)."""
    t_sec = i / max(1, fps)
    if seamless:
        th = 2.0 * math.pi * i / max(1, n_frames)
        wave = 0.5 * (1.0 - math.cos(th))
        s1 = math.sin(th)
        s2 = math.sin(2.0 * th)
        if preset in ("orbit_right", "orbit_left", "scroll_pan_right", "scroll_pan_left"):
            sgn = 1.0 if preset.endswith("right") else -1.0
            return 1.035 + strength * 0.45 * wave, sgn * shift_px * s1, 0.0, 1.0, 0.0, 0.0, 0.0
        if preset in ("dolly_in", "dolly_out", "dramatic_push", "rail_dolly_in", "whip_push"):
            return 1.03 + strength * wave, 0.0, -shift_px * 0.14 * wave, 1.0, 0.0, 0.0, 0.0
        return 1.035 + strength * 0.55 * wave, shift_px * 0.80 * s1, shift_px * 0.25 * s2, 1.0, 0.0, 0.0, 0.0

    u = i / max(1, n_frames - 1)
    ease = u * u * (3.0 - 2.0 * u)
    quint = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))

    zoom, dx, dy, blur_bg, blur_fg = 1.03, 0.0, 0.0, 1.0, 0.0
    if preset == "dolly_in":
        zoom, dy = 1.02 + strength * ease, -shift_px * 0.16 * ease
    elif preset == "dolly_out":
        inv = 1.0 - ease
        zoom, dy = 1.02 + strength * inv, -shift_px * 0.16 * inv
    elif preset == "rail_dolly_in":
        zoom, dx, dy = 1.02 + strength * 1.15 * quint, shift_px * 0.28 * math.sin(math.pi * quint), -shift_px * 0.15 * quint
    elif preset == "orbit_right":
        c = (ease - 0.5) * 2.0
        zoom, dx = 1.035 + strength * 0.35 * math.sin(math.pi * u), shift_px * c
    elif preset == "orbit_left":
        c = (ease - 0.5) * 2.0
        zoom, dx = 1.035 + strength * 0.35 * math.sin(math.pi * u), -shift_px * c
    elif preset == "scroll_pan_right":
        c = (quint - 0.5) * 2.0
        zoom, dx = 1.035 + strength * 0.25 * math.sin(math.pi * u), shift_px * 1.25 * c
    elif preset == "scroll_pan_left":
        c = (quint - 0.5) * 2.0
        zoom, dx = 1.035 + strength * 0.25 * math.sin(math.pi * u), -shift_px * 1.25 * c
    elif preset == "dramatic_push":
        push = u ** 0.72
        zoom, dx, dy = 1.02 + strength * 1.35 * push, shift_px * 0.35 * math.sin(math.pi * u), -shift_px * 0.18 * push
    elif preset == "whip_push":
        snap = 1.0 - (1.0 - min(1.0, u / 0.34)) ** 3
        creep = 0.82 * snap + 0.18 * u
        zoom, dx, dy = 1.02 + strength * 1.45 * creep, shift_px * 0.45 * snap, -shift_px * 0.15 * creep
    elif preset == "rack_focus_reveal":
        zoom, dx = 1.03 + strength * 0.85 * quint, shift_px * 0.65 * (quint - 0.5) * 2.0
        p = min(1.0, u / 0.48)
        blur_bg = 0.2 + 0.8 * p
        blur_fg = max(0.0, 1.0 - p)
    elif preset == "tension_breathe":
        zoom = 1.03 + strength * 0.45 * ease + 0.005 * math.sin(2.0 * math.pi * u * 1.5)
        dx = shift_px * 0.65 * math.sin(math.pi * u - 0.5 * math.pi)
        dy = shift_px * 0.12 * math.sin(2.0 * math.pi * u)
    else:  # float_25d
        zoom = 1.03 + strength * 0.55 * (0.5 - 0.5 * math.cos(2.0 * math.pi * u))
        dx = shift_px * 0.85 * math.sin(2.0 * math.pi * u)
        dy = shift_px * 0.28 * math.sin(2.0 * math.pi * u + 1.1)

    sx_sh, sy_sh = 0.0, 0.0
    if impact_at is not None and 0.0 <= t_sec - impact_at <= 0.28:
        dt = t_sec - impact_at
        amp = 7.0 * math.exp(-14.0 * dt)
        sx_sh = amp * math.sin(dt * 95.0)
        sy_sh = amp * 0.65 * math.cos(dt * 115.0)

    return zoom, dx, dy, blur_bg, blur_fg, sx_sh, sy_sh


def _warp_plane(
    img: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    cx: float,
    cy: float,
    zoom: float,
    dx: float,
    dy: float,
    depth_w: np.ndarray | None = None,
    depth_shift: float = 0.0,
    border_mode: int = cv2.BORDER_REFLECT_101,
) -> np.ndarray:
    if depth_w is not None and abs(depth_shift) > 0.01:
        mx = cx + (grid_x - cx) / zoom - dx - depth_shift * depth_w
        my = cy + (grid_y - cy) / zoom - dy
    else:
        mx = cx + (grid_x - cx) / zoom - dx
        my = cy + (grid_y - cy) / zoom - dy
    return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), interpolation=cv2.INTER_LINEAR, borderMode=border_mode)


def _scroll_mist_overlay(
    mist_tile: np.ndarray,
    w: int,
    h: int,
    t_sec: float,
    cam_dx: float,
    duration: float,
    seamless: bool,
    tint_rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mist_rgb uint8, mist_alpha float32 [H,W,1]) scrolled seamlessly."""
    th, tw = mist_tile.shape[:2]
    speed_x = (tw / max(duration, 0.5)) if seamless else 26.0
    ox = int((t_sec * speed_x - cam_dx * 0.65) % tw)
    oy = int((t_sec * (th / max(duration, 0.5) if seamless else 6.0)) % th)
    rolled = np.roll(np.roll(mist_tile, ox, axis=1), oy, axis=0)
    m = cv2.resize(rolled, (w, h), interpolation=cv2.INTER_LINEAR)
    ys = np.linspace(0.15, 1.0, h, dtype=np.float32)[:, None]
    alpha = np.clip(m * 0.24 * (0.45 + 0.55 * ys), 0.0, 0.26)[..., None]
    return np.broadcast_to(tint_rgb.astype(np.float32), (h, w, 3)), alpha


def _open_ffmpeg_writer(output: Path, w: int, h: int, fps: int, use_hw: bool) -> subprocess.Popen:
    codec_args = (
        ["-c:v", "h264_videotoolbox", "-b:v", "10M"]
        if use_hw
        else ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
    )
    cmd = [
        FFMPEG, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        *codec_args,
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _build_plane_views(
    layers: dict[str, Any],
    vw: int,
    vh: int,
    mode: str,
    dof: float,
) -> dict[str, Any]:
    """Map cached decomposition onto a working viewport canvas (vw x vh) with overscan safety."""
    base_src = layers["base_rgb"]
    bg_src = layers["bg_clean"]
    depth_src = layers["depth"]
    fg_src = layers["fg_alpha"]
    near_src = layers["near_alpha"]

    if mode == "cover":
        bg_v = _fit_cover(bg_src, vw, vh)
        base_v = _fit_cover(base_src, vw, vh)
        sh, sw = base_src.shape[:2]
        sc = max(vw / sw, vh / sh)
        nw, nh = max(vw, int(round(sw * sc))), max(vh, int(round(sh * sc)))
        x0, y0 = (nw - vw) // 2, (nh - vh) // 2
        depth_v = cv2.resize(depth_src, (nw, nh), interpolation=cv2.INTER_LINEAR)[y0 : y0 + vh, x0 : x0 + vw]
        fg_v = cv2.resize(fg_src, (nw, nh), interpolation=cv2.INTER_LINEAR)[y0 : y0 + vh, x0 : x0 + vw] if fg_src is not None else None
        near_v = cv2.resize(near_src, (nw, nh), interpolation=cv2.INTER_LINEAR)[y0 : y0 + vh, x0 : x0 + vw] if near_src is not None else None
    else:
        bg_v = cv2.resize(bg_src, (vw, vh), interpolation=cv2.INTER_LANCZOS4)
        base_v = cv2.resize(base_src, (vw, vh), interpolation=cv2.INTER_LANCZOS4)
        depth_v = cv2.resize(depth_src, (vw, vh), interpolation=cv2.INTER_LINEAR)
        fg_v = cv2.resize(fg_src, (vw, vh), interpolation=cv2.INTER_LINEAR) if fg_src is not None else None
        near_v = cv2.resize(near_src, (vw, vh), interpolation=cv2.INTER_LINEAR) if near_src is not None else None

    k_bg = max(5, int(min(vw, vh) * 0.018 * max(0.2, dof * 3.0)) | 1)
    bg_blur = cv2.GaussianBlur(bg_v, (k_bg, k_bg), 0) if dof > 0.02 else bg_v
    fg_soft = cv2.GaussianBlur(base_v, (5, 5), 1.4)
    fg_shadow = cv2.GaussianBlur(fg_v, (21, 21), 0) if fg_v is not None else None

    # Bottom-edge anchor damping prevents waist-up portraits from floating awkwardly at the bottom.
    bottom_anchored = bool(fg_v is not None and layers["meta"]["layer_mode"] == "subject" and fg_v[-4:, :].mean() > 0.12)
    return {
        "bg_sharp": bg_v,
        "bg_blur": bg_blur,
        "fg_rgb": base_v,
        "fg_soft": fg_soft,
        "fg_alpha": fg_v,
        "fg_shadow": fg_shadow,
        "near_alpha": near_v,
        "depth_w": (depth_v - 0.42).astype(np.float32),
        "bottom_anchored": bottom_anchored,
    }


def _composite_viewport(
    planes: dict[str, Any],
    gx: np.ndarray,
    gy: np.ndarray,
    zoom: float,
    dx: float,
    dy: float,
    blur_bg_scale: float,
    blur_fg_scale: float,
    dof: float,
    layer_mode: str,
    zmid_rgba: np.ndarray | None = None,
    mist_pair: tuple[np.ndarray, np.ndarray] | None = None,
    paper_edge_bg: np.ndarray | None = None,
    skip_hero: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Composite far clean plate + Z-mid + hero cutout (+ optional near framing plane).

    Returns (composite_rgb, hero_warped_rgb_or_None, hero_warped_alpha_or_None).
    """
    vh, vw = gx.shape[:2]
    cx, cy = vw * 0.5, vh * 0.5
    anchor_y = vh * 0.86 if planes["bottom_anchored"] else cy

    # 1. Far Background Clean Plate (moves 0.35x)
    bg_src = planes["bg_sharp"]
    if dof > 0.02 and blur_bg_scale > 0.05:
        b = min(1.0, blur_bg_scale * max(0.25, dof * 2.2))
        bg_mix = cv2.addWeighted(planes["bg_sharp"], 1.0 - b, planes["bg_blur"], b, 0.0)
    else:
        bg_mix = bg_src
    zoom_bg = 1.0 + 0.50 * (zoom - 1.0)
    bg_frame = _warp_plane(bg_mix, gx, gy, cx, cy, zoom_bg, dx * 0.35, dy * 0.30, planes["depth_w"], depth_shift=dx * 0.15)
    canvas = bg_frame.astype(np.float32)

    if paper_edge_bg is not None:
        # Feather top/bottom into vertical paper canvas (vertical_popout stage)
        canvas = canvas * paper_edge_bg[..., None]

    # 2. Z-Mid Layer (BEHIND Hero, IN FRONT of Background)
    if mist_pair is not None:
        m_rgb, m_alpha = mist_pair
        canvas = canvas * (1.0 - m_alpha) + m_rgb * m_alpha

    if zmid_rgba is not None:
        zoom_mid = 1.0 + 0.72 * (zoom - 1.0)
        zw = _warp_plane(zmid_rgba, gx, gy, cx, cy, zoom_mid, dx * 0.65, dy * 0.55, border_mode=cv2.BORDER_CONSTANT)
        za = (zw[..., 3:4].astype(np.float32)) / 255.0
        canvas = canvas * (1.0 - za) + zw[..., :3].astype(np.float32) * za

    # 3. Hero Foreground Layer (moves 1.25x for true separation, zero background stretch)
    hero_a_warped = None
    hero_rgb_warped = None
    fg_alpha = planes["fg_alpha"]
    if fg_alpha is not None:
        fg_src = planes["fg_rgb"] if blur_fg_scale <= 0.05 else cv2.addWeighted(planes["fg_rgb"], 1.0 - 0.65 * blur_fg_scale, planes["fg_soft"], 0.65 * blur_fg_scale, 0.0)
        zoom_fg = 1.0 + 1.15 * (zoom - 1.0)
        dy_fg = dy * (0.25 if planes["bottom_anchored"] else 1.20)
        fg_rgb_w = _warp_plane(fg_src, gx, gy, cx, anchor_y, zoom_fg, dx * 1.25, dy_fg, planes["depth_w"], depth_shift=dx * 0.12)
        fg_a_w = _warp_plane(fg_alpha, gx, gy, cx, anchor_y, zoom_fg, dx * 1.25, dy_fg, planes["depth_w"], depth_shift=dx * 0.12, border_mode=cv2.BORDER_CONSTANT)
        fg_a_w = np.clip(fg_a_w, 0.0, 1.0)
        hero_a_warped = fg_a_w
        hero_rgb_warped = fg_rgb_w

        if not skip_hero:
            if layer_mode == "subject":
                sh_dx = int(round(-dx * 0.16))
                sh_dy = int(round(max(2.0, vh * 0.005) - dy * 0.10))
                M = np.float32([[1, 0, sh_dx], [0, 1, sh_dy]])
                sh_mask = cv2.warpAffine(fg_a_w, M, (vw, vh), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                sh_blur = cv2.GaussianBlur(sh_mask, (19, 19), 0) * (1.0 - fg_a_w * 0.7) * 0.16
                canvas = canvas * (1.0 - sh_blur[..., None])

            fa3 = fg_a_w[..., None]
            canvas = canvas * (1.0 - fa3) + fg_rgb_w.astype(np.float32) * fa3

    # 4. Optional Near-Framing Plane (moves 1.60x for foreground pillars / eaves)
    near_alpha = planes["near_alpha"]
    if near_alpha is not None and layer_mode == "subject" and not skip_hero:
        zoom_nr = 1.0 + 1.35 * (zoom - 1.0)
        nr_rgb_w = _warp_plane(planes["fg_rgb"], gx, gy, cx, cy, zoom_nr, dx * 1.60, dy * 1.35)
        nr_a_w = _warp_plane(near_alpha, gx, gy, cx, cy, zoom_nr, dx * 1.60, dy * 1.35, border_mode=cv2.BORDER_CONSTANT)
        na3 = np.clip(nr_a_w, 0.0, 1.0)[..., None]
        canvas = canvas * (1.0 - na3) + nr_rgb_w.astype(np.float32) * na3

    return np.clip(canvas, 0, 255).astype(np.uint8), hero_rgb_warped, hero_a_warped


def render_25d_v2(
    input_path: str | Path,
    output_path: str | Path,
    *,
    duration: float = 4.0,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    preset: str = "orbit_right",
    strength: float = 0.055,
    shift_px: float = 42.0,
    dof: float = 0.28,
    atmosphere: str = "ink_mist",
    layout: str = "standard",
    bg_text: str = "",
    upscale: bool = True,
    monochrome_ink: bool = False,
    seamless: bool = False,
    impact_at: float | None = None,
    fade_in: float = 0.0,
    fade_out: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {PRESETS}")
    if atmosphere not in ATMOSPHERES:
        raise ValueError(f"unknown atmosphere {atmosphere!r}; choose from {ATMOSPHERES}")
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}; choose from {LAYOUTS}")

    in_path = Path(input_path).resolve()
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = _even(width), _even(height)
    n_frames = max(2, int(round(float(duration) * int(fps))))

    if not has_v2_deps():
        if Path(V2_PYTHON).resolve() == Path(sys.executable).resolve() or not Path(V2_PYTHON).is_file():
            raise ImportError(
                "Missing dependencies (rembg, simple-lama-inpainting, torch, transformers). "
                "Install them with `pip install -r requirements.txt` or set MOTION25D_PYTHON."
            )
        cmd = [
            V2_PYTHON, str(Path(__file__).resolve()),
            "--input", str(in_path), "--output", str(out_path),
            "--duration", f"{duration:.4f}", "--width", str(w), "--height", str(h), "--fps", str(fps),
            "--preset", preset, "--strength", str(strength), "--shift", str(shift_px), "--dof", str(dof),
            "--atmosphere", atmosphere, "--layout", layout, "--seed", str(seed),
            "--fade-in", str(fade_in), "--fade-out", str(fade_out),
        ]
        if bg_text:
            cmd += ["--bg-text", bg_text]
        if not upscale:
            cmd.append("--no-upscale")
        if monochrome_ink:
            cmd.append("--monochrome-ink")
        if seamless:
            cmd.append("--seamless")
        if impact_at is not None:
            cmd += ["--impact-at", str(impact_at)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        for ln in reversed(res.stdout.splitlines()):
            if ln.strip().startswith("{"):
                return json.loads(ln.strip())
        return {"output": str(out_path)}

    layers = decompose_layers(
        in_path,
        target_w=w,
        target_h=h,
        layout=layout,
        upscale=upscale,
        monochrome_ink=monochrome_ink,
    )
    meta = layers["meta"]
    layer_mode = meta["layer_mode"]

    # Determine viewport and compositing strategy for each layout
    paper_rgb = np.array([234, 229, 217], dtype=np.uint8) if (layout == "vertical_popout" or monochrome_ink) else np.array([232, 226, 214], dtype=np.uint8)
    mist_tile = _make_mist_tile(512, seed=seed + 7) if atmosphere in ("ink_mist", "ink_rain") else None
    mist_tint = np.array([62, 60, 56], dtype=np.uint8) if monochrome_ink else np.array([218, 224, 234], dtype=np.uint8)

    if layout == "vertical_popout":
        # 9:16 #EAE5D9 hanji scroll canvas + feathered 760px central 2.5D stage + bounded hero pop-out
        stage_w = w
        stage_h = 760
        stage_y0 = 340
        planes = _build_plane_views(layers, stage_w, stage_h, mode="cover", dof=dof)
        gy, gx = np.mgrid[0:stage_h, 0:stage_w].astype(np.float32)

        v_canvas_base = _make_hanji_paper_canvas(w, h, (234, 229, 217), seed=seed)

        # 96px cosine vertical feather mask so the stage melts seamlessly into #EAE5D9 hanji
        fe = 96
        wy = np.ones(stage_h, dtype=np.float32)
        ramp = 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, fe, dtype=np.float32)))
        wy[:fe] = ramp
        wy[-fe:] = ramp[::-1]
        stage_mask_y = wy[:, None]
        zmid_rgba = None
        full_zmid = None
        backdrop = v_canvas_base
        vx0, vy0, vw, vh = 0, stage_y0, stage_w, stage_h
    elif layout in ("contain", "magazine_cutout"):
        backdrop = _blurred_backdrop(layers["base_rgb"], w, h, darken=0.68)
        sh_img, sw_img = layers["base_rgb"].shape[:2]
        sc = min(w / sw_img, h / sh_img)
        vw = _even(max(32, int(round(sw_img * sc))))
        vh = _even(max(32, int(round(sh_img * sc))))
        vx0, vy0 = (w - vw) // 2, (h - vh) // 2
        planes = _build_plane_views(layers, vw, vh, mode="fit", dof=dof * 0.8)
        gy, gx = np.mgrid[0:vh, 0:vw].astype(np.float32)
        zmid_rgba = _render_bg_text_layer(bg_text, vw, vh, top_band_h=max(120, int(vh * 0.38))) if (layout == "magazine_cutout" and bg_text and layer_mode == "subject") else None
        full_zmid = None
        if layout == "magazine_cutout" and bg_text and layer_mode == "subject" and vy0 >= 110:
            zmid_rgba = None
            full_zmid = _render_bg_text_layer(bg_text, w, h, top_band_h=vy0, center_y=max(64, int(vy0 * 0.52)))
        stage_mask_y = None
    else:  # standard
        backdrop = None
        vx0, vy0, vw, vh = 0, 0, w, h
        planes = _build_plane_views(layers, vw, vh, mode="cover", dof=dof)
        gy, gx = np.mgrid[0:vh, 0:vw].astype(np.float32)
        zmid_rgba = None
        full_zmid = None
        stage_mask_y = None

    particles = _init_particles(atmosphere, w, h, seed)
    if layout == "vertical_popout":
        vig = np.ones((h, w), dtype=np.float32)
    else:
        # Subtle monochrome vignette (softens paper borders)
        yy_v = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx_v = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        vig = 1.0 - 0.14 * np.clip((xx_v ** 2 + yy_v ** 2 - 0.55) / 0.9, 0.0, 1.0)
    vig3 = vig[..., None]
    fade_col = paper_rgb.astype(np.float32) if monochrome_ink else np.array([12.0, 12.0, 14.0], dtype=np.float32)
    defer_hero = (layout == "vertical_popout" and layer_mode == "subject") or (full_zmid is not None)

    def _np_rgb_to_mps(arr: np.ndarray, dev: Any) -> Any:
        import torch
        return torch.from_numpy(np.ascontiguousarray(arr)).to(dev, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0

    def _np_rgba_to_mps(arr: np.ndarray, dev: Any) -> Any:
        import torch
        return torch.from_numpy(np.ascontiguousarray(arr)).to(dev, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0

    def _np_map_to_mps(arr: np.ndarray, dev: Any) -> Any:
        import torch
        return torch.from_numpy(np.ascontiguousarray(arr)).to(dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    def write_frames_mps(proc: subprocess.Popen) -> None:
        import torch
        import torch.nn.functional as F

        assert proc.stdin is not None
        dev = torch.device("mps")
        inv_wm1 = 2.0 / max(1, vw - 1)
        inv_hm1 = 2.0 / max(1, vh - 1)
        cx_n = (vw * 0.5) * inv_wm1 - 1.0
        cy_n = (vh * 0.5) * inv_hm1 - 1.0
        anchor_n = (vh * 0.86 if planes["bottom_anchored"] else vh * 0.5) * inv_hm1 - 1.0

        xs_n = torch.linspace(-1.0, 1.0, vw, device=dev, dtype=torch.float32).view(1, 1, vw).expand(1, vh, vw)
        ys_n = torch.linspace(-1.0, 1.0, vh, device=dev, dtype=torch.float32).view(1, vh, 1).expand(1, vh, vw)

        bg_sharp_t = _np_rgb_to_mps(planes["bg_sharp"], dev)
        bg_blur_t = _np_rgb_to_mps(planes["bg_blur"], dev)
        fg_rgb_t = _np_rgb_to_mps(planes["fg_rgb"], dev)
        fg_soft_t = _np_rgb_to_mps(planes["fg_soft"], dev)
        depth_w_t = torch.from_numpy(np.ascontiguousarray(planes["depth_w"])).to(dev, dtype=torch.float32).unsqueeze(0)
        fg_alpha_t = _np_map_to_mps(planes["fg_alpha"], dev) if planes["fg_alpha"] is not None else None
        fg_shadow_t = _np_map_to_mps(planes["fg_shadow"], dev) if planes["fg_shadow"] is not None else None
        near_alpha_t = _np_map_to_mps(planes["near_alpha"], dev) if (planes["near_alpha"] is not None and layer_mode == "subject" and not defer_hero) else None

        zmid_t = _np_rgba_to_mps(zmid_rgba, dev) if zmid_rgba is not None else None
        full_zmid_t = _np_rgba_to_mps(full_zmid, dev) if full_zmid is not None else None
        if full_zmid_t is not None:
            f_inv_wm1 = 2.0 / max(1, w - 1)
            f_inv_hm1 = 2.0 / max(1, h - 1)
            fxs_n = torch.linspace(-1.0, 1.0, w, device=dev, dtype=torch.float32).view(1, 1, w).expand(1, h, w)
            fys_n = torch.linspace(-1.0, 1.0, h, device=dev, dtype=torch.float32).view(1, h, 1).expand(1, h, w)

        backdrop_t = _np_rgb_to_mps(backdrop, dev) if backdrop is not None else None
        stage_mask_y_t = torch.from_numpy(np.ascontiguousarray(stage_mask_y)).to(dev, dtype=torch.float32).view(1, 1, vh, 1) if stage_mask_y is not None else None
        vig_t = torch.from_numpy(np.ascontiguousarray(vig)).to(dev, dtype=torch.float32).view(1, 1, h, w)
        fade_col_t = (torch.from_numpy(fade_col).to(dev, dtype=torch.float32).view(1, 3, 1, 1)) / 255.0

        if mist_tile is not None:
            mist_tile_t = torch.from_numpy(np.ascontiguousarray(mist_tile)).to(dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            mist_ys_t = torch.linspace(0.15, 1.0, vh, device=dev, dtype=torch.float32).view(1, 1, vh, 1)
            mist_tint_t = (torch.from_numpy(mist_tint.astype(np.float32)).to(dev, dtype=torch.float32).view(1, 3, 1, 1)) / 255.0
            mt_h, mt_w = mist_tile.shape[:2]
            mist_sx = (mt_w / max(duration, 0.5)) if seamless else 26.0
            mist_sy = (mt_h / max(duration, 0.5)) if seamless else 6.0
        else:
            mist_tile_t = None

        pop_h = _even(int(round(vh * 1.08)))
        pop_w = _even(int(round(vw * 1.08)))
        px0 = (pop_w - w) // 2
        py_off = vy0 - int(round((pop_h - vh) * 0.55))
        dst_y0, dst_y1 = max(314, py_off), min(1116, py_off + pop_h)
        src_y0 = dst_y0 - py_off
        src_y1 = src_y0 + (dst_y1 - dst_y0)

        for i in range(n_frames):
            t_sec = i / max(1, fps)
            zoom, dx, dy, blur_bg, blur_fg, shx, shy = _camera_v2(
                preset, i, n_frames, fps, strength, shift_px, seamless, impact_at
            )
            dx_t, dy_t = dx + shx, dy + shy

            # 1. Background clean plate (0.35x)
            if dof > 0.02 and blur_bg > 0.05:
                b = min(1.0, blur_bg * max(0.25, dof * 2.2))
                bg_src_t = bg_sharp_t * (1.0 - b) + bg_blur_t * b
            else:
                bg_src_t = bg_sharp_t
            zoom_bg = 1.0 + 0.50 * (zoom - 1.0)
            bg_mx = cx_n + (xs_n - cx_n) / zoom_bg - (dx_t * 0.35) * inv_wm1 - (dx_t * 0.15 * inv_wm1) * depth_w_t
            bg_my = cy_n + (ys_n - cy_n) / zoom_bg - (dy_t * 0.30) * inv_hm1
            canvas_stage = F.grid_sample(bg_src_t, torch.stack((bg_mx, bg_my), dim=-1), mode="bilinear", padding_mode="reflection", align_corners=True)

            # 2. Z-Mid ink mist + optional typography
            if mist_tile_t is not None:
                ox = int((t_sec * mist_sx - dx_t * 0.65) % mt_w)
                oy = int((t_sec * mist_sy) % mt_h)
                rolled = torch.roll(mist_tile_t, shifts=(oy, ox), dims=(2, 3))
                m_up = F.interpolate(rolled, size=(vh, vw), mode="bilinear", align_corners=False)
                m_a = torch.clamp(m_up * 0.24 * (0.45 + 0.55 * mist_ys_t), 0.0, 0.26)
                canvas_stage = canvas_stage * (1.0 - m_a) + mist_tint_t * m_a

            if zmid_t is not None:
                zoom_mid = 1.0 + 0.72 * (zoom - 1.0)
                zm_mx = cx_n + (xs_n - cx_n) / zoom_mid - (dx_t * 0.65) * inv_wm1
                zm_my = cy_n + (ys_n - cy_n) / zoom_mid - (dy_t * 0.55) * inv_hm1
                zw = F.grid_sample(zmid_t, torch.stack((zm_mx, zm_my), dim=-1), mode="bilinear", padding_mode="zeros", align_corners=True)
                za = zw[:, 3:4]
                canvas_stage = canvas_stage * (1.0 - za) + zw[:, :3] * za

            # 3. Hero foreground layer (1.25x parallax)
            hero_rgb_w = hero_a_w = hero_sh_w = None
            if fg_alpha_t is not None:
                fg_src_t = fg_rgb_t if blur_fg <= 0.05 else (fg_rgb_t * (1.0 - 0.65 * blur_fg) + fg_soft_t * (0.65 * blur_fg))
                zoom_fg = 1.0 + 1.15 * (zoom - 1.0)
                dy_fg = dy_t * (0.25 if planes["bottom_anchored"] else 1.20)
                fg_mx = cx_n + (xs_n - cx_n) / zoom_fg - (dx_t * 1.25) * inv_wm1 - (dx_t * 0.12 * inv_wm1) * depth_w_t
                fg_my = anchor_n + (ys_n - anchor_n) / zoom_fg - dy_fg * inv_hm1
                fg_grid = torch.stack((fg_mx, fg_my), dim=-1)
                hero_rgb_w = F.grid_sample(fg_src_t, fg_grid, mode="bilinear", padding_mode="border", align_corners=True)
                hero_a_w = torch.clamp(F.grid_sample(fg_alpha_t, fg_grid, mode="bilinear", padding_mode="zeros", align_corners=True), 0.0, 1.0)

                if fg_shadow_t is not None and layer_mode == "subject":
                    sh_dx = -dx_t * 0.16
                    sh_dy = max(2.0, vh * 0.005) - dy_t * 0.10
                    sh_grid = torch.stack((fg_mx - sh_dx * inv_wm1, fg_my - sh_dy * inv_hm1), dim=-1)
                    sh_raw = F.grid_sample(fg_shadow_t, sh_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
                    hero_sh_w = torch.clamp(sh_raw * (1.0 - hero_a_w * 0.7) * 0.16, 0.0, 0.25)

                if not defer_hero:
                    if hero_sh_w is not None:
                        canvas_stage = canvas_stage * (1.0 - hero_sh_w)
                    canvas_stage = canvas_stage * (1.0 - hero_a_w) + hero_rgb_w * hero_a_w

            # 4. Near framing plane (1.60x)
            if near_alpha_t is not None:
                zoom_nr = 1.0 + 1.35 * (zoom - 1.0)
                nr_mx = cx_n + (xs_n - cx_n) / zoom_nr - (dx_t * 1.60) * inv_wm1
                nr_my = cy_n + (ys_n - cy_n) / zoom_nr - (dy_t * 1.35) * inv_hm1
                nr_grid = torch.stack((nr_mx, nr_my), dim=-1)
                nr_rgb_w = F.grid_sample(fg_rgb_t, nr_grid, mode="bilinear", padding_mode="reflection", align_corners=True)
                nr_a_w = torch.clamp(F.grid_sample(near_alpha_t, nr_grid, mode="bilinear", padding_mode="zeros", align_corners=True), 0.0, 1.0)
                canvas_stage = canvas_stage * (1.0 - nr_a_w) + nr_rgb_w * nr_a_w

            # Layout composition onto full frame
            if layout == "vertical_popout":
                out_t = backdrop_t.clone()
                reg = out_t[:, :, vy0 : vy0 + vh, vx0 : vx0 + vw]
                out_t[:, :, vy0 : vy0 + vh, vx0 : vx0 + vw] = reg * (1.0 - stage_mask_y_t) + canvas_stage * stage_mask_y_t
                if layer_mode == "subject" and hero_rgb_w is not None and hero_a_w is not None and dst_y1 > dst_y0:
                    p_rgb = F.interpolate(hero_rgb_w, size=(pop_h, pop_w), mode="bilinear", align_corners=False)
                    p_a = torch.clamp(F.interpolate(hero_a_w, size=(pop_h, pop_w), mode="bilinear", align_corners=False), 0.0, 1.0)
                    pr = p_rgb[:, :, src_y0:src_y1, px0 : px0 + w]
                    pa = p_a[:, :, src_y0:src_y1, px0 : px0 + w]
                    if hero_sh_w is not None:
                        p_sh = F.interpolate(hero_sh_w, size=(pop_h, pop_w), mode="bilinear", align_corners=False)
                        psh = p_sh[:, :, src_y0:src_y1, px0 : px0 + w]
                        out_t[:, :, dst_y0:dst_y1, :] = out_t[:, :, dst_y0:dst_y1, :] * (1.0 - psh)
                    out_t[:, :, dst_y0:dst_y1, :] = out_t[:, :, dst_y0:dst_y1, :] * (1.0 - pa) + pr * pa
            elif layout in ("contain", "magazine_cutout"):
                out_t = backdrop_t.clone()
                out_t[:, :, vy0 : vy0 + vh, vx0 : vx0 + vw] = canvas_stage
                if full_zmid_t is not None:
                    f_grid = torch.stack((fxs_n - (dx_t * 0.55) * f_inv_wm1, fys_n - (dy_t * 0.45) * f_inv_hm1), dim=-1)
                    zm_w = F.grid_sample(full_zmid_t, f_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
                    za = zm_w[:, 3:4]
                    out_t = out_t * (1.0 - za) + zm_w[:, :3] * za
                if defer_hero and hero_rgb_w is not None and hero_a_w is not None:
                    if hero_sh_w is not None:
                        out_t[:, :, vy0 : vy0 + vh, vx0 : vx0 + vw] = out_t[:, :, vy0 : vy0 + vh, vx0 : vx0 + vw] * (1.0 - hero_sh_w * 1.12)
                    out_t[:, :, vy0 : vy0 + vh, vx0 : vx0 + vw] = (
                        out_t[:, :, vy0 : vy0 + vh, vx0 : vx0 + vw] * (1.0 - hero_a_w) + hero_rgb_w * hero_a_w
                    )
            else:
                out_t = canvas_stage

            # Vignette + optional scene cut fades
            out_t = out_t * vig_t
            if fade_in > 0.01 and t_sec < fade_in:
                fa = 1.0 - max(0.0, min(1.0, t_sec / fade_in))
                out_t = out_t * (1.0 - fa) + fade_col_t * fa
            elif fade_out > 0.01 and (duration - t_sec) < fade_out:
                fa = 1.0 - max(0.0, min(1.0, (duration - t_sec) / fade_out))
                out_t = out_t * (1.0 - fa) + fade_col_t * fa

            frame_u8 = (out_t[0].permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
            if particles:
                frame_u8 = _draw_particles(frame_u8, atmosphere, particles, t_sec, duration, seamless, dx_t, dy_t)
            proc.stdin.write(frame_u8.tobytes())

    def write_frames_cpu(proc: subprocess.Popen) -> None:
        assert proc.stdin is not None
        for i in range(n_frames):
            t_sec = i / max(1, fps)
            zoom, dx, dy, blur_bg, blur_fg, shx, shy = _camera_v2(
                preset, i, n_frames, fps, strength, shift_px, seamless, impact_at
            )
            dx_t, dy_t = dx + shx, dy + shy
            mist_pair = _scroll_mist_overlay(mist_tile, vw, vh, t_sec, dx_t, duration, seamless, mist_tint) if mist_tile is not None else None

            stage_rgb, hero_rgb_w, hero_a_w = _composite_viewport(
                planes, gx, gy, zoom, dx_t, dy_t, blur_bg, blur_fg, dof, layer_mode,
                zmid_rgba=zmid_rgba, mist_pair=mist_pair, paper_edge_bg=None,
                skip_hero=defer_hero,
            )

            if layout == "vertical_popout":
                canvas = backdrop.astype(np.float32)
                m_y = stage_mask_y[..., None]
                region = canvas[vy0 : vy0 + vh, vx0 : vx0 + vw]
                canvas[vy0 : vy0 + vh, vx0 : vx0 + vw] = region * (1.0 - m_y) + stage_rgb.astype(np.float32) * m_y
                if layer_mode == "subject" and hero_rgb_w is not None and hero_a_w is not None:
                    pop_h = _even(int(round(vh * 1.08)))
                    pop_w = _even(int(round(vw * 1.08)))
                    p_rgb = cv2.resize(hero_rgb_w, (pop_w, pop_h), interpolation=cv2.INTER_LANCZOS4)
                    p_a = cv2.resize(hero_a_w, (pop_w, pop_h), interpolation=cv2.INTER_LINEAR)
                    px0 = (pop_w - w) // 2
                    py_off = vy0 - int(round((pop_h - vh) * 0.55))
                    dst_y0, dst_y1 = max(314, py_off), min(1116, py_off + pop_h)
                    src_y0 = dst_y0 - py_off
                    src_y1 = src_y0 + (dst_y1 - dst_y0)
                    if dst_y1 > dst_y0:
                        pa_crop = np.clip(p_a[src_y0:src_y1, px0 : px0 + w], 0.0, 1.0)
                        sh_m = np.float32([[1, 0, int(round(-dx_t * 0.16))], [0, 1, 6]])
                        sh_k = cv2.warpAffine(pa_crop, sh_m, (w, dst_y1 - dst_y0), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                        sh_blur = cv2.GaussianBlur(sh_k, (19, 19), 0) * (1.0 - pa_crop * 0.7) * 0.15
                        canvas[dst_y0:dst_y1, :] *= (1.0 - sh_blur[..., None])
                        pa = pa_crop[..., None]
                        pr = p_rgb[src_y0:src_y1, px0 : px0 + w].astype(np.float32)
                        canvas[dst_y0:dst_y1, :] = canvas[dst_y0:dst_y1, :] * (1.0 - pa) + pr * pa
                frame_u8 = np.clip(canvas, 0, 255).astype(np.uint8)

            elif layout in ("contain", "magazine_cutout"):
                canvas = backdrop.astype(np.float32)
                canvas[vy0 : vy0 + vh, vx0 : vx0 + vw] = stage_rgb.astype(np.float32)
                if full_zmid is not None:
                    mx_off = int(round(dx_t * 0.55))
                    my_off = int(round(dy_t * 0.45))
                    M = np.float32([[1, 0, mx_off], [0, 1, my_off]])
                    zm = cv2.warpAffine(full_zmid, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
                    za = zm[..., 3:4].astype(np.float32) / 255.0
                    canvas = canvas * (1.0 - za) + zm[..., :3].astype(np.float32) * za
                if defer_hero and hero_rgb_w is not None and hero_a_w is not None:
                    sh_m = np.float32([[1, 0, int(round(-dx_t * 0.16))], [0, 1, 5]])
                    sh_k = cv2.warpAffine(hero_a_w, sh_m, (vw, vh), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    sh_blur = cv2.GaussianBlur(sh_k, (19, 19), 0) * (1.0 - hero_a_w * 0.7) * 0.18
                    canvas[vy0 : vy0 + vh, vx0 : vx0 + vw] *= (1.0 - sh_blur[..., None])
                    ha = hero_a_w[..., None]
                    canvas[vy0 : vy0 + vh, vx0 : vx0 + vw] = (
                        canvas[vy0 : vy0 + vh, vx0 : vx0 + vw] * (1.0 - ha)
                        + hero_rgb_w.astype(np.float32) * ha
                    )
                frame_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
            else:
                frame_u8 = stage_rgb

            if particles:
                frame_u8 = _draw_particles(frame_u8, atmosphere, particles, t_sec, duration, seamless, dx_t, dy_t)

            out_f = frame_u8.astype(np.float32) * vig3
            if fade_in > 0.01 and t_sec < fade_in:
                a = 1.0 - max(0.0, min(1.0, t_sec / fade_in))
                out_f = out_f * (1.0 - a) + fade_col * a
            elif fade_out > 0.01 and (duration - t_sec) < fade_out:
                a = 1.0 - max(0.0, min(1.0, (duration - t_sec) / fade_out))
                out_f = out_f * (1.0 - a) + fade_col * a

            proc.stdin.write(np.clip(out_f, 0, 255).astype(np.uint8).tobytes())

    def write_all(use_hw: bool) -> str:
        import torch
        use_mps = torch.backends.mps.is_available() and os.environ.get("MOTION25D_V2_CPU", "0") != "1"
        backend = "cpu"
        if use_mps:
            proc = _open_ffmpeg_writer(out_path, w, h, fps, use_hw)
            try:
                write_frames_mps(proc)
                if proc.stdin:
                    proc.stdin.close()
                stderr = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"ffmpeg rc={rc}: {stderr[-400:]}")
                return "mps"
            except Exception as exc:
                print(f"[motion25d_v2] mps compositor fallback to cpu: {exc}", file=sys.stderr, flush=True)
                try:
                    proc.kill()
                    proc.wait()
                except Exception:
                    pass
        proc = _open_ffmpeg_writer(out_path, w, h, fps, use_hw)
        try:
            write_frames_cpu(proc)
            if proc.stdin:
                proc.stdin.close()
        except BrokenPipeError:
            pass
        stderr = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg rc={rc}: {stderr[-400:]}")
        return backend

    try:
        comp_backend = write_all(use_hw=True)
    except Exception:
        comp_backend = write_all(use_hw=False)

    return {
        "output": str(out_path),
        "width": w,
        "height": h,
        "fps": fps,
        "frames": n_frames,
        "duration_sec": round(n_frames / fps, 3),
        "preset": preset,
        "atmosphere": atmosphere,
        "layout": layout,
        "layer_mode": layer_mode,
        "fg_ratio": meta["fg_ratio"],
        "depth_backend": meta["depth_backend"],
        "compositor": comp_backend,
        "cache_hit": layers["cache_hit"],
    }


def precache_layers(
    inputs: list[str | Path],
    *,
    width: int = 1920,
    height: int = 1080,
    layout: str = "standard",
    upscale: bool = True,
    monochrome_ink: bool = False,
) -> list[dict[str, Any]]:
    """Decompose a batch of unique images in one process so models load only once."""
    seen: set[str] = set()
    results: list[dict[str, Any]] = []
    for p in inputs:
        rp = str(Path(p).resolve())
        if rp in seen or not Path(rp).is_file():
            continue
        seen.add(rp)
        res = decompose_layers(
            rp,
            target_w=width,
            target_h=height,
            layout=layout,
            upscale=upscale,
            monochrome_ink=monochrome_ink,
        )
        results.append({"input": rp, **res["meta"], "cache_hit": res["cache_hit"]})
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", help="Single input image path")
    p.add_argument("--output", help="Output MP4 path")
    p.add_argument("--precache", nargs="+", help="Pre-decompose and cache layers for multiple images")
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--preset", choices=PRESETS, default="orbit_right")
    p.add_argument("--strength", type=float, default=0.055)
    p.add_argument("--shift", type=float, default=42.0)
    p.add_argument("--dof", type=float, default=0.28)
    p.add_argument("--atmosphere", choices=ATMOSPHERES, default="ink_mist")
    p.add_argument("--layout", choices=LAYOUTS, default="standard")
    p.add_argument("--bg-text", default="")
    p.add_argument("--no-upscale", action="store_true")
    p.add_argument("--monochrome-ink", action="store_true")
    p.add_argument("--seamless", action="store_true")
    p.add_argument("--impact-at", type=float, default=None)
    p.add_argument("--fade-in", type=float, default=0.0)
    p.add_argument("--fade-out", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    if a.precache:
        res = precache_layers(
            a.precache,
            width=a.width,
            height=a.height,
            layout=a.layout,
            upscale=not a.no_upscale,
            monochrome_ink=a.monochrome_ink,
        )
        print(json.dumps(res, ensure_ascii=False))
        return

    if not a.input or not a.output:
        p.error("--input and --output are required unless --precache is used")

    res = render_25d_v2(
        a.input,
        a.output,
        duration=a.duration,
        width=a.width,
        height=a.height,
        fps=a.fps,
        preset=a.preset,
        strength=a.strength,
        shift_px=a.shift,
        dof=a.dof,
        atmosphere=a.atmosphere,
        layout=a.layout,
        bg_text=a.bg_text,
        upscale=not a.no_upscale,
        monochrome_ink=a.monochrome_ink,
        seamless=a.seamless,
        impact_at=a.impact_at,
        fade_in=a.fade_in,
        fade_out=a.fade_out,
        seed=a.seed,
    )
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
