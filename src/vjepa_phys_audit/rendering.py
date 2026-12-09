"""Native-resolution (224px or 256px) trajectory rendering.

Two visual styles share identical `[0, 224]^2` canonical coordinates:
  - `synthetic_shaded`: Lambertian + specular 3D sphere over a smooth gradient background.
  - `intphys_3d_textured`: Striped 3D sphere with rotational phase and drop shadow over
    IntPhys room backgrounds (falls back to procedural textured interior if `INTPHYS_DEV_DIR` is absent).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
import torch

from vjepa_phys_audit.scenarios import CANONICAL_SIZE, EpisodeSpec

REPO_ROOT = Path(__file__).resolve().parents[2]

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1, 1)

RenderStyle = Literal["synthetic_shaded", "intphys_3d_textured", "floor_room"]


def _resolve_intphys_o1_dir() -> Path | None:
    candidates = []
    env_dir = os.environ.get("INTPHYS_DEV_DIR")
    if env_dir:
        p = Path(env_dir)
        candidates.extend([p / "O1", p])
    candidates.extend(
        [
            REPO_ROOT / "data" / "intphys" / "dev" / "O1",
            REPO_ROOT.parent / "VJEPA" / "data" / "intphys" / "dev" / "O1",
            REPO_ROOT.parent.parent / "VJEPA" / "data" / "intphys" / "dev" / "O1",
        ]
    )
    for c in candidates:
        if c.exists():
            return c
    return None


def _discover_intphys_backgrounds(max_bgs: int = 30) -> list[Path]:
    o1_dir = _resolve_intphys_o1_dir()
    if o1_dir is None:
        return []
    paths = sorted(o1_dir.glob("*/1/scene/scene_001.png"))
    return paths[:max_bgs]


_CACHED_BG_PATHS: list[Path] | None = None


def make_background(
    rng: np.random.Generator,
    img_size: int = 224,
    style: RenderStyle = "synthetic_shaded",
) -> np.ndarray:
    """Return float32 `[img_size, img_size, 3]` background in `[0, 1]`."""
    global _CACHED_BG_PATHS
    if style == "intphys_3d_textured":
        if _CACHED_BG_PATHS is None:
            _CACHED_BG_PATHS = _discover_intphys_backgrounds()
        if _CACHED_BG_PATHS:
            p = _CACHED_BG_PATHS[int(rng.integers(0, len(_CACHED_BG_PATHS)))]
            im = Image.open(p).convert("RGB").resize((img_size, img_size), Image.Resampling.BICUBIC)
            return np.asarray(im, dtype=np.float32) / 255.0
        # Deterministic textured sky + perspective checkerboard floor fallback when IntPhys frames are absent
        y = np.linspace(0.0, 1.0, img_size, dtype=np.float32)[:, None]
        x = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)[None, :]
        horizon = 0.46
        sky = np.array([0.42, 0.56, 0.78], dtype=np.float32)[None, None, :] * (1.0 - 0.5 * y[:, :, None])
        depth = np.maximum(y - horizon, 1e-3)
        u = x / depth
        v = 1.0 / depth
        checker = ((np.floor(u * 1.8) + np.floor(v * 1.4)) % 2 == 0).astype(np.float32)
        floor = (0.22 + 0.14 * checker)[:, :, None] * np.array([0.85, 0.84, 0.82], dtype=np.float32)
        return np.where(y[:, :, None] < horizon, sky, floor).astype(np.float32)

    if style == "floor_room":
        # Shared studio back wall + perspective floor plane with clear ground seam at y_horizon
        y = np.linspace(0.0, 1.0, img_size, dtype=np.float32)[:, None]
        x = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)[None, :]
        # Wall-floor baseboard sits slightly behind the co-planar contact line (172/224 = 0.768)
        horizon = 0.66
        wall_top = rng.uniform(0.68, 0.78, size=3).astype(np.float32)
        wall_bot = wall_top * 0.80
        w_t = np.clip(y / horizon, 0.0, 1.0)[:, :, None]
        back_wall = wall_top[None, None, :] * (1.0 - w_t) + wall_bot[None, None, :] * w_t
        depth = np.maximum(y - horizon, 1e-3)
        u = x / (depth + 0.18)
        v = 0.35 / (depth + 0.08)
        checker = ((np.floor(u * 2.2) + np.floor(v * 2.2)) % 2 == 0).astype(np.float32)
        floor_base = rng.uniform(0.32, 0.42, size=3).astype(np.float32)
        floor = floor_base[None, None, :] * (0.85 + 0.22 * checker[:, :, None]) * (0.90 + 0.15 * y[:, :, None])
        bg = np.where(y[:, :, None] < horizon, back_wall, floor).astype(np.float32)
        seam_y = int(round(horizon * img_size))
        bg[max(0, seam_y - 1) : min(img_size, seam_y + 2), :, :] *= 0.62
        return np.clip(bg, 0.0, 1.0)

    y = np.linspace(0.0, 1.0, img_size, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, img_size, dtype=np.float32)[None, :]
    base_top = rng.uniform(0.18, 0.28, size=3).astype(np.float32)
    base_bot = rng.uniform(0.32, 0.45, size=3).astype(np.float32)
    bg = base_top[None, None, :] * (1.0 - y[:, :, None]) + base_bot[None, None, :] * y[:, :, None]
    wave = 0.025 * np.sin(2 * np.pi * (x * rng.uniform(1.0, 2.5) + rng.uniform(0, 1))) * np.cos(
        2 * np.pi * (y * rng.uniform(1.0, 2.5) + rng.uniform(0, 1))
    )
    return np.clip(bg + wave[:, :, None], 0.0, 1.0)


def draw_sphere(
    frame: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    color: np.ndarray,
    textured: bool = False,
    phase: float = 0.0,
) -> None:
    """Draw anti-aliased 3D-shaded sphere onto float32 `[H, W, 3]` frame in-place."""
    H, W, _ = frame.shape
    if textured:
        sx, sy = cx + 0.22 * radius, cy + 0.28 * radius
        sr = radius * 1.05
        sx0 = max(0, int(np.floor(sx - sr - 2)))
        sx1 = min(W, int(np.ceil(sx + sr + 2)))
        sy0 = max(0, int(np.floor(sy - sr - 2)))
        sy1 = min(H, int(np.ceil(sy + sr + 2)))
        if sx1 > sx0 and sy1 > sy0:
            yy, xx = np.mgrid[sy0:sy1, sx0:sx1].astype(np.float32)
            sd = np.sqrt(((xx - sx) / sr) ** 2 + ((yy - sy) / sr) ** 2)
            s_alpha = 0.24 * np.clip(1.0 - sd, 0.0, 1.0) ** 1.5
            frame[sy0:sy1, sx0:sx1] *= 1.0 - s_alpha[:, :, None]

    x0 = max(0, int(np.floor(cx - radius - 2)))
    x1 = min(W, int(np.ceil(cx + radius + 2)))
    y0 = max(0, int(np.floor(cy - radius - 2)))
    y1 = min(H, int(np.ceil(cy + radius + 2)))
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = (xx - cx) / radius
    dy = (yy - cy) / radius
    dist = np.sqrt(dx * dx + dy * dy)
    alpha = np.clip((1.0 - dist) * radius * 0.8 + 0.5, 0.0, 1.0)
    if not np.any(alpha > 0.0):
        return

    nz = np.sqrt(np.clip(1.0 - dx * dx - dy * dy, 0.0, 1.0))
    base_rgb = np.broadcast_to(color[None, None, :], (y1 - y0, x1 - x0, 3)).copy()
    if textured:
        lon = np.arctan2(dx, nz + 1e-4) + phase
        lat = np.arcsin(np.clip(dy, -1.0, 1.0))
        stripes = 0.5 + 0.5 * np.cos(3.0 * lon) * np.cos(2.0 * lat)
        alt_col = np.array([0.96, 0.95, 0.92], dtype=np.float32)
        w = (stripes > 0.58).astype(np.float32)[:, :, None]
        base_rgb = base_rgb * (1.0 - 0.65 * w) + alt_col[None, None, :] * (0.65 * w)

    light = np.clip(-0.45 * dx - 0.55 * dy + 0.72 * nz, 0.18, 1.0)
    spec = np.clip(-0.35 * dx - 0.45 * dy + 0.82 * nz, 0.0, 1.0) ** 14
    ball_rgb = np.clip(base_rgb * light[:, :, None] + 0.35 * spec[:, :, None], 0.0, 1.0)
    patch = frame[y0:y1, x0:x1]
    patch[:] = patch * (1.0 - alpha[:, :, None]) + ball_rgb * alpha[:, :, None]


def render_trajectory(
    positions_224: np.ndarray,
    bg: np.ndarray,
    radius_224: float,
    color: np.ndarray,
    wall_x_224: float | None = None,
    wall_w_224: float = 12.0,
    style: RenderStyle = "synthetic_shaded",
) -> np.ndarray:
    """Render `[0, 224]^2` trajectory natively at `bg.shape[0]` resolution -> uint8 `(T, H, W, 3)`."""
    img_size = bg.shape[0]
    scale = float(img_size) / CANONICAL_SIZE
    pos = positions_224 * scale
    radius = radius_224 * scale
    textured = style in ("intphys_3d_textured", "floor_room")
    is_floor = style == "floor_room"
    floor_y_px = int(round(172.0 * scale))

    T = pos.shape[0]
    frames = np.empty((T, img_size, img_size, 3), dtype=np.uint8)
    for t in range(T):
        f = bg.copy()
        if wall_x_224 is not None:
            wx = wall_x_224 * scale
            ww = wall_w_224 * scale
            x0 = max(0, int(round(wx - ww / 2.0)))
            x1 = min(img_size, int(round(wx + ww / 2.0)))
            y_top = int(round(32.0 * scale)) if is_floor else 0
            y_bot = floor_y_px if is_floor else img_size
            if x1 > x0 and y_bot > y_top:
                if is_floor:
                    # Grounded contact shadow on floor along wall base
                    sh_y0 = max(0, y_bot - 1)
                    sh_y1 = min(img_size, y_bot + int(round(7 * scale)))
                    sh_x0 = max(0, x0 - int(round(4 * scale)))
                    sh_x1 = min(img_size, x1 + int(round(6 * scale)))
                    f[sh_y0:sh_y1, sh_x0:sh_x1, :] *= 0.55
                f[y_top:y_bot, x0:x1, :] = np.array([0.68, 0.64, 0.60], dtype=np.float32)
                if textured:
                    rows = np.arange(y_bot - y_top)
                    mortar = (rows % max(1, int(round(14 * scale)))) < 2
                    f[y_top:y_bot][mortar, x0:x1, :] *= 0.78
                f[y_top:y_bot, x0 : min(x1, x0 + 2), :] = 0.88
                f[y_top:y_bot, max(x0, x1 - 2) : x1, :] = 0.42
                if is_floor:
                    # Top bevel and dark floor contact line
                    f[y_top : min(y_bot, y_top + 2), x0:x1, :] = 0.86
                    f[max(y_top, y_bot - 2) : y_bot, x0:x1, :] = 0.30
        if is_floor:
            # Grounded elliptical contact shadow directly beneath the rolling sphere on the floor plane
            cx, cy = float(pos[t, 0]), float(pos[t, 1])
            sy = float(floor_y_px) + 1.0
            rx, ry = radius * 0.95, radius * 0.28
            sx0 = max(0, int(np.floor(cx - rx - 2)))
            sx1 = min(img_size, int(np.ceil(cx + rx + 2)))
            sy0 = max(0, int(np.floor(sy - ry - 2)))
            sy1 = min(img_size, int(np.ceil(sy + ry + 2)))
            if sx1 > sx0 and sy1 > sy0:
                yy, xx = np.mgrid[sy0:sy1, sx0:sx1].astype(np.float32)
                sd = np.sqrt(((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - sy) / max(ry, 1.0)) ** 2)
                s_alpha = 0.48 * np.clip(1.0 - sd, 0.0, 1.0) ** 1.4
                f[sy0:sy1, sx0:sx1] *= 1.0 - s_alpha[:, :, None]
        phase = float(pos[t, 0] / max(radius, 1.0)) * 0.35 if textured else 0.0
        draw_sphere(f, float(pos[t, 0]), float(pos[t, 1]), radius, color, textured=textured, phase=phase)
        frames[t] = (np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)
    return frames


def frames_to_tensor(frames: np.ndarray) -> torch.Tensor:
    """Convert uint8 `(T, H, W, 3)` -> ImageNet-normalized float32 `(3, T, H, W)`."""
    t = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0
    return (t - IMAGENET_MEAN) / IMAGENET_STD


def render_episode_tensors(
    ep: EpisodeSpec,
    rng: np.random.Generator,
    img_size: int = 224,
    style: RenderStyle = "synthetic_shaded",
) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Render all branches of an `EpisodeSpec` with shared background and sphere parameters."""
    bg = make_background(rng, img_size=img_size, style=style)
    color = rng.uniform(0.15, 0.92, size=3).astype(np.float32)
    color[int(rng.integers(0, 3))] = float(rng.uniform(0.82, 1.0))

    tensors: dict[str, torch.Tensor] = {}
    raw_frames: dict[str, np.ndarray] = {}
    for label in ep.labels:
        fr = render_trajectory(
            ep.trajectories[label],
            bg=bg,
            radius_224=ep.radius,
            color=color,
            wall_x_224=ep.wall_x,
            wall_w_224=ep.wall_w,
            style=style,
        )
        raw_frames[label] = fr
        tensors[label] = frames_to_tensor(fr)
    return tensors, raw_frames
