"""Generate visual evidence videos with synchronized V-JEPA 2 surprise graphs below each video.

Creates `evidence/<scenario>/ep00.mp4`, `ep01.mp4`, `ep02.mp4` for:
  - Core synthetic scenarios:
      gravity_apex, gravity_downward, circular_orbit, wall_bounce, straight_inertia
  - Photorealistic 3D IntPhys room + textured sphere controls:
      3d_room_gravity_downward, 3d_room_circular_orbit, 3d_room_wall_bounce, 3d_room_straight_inertia

Each MP4 displays:
  - Top: Side-by-side 256x256 clips (`True Physics` vs. `Linear Tangent / Pass-Through`) in sync
  - Bottom: V-JEPA 2 (ViT-L/16) localized L1 surprise curve across frames t=0..15 with a live playhead
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from vjepa_phys_audit.models import FrozenVJEPABundle, load_vjepa2_vitl16
from vjepa_phys_audit.rendering import RenderStyle, render_episode_tensors
from vjepa_phys_audit.scenarios import (
    EpisodeSpec,
    gen_circular_orbit,
    gen_gravity_apex,
    gen_gravity_downward,
    gen_straight_inertia,
    gen_wall_bounce,
)
from vjepa_phys_audit.surprise import build_union_patch_mask

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = ROOT / "evidence"


@torch.no_grad()
def compute_per_frame_local_surprise(
    bundle: FrozenVJEPABundle,
    ep: EpisodeSpec,
    tensors: dict[str, torch.Tensor],
    ref_lb: str,
    alt_lb: str,
    context_frames: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ref_curve, alt_curve)` of shape `(16,)` with NaN on context `[0..7]` and
    localized union-mask L1 surprise on target frames `[8..15]`."""
    g = bundle.grid_size
    n_slices = (bundle.num_frames - context_frames) // bundle.tubelet_size
    mask = build_union_patch_mask(
        [ep.trajectories[ref_lb], ep.trajectories[alt_lb]],
        radius_224=ep.radius,
        grid_size=g,
        context_frames=context_frames,
        total_frames=bundle.num_frames,
        tubelet_size=bundle.tubelet_size,
    )  # (4, G, G)

    batch = torch.stack([tensors[ref_lb], tensors[alt_lb]])
    pred, target = bundle.forward_predict(batch, context_frames=context_frames, dtype=torch.float16)
    l1_map = (pred - target).abs().mean(dim=-1).view(2, n_slices, g, g).cpu().numpy()

    curves = []
    for bi in range(2):
        c = np.full(16, np.nan, dtype=np.float64)
        for s in range(n_slices):
            val = float(l1_map[bi, s][mask[s]].mean())
            f0 = context_frames + s * bundle.tubelet_size
            c[f0 : f0 + bundle.tubelet_size] = val
        curves.append(c)
    return curves[0], curves[1]


def render_evidence_video(
    out_path: Path,
    title: str,
    ref_name: str,
    alt_name: str,
    ref_frames: np.ndarray,  # (16, 256, 256, 3) uint8
    alt_frames: np.ndarray,  # (16, 256, 256, 3) uint8
    ref_curve: np.ndarray,   # (16,) float64
    alt_curve: np.ndarray,   # (16,) float64
    fps: int = 4,
) -> None:
    """Render side-by-side video + live synchronized surprise plot below it directly to MP4 via ffmpeg."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ref_mean = float(np.nanmean(ref_curve))
    alt_mean = float(np.nanmean(alt_curve))

    y_vals = np.concatenate([ref_curve[8:], alt_curve[8:]])
    y_min = max(0.0, float(y_vals.min()) - 0.04)
    y_max = float(y_vals.max()) + 0.05

    fig = plt.figure(figsize=(7.2, 6.0), dpi=100, facecolor="#111418")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.28, wspace=0.10, left=0.09, right=0.96, top=0.90, bottom=0.10)

    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])
    ax_plot = fig.add_subplot(gs[1, :])

    # Pre-create image artists
    im_left = ax_left.imshow(ref_frames[0])
    im_right = ax_right.imshow(alt_frames[0])
    for ax, col, label in [(ax_left, "#2ECC71", f"TRUE: {ref_name}"), (ax_right, "#E74C3C", f"FAKE: {alt_name}")]:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.5)
        ax.set_title(label, color=col, fontsize=10.5, fontweight="bold", pad=6)

    # Configure surprise graph below the videos
    ax_plot.set_facecolor("#1B1F24")
    ax_plot.axvspan(-0.5, 7.5, color="#2C323B", alpha=0.85, label="Context (t=0..7, identical)")
    ax_plot.axvline(7.5, color="#AAAAAA", linestyle="--", linewidth=1.2)
    ts = np.arange(16)
    ax_plot.plot(ts[8:], ref_curve[8:], "-o", color="#2ECC71", linewidth=2.4, markersize=5, label=f"True Physics (mean={ref_mean:.3f})")
    ax_plot.plot(ts[8:], alt_curve[8:], "-s", color="#E74C3C", linewidth=2.4, markersize=5, label=f"Fake Linear (mean={alt_mean:.3f})")
    playhead = ax_plot.axvline(0, color="#3498DB", linewidth=2.2, alpha=0.95)

    ax_plot.set_xlim(-0.5, 15.5)
    ax_plot.set_xticks(range(0, 16))
    ax_plot.set_ylim(y_min, y_max)
    ax_plot.set_xlabel("Frame Index $t$", color="#DDDDDD", fontsize=9.5)
    ax_plot.set_ylabel("V-JEPA 2 Local Surprise (L1)", color="#DDDDDD", fontsize=9.5)
    ax_plot.tick_params(colors="#CCCCCC", labelsize=8.5)
    for sp in ax_plot.spines.values():
        sp.set_edgecolor("#444B55")
    ax_plot.grid(alpha=0.2, color="#888888")
    leg = ax_plot.legend(loc="lower left", fontsize=8.0, facecolor="#14171B", edgecolor="#444B55", labelcolor="#EEEEEE")
    _ = leg

    verdict = "alt > true" if alt_mean > ref_mean else "alt < true"
    v_col = "#2ECC71" if alt_mean > ref_mean else "#FF6B6B"
    suptitle = fig.suptitle(f"{title}  |  t = 00/15 (CONTEXT)", color="#FFFFFF", fontsize=11, fontweight="bold", y=0.965)
    ax_plot.text(
        0.985,
        0.93,
        verdict,
        transform=ax_plot.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color=v_col,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#14171B", edgecolor=v_col, linewidth=1.2),
    )

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    # Render frames 0..15 plus 2 pause frames on the final frame so viewer can read the ending clearly
    frame_indices = list(range(16)) + [15, 15]
    for t in frame_indices:
        phase = "CONTEXT" if t < 8 else "PREDICTED TARGET"
        suptitle.set_text(f"{title}  |  Frame t = {t:02d}/15  ({phase})")
        im_left.set_data(ref_frames[t])
        im_right.set_data(alt_frames[t])
        playhead.set_xdata([t, t])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        proc.stdin.write(buf.tobytes())

    proc.stdin.close()
    ret = proc.wait()
    plt.close(fig)
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret} for {out_path}")


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[make_evidence] Loading frozen V-JEPA 2 (ViT-L/16, 256px) on {device}...")
    bundle = load_vjepa2_vitl16(device=device)

    specs: list[tuple[str, str, object, str, str, str, str, RenderStyle, int]] = [
        ("gravity_apex", "Gravity (Apex Arc)", gen_gravity_apex, "true_pos_g", "linear_0g", "Gravity (+g)", "Zero-G Straight", "synthetic_shaded", 1001),
        ("gravity_downward", "Gravity (Downward Free-Fall)", gen_gravity_downward, "true_pos_g", "linear_0g", "Gravity (+g)", "Constant-Speed Straight", "synthetic_shaded", 1002),
        ("circular_orbit", "Circular Orbit (Equal Speed)", gen_circular_orbit, "true_orbit", "linear_tan", "Circular Orbit", "Straight Tangent", "synthetic_shaded", 1003),
        ("wall_bounce", "Solid Wall Bounce", gen_wall_bounce, "true_bounce", "pass_through", "Elastic Bounce", "Ghost Pass-Through", "synthetic_shaded", 1005),
        ("straight_inertia", "Straight-Line Control", gen_straight_inertia, "true_straight", "curve_down", "Straight Inertia", "Sudden Curve", "synthetic_shaded", 1004),
        ("3d_room_gravity_downward", "3D Room: Gravity (Downward)", gen_gravity_downward, "true_pos_g", "linear_0g", "Gravity (+g)", "Constant-Speed Straight", "intphys_3d_textured", 2002),
        ("3d_room_circular_orbit", "3D Room: Circular Orbit", gen_circular_orbit, "true_orbit", "linear_tan", "Circular Orbit", "Straight Tangent", "intphys_3d_textured", 2003),
        ("3d_room_wall_bounce", "3D Room: Solid Wall Bounce", gen_wall_bounce, "true_bounce", "pass_through", "Elastic Bounce", "Ghost Pass-Through", "intphys_3d_textured", 2005),
        ("3d_room_straight_inertia", "3D Room: Straight Control", gen_straight_inertia, "true_straight", "curve_down", "Straight Inertia", "Sudden Curve", "intphys_3d_textured", 2004),
    ]

    n_per_scenario = 3
    total = 0
    for subdir, title, gen_fn, ref_lb, alt_lb, ref_name, alt_name, style, seed in specs:
        ep_rng = np.random.default_rng(seed)
        vis_rng = np.random.default_rng(seed + 5000)
        for i in range(n_per_scenario):
            ep = gen_fn(ep_rng)
            tensors, raw = render_episode_tensors(ep, vis_rng, img_size=bundle.img_size, style=style)
            ref_curve, alt_curve = compute_per_frame_local_surprise(bundle, ep, tensors, ref_lb, alt_lb)
            out_mp4 = EVIDENCE_DIR / subdir / f"ep{i:02d}.mp4"
            render_evidence_video(
                out_path=out_mp4,
                title=f"{title} (ep{i:02d})",
                ref_name=ref_name,
                alt_name=alt_name,
                ref_frames=raw[ref_lb],
                alt_frames=raw[alt_lb],
                ref_curve=ref_curve,
                alt_curve=alt_curve,
            )
            total += 1
        print(f"  [evidence/{subdir}] wrote {n_per_scenario} videos", flush=True)

    print(f"[make_evidence] Wrote {total} MP4 videos under {EVIDENCE_DIR} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
