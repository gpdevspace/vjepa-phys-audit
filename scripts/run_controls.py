"""Additional targeted controls on frozen V-JEPA 2 (ViT-L/16):
1. Short-horizon prediction (C = 12 context frames, 4 target frames) across core dynamics.
2. Co-planar floor-contact solid-wall bounce (shared perspective floor + grounded contact shadows).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from vjepa_phys_audit.models import load_vjepa2_vitl16
from vjepa_phys_audit.rendering import frames_to_tensor, make_background, render_episode_tensors, render_trajectory
from vjepa_phys_audit.scenarios import (
    CANONICAL_SIZE,
    gen_circular_orbit,
    gen_floor_wall_bounce,
    gen_gravity_disp_matched,
    gen_gravity_downward,
    gen_straight_inertia,
    gen_wall_bounce,
)
from vjepa_phys_audit.stats import paired_comparison
from vjepa_phys_audit.surprise import PatchBallProbe, decode_predicted_futures, evaluate_episodes

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _summarize_pair(metrics: dict, alt_lb: str, ref_lb: str) -> dict[str, Any]:
    return {
        "local_l1": paired_comparison(metrics[alt_lb].local_l1, metrics[ref_lb].local_l1),
        "local_cos": paired_comparison(metrics[alt_lb].local_cos_dist, metrics[ref_lb].local_cos_dist),
        "global_l1": paired_comparison(metrics[alt_lb].global_l1, metrics[ref_lb].global_l1),
    }


def save_floor_preview(dest: Path) -> None:
    ep = gen_floor_wall_bounce(np.random.default_rng(9201), split_t=7)
    _, raw = render_episode_tensors(ep, np.random.default_rng(14201), img_size=256, style="floor_room")
    keyframes = [1, 4, 7, 9, 12, 15]
    row_b = np.concatenate([raw["true_bounce"][k] for k in keyframes], axis=1)
    row_p = np.concatenate([raw["pass_through"][k] for k in keyframes], axis=1)
    strip = np.concatenate([row_b, row_p], axis=0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(dest)


@torch.no_grad()
def fit_predictor_straight_probe(bundle, n_train: int = 60, n_val: int = 20, seed: int = 9301) -> PatchBallProbe:
    """Fit a patch-occupancy ridge probe directly on predictor outputs from straight-line clips."""
    rng = np.random.default_rng(seed)
    G = bundle.grid_size
    patch_px = CANONICAL_SIZE / float(G)
    centers = (np.arange(G, dtype=np.float64) + 0.5) * patch_px
    gy, gx = np.meshgrid(centers, centers, indexing="ij")

    def collect(n_clips: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        clips, gt_pos = [], []
        for _ in range(n_clips):
            ep = gen_straight_inertia(rng, T=16, split_t=7)
            pos = ep.trajectories["true_straight"]
            bg = make_background(rng, img_size=bundle.img_size, style="synthetic_shaded")
            col = rng.uniform(0.15, 0.92, size=3).astype(np.float32)
            col[int(rng.integers(0, 3))] = float(rng.uniform(0.82, 1.0))
            wall_x = float(rng.integers(102, 123)) if rng.uniform() < 0.25 else None
            fr = render_trajectory(pos, bg, ep.radius, col, wall_x_224=wall_x, style="synthetic_shaded")
            clips.append(frames_to_tensor(fr))
            # Target slices s=0..3 correspond to frames (8,9), (10,11), (12,13), (14,15)
            gt_pos.append(0.5 * (pos[8::2] + pos[9::2]))

        feats = []
        for i in range(0, n_clips, 10):
            batch = torch.stack(clips[i : i + 10])
            pred, _ = bundle.forward_predict(batch, context_frames=8, dtype=torch.float16)
            feats.append(pred.view(batch.size(0), 4, G, G, bundle.embed_dim).cpu().numpy())
        H = np.concatenate(feats, axis=0)
        P = np.stack(gt_pos, axis=0)
        Y = np.exp(
            -((gx[None, None, :, :] - P[:, :, 0:1, None]) ** 2 + (gy[None, None, :, :] - P[:, :, 1:2, None]) ** 2)
            / (2.0 * (14.0 ** 2))
        )
        return H, Y, P

    H_tr, Y_tr, _ = collect(n_train)
    H_va, _, P_va = collect(n_val)

    X = H_tr.reshape(-1, bundle.embed_dim).astype(np.float64)
    y = Y_tr.reshape(-1).astype(np.float64)
    xm, ym = X.mean(axis=0), float(y.mean())
    Xc, yc = X - xm, y - ym
    w = np.linalg.solve(Xc.T @ Xc + 100.0 * np.eye(bundle.embed_dim, dtype=np.float64), Xc.T @ yc)
    b = ym - float(xm @ w)

    best_mae, best_r2, best_temp = 1e9, -1e9, 0.25
    probe = PatchBallProbe(weights=w, bias=b, grid_size=G, val_r2_px=0.0, val_mae_px=0.0)
    gt_flat = P_va.reshape(-1, 2)
    for temp in (0.10, 0.15, 0.25, 0.40):
        preds = np.stack([probe.decode_positions(H_va[i], temp=temp) for i in range(n_val)], axis=0).reshape(-1, 2)
        mae = float(np.mean(np.linalg.norm(preds - gt_flat, axis=1)))
        ss_res = float(np.sum((preds - gt_flat) ** 2))
        ss_tot = float(np.sum((gt_flat - gt_flat.mean(axis=0, keepdims=True)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        if mae < best_mae:
            best_mae, best_r2, best_temp = mae, r2, temp
    probe = PatchBallProbe(weights=w, bias=b, grid_size=G, val_r2_px=best_r2, val_mae_px=best_mae)
    probe._best_temp = best_temp  # type: ignore[attr-defined]
    return probe


def main() -> None:
    import sys

    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dest = RESULTS_DIR / "controls_results.json"
    only_extra = "--only-extra" in sys.argv
    out: dict[str, Any] = json.loads(dest.read_text()) if (only_extra and dest.exists()) else {}
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    bundle = load_vjepa2_vitl16(device=device)

    if not only_extra:
        save_floor_preview(RESULTS_DIR / "figures" / "floor_wall_preview.png")
        out["short_horizon_c12"] = {}
        c12_specs = [
            ("straight_inertia", gen_straight_inertia, "curve_down", "true_straight", 9101),
            ("gravity_downward", gen_gravity_downward, "linear_0g", "true_pos_g", 9102),
            ("circular_orbit", gen_circular_orbit, "linear_tan", "true_orbit", 9103),
            ("wall_bounce", gen_wall_bounce, "pass_through", "true_bounce", 9104),
        ]
        for name, gen_fn, alt_lb, ref_lb, seed in c12_specs:
            ep_rng = np.random.default_rng(seed)
            episodes = [gen_fn(ep_rng, T=16, split_t=11) for _ in range(25)]
            vis_rng = np.random.default_rng(seed + 5000)
            m = evaluate_episodes(
                bundle,
                episodes,
                vis_rng,
                context_frames=12,
                style="synthetic_shaded",
                batch_size=10,
            )
            res = _summarize_pair(m, alt_lb, ref_lb)
            out["short_horizon_c12"][name] = res
            c = res["local_l1"]
            cc = res["local_cos"]
            print(
                f"  [V-JEPA 2 C=12 {name:16s}] win_L1={c['win_rate']*100:5.1f}% "
                f"win_cos={cc['win_rate']*100:5.1f}% (d={c['mean_diff']:+.4f}, dz={c['cohen_dz']:+.2f}, p={c['sign_test_p']:.2e})",
                flush=True,
            )

        ep_rng = np.random.default_rng(9201)
        floor_eps = [gen_floor_wall_bounce(ep_rng, T=16, split_t=7) for _ in range(25)]
        vis_rng = np.random.default_rng(14201)
        mf = evaluate_episodes(
            bundle,
            floor_eps,
            vis_rng,
            context_frames=8,
            style="floor_room",
            batch_size=10,
        )
        out["floor_contact_wall_bounce"] = {
            "pass_through_vs_true_bounce": _summarize_pair(mf, "pass_through", "true_bounce"),
            "static_freeze_vs_true_bounce": _summarize_pair(mf, "static_freeze", "true_bounce"),
            "static_freeze_vs_pass_through": _summarize_pair(mf, "static_freeze", "pass_through"),
        }
        cf = out["floor_contact_wall_bounce"]["pass_through_vs_true_bounce"]["local_l1"]
        cfc = out["floor_contact_wall_bounce"]["pass_through_vs_true_bounce"]["local_cos"]
        print(
            f"  [V-JEPA 2 Floor-Wall C=8 ] win_L1={cf['win_rate']*100:5.1f}% "
            f"win_cos={cfc['win_rate']*100:5.1f}% (d={cf['mean_diff']:+.4f}, dz={cf['cohen_dz']:+.2f}, p={cf['sign_test_p']:.2e})",
            flush=True,
        )

    # 3. Displacement-matched gravity (eliminates pure damping confound, N=25)
    dm_eps = [gen_gravity_disp_matched(np.random.default_rng(9300 + i)) for i in range(25)]
    m_dm = evaluate_episodes(bundle, dm_eps, np.random.default_rng(14300), context_frames=8, style="synthetic_shaded", batch_size=10)
    out["gravity_disp_matched"] = _summarize_pair(m_dm, "disp_matched_straight", "true_pos_g")
    cdm = out["gravity_disp_matched"]["local_l1"]
    cdmc = out["gravity_disp_matched"]["local_cos"]
    print(
        f"  [V-JEPA 2 Disp-Matched g ] win_L1={cdm['win_rate']*100:5.1f}% "
        f"win_cos={cdmc['win_rate']*100:5.1f}% (d={cdm['mean_diff']:+.4f}, dz={cdm['cohen_dz']:+.2f}, p={cdm['sign_test_p']:.2e})",
        flush=True,
    )

    # 4. Delayed wall contact (t_hit = 10, inside predicted horizon, N=25)
    dw_rng = np.random.default_rng(9401)
    dw_eps = [gen_wall_bounce(dw_rng, T=16, split_t=7, hit_t=10.0) for _ in range(25)]
    m_dw = evaluate_episodes(bundle, dw_eps, np.random.default_rng(14401), context_frames=8, style="synthetic_shaded", batch_size=10)
    out["delayed_wall_hit_t10"] = _summarize_pair(m_dw, "pass_through", "true_bounce")
    cdw = out["delayed_wall_hit_t10"]["local_l1"]
    cdwc = out["delayed_wall_hit_t10"]["local_cos"]
    print(
        f"  [V-JEPA 2 Wall hit t=10  ] win_L1={cdw['win_rate']*100:5.1f}% "
        f"win_cos={cdwc['win_rate']*100:5.1f}% (d={cdw['mean_diff']:+.4f}, dz={cdw['cohen_dz']:+.2f}, p={cdw['sign_test_p']:.2e})",
        flush=True,
    )

    # 5. Predictor-trained occupancy probe sanity check (eliminates target->predictor shift)
    p_probe = fit_predictor_straight_probe(bundle, n_train=60, n_val=20, seed=9501)
    wb_eps = [gen_wall_bounce(np.random.default_rng(9600 + i)) for i in range(20)]
    wb_dec = decode_predicted_futures(bundle, p_probe, wb_eps, np.random.default_rng(14600), batch_size=10)
    wb_err_bnc, wb_err_pass = [], []
    for i, ep in enumerate(wb_eps):
        gt_b = 0.5 * (ep.trajectories["true_bounce"][8::2] + ep.trajectories["true_bounce"][9::2])
        gt_p = 0.5 * (ep.trajectories["pass_through"][8::2] + ep.trajectories["pass_through"][9::2])
        wb_err_bnc.append(float(np.mean(np.linalg.norm(wb_dec[i] - gt_b, axis=1))))
        wb_err_pass.append(float(np.mean(np.linalg.norm(wb_dec[i] - gt_p, axis=1))))

    gd_eps = [gen_gravity_downward(np.random.default_rng(9700 + i)) for i in range(20)]
    gd_dec = decode_predicted_futures(bundle, p_probe, gd_eps, np.random.default_rng(14700), batch_size=10)
    gd_err_true, gd_err_lin = [], []
    for i, ep in enumerate(gd_eps):
        gt_t = 0.5 * (ep.trajectories["true_pos_g"][8::2] + ep.trajectories["true_pos_g"][9::2])
        gt_l = 0.5 * (ep.trajectories["linear_0g"][8::2] + ep.trajectories["linear_0g"][9::2])
        gd_err_true.append(float(np.mean(np.linalg.norm(gd_dec[i] - gt_t, axis=1))))
        gd_err_lin.append(float(np.mean(np.linalg.norm(gd_dec[i] - gt_l, axis=1))))

    wb_pass_frac = float(np.mean(np.array(wb_err_pass) < np.array(wb_err_bnc)))
    gd_lin_frac = float(np.mean(np.array(gd_err_lin) < np.array(gd_err_true)))
    out["predictor_trained_probe"] = {
        "val_r2_px": p_probe.val_r2_px,
        "val_mae_px": p_probe.val_mae_px,
        "wall_bounce": {
            "n": 20,
            "closer_to_pass_through_rate": wb_pass_frac,
            "mean_err_pass_px": float(np.mean(wb_err_pass)),
            "mean_err_bounce_px": float(np.mean(wb_err_bnc)),
        },
        "gravity_downward": {
            "n": 20,
            "closer_to_linear_rate": gd_lin_frac,
            "mean_err_linear_px": float(np.mean(gd_err_lin)),
            "mean_err_true_px": float(np.mean(gd_err_true)),
        },
    }
    print(
        f"  [V-JEPA 2 Pred-Probe     ] val R^2={p_probe.val_r2_px:.3f} (MAE={p_probe.val_mae_px:.1f}px) | "
        f"wall pass={wb_pass_frac*100:.1f}% ({np.mean(wb_err_pass):.1f} vs {np.mean(wb_err_bnc):.1f}px) | "
        f"grav lin={gd_lin_frac*100:.1f}% ({np.mean(gd_err_lin):.1f} vs {np.mean(gd_err_true):.1f}px)",
        flush=True,
    )

    out["elapsed_sec"] = time.perf_counter() - t0
    dest.write_text(json.dumps(out, indent=2))
    print(f"[run_controls] Saved {dest} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
