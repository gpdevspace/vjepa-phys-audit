"""Evaluate frozen V-JEPA 1 (ViT-L/16) and V-JEPA 2 (ViT-L/16) predictors on matched kinematic episodes."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vjepa_phys_audit.models import FrozenVJEPABundle, load_vjepa1_vitl16, load_vjepa2_vitl16
from vjepa_phys_audit.rendering import RenderStyle
from vjepa_phys_audit.scenarios import (
    EpisodeSpec,
    gen_circular_orbit,
    gen_gravity_apex,
    gen_gravity_downward,
    gen_gravity_fixed_g,
    gen_straight_inertia,
    gen_wall_bounce,
)
from vjepa_phys_audit.stats import paired_comparison
from vjepa_phys_audit.surprise import (
    BranchMetrics,
    decode_predicted_futures,
    evaluate_episodes,
    fit_patch_ball_probe,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _summarize_scenario(
    episodes: list[EpisodeSpec],
    metrics: dict[str, BranchMetrics],
    ref_label: str,
) -> dict[str, Any]:
    labels = list(metrics.keys())
    means: dict[str, dict[str, float]] = {}
    for lb in labels:
        m = metrics[lb]
        means[lb] = {
            "global_l1": float(m.global_l1.mean()),
            "global_l2": float(m.global_l2.mean()),
            "global_cos_dist": float(m.global_cos_dist.mean()),
            "local_l1": float(m.local_l1.mean()),
            "local_cos_dist": float(m.local_cos_dist.mean()),
            "target_step_l1": float(m.target_step_l1.mean()),
            "pixel_last_mse": float(m.pixel_last_mse.mean()),
        }

    comparisons: dict[str, Any] = {}
    ref_m = metrics[ref_label]
    for lb in labels:
        if lb == ref_label:
            continue
        alt_m = metrics[lb]
        key = f"{lb}_vs_{ref_label}"
        comparisons[key] = {
            "local_l1": paired_comparison(alt_m.local_l1, ref_m.local_l1),
            "local_cos_dist": paired_comparison(alt_m.local_cos_dist, ref_m.local_cos_dist),
            "global_l1": paired_comparison(alt_m.global_l1, ref_m.global_l1),
            "global_cos_dist": paired_comparison(alt_m.global_cos_dist, ref_m.global_cos_dist),
            "pixel_last_mse": paired_comparison(alt_m.pixel_last_mse, ref_m.pixel_last_mse),
        }

    # Extra pairwise comparison between secondary branches (e.g., anti_neg_g vs linear_0g, chord_vel vs linear_0g)
    non_ref = [lb for lb in labels if lb != ref_label]
    if len(non_ref) >= 2:
        first_alt = non_ref[0]
        for other in non_ref[1:]:
            comparisons[f"{other}_vs_{first_alt}"] = {
                "local_l1": paired_comparison(metrics[other].local_l1, metrics[first_alt].local_l1),
                "global_l1": paired_comparison(metrics[other].global_l1, metrics[first_alt].global_l1),
            }

    return {
        "n_episodes": len(episodes),
        "labels": labels,
        "ref_label": ref_label,
        "means": means,
        "comparisons": comparisons,
    }


def run_model_audit(bundle: FrozenVJEPABundle) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n============================================================")
    print(f" Auditing {bundle.name} on {bundle.device}")
    print(f"============================================================")

    out: dict[str, Any] = {
        "model_family": bundle.family,
        "model_name": bundle.name,
        "img_size": bundle.img_size,
        "grid_size": bundle.grid_size,
        "core_synthetic": {},
        "intphys_3d_control": {},
        "gravity_dose_response": [],
        "direct_latent_decoding": {},
    }

    core_specs = [
        ("gravity_apex", gen_gravity_apex, "true_pos_g", 40, 1001),
        ("gravity_downward", gen_gravity_downward, "true_pos_g", 40, 1002),
        ("circular_orbit", gen_circular_orbit, "true_orbit", 40, 1003),
        ("straight_inertia", gen_straight_inertia, "true_straight", 40, 1004),
        ("wall_bounce", gen_wall_bounce, "true_bounce", 40, 1005),
    ]

    # 1. Core Synthetic Suite (N=40 each)
    for sc_name, gen_fn, ref_lb, n_ep, seed in core_specs:
        ep_rng = np.random.default_rng(seed)
        episodes = [gen_fn(ep_rng) for _ in range(n_ep)]
        vis_rng = np.random.default_rng(seed + 5000)
        metrics = evaluate_episodes(bundle, episodes, vis_rng, style="synthetic_shaded")
        summary = _summarize_scenario(episodes, metrics, ref_lb)
        out["core_synthetic"][sc_name] = summary

        first_alt = [lb for lb in summary["labels"] if lb != ref_lb][0]
        cmp_loc = summary["comparisons"][f"{first_alt}_vs_{ref_lb}"]["local_l1"]
        cmp_cos = summary["comparisons"][f"{first_alt}_vs_{ref_lb}"]["local_cos_dist"]
        cmp_glb = summary["comparisons"][f"{first_alt}_vs_{ref_lb}"]["global_l1"]
        print(
            f"  [Core | {sc_name:17s}] P({first_alt} > {ref_lb}): "
            f"LocalL1={cmp_loc['win_rate']*100:5.1f}% (d={cmp_loc['mean_diff']:+.4f}, p={cmp_loc['sign_test_p']:.2e}) | "
            f"LocalCos={cmp_cos['win_rate']*100:5.1f}% | GlobalL1={cmp_glb['win_rate']*100:5.1f}%"
        )

    # 2. Photorealistic 3D IntPhys Room + Textured Sphere Control (N=25 each)
    ctrl_specs = [
        ("gravity_downward", gen_gravity_downward, "true_pos_g", 25, 2002),
        ("circular_orbit", gen_circular_orbit, "true_orbit", 25, 2003),
        ("straight_inertia", gen_straight_inertia, "true_straight", 25, 2004),
        ("wall_bounce", gen_wall_bounce, "true_bounce", 25, 2005),
    ]
    for sc_name, gen_fn, ref_lb, n_ep, seed in ctrl_specs:
        ep_rng = np.random.default_rng(seed)
        episodes = [gen_fn(ep_rng) for _ in range(n_ep)]
        vis_rng = np.random.default_rng(seed + 5000)
        metrics = evaluate_episodes(bundle, episodes, vis_rng, style="intphys_3d_textured")
        summary = _summarize_scenario(episodes, metrics, ref_lb)
        out["intphys_3d_control"][sc_name] = summary

        first_alt = [lb for lb in summary["labels"] if lb != ref_lb][0]
        cmp_loc = summary["comparisons"][f"{first_alt}_vs_{ref_lb}"]["local_l1"]
        print(
            f"  [3DRoom | {sc_name:15s}] P({first_alt} > {ref_lb}): "
            f"LocalL1={cmp_loc['win_rate']*100:5.1f}% (d={cmp_loc['mean_diff']:+.4f}, p={cmp_loc['sign_test_p']:.2e})"
        )

    # 3. Gravity Dose-Response Sweep across 8x range of accelerations
    for idx_g, g_val in enumerate((0.30, 0.60, 1.00, 1.60, 2.40)):
        seed = 3000 + idx_g
        ep_rng = np.random.default_rng(seed)
        episodes = [gen_gravity_fixed_g(ep_rng, g=g_val) for _ in range(25)]
        vis_rng = np.random.default_rng(seed + 5000)
        metrics = evaluate_episodes(bundle, episodes, vis_rng, style="synthetic_shaded")
        cmp_loc = paired_comparison(metrics["linear_0g"].local_l1, metrics["true_pos_g"].local_l1)
        cmp_glb = paired_comparison(metrics["linear_0g"].global_l1, metrics["true_pos_g"].global_l1)
        # End-of-clip pixel separation at t=15: 0.5 * g * (8)^2 = 32 * g pixels
        end_disp_px = 0.5 * g_val * (8.0 ** 2)
        out["gravity_dose_response"].append(
            {
                "g": g_val,
                "end_divergence_px": end_disp_px,
                "local_l1": cmp_loc,
                "global_l1": cmp_glb,
            }
        )
        print(
            f"  [Dose g={g_val:.2f} ({end_disp_px:4.1f}px)] P(linear_0g > true_pos_g): "
            f"LocalL1={cmp_loc['win_rate']*100:5.1f}% (d={cmp_loc['mean_diff']:+.4f})"
        )

    # 4. Patch-occupancy position decoding from predicted tokens
    probe = fit_patch_ball_probe(bundle, n_train_clips=80, n_val_clips=20, seed=4242)
    print(
        f"  [DirectDecoder] Probe val R^2={probe.val_r2_px:.3f}, val MAE={probe.val_mae_px:.2f} px (on {bundle.grid_size}x{bundle.grid_size} patch grid)"
    )
    decode_summary: dict[str, Any] = {
        "probe_val_r2": probe.val_r2_px,
        "probe_val_mae_px": probe.val_mae_px,
        "scenarios": {},
        "examples": {},
    }

    for sc_name, gen_fn, seed in [
        ("gravity_apex", gen_gravity_apex, 1001),
        ("gravity_downward", gen_gravity_downward, 1002),
        ("circular_orbit", gen_circular_orbit, 1003),
        ("wall_bounce", gen_wall_bounce, 1005),
    ]:
        ep_rng = np.random.default_rng(seed)
        episodes = [gen_fn(ep_rng) for _ in range(30)]
        vis_rng = np.random.default_rng(seed + 5000)
        pred_xy = decode_predicted_futures(bundle, probe, episodes, vis_rng)  # (30, 4, 2) for slices 4,5,6,7

        branch_errors: dict[str, np.ndarray] = {}
        for lb in episodes[0].labels:
            gt_slices = np.stack(
                [0.5 * (ep.trajectories[lb][8::2] + ep.trajectories[lb][9::2]) for ep in episodes],
                axis=0,
            )  # (30, 4, 2)
            # Mean Euclidean pixel distance over predicted slices (frames 8..15)
            err_px = np.linalg.norm(pred_xy - gt_slices, axis=-1).mean(axis=1)  # (30,)
            branch_errors[lb] = err_px

        ref_lb = episodes[0].labels[0]
        first_alt = episodes[0].labels[1]
        # paired_comparison(alt_err, ref_err): win_rate < 0.5 indicates alt_err < ref_err
        cmp_px = paired_comparison(branch_errors[first_alt], branch_errors[ref_lb])
        sc_entry: dict[str, Any] = {
            "mean_rmse_px": {lb: float(branch_errors[lb].mean()) for lb in episodes[0].labels},
            "alt_vs_true_px": cmp_px,
        }
        if "chord_vel" in branch_errors:
            sc_entry["chord_vs_true_px"] = paired_comparison(branch_errors["chord_vel"], branch_errors[ref_lb])
            sc_entry["chord_vs_linear_px"] = paired_comparison(branch_errors["chord_vel"], branch_errors["linear_0g"])

        decode_summary["scenarios"][sc_name] = sc_entry

        # Save episode 0 trajectories for clean visualization
        ep0 = episodes[0]
        decode_summary["examples"][sc_name] = {
            "radius": ep0.radius,
            "wall_x": ep0.wall_x,
            "wall_w": ep0.wall_w,
            "decoded_slices_xy": pred_xy[0].tolist(),
            "trajectories": {lb: ep0.trajectories[lb].tolist() for lb in ep0.labels},
        }
        closer_lin_pct = (1.0 - cmp_px["win_rate"]) * 100.0
        print(
            f"  [DirectDecoder | {sc_name:16s}] Err to {ref_lb}={branch_errors[ref_lb].mean():5.1f}px vs "
            f"{first_alt}={branch_errors[first_alt].mean():5.1f}px | Closer to {first_alt}: {closer_lin_pct:5.1f}%"
        )

    out["direct_latent_decoding"] = decode_summary
    out["elapsed_sec"] = time.perf_counter() - t0
    print(f"  Completed {bundle.name} audit in {out['elapsed_sec']:.1f}s")
    return out


def write_markdown_report(all_results: dict[str, Any], dest: Path) -> None:
    lines = [
        "# Evaluation Summary: Frozen V-JEPA 1 and V-JEPA 2",
        "",
        "## 1. Core Suite (`N = 40` matched episodes per scenario, `C = 8`)",
        "",
        "Values show `P(Surprise(alt) > Surprise(ref))` (`100%` prefers `ref`; `0%` prefers `alt`).",
        "",
        "| Scenario | Comparison | V-JEPA 1 Local L1 | V-JEPA 1 Local Cos | V-JEPA 2 Local L1 | V-JEPA 2 Local Cos | V-JEPA 2 Global L1 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    core_rows = [
        ("gravity_apex", "linear_0g_vs_true_pos_g", "Gravity Apex (`0g` Tangent vs `+g`)"),
        ("gravity_apex", "anti_neg_g_vs_true_pos_g", "Gravity Apex (`-g` Anti-Grav vs `+g`)"),
        ("gravity_apex", "chord_vel_vs_true_pos_g", "Gravity Apex (4-Frame Chord vs `+g`)"),
        ("gravity_downward", "linear_0g_vs_true_pos_g", "Gravity Downward-Only (`0g` vs `+g`)"),
        ("gravity_downward", "anti_neg_g_vs_true_pos_g", "Gravity Downward-Only (`-g` vs `+g`)"),
        ("circular_orbit", "linear_tan_vs_true_orbit", "Circular Orbit (`0` Tangent vs `+ω`, equal speed)"),
        ("circular_orbit", "rev_orbit_vs_true_orbit", "Circular Orbit (`-ω` Reverse vs `+ω`, equal speed)"),
        ("straight_inertia", "curve_down_vs_true_straight", "Straight Control (`+g` Curve vs `0g` Straight)"),
        ("straight_inertia", "curve_up_vs_true_straight", "Straight Control (`-g` Curve vs `0g` Straight)"),
        ("wall_bounce", "pass_through_vs_true_bounce", "Wall Bounce (Ghost Pass-Through vs Bounce)"),
        ("wall_bounce", "static_freeze_vs_true_bounce", "Wall Bounce (Static Freeze vs Bounce)"),
    ]
    r1 = all_results["models"]["vjepa1"]["core_synthetic"]
    r2 = all_results["models"]["vjepa2"]["core_synthetic"]
    for sc, key, label in core_rows:
        c1_l1 = r1[sc]["comparisons"][key]["local_l1"]["win_rate"] * 100
        c1_cs = r1[sc]["comparisons"][key]["local_cos_dist"]["win_rate"] * 100
        c2_l1 = r2[sc]["comparisons"][key]["local_l1"]["win_rate"] * 100
        c2_cs = r2[sc]["comparisons"][key]["local_cos_dist"]["win_rate"] * 100
        c2_gl = r2[sc]["comparisons"][key]["global_l1"]["win_rate"] * 100
        lines.append(
            f"| {sc} | {label} | **{c1_l1:.1f}%** | {c1_cs:.1f}% | **{c2_l1:.1f}%** | {c2_cs:.1f}% | {c2_gl:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. 3D Room + Textured Sphere Suite (`N = 25` per scenario)",
            "",
            "| Scenario | Comparison | V-JEPA 1 Local L1 | V-JEPA 2 Local L1 | V-JEPA 2 Local Cos |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    for sc, key in [
        ("gravity_downward", "linear_0g_vs_true_pos_g"),
        ("circular_orbit", "linear_tan_vs_true_orbit"),
        ("straight_inertia", "curve_down_vs_true_straight"),
        ("wall_bounce", "pass_through_vs_true_bounce"),
    ]:
        p1 = all_results["models"]["vjepa1"]["intphys_3d_control"][sc]["comparisons"][key]["local_l1"]["win_rate"] * 100
        p2 = all_results["models"]["vjepa2"]["intphys_3d_control"][sc]["comparisons"][key]["local_l1"]["win_rate"] * 100
        p2c = all_results["models"]["vjepa2"]["intphys_3d_control"][sc]["comparisons"][key]["local_cos_dist"]["win_rate"] * 100
        lines.append(f"| {sc} | `{key}` | **{p1:.1f}%** | **{p2:.1f}%** | {p2c:.1f}% |")

    lines.extend(
        [
            "",
            "## 3. Patch-Occupancy Position Decoding (`N = 30` per scenario)",
            "",
            "Soft-argmax `(x_hat, y_hat)` decoded from `predictor(encoder(x_{0..7}))`.",
            "",
            "| Model | Probe Val R^2 / MAE | Scenario | Dist to True (px) | Dist to Linear/Pass (px) | % Closer to Linear/Pass |",
            "| :--- | :---: | :--- | :---: | :---: | :---: |",
        ]
    )
    for mkey in ("vjepa1", "vjepa2"):
        md = all_results["models"][mkey]
        dec = md["direct_latent_decoding"]
        for sc, ref_lb, alt_lb in [
            ("gravity_apex", "true_pos_g", "linear_0g"),
            ("gravity_downward", "true_pos_g", "linear_0g"),
            ("circular_orbit", "true_orbit", "linear_tan"),
            ("wall_bounce", "true_bounce", "pass_through"),
        ]:
            s = dec["scenarios"][sc]
            d_true = s["mean_rmse_px"][ref_lb]
            d_lin = s["mean_rmse_px"][alt_lb]
            pct_lin = (1.0 - s["alt_vs_true_px"]["win_rate"]) * 100
            lines.append(
                f"| {md['model_name']} | {dec['probe_val_r2']:.3f} / {dec['probe_val_mae_px']:.1f}px | `{sc}` | {d_true:.1f} px | **{d_lin:.1f} px** | **{pct_lin:.1f}%** |"
            )

    dest.write_text("\n".join(lines) + "\n")


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    all_results: dict[str, Any] = {"device": str(device), "models": {}}

    b1 = load_vjepa1_vitl16(device=device)
    all_results["models"]["vjepa1"] = run_model_audit(b1)
    del b1
    if device.type == "mps":
        torch.mps.empty_cache()

    b2 = load_vjepa2_vitl16(device=device)
    all_results["models"]["vjepa2"] = run_model_audit(b2)
    del b2
    if device.type == "mps":
        torch.mps.empty_cache()

    all_results["total_elapsed_sec"] = time.perf_counter() - t_start

    json_path = RESULTS_DIR / "audit_results.json"
    md_path = RESULTS_DIR / "summary_report.md"
    json_path.write_text(json.dumps(all_results, indent=2))
    write_markdown_report(all_results, md_path)
    print(f"\n[run_audit] Saved {json_path} and {md_path} in {all_results['total_elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
