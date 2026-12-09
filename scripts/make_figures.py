"""Generate clean diagnostic figures from `results/audit_results.json`."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "results" / "audit_results.json"
FIG_DIR = ROOT / "results" / "figures"


def make_fig1_win_rates(data: dict) -> None:
    """Bar chart of Physics Win Rates across Core Synthetic & 3D Room Control for V-JEPA 1 & V-JEPA 2."""
    tasks = [
        ("gravity_apex", "linear_0g_vs_true_pos_g", "Gravity\n(Apex)"),
        ("gravity_downward", "linear_0g_vs_true_pos_g", "Gravity\n(Downward)"),
        ("circular_orbit", "linear_tan_vs_true_orbit", "Circular Orbit\n(Equal Speed)"),
        ("wall_bounce", "pass_through_vs_true_bounce", "Wall Bounce\n(Solid Barrier)"),
        ("straight_inertia", "curve_down_vs_true_straight", "Straight Line\n(Control)"),
    ]

    v1_vals, v1_ci = [], []
    v2_vals, v2_ci = [], []
    v2_3d_vals = []

    r1 = data["models"]["vjepa1"]
    r2 = data["models"]["vjepa2"]

    for sc, key, _ in tasks:
        c1 = r1["core_synthetic"][sc]["comparisons"][key]["local_l1"]
        c2 = r2["core_synthetic"][sc]["comparisons"][key]["local_l1"]
        v1_vals.append(c1["win_rate"] * 100)
        v1_ci.append([(c1["win_rate"] - c1["win_rate_ci95"][0]) * 100, (c1["win_rate_ci95"][1] - c1["win_rate"]) * 100])
        v2_vals.append(c2["win_rate"] * 100)
        v2_ci.append([(c2["win_rate"] - c2["win_rate_ci95"][0]) * 100, (c2["win_rate_ci95"][1] - c2["win_rate"]) * 100])

        if sc in r2["intphys_3d_control"]:
            v2_3d_vals.append(r2["intphys_3d_control"][sc]["comparisons"][key]["local_l1"]["win_rate"] * 100)
        else:
            v2_3d_vals.append(np.nan)

    x = np.arange(len(tasks))
    w = 0.27
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=200)
    ax.axhline(50.0, color="#666666", linestyle="--", linewidth=1.0, label="Chance (50%)")

    ax.bar(x - w, v1_vals, width=w, yerr=np.array(v1_ci).T, capsize=3, color="#4C78A8", label="V-JEPA 1 (ViT-L/16)")
    ax.bar(x, v2_vals, width=w, yerr=np.array(v2_ci).T, capsize=3, color="#E45756", label="V-JEPA 2 (ViT-L/16)")

    valid_3d = ~np.isnan(v2_3d_vals)
    ax.bar(
        x[valid_3d] + w,
        np.array(v2_3d_vals)[valid_3d],
        width=w,
        color="#F58518",
        alpha=0.88,
        label="V-JEPA 2 (3D Room + Textured Ball)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([t[2] for t in tasks], fontsize=9.5)
    ax.set_ylabel("Physics Win Rate (%)  [100% = Physics, 0% = Linear]", fontsize=9.5)
    ax.set_ylim(-4, 108)
    ax.set_title("Frozen V-JEPA 1 & V-JEPA 2 Prefer Linear Extrapolation Over 2nd-Order Physics", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_physics_win_rates.png")
    fig.savefig(FIG_DIR / "fig1_physics_win_rates.pdf")
    plt.close(fig)


def make_fig2_dose_response(data: dict) -> None:
    """Plot surprise difference (Surprise(Linear 0g) - Surprise(True +g)) vs. gravity acceleration g."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=200)
    for col, (mkey, color, label) in enumerate(
        [("vjepa1", "#4C78A8", "V-JEPA 1 (ViT-L/16)"), ("vjepa2", "#E45756", "V-JEPA 2 (ViT-L/16)")]
    ):
        dr = data["models"][mkey]["gravity_dose_response"]
        gs = [d["g"] for d in dr]
        diffs = [d["local_l1"]["mean_diff"] for d in dr]
        lo = [d["local_l1"]["mean_diff"] - d["local_l1"]["diff_ci95"][0] for d in dr]
        hi = [d["local_l1"]["diff_ci95"][1] - d["local_l1"]["mean_diff"] for d in dr]
        wins = [d["local_l1"]["win_rate"] * 100 for d in dr]

        axes[0].errorbar(gs, diffs, yerr=[lo, hi], marker="o", capsize=3, linewidth=2, color=color, label=label)
        axes[1].plot(gs, wins, marker="s", linewidth=2, color=color, label=label)

    axes[0].axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("Gravity Acceleration $g$ (px / frame$^2$)")
    axes[0].set_ylabel("$\\Delta$ Local Surprise: $S(\\mathrm{Linear\\ 0g}) - S(\\mathrm{True\\ +g})$")
    axes[0].set_title("Surprise Margin Across Gravity Scales (<0 = Prefers Linear)", fontsize=9.8, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    axes[1].axhline(50.0, color="#666666", linestyle="--", linewidth=1.0, label="Chance (50%)")
    axes[1].set_xlabel("Gravity Acceleration $g$ (px / frame$^2$)")
    axes[1].set_ylabel("Physics Win Rate (%)")
    axes[1].set_ylim(-5, 105)
    axes[1].set_title("Physics Win Rate Across 8x Acceleration Range", fontsize=9.8, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_gravity_dose_response.png")
    fig.savefig(FIG_DIR / "fig2_gravity_dose_response.pdf")
    plt.close(fig)


def make_fig3_decoded_trajectories(data: dict) -> None:
    """Plot decoded predictor trajectories (x_hat, y_hat) for V-JEPA 2."""
    ex = data["models"]["vjepa2"]["direct_latent_decoding"]["examples"]
    panels = [
        ("gravity_downward", "true_pos_g", "linear_0g", "Downward Gravity"),
        ("circular_orbit", "true_orbit", "linear_tan", "Circular Orbit (Equal Speed)"),
        ("wall_bounce", "true_bounce", "pass_through", "Solid Wall Bounce"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=200)
    for ax, (sc, ref_lb, alt_lb, title) in zip(axes, panels):
        item = ex[sc]
        tr_true = np.array(item["trajectories"][ref_lb])
        tr_lin = np.array(item["trajectories"][alt_lb])
        dec = np.array(item["decoded_slices_xy"])  # (4, 2)

        if item["wall_x"] is not None:
            wx, ww = item["wall_x"], item["wall_w"]
            ax.axvspan(wx - ww / 2, wx + ww / 2, color="#888888", alpha=0.45, label="Solid Wall")

        # Context 0..7
        ax.plot(tr_true[:8, 0], tr_true[:8, 1], "k-o", markersize=4, linewidth=2.0, label="Context (t=0..7)")
        # True future 7..15
        ax.plot(tr_true[7:, 0], tr_true[7:, 1], "-s", color="#2CA02C", markersize=4, linewidth=1.8, label="True Physics")
        # Fake linear future 7..15
        ax.plot(tr_lin[7:, 0], tr_lin[7:, 1], "--^", color="#7F7F7F", markersize=4, linewidth=1.6, label="Linear Tangent")
        # Decoded V-JEPA 2 predicted latent positions
        dec_chain = np.vstack([tr_true[7:8], dec])
        ax.plot(dec_chain[:, 0], dec_chain[:, 1], "-*", color="#E45756", markersize=8, linewidth=2.2, label="V-JEPA 2 Decoded $\\hat{h}$")

        ax.set_xlim(0, 224)
        ax.set_ylim(224, 0)  # image y-down convention
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.grid(alpha=0.25)

    axes[0].legend(loc="best", fontsize=7.5, frameon=True)
    fig.suptitle("Decoded V-JEPA 2 Predicted Latent Positions $\\hat{h}_{8..15}$", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_decoded_trajectories.png")
    fig.savefig(FIG_DIR / "fig3_decoded_trajectories.pdf")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(RESULTS_JSON.read_text())
    make_fig1_win_rates(data)
    make_fig2_dose_response(data)
    make_fig3_decoded_trajectories(data)
    print(f"[make_figures] Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
