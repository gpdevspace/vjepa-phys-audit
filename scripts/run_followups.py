"""Follow-up diagnostics:
1. Encoder vs. predictor kinematic order probing (position, velocity, acceleration R^2).
2. Fine-grained low-g transition sweep (g from 0.03 to 2.00 px/frame^2) with raw per-episode scores.
3. Checkpoint SHA-256 hashes and runtime environment provenance.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch

from vjepa_phys_audit.models import (
    FrozenVJEPABundle,
    VJEPA1_VITL_URL,
    VJEPA2_VITL_URL,
    _resolve_vjepa1_sources,
    load_vjepa1_vitl16,
    load_vjepa2_vitl16,
)
from vjepa_phys_audit.rendering import frames_to_tensor, make_background, render_trajectory
from vjepa_phys_audit.scenarios import CANONICAL_SIZE, gen_gravity_fixed_g
from vjepa_phys_audit.stats import paired_comparison
from vjepa_phys_audit.surprise import evaluate_episodes

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_provenance() -> dict[str, Any]:
    prov: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "numpy": np.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "checkpoints": {},
    }

    vj2_pt = Path(torch.hub.get_dir()) / "checkpoints" / "vitl.pt"
    if vj2_pt.exists():
        prov["checkpoints"]["vjepa2_vitl16"] = {
            "url": VJEPA2_VITL_URL,
            "filename": vj2_pt.name,
            "size_bytes": vj2_pt.stat().st_size,
            "sha256": sha256_file(vj2_pt),
        }

    _, vj1_dir = _resolve_vjepa1_sources()
    if vj1_dir is not None:
        parts = {}
        for part in ("encoder.safetensors", "target_encoder.safetensors", "predictor.safetensors"):
            p = vj1_dir / part
            if p.exists():
                parts[part] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
        prov["checkpoints"]["vjepa1_vitl16"] = {
            "url": VJEPA1_VITL_URL,
            "parts": parts,
        }
    return prov


def sample_kinematic_dataset(
    n_clips: int,
    img_size: int,
    seed: int,
) -> tuple[list[torch.Tensor], dict[str, np.ndarray]]:
    """Sample parabolic trajectories where acceleration a_y is independent of boundary velocity v_y(7)."""
    rng = np.random.default_rng(seed)
    ts = np.arange(16, dtype=np.float64)
    clips: list[torch.Tensor] = []
    pos7, vel7, acc_y = [], [], []

    for _ in range(n_clips):
        radius = float(rng.uniform(13.0, 16.0))
        margin = radius + 10.0
        for _attempt in range(2000):
            x7 = float(rng.uniform(75.0, 149.0))
            y7 = float(rng.uniform(75.0, 149.0))
            vx = float(rng.uniform(-5.5, 5.5))
            vy7 = float(rng.uniform(-4.5, 4.5))
            ay = float(rng.uniform(-2.0, 2.0))

            dt = ts - 7.0
            xs = x7 + vx * dt
            ys = y7 + vy7 * dt + 0.5 * ay * dt * dt
            if xs.min() >= margin and xs.max() <= CANONICAL_SIZE - margin and ys.min() >= margin and ys.max() <= CANONICAL_SIZE - margin:
                bg = make_background(rng, img_size=img_size, style="synthetic_shaded")
                col = rng.uniform(0.15, 0.92, size=3).astype(np.float32)
                col[int(rng.integers(0, 3))] = float(rng.uniform(0.82, 1.0))
                pos = np.stack([xs, ys], axis=1)
                fr = render_trajectory(pos, bg, radius, col, style="synthetic_shaded")
                clips.append(frames_to_tensor(fr))
                pos7.append([x7, y7])
                vel7.append([vx, vy7])
                acc_y.append([ay])
                break
        else:
            raise RuntimeError("Failed to sample kinematic probe clip")

    targets = {
        "pos7": np.asarray(pos7, dtype=np.float64),
        "vel7": np.asarray(vel7, dtype=np.float64),
        "acc_y": np.asarray(acc_y, dtype=np.float64),
    }
    return clips, targets


def fit_cv_ridge_r2(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
) -> dict[str, float]:
    """Standardize features on train split, select ridge alpha via 5-fold CV, and return test R^2 / RMSE."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd

    ymu = Y_tr.mean(axis=0, keepdims=True)
    Ytr_c = Y_tr - ymu

    # Dual ridge (N x N Gram matrix) is exact and fast when D > N
    n_tr = Xtr.shape[0]
    alphas = np.logspace(-1, 6, 15)
    fold_ids = np.arange(n_tr) % 5

    best_alpha = float(alphas[0])
    best_cv_mse = float("inf")
    for alpha in alphas:
        val_sq = 0.0
        for f in range(5):
            va_m = fold_ids == f
            tr_m = ~va_m
            Xa, Ya = Xtr[tr_m], Ytr_c[tr_m]
            Xb, Yb = Xtr[va_m], Ytr_c[va_m]
            K = Xa @ Xa.T + alpha * np.eye(Xa.shape[0], dtype=np.float64)
            dual = np.linalg.solve(K, Ya)
            pred_b = (Xb @ Xa.T) @ dual
            val_sq += float(np.sum((pred_b - Yb) ** 2))
        if val_sq < best_cv_mse:
            best_cv_mse = val_sq
            best_alpha = float(alpha)

    K_full = Xtr @ Xtr.T + best_alpha * np.eye(n_tr, dtype=np.float64)
    dual_full = np.linalg.solve(K_full, Ytr_c)
    Y_pred = (Xte @ Xtr.T) @ dual_full + ymu

    ss_res = float(np.sum((Y_pred - Y_te) ** 2))
    ss_tot = float(np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rmse = float(np.sqrt(np.mean((Y_pred - Y_te) ** 2)))
    return {"r2": r2, "rmse": rmse, "best_alpha": best_alpha}


@torch.no_grad()
def extract_enc_and_pred_features(
    bundle: FrozenVJEPABundle,
    clips: list[torch.Tensor],
    batch_size: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract concatenated per-slice mean-pooled features from frozen context encoder and predictor."""
    g = bundle.grid_size
    enc_feats, pred_feats = [], []
    for i in range(0, len(clips), batch_size):
        batch = torch.stack(clips[i : i + batch_size])
        B = batch.size(0)
        ctx, tgt = bundle.time_masks(8, total_frames=16, batch_size=B)
        x_dev = batch.to(bundle.device)
        with torch.autocast(device_type=bundle.device.type, dtype=torch.float16):
            z_ctx = bundle.encoder(x_dev, masks=[ctx])
            if bundle.family == "vjepa1":
                dummy_tgt = torch.empty((B, tgt.size(1), bundle.embed_dim), device=bundle.device, dtype=z_ctx.dtype)
                p_out = bundle.predictor(z_ctx, dummy_tgt, [ctx], [tgt], mask_index=0)
            else:
                p_out = bundle.predictor(z_ctx, masks_x=[ctx], masks_y=[tgt], mask_index=0)

        # Pool spatially per temporal slice -> (B, 4, D) -> flatten (B, 4*D)
        z_s = z_ctx.float().view(B, 4, g * g, bundle.embed_dim).mean(dim=2).reshape(B, -1).cpu().numpy()
        p_s = p_out.float().view(B, 4, g * g, bundle.embed_dim).mean(dim=2).reshape(B, -1).cpu().numpy()
        enc_feats.append(z_s)
        pred_feats.append(p_s)

    return np.concatenate(enc_feats, axis=0), np.concatenate(pred_feats, axis=0)


def run_kinematic_order_probe(bundle: FrozenVJEPABundle) -> dict[str, Any]:
    tr_clips, tr_y = sample_kinematic_dataset(120, bundle.img_size, seed=7101)
    te_clips, te_y = sample_kinematic_dataset(60, bundle.img_size, seed=7202)

    corr_vy_ay = float(np.corrcoef(tr_y["vel7"][:, 1], tr_y["acc_y"][:, 0])[0, 1])
    X_enc_tr, X_prd_tr = extract_enc_and_pred_features(bundle, tr_clips)
    X_enc_te, X_prd_te = extract_enc_and_pred_features(bundle, te_clips)

    res: dict[str, Any] = {
        "n_train": 120,
        "n_test": 60,
        "train_corr_vy7_ay": corr_vy_ay,
        "encoder": {},
        "predictor": {},
    }
    for key in ("pos7", "vel7", "acc_y"):
        res["encoder"][key] = fit_cv_ridge_r2(X_enc_tr, tr_y[key], X_enc_te, te_y[key])
        res["predictor"][key] = fit_cv_ridge_r2(X_prd_tr, tr_y[key], X_prd_te, te_y[key])

    print(
        f"  [{bundle.family} Probe] Encoder R^2: pos={res['encoder']['pos7']['r2']:.3f}, "
        f"vel={res['encoder']['vel7']['r2']:.3f}, acc={res['encoder']['acc_y']['r2']:.3f} | "
        f"Predictor R^2: pos={res['predictor']['pos7']['r2']:.3f}, "
        f"vel={res['predictor']['vel7']['r2']:.3f}, acc={res['predictor']['acc_y']['r2']:.3f}",
        flush=True,
    )
    return res


def run_low_g_transition(bundle: FrozenVJEPABundle) -> list[dict[str, Any]]:
    levels = (0.03, 0.06, 0.12, 0.25, 0.50, 1.00, 2.00)
    rows = []
    for idx, g_val in enumerate(levels):
        seed = 8100 + idx
        ep_rng = np.random.default_rng(seed)
        episodes = [gen_gravity_fixed_g(ep_rng, g=g_val) for _ in range(20)]
        vis_rng = np.random.default_rng(seed + 5000)
        metrics = evaluate_episodes(bundle, episodes, vis_rng, style="synthetic_shaded", batch_size=10)
        cmp_loc = paired_comparison(metrics["linear_0g"].local_l1, metrics["true_pos_g"].local_l1)
        end_px = 0.5 * g_val * (8.0 ** 2)
        rows.append(
            {
                "g": g_val,
                "end_divergence_px": end_px,
                "local_l1": cmp_loc,
                "raw_true_local_l1": metrics["true_pos_g"].local_l1.tolist(),
                "raw_linear_local_l1": metrics["linear_0g"].local_l1.tolist(),
            }
        )
        print(
            f"  [{bundle.family} Low-g={g_val:.2f} ({end_px:4.1f}px)] win={cmp_loc['win_rate']*100:5.1f}% "
            f"(d={cmp_loc['mean_diff']:+.4f}, p={cmp_loc['sign_test_p']:.2e})",
            flush=True,
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print("[run_followups] Collecting checkpoint SHA-256 hashes and environment info...", flush=True)
    out: dict[str, Any] = {
        "provenance": collect_provenance(),
        "kinematic_order_probe": {},
        "vjepa2_low_g_transition": [],
    }

    b1 = load_vjepa1_vitl16(device=device)
    out["kinematic_order_probe"]["vjepa1"] = run_kinematic_order_probe(b1)
    del b1
    if device.type == "mps":
        torch.mps.empty_cache()

    b2 = load_vjepa2_vitl16(device=device)
    out["kinematic_order_probe"]["vjepa2"] = run_kinematic_order_probe(b2)
    out["vjepa2_low_g_transition"] = run_low_g_transition(b2)
    del b2
    if device.type == "mps":
        torch.mps.empty_cache()

    out["elapsed_sec"] = time.perf_counter() - t0
    dest = RESULTS_DIR / "followup_results.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"[run_followups] Saved {dest} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
