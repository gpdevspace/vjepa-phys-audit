"""Predictor surprise metrics and patch-level position decoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from vjepa_phys_audit.models import FrozenVJEPABundle
from vjepa_phys_audit.rendering import RenderStyle, frames_to_tensor, make_background, render_trajectory
from vjepa_phys_audit.scenarios import CANONICAL_SIZE, EpisodeSpec


def build_union_patch_mask(
    trajectories_224: Sequence[np.ndarray],
    radius_224: float,
    grid_size: int,
    context_frames: int = 8,
    total_frames: int = 16,
    tubelet_size: int = 2,
) -> np.ndarray:
    """Boolean `(S, grid_size, grid_size)` union mask covering all patches within 1 patch of ANY candidate path."""
    n_slices = (total_frames - context_frames) // tubelet_size
    mask = np.zeros((n_slices, grid_size, grid_size), dtype=bool)
    patch_px_224 = CANONICAL_SIZE / float(grid_size)
    centers = (np.arange(grid_size, dtype=np.float64) + 0.5) * patch_px_224
    gy, gx = np.meshgrid(centers, centers, indexing="ij")
    thresh2 = (radius_224 + patch_px_224) ** 2

    for s in range(n_slices):
        f0 = context_frames + s * tubelet_size
        for f in range(f0, f0 + tubelet_size):
            for pos in trajectories_224:
                cx, cy = float(pos[f, 0]), float(pos[f, 1])
                mask[s] |= ((gx - cx) ** 2 + (gy - cy) ** 2) <= thresh2
    return mask


@dataclass
class BranchMetrics:
    """All surprise and target-representation diagnostic metrics for one branch across N episodes."""

    global_l1: np.ndarray       # (N,)
    global_l2: np.ndarray       # (N,)
    global_cos_dist: np.ndarray # (N,) 1 - cosine_similarity
    local_l1: np.ndarray        # (N,) union ball-patch L1
    local_cos_dist: np.ndarray  # (N,) union ball-patch (1 - cosine)
    target_step_l1: np.ndarray  # (N,) intrinsic temporal step ||h_{s+1} - h_s||_1 inside target_encoder
    pixel_last_mse: np.ndarray  # (N,) pixel MSE vs last context frame


def evaluate_episodes(
    bundle: FrozenVJEPABundle,
    episodes: Sequence[EpisodeSpec],
    rng: np.random.Generator,
    context_frames: int = 8,
    style: RenderStyle = "synthetic_shaded",
    batch_size: int = 8,
    dtype: torch.dtype = torch.float16,
) -> dict[str, BranchMetrics]:
    """Score all branches across `episodes` with identical visual seeds and union patch masks."""
    if not episodes:
        raise ValueError("episodes must be non-empty")
    labels = episodes[0].labels
    n_ep = len(episodes)
    g = bundle.grid_size
    n_slices = (bundle.num_frames - context_frames) // bundle.tubelet_size

    branch_clips: dict[str, list[torch.Tensor]] = {lb: [] for lb in labels}
    px_mse: dict[str, np.ndarray] = {lb: np.zeros(n_ep, dtype=np.float64) for lb in labels}
    union_masks: list[np.ndarray] = []

    from vjepa_phys_audit.rendering import render_episode_tensors

    for i, ep in enumerate(episodes):
        tensors, raw = render_episode_tensors(ep, rng, img_size=bundle.img_size, style=style)
        for lb in labels:
            branch_clips[lb].append(tensors[lb])
            fr = raw[lb].astype(np.float32) / 255.0
            px_mse[lb][i] = float(np.mean((fr[context_frames:] - fr[context_frames - 1 : context_frames]) ** 2))
        union_masks.append(
            build_union_patch_mask(
                [ep.trajectories[lb] for lb in labels],
                radius_224=ep.radius,
                grid_size=g,
                context_frames=context_frames,
                total_frames=bundle.num_frames,
                tubelet_size=bundle.tubelet_size,
            )
        )

    results: dict[str, BranchMetrics] = {}
    for lb in labels:
        g_l1, g_l2, g_cd, l_l1, l_cd, t_step = [], [], [], [], [], []
        clips = branch_clips[lb]
        for start in range(0, n_ep, batch_size):
            end = min(start + batch_size, n_ep)
            batch = torch.stack(clips[start:end])
            pred, target = bundle.forward_predict(batch, context_frames=context_frames, dtype=dtype)
            B = pred.size(0)

            l1_tok = (pred - target).abs().mean(dim=-1)  # (B, N_tgt)
            l2_tok = (pred - target).pow(2).mean(dim=-1).sqrt()
            cd_tok = 1.0 - F.cosine_similarity(pred, target, dim=-1)

            g_l1.append(l1_tok.mean(dim=-1).cpu().numpy())
            g_l2.append(l2_tok.mean(dim=-1).cpu().numpy())
            g_cd.append(cd_tok.mean(dim=-1).cpu().numpy())

            l1_map = l1_tok.view(B, n_slices, g, g).cpu().numpy()
            cd_map = cd_tok.view(B, n_slices, g, g).cpu().numpy()

            tgt_4d = target.view(B, n_slices, g * g, -1)
            step_l1 = (tgt_4d[:, 1:] - tgt_4d[:, :-1]).abs().mean(dim=(1, 2, 3)).cpu().numpy()
            t_step.append(step_l1)

            for bi in range(B):
                m = union_masks[start + bi]
                l_l1.append(float(l1_map[bi][m].mean()))
                l_cd.append(float(cd_map[bi][m].mean()))

        results[lb] = BranchMetrics(
            global_l1=np.concatenate(g_l1),
            global_l2=np.concatenate(g_l2),
            global_cos_dist=np.concatenate(g_cd),
            local_l1=np.asarray(l_l1, dtype=np.float64),
            local_cos_dist=np.asarray(l_cd, dtype=np.float64),
            target_step_l1=np.concatenate(t_step),
            pixel_last_mse=px_mse[lb],
        )

    return results


@dataclass
class PatchBallProbe:
    """Linear ridge patch-occupancy decoder trained on frozen `target_encoder` tokens."""

    weights: np.ndarray  # (D,) float64
    bias: float
    grid_size: int
    val_r2_px: float
    val_mae_px: float

    def decode_positions(self, tokens_sggd: np.ndarray, temp: float = 0.25) -> np.ndarray:
        """Decode `(S, G, G, D)` -> `(S, 2)` `(x, y)` coordinates in `[0, 224]^2` via soft-argmax."""
        scores = tokens_sggd @ self.weights + self.bias  # (S, G, G)
        S, G, _ = scores.shape
        flat = scores.reshape(S, G * G) / max(temp, 1e-4)
        flat = flat - flat.max(axis=1, keepdims=True)
        probs = np.exp(flat)
        probs /= probs.sum(axis=1, keepdims=True)
        probs = probs.reshape(S, G, G)

        patch_px = CANONICAL_SIZE / float(G)
        centers = (np.arange(G, dtype=np.float64) + 0.5) * patch_px
        gy, gx = np.meshgrid(centers, centers, indexing="ij")
        x_hat = (probs * gx[None, :, :]).sum(axis=(1, 2))
        y_hat = (probs * gy[None, :, :]).sum(axis=(1, 2))
        return np.stack([x_hat, y_hat], axis=1)


def fit_patch_ball_probe(
    bundle: FrozenVJEPABundle,
    n_train_clips: int = 80,
    n_val_clips: int = 20,
    seed: int = 1234,
    style: RenderStyle = "synthetic_shaded",
    ridge_alpha: float = 100.0,
    dtype: torch.dtype = torch.float16,
) -> PatchBallProbe:
    """Fit a lightweight patch-level Gaussian ball-occupancy ridge probe on `target_encoder` tokens."""
    rng = np.random.default_rng(seed)
    G = bundle.grid_size
    patch_px = CANONICAL_SIZE / float(G)
    centers = (np.arange(G, dtype=np.float64) + 0.5) * patch_px
    gy, gx = np.meshgrid(centers, centers, indexing="ij")

    def collect(n_clips: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        clips = []
        gt_pos_slices = []  # (n_clips, 8, 2)
        for _ in range(n_clips):
            radius = float(rng.uniform(13.0, 17.0))
            margin = radius + 12.0
            # Random smooth linear or gently curved motion across workspace
            p0 = rng.uniform(margin + 20.0, CANONICAL_SIZE - margin - 20.0, size=2)
            v = rng.uniform(-5.5, 5.5, size=2)
            ts = np.arange(16, dtype=np.float64)[:, None]
            pos = np.clip(p0[None, :] + v[None, :] * (ts - 7.5), margin, CANONICAL_SIZE - margin)
            bg = make_background(rng, img_size=bundle.img_size, style=style)
            col = rng.uniform(0.15, 0.92, size=3).astype(np.float32)
            col[int(rng.integers(0, 3))] = float(rng.uniform(0.82, 1.0))
            wall_x = float(rng.integers(102, 123)) if rng.uniform() < 0.25 else None
            fr = render_trajectory(pos, bg, radius, col, wall_x_224=wall_x, style=style)
            clips.append(frames_to_tensor(fr))
            # Tubelet midpoint positions: slices 0..7 correspond to frames (0,1), (2,3), ..., (14,15)
            slice_pos = 0.5 * (pos[0::2] + pos[1::2])
            gt_pos_slices.append(slice_pos)

        feats = []
        for i in range(0, n_clips, 8):
            batch = torch.stack(clips[i : i + 8])
            h = bundle.encode_target_full(batch, dtype=dtype).cpu().numpy()  # (B, 8, G, G, D)
            feats.append(h)
        H_all = np.concatenate(feats, axis=0)  # (N, 8, G, G, D)
        P_all = np.stack(gt_pos_slices, axis=0)  # (N, 8, 2)

        # Target heatmap: Gaussian centered at true slice ball position (sigma = 14 px)
        sigma2 = 14.0 ** 2
        Y_all = np.exp(
            -((gx[None, None, :, :] - P_all[:, :, 0:1, None]) ** 2 + (gy[None, None, :, :] - P_all[:, :, 1:2, None]) ** 2)
            / (2.0 * sigma2)
        )
        return H_all, Y_all, P_all

    H_tr, Y_tr, _ = collect(n_train_clips)
    H_va, _, P_va = collect(n_val_clips)

    X = H_tr.reshape(-1, bundle.embed_dim).astype(np.float64)
    y = Y_tr.reshape(-1).astype(np.float64)
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    yc = y - y_mean

    # Closed-form ridge regression in D=1024
    A = Xc.T @ Xc + ridge_alpha * np.eye(bundle.embed_dim, dtype=np.float64)
    w = np.linalg.solve(A, Xc.T @ yc)
    b = y_mean - float(x_mean @ w)

    # Calibrate soft-argmax temperature on validation set
    best_mae = 1e9
    best_r2 = -1e9
    probe = PatchBallProbe(weights=w, bias=b, grid_size=G, val_r2_px=0.0, val_mae_px=0.0)
    gt_flat = P_va.reshape(-1, 2)
    for temp in (0.10, 0.15, 0.25, 0.40):
        preds = np.stack([probe.decode_positions(H_va[i], temp=temp) for i in range(n_val_clips)], axis=0).reshape(-1, 2)
        mae = float(np.mean(np.linalg.norm(preds - gt_flat, axis=1)))
        ss_res = float(np.sum((preds - gt_flat) ** 2))
        ss_tot = float(np.sum((gt_flat - gt_flat.mean(axis=0, keepdims=True)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        if mae < best_mae:
            best_mae = mae
            best_r2 = r2
            best_temp = temp

    probe = PatchBallProbe(weights=w, bias=b, grid_size=G, val_r2_px=best_r2, val_mae_px=best_mae)
    probe._best_temp = best_temp  # type: ignore[attr-defined]
    return probe


@torch.no_grad()
def decode_predicted_futures(
    bundle: FrozenVJEPABundle,
    probe: PatchBallProbe,
    episodes: Sequence[EpisodeSpec],
    rng: np.random.Generator,
    context_frames: int = 8,
    style: RenderStyle = "synthetic_shaded",
    batch_size: int = 8,
    dtype: torch.dtype = torch.float16,
) -> np.ndarray:
    """Decode `(N, S, 2)` predicted `(x, y)` coordinates from `predictor(encoder(x_{0..7}))`."""
    from vjepa_phys_audit.rendering import render_episode_tensors

    first_label = episodes[0].labels[0]
    clips = []
    for ep in episodes:
        tensors, _ = render_episode_tensors(ep, rng, img_size=bundle.img_size, style=style)
        clips.append(tensors[first_label])

    G = bundle.grid_size
    n_slices = (bundle.num_frames - context_frames) // bundle.tubelet_size
    temp = getattr(probe, "_best_temp", 0.25)
    decoded = []

    for start in range(0, len(clips), batch_size):
        batch = torch.stack(clips[start : start + batch_size])
        pred, _ = bundle.forward_predict(batch, context_frames=context_frames, dtype=dtype)
        pred_np = pred.view(pred.size(0), n_slices, G, G, bundle.embed_dim).cpu().numpy()
        for bi in range(pred_np.shape[0]):
            decoded.append(probe.decode_positions(pred_np[bi], temp=temp))

    return np.stack(decoded, axis=0)  # (N, S, 2)
