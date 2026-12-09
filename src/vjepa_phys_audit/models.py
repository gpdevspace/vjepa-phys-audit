"""Loaders for frozen V-JEPA 1 (ViT-L/16, 224px) and V-JEPA 2 (ViT-L/16, 256px) checkpoints."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[2]

VJEPA1_VITL_URL = "https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar"
VJEPA1_GITHUB_ZIP = "https://github.com/facebookresearch/jepa/archive/refs/heads/main.zip"

VJEPA2_VITL_URL = "https://dl.fbaipublicfiles.com/vjepa2/vitl.pt"
VJEPA2_GITHUB_ZIP = "https://github.com/facebookresearch/vjepa2/archive/refs/heads/main.zip"


def _ensure_hub_repo(folder_name: str, zip_url: str) -> Path:
    """Return cached GitHub source tree inside `torch.hub.get_dir()`, downloading if needed."""
    hub_root = Path(torch.hub.get_dir())
    target = hub_root / folder_name
    if target.exists():
        return target
    hub_root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(zip_url) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        extracted_name = zf.namelist()[0].split("/")[0]
        zf.extractall(hub_root)
    extracted = hub_root / extracted_name
    if extracted != target and extracted.exists():
        extracted.rename(target)
    return target


def _resolve_vjepa1_sources() -> tuple[Path | None, Path | None]:
    """Locate local V-JEPA 1 vendored source and converted safetensors if present."""
    candidates = []
    env_dir = os.environ.get("VJEPA1_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([REPO_ROOT, REPO_ROOT.parent / "VJEPA", REPO_ROOT.parent.parent / "VJEPA"])

    src_dir: Path | None = None
    ckpt_dir: Path | None = None
    for base in candidates:
        if src_dir is None and (base / "src" / "vjepa" / "third_party" / "jepa").exists():
            src_dir = base / "src"
        cand_ckpt = base / "checkpoints" / "vitl16" if (base / "checkpoints" / "vitl16").exists() else base
        if ckpt_dir is None and (cand_ckpt / "target_encoder.safetensors").exists():
            ckpt_dir = cand_ckpt
    return src_dir, ckpt_dir


def _clean_state_keys(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}


@dataclass(frozen=True)
class FrozenVJEPABundle:
    """Frozen `(encoder, target_encoder, predictor)` bundle for V-JEPA 1 or V-JEPA 2."""

    family: Literal["vjepa1", "vjepa2"]
    name: str
    img_size: int
    patch_size: int
    tubelet_size: int
    num_frames: int
    embed_dim: int
    encoder: nn.Module
    target_encoder: nn.Module
    predictor: nn.Module
    device: torch.device

    @property
    def grid_size(self) -> int:
        return self.img_size // self.patch_size

    def time_masks(self, context_frames: int, total_frames: int = 16, batch_size: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Token index masks `(ctx_mask, tgt_mask)` of shape `(B, N_ctx)` and `(B, N_tgt)` in `(t, h, w)` order."""
        if context_frames % self.tubelet_size != 0 or not (0 < context_frames < total_frames):
            raise ValueError(f"context_frames={context_frames} must be a multiple of {self.tubelet_size} in (0, {total_frames})")
        per_slice = self.grid_size * self.grid_size
        n_ctx = per_slice * (context_frames // self.tubelet_size)
        n_tot = per_slice * (total_frames // self.tubelet_size)
        idx = torch.arange(n_tot, device=self.device)
        ctx = idx[:n_ctx].unsqueeze(0).repeat(batch_size, 1)
        tgt = idx[n_ctx:].unsqueeze(0).repeat(batch_size, 1)
        return ctx, tgt

    @torch.no_grad()
    def forward_predict(
        self,
        x: torch.Tensor,
        context_frames: int = 8,
        dtype: torch.dtype = torch.float16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(pred, target)` representations `(B, N_tgt, D)` for frames `[context_frames:]`."""
        B, _, T, H, W = x.shape
        if H != self.img_size or W != self.img_size:
            raise ValueError(f"{self.name} expects {self.img_size}x{self.img_size}, got {H}x{W}")
        ctx, tgt = self.time_masks(context_frames, total_frames=T, batch_size=B)
        x_dev = x.to(self.device)

        use_amp = dtype != torch.float32 and self.device.type in ("mps", "cuda")
        amp_ctx = torch.autocast(device_type=self.device.type, dtype=dtype) if use_amp else nullcontext()

        with amp_ctx:
            h_full = self.target_encoder(x_dev)
            h_full = F.layer_norm(h_full, (h_full.size(-1),))
            n_ctx = ctx.size(1)
            target = h_full[:, n_ctx:]

            z_ctx = self.encoder(x_dev, masks=[ctx])
            if self.family == "vjepa1":
                pred = self.predictor(z_ctx, target, [ctx], [tgt], mask_index=0)
            else:
                # In vitl.pt, mask_tokens[0] holds the trained token (norm=0.769); indices 1..9 are zero.
                pred = self.predictor(z_ctx, masks_x=[ctx], masks_y=[tgt], mask_index=0)

        return pred.float(), target.float()

    @torch.no_grad()
    def encode_target_full(self, x: torch.Tensor, dtype: torch.dtype = torch.float16) -> torch.Tensor:
        """Layer-normalized `target_encoder(x)` features shaped `(B, T//2, G, G, D)`."""
        B, _, T, H, W = x.shape
        x_dev = x.to(self.device)
        use_amp = dtype != torch.float32 and self.device.type in ("mps", "cuda")
        amp_ctx = torch.autocast(device_type=self.device.type, dtype=dtype) if use_amp else nullcontext()
        with amp_ctx:
            h = self.target_encoder(x_dev)
            h = F.layer_norm(h, (h.size(-1),))
        g = self.grid_size
        return h.float().view(B, T // self.tubelet_size, g, g, self.embed_dim)


def load_vjepa1_vitl16(
    device: torch.device | str = "mps",
    ckpt_dir: Path | None = None,
) -> FrozenVJEPABundle:
    """Load frozen V-JEPA 1 ViT-L/16 (224px, 16 frames)."""
    local_src, local_ckpt = _resolve_vjepa1_sources()
    if ckpt_dir is None:
        ckpt_dir = local_ckpt

    if local_src is not None:
        if str(local_src) not in sys.path:
            sys.path.insert(0, str(local_src))
        from vjepa.third_party.jepa.models import vision_transformer as vit1
        from vjepa.third_party.jepa.models.predictor import vit_predictor as vit_pred1
    else:
        jepa_repo = _ensure_hub_repo("facebookresearch_jepa_main", VJEPA1_GITHUB_ZIP)
        if str(jepa_repo) not in sys.path:
            sys.path.insert(0, str(jepa_repo))
        import src.models.vision_transformer as vit1  # type: ignore[no-redef]
        from src.models.predictor import vit_predictor as vit_pred1  # type: ignore[no-redef]

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "sdp_kernel"):
        torch.backends.cuda.sdp_kernel = lambda *a, **kw: nullcontext()  # type: ignore[assignment]

    dev = torch.device(device)
    enc_kw = dict(img_size=224, patch_size=16, num_frames=16, tubelet_size=2, uniform_power=True)
    encoder = vit1.vit_large(**enc_kw)
    target_encoder = vit1.vit_large(**enc_kw)
    predictor = vit_pred1(
        img_size=224,
        patch_size=16,
        num_frames=16,
        tubelet_size=2,
        embed_dim=target_encoder.embed_dim,
        predictor_embed_dim=384,
        depth=12,
        num_heads=target_encoder.num_heads,
        uniform_power=True,
        use_mask_tokens=True,
        num_mask_tokens=2,
        zero_init_mask_tokens=True,
    )

    if ckpt_dir is not None and (ckpt_dir / "target_encoder.safetensors").exists():
        encoder.load_state_dict(load_file(str(ckpt_dir / "encoder.safetensors")), strict=True)
        target_encoder.load_state_dict(load_file(str(ckpt_dir / "target_encoder.safetensors")), strict=True)
        predictor.load_state_dict(load_file(str(ckpt_dir / "predictor.safetensors")), strict=True)
    else:
        raw = torch.hub.load_state_dict_from_url(VJEPA1_VITL_URL, map_location="cpu")
        encoder.load_state_dict(_clean_state_keys(raw["encoder"]), strict=True)
        target_encoder.load_state_dict(_clean_state_keys(raw["target_encoder"]), strict=True)
        predictor.load_state_dict(_clean_state_keys(raw["predictor"]), strict=True)

    for m in (encoder, target_encoder, predictor):
        m.requires_grad_(False).eval().to(dev)

    return FrozenVJEPABundle(
        family="vjepa1",
        name="V-JEPA 1 (ViT-L/16, 224px)",
        img_size=224,
        patch_size=16,
        tubelet_size=2,
        num_frames=16,
        embed_dim=1024,
        encoder=encoder,
        target_encoder=target_encoder,
        predictor=predictor,
        device=dev,
    )


def load_vjepa2_vitl16(
    device: torch.device | str = "mps",
    hub_dir: Path | None = None,
) -> FrozenVJEPABundle:
    """Load frozen V-JEPA 2 ViT-L/16 (256px, 3D RoPE)."""
    if hub_dir is None:
        env_hub = os.environ.get("VJEPA2_HUB_DIR")
        hub_dir = Path(env_hub) if env_hub else _ensure_hub_repo("facebookresearch_vjepa2_main", VJEPA2_GITHUB_ZIP)

    hub_str = str(hub_dir)
    if hub_str not in sys.path:
        sys.path.insert(0, hub_str)

    import src.models.utils.modules as vj2_modules
    from src.models import predictor as vit_pred2
    from src.models import vision_transformer as vit2

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "sdp_kernel"):
        torch.backends.cuda.sdp_kernel = lambda *a, **kw: nullcontext()  # type: ignore[assignment]

    dev = torch.device(device)
    enc_kw = dict(
        patch_size=16,
        img_size=(256, 256),
        num_frames=64,
        tubelet_size=2,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
    )
    encoder = vit2.vit_large(**enc_kw)
    target_encoder = vit2.vit_large(**enc_kw)
    predictor = vit_pred2.vit_predictor(
        img_size=(256, 256),
        patch_size=16,
        use_mask_tokens=True,
        embed_dim=encoder.embed_dim,
        predictor_embed_dim=384,
        out_embed_dim=None,
        num_frames=64,
        tubelet_size=2,
        depth=12,
        num_heads=12,
        num_mask_tokens=10,
        use_rope=True,
        uniform_power=False,
        use_sdpa=True,
        use_silu=False,
        wide_silu=True,
    )

    state = torch.hub.load_state_dict_from_url(VJEPA2_VITL_URL, map_location="cpu")
    encoder.load_state_dict(_clean_state_keys(state["encoder"]), strict=True)
    target_encoder.load_state_dict(_clean_state_keys(state["target_encoder"]), strict=True)
    predictor.load_state_dict(_clean_state_keys(state["predictor"]), strict=True)

    mt0_norm = float(predictor.mask_tokens[0].detach().float().norm().item())
    if mt0_norm < 0.5:
        raise RuntimeError(f"Unexpected mask_tokens[0] norm ({mt0_norm:.4f})")

    for m in (encoder, target_encoder, predictor):
        m.requires_grad_(False).eval().to(dev)
    _ = vj2_modules

    return FrozenVJEPABundle(
        family="vjepa2",
        name="V-JEPA 2 (ViT-L/16, 256px)",
        img_size=256,
        patch_size=16,
        tubelet_size=2,
        num_frames=16,
        embed_dim=1024,
        encoder=encoder,
        target_encoder=target_encoder,
        predictor=predictor,
        device=dev,
    )
