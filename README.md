# Frozen V-JEPA 1 and V-JEPA 2: Kinematic Trajectory Evaluation

Controlled 16-frame kinematic benchmarks testing whether frozen **V-JEPA 1 (`ViT-L/16`, 224px)** and **V-JEPA 2 (`ViT-L/16`, 256px)** predictors distinguish second-order mechanics (gravity, constant-speed circular orbits, elastic wall rebounds) from first-order constant-velocity tangent continuations.

## Setup

Requires Python `>= 3.12`, [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` (optional, only for rendering `evidence/` MP4 clips). Pretrained checkpoints are fetched automatically from Meta's public model hosts on first run and cached under `~/.cache/torch/hub/`.

```bash
uv sync --extra dev
uv run pytest -q
```

Optional environment variables:
- `VJEPA1_DIR`: path to a local V-JEPA 1 directory containing pre-converted `checkpoints/vitl16/{encoder,target_encoder,predictor}.safetensors` (skips downloading `vitl16.pth.tar`).
- `INTPHYS_DEV_DIR`: path to local IntPhys 2019 `dev/` frames used by the `intphys_3d_textured` background suite (falls back to a procedural perspective floor/sky scene if unset).

## Running

| Command | Description |
| :--- | :--- |
| `uv run pytest -q` | Verify context-frame identity, speed invariants, boundary margins, mask symmetry, and binomial statistics |
| `uv run python scripts/run_audit.py` | Run the V-JEPA 1 and V-JEPA 2 evaluation suites and write `results/audit_results.json` + `results/summary_report.md` |
| `uv run python scripts/run_followups.py` | Run encoder-vs-predictor kinematic order probes, low-$g$ transition sweep, and checkpoint SHA-256 provenance (`results/followup_results.json`) |
| `uv run python scripts/run_controls.py` | Run $C=12$ short-horizon, co-planar floor-contact wall bounce, displacement-matched gravity, delayed-contact, and predictor-probe controls (`results/controls_results.json`) |
| `uv run python scripts/make_figures.py` | Plot diagnostic figures under `results/figures/` |
| `uv run python scripts/make_evidence.py` | Render side-by-side MP4 clips with synchronized per-frame local surprise curves under `evidence/` |

## Structure

- `src/vjepa_phys_audit/models.py` — `strict=True` checkpoint loaders and temporal context/target masking for V-JEPA 1 and V-JEPA 2 (`mask_index=0`).
- `src/vjepa_phys_audit/scenarios.py` — 16-frame trajectory generators (`gravity_apex`, `gravity_downward`, `gravity_disp_matched`, `circular_orbit`, `straight_inertia`, `wall_bounce`, `floor_wall_bounce`, `gravity_fixed_g`) with shared context frames.
- `src/vjepa_phys_audit/rendering.py` — Native-resolution (`224px` / `256px`) sphere rendering (`synthetic_shaded`, `intphys_3d_textured`, and `floor_room`).
- `src/vjepa_phys_audit/surprise.py` — Global and union-mask localized $L_1$, $L_2$, and cosine distance metrics, target-encoder step-norm diagnostics, and ridge patch-occupancy decoding.
- `src/vjepa_phys_audit/stats.py` — Paired win rates, exact two-sided binomial sign tests, bootstrap confidence intervals, and paired $d_z$.

## Summary of Measured Results (`C = 8`, Localized $L_1$ / Cosine)

Pairwise win rates `P(Surprise(linear/pass-through) > Surprise(true))` across `N = 40` matched episodes per scenario:

| Scenario | V-JEPA 1 (`ViT-L/16`) | V-JEPA 2 (`ViT-L/16`) | V-JEPA 2 (`intphys_3d_textured`, `N = 25`) |
| :--- | :---: | :---: | :---: |
| `straight_inertia` (control) | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| `gravity_apex` | 2.5% / 0.0% | 0.0% / 0.0% | — |
| `gravity_downward` | 0.0% / 0.0% | 5.0% / 2.5% | 0.0% / 0.0% |
| `circular_orbit` (equal speed) | 15.0% / 17.5% | 0.0% / 0.0% | 0.0% / 0.0% |
| `wall_bounce` | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |

## License

Code in this repository is for research evaluation. Pretrained V-JEPA 1 and V-JEPA 2 weights are downloaded from Meta's official releases and remain subject to their respective upstream licenses.
