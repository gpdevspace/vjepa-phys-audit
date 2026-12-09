# Evaluation Summary: Frozen V-JEPA 1 and V-JEPA 2

## 1. Core Suite (`N = 40` matched episodes per scenario, `C = 8`)

Values show `P(Surprise(alt) > Surprise(ref))` (`100%` prefers `ref`; `0%` prefers `alt`).

| Scenario | Comparison | V-JEPA 1 Local L1 | V-JEPA 1 Local Cos | V-JEPA 2 Local L1 | V-JEPA 2 Local Cos | V-JEPA 2 Global L1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| gravity_apex | Gravity Apex (`0g` Tangent vs `+g`) | **2.5%** | 0.0% | **0.0%** | 0.0% | 0.0% |
| gravity_apex | Gravity Apex (`-g` Anti-Grav vs `+g`) | **77.5%** | 75.0% | **12.5%** | 5.0% | 5.0% |
| gravity_apex | Gravity Apex (4-Frame Chord vs `+g`) | **67.5%** | 50.0% | **10.0%** | 2.5% | 2.5% |
| gravity_downward | Gravity Downward-Only (`0g` vs `+g`) | **0.0%** | 0.0% | **5.0%** | 2.5% | 2.5% |
| gravity_downward | Gravity Downward-Only (`-g` vs `+g`) | **2.5%** | 2.5% | **35.0%** | 27.5% | 40.0% |
| circular_orbit | Circular Orbit (`0` Tangent vs `+ω`, equal speed) | **15.0%** | 17.5% | **0.0%** | 0.0% | 2.5% |
| circular_orbit | Circular Orbit (`-ω` Reverse vs `+ω`, equal speed) | **72.5%** | 82.5% | **22.5%** | 12.5% | 7.5% |
| straight_inertia | Straight Control (`+g` Curve vs `0g` Straight) | **100.0%** | 100.0% | **100.0%** | 100.0% | 100.0% |
| straight_inertia | Straight Control (`-g` Curve vs `0g` Straight) | **100.0%** | 100.0% | **100.0%** | 100.0% | 100.0% |
| wall_bounce | Wall Bounce (Ghost Pass-Through vs Bounce) | **0.0%** | 0.0% | **0.0%** | 0.0% | 0.0% |
| wall_bounce | Wall Bounce (Static Freeze vs Bounce) | **67.5%** | 20.0% | **70.0%** | 52.5% | 65.0% |

## 2. 3D Room + Textured Sphere Suite (`N = 25` per scenario)

| Scenario | Comparison | V-JEPA 1 Local L1 | V-JEPA 2 Local L1 | V-JEPA 2 Local Cos |
| :--- | :--- | :---: | :---: | :---: |
| gravity_downward | `linear_0g_vs_true_pos_g` | **0.0%** | **0.0%** | 0.0% |
| circular_orbit | `linear_tan_vs_true_orbit` | **36.0%** | **0.0%** | 0.0% |
| straight_inertia | `curve_down_vs_true_straight` | **100.0%** | **100.0%** | 100.0% |
| wall_bounce | `pass_through_vs_true_bounce` | **0.0%** | **0.0%** | 0.0% |

## 3. Patch-Occupancy Position Decoding (`N = 30` per scenario)

Soft-argmax `(x_hat, y_hat)` decoded from `predictor(encoder(x_{0..7}))`.

| Model | Probe Val R^2 / MAE | Scenario | Dist to True (px) | Dist to Linear/Pass (px) | % Closer to Linear/Pass |
| :--- | :---: | :--- | :---: | :---: | :---: |
| V-JEPA 1 (ViT-L/16, 224px) | 0.995 / 3.8px | `gravity_apex` | 25.1 px | **22.0 px** | **73.3%** |
| V-JEPA 1 (ViT-L/16, 224px) | 0.995 / 3.8px | `gravity_downward` | 33.9 px | **24.3 px** | **100.0%** |
| V-JEPA 1 (ViT-L/16, 224px) | 0.995 / 3.8px | `circular_orbit` | 28.6 px | **41.0 px** | **0.0%** |
| V-JEPA 1 (ViT-L/16, 224px) | 0.995 / 3.8px | `wall_bounce` | 37.5 px | **18.5 px** | **100.0%** |
| V-JEPA 2 (ViT-L/16, 256px) | 0.996 / 3.2px | `gravity_apex` | 22.9 px | **17.8 px** | **76.7%** |
| V-JEPA 2 (ViT-L/16, 256px) | 0.996 / 3.2px | `gravity_downward` | 29.5 px | **21.2 px** | **100.0%** |
| V-JEPA 2 (ViT-L/16, 256px) | 0.996 / 3.2px | `circular_orbit` | 22.9 px | **36.7 px** | **0.0%** |
| V-JEPA 2 (ViT-L/16, 256px) | 0.996 / 3.2px | `wall_bounce` | 40.5 px | **14.7 px** | **100.0%** |
