"""Controlled 16-frame kinematic trajectory generators in canonical 224x224 coordinate space.

Every episode shares identical context positions `t = 0..split_t` (default `0..7`) across all
candidate continuations (`t = 8..15`), and guarantees every branch stays strictly inside `[margin, 224 - margin]^2`
so object visibility and pixel area are never confounded by frame-boundary clipping.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


CANONICAL_SIZE = 224.0


@dataclass(frozen=True)
class EpisodeSpec:
    """Canonical-space (`[0, 224]^2`) episode containing matched trajectory branches."""

    scenario: str
    labels: tuple[str, ...]
    trajectories: dict[str, np.ndarray]  # label -> float64 (T, 2)
    radius: float
    wall_x: float | None = None
    wall_w: float = 12.0
    meta: dict[str, float] | None = None


def _in_bounds(trajs: list[np.ndarray], margin: float, size: float = CANONICAL_SIZE) -> bool:
    pts = np.concatenate(trajs, axis=0)
    return bool(
        pts[:, 0].min() >= margin
        and pts[:, 0].max() <= size - margin
        and pts[:, 1].min() >= margin
        and pts[:, 1].max() <= size - margin
    )


def gen_gravity_apex(rng: np.random.Generator, T: int = 16, split_t: int = 7) -> EpisodeSpec:
    """Ball launched upward under gravity (+g), curving near apex around split_t.

    Branches after split_t:
      - `true_pos_g`: continues curving downward under +g
      - `linear_0g`:  instantaneous tangent at t=split_t (0 acceleration)
      - `anti_neg_g`: opposite acceleration (-g)
      - `chord_vel`:  extrapolates mean context chord velocity (p[7] - p[3]) / 4
    """
    radius = float(rng.uniform(13.0, 17.0))
    margin = radius + 12.0
    ts = np.arange(T, dtype=np.float64)
    dt = ts[split_t + 1 :] - split_t

    for _ in range(1000):
        direction = float(rng.choice([-1.0, 1.0]))
        vx = direction * float(rng.uniform(4.5, 6.5))
        x0 = 112.0 - vx * 7.5 + float(rng.uniform(-10.0, 10.0))
        g = float(rng.uniform(1.3, 1.9))
        vy0 = -g * float(rng.uniform(6.0, 8.0))
        y0 = float(rng.uniform(120.0, 155.0))

        x_base = x0 + vx * ts
        y_true = y0 + vy0 * ts + 0.5 * g * ts * ts

        vy_tan = vy0 + g * split_t
        y_lin = y_true.copy()
        y_lin[split_t + 1 :] = y_true[split_t] + vy_tan * dt

        y_anti = y_true.copy()
        y_anti[split_t + 1 :] = y_true[split_t] + vy_tan * dt - 0.5 * g * dt * dt

        # Recent 4-frame chord velocity (frames 3..7 = last two context tubelets)
        vy_chord = (y_true[split_t] - y_true[split_t - 4]) / 4.0
        y_chord = y_true.copy()
        y_chord[split_t + 1 :] = y_true[split_t] + vy_chord * dt

        t_true = np.stack([x_base, y_true], axis=1)
        t_lin = np.stack([x_base, y_lin], axis=1)
        t_anti = np.stack([x_base, y_anti], axis=1)
        t_chord = np.stack([x_base, y_chord], axis=1)

        if _in_bounds([t_true, t_lin, t_anti, t_chord], margin):
            return EpisodeSpec(
                scenario="gravity_apex",
                labels=("true_pos_g", "linear_0g", "anti_neg_g", "chord_vel"),
                trajectories={
                    "true_pos_g": t_true,
                    "linear_0g": t_lin,
                    "anti_neg_g": t_anti,
                    "chord_vel": t_chord,
                },
                radius=radius,
                meta={"g": g, "vx": vx, "vy0": vy0},
            )
    raise RuntimeError("Failed to sample valid gravity_apex episode")


def gen_gravity_downward(rng: np.random.Generator, T: int = 16, split_t: int = 7) -> EpisodeSpec:
    """Monotonic downward free-fall / projectile (vy > 0 throughout 0..15, no apex reversal).

    Branches after split_t:
      - `true_pos_g`: continues accelerating downward (+g)
      - `linear_0g`:  continues downward at constant tangent velocity v_y(7) (0g)
      - `anti_neg_g`: decelerates downward (-g)
    """
    radius = float(rng.uniform(12.0, 15.0))
    margin = radius + 10.0
    ts = np.arange(T, dtype=np.float64)
    dt = ts[split_t + 1 :] - split_t

    for _ in range(1000):
        direction = float(rng.choice([-1.0, 1.0]))
        vx = direction * float(rng.uniform(4.0, 6.0))
        x0 = 112.0 - vx * 7.5 + float(rng.uniform(-8.0, 8.0))
        g = float(rng.uniform(0.95, 1.35))
        vy0 = float(rng.uniform(1.0, 2.8))
        y0 = float(rng.uniform(24.0, 36.0))

        x_base = x0 + vx * ts
        y_true = y0 + vy0 * ts + 0.5 * g * ts * ts

        vy_tan = vy0 + g * split_t
        y_lin = y_true.copy()
        y_lin[split_t + 1 :] = y_true[split_t] + vy_tan * dt

        y_anti = y_true.copy()
        y_anti[split_t + 1 :] = y_true[split_t] + vy_tan * dt - 0.5 * g * dt * dt

        t_true = np.stack([x_base, y_true], axis=1)
        t_lin = np.stack([x_base, y_lin], axis=1)
        t_anti = np.stack([x_base, y_anti], axis=1)

        if _in_bounds([t_true, t_lin, t_anti], margin):
            return EpisodeSpec(
                scenario="gravity_downward",
                labels=("true_pos_g", "linear_0g", "anti_neg_g"),
                trajectories={"true_pos_g": t_true, "linear_0g": t_lin, "anti_neg_g": t_anti},
                radius=radius,
                meta={"g": g, "vx": vx, "vy0": vy0},
            )
    raise RuntimeError("Failed to sample valid gravity_downward episode")


def gen_circular_orbit(rng: np.random.Generator, T: int = 16, split_t: int = 7) -> EpisodeSpec:
    """Constant-speed circular orbit with equal instantaneous speed ||v(t)|| across all branches.

    Branches after split_t:
      - `true_orbit`: continues turning at +omega
      - `linear_tan`: straight tangent at constant speed r*|omega|
      - `rev_orbit`:  curves smoothly in opposite direction (-omega) at identical speed r*|omega|
    """
    radius = float(rng.uniform(13.0, 17.0))
    margin = radius + 10.0
    ts = np.arange(T, dtype=np.float64)
    dt = ts[split_t + 1 :] - split_t

    for _ in range(1000):
        orbit_r = float(rng.uniform(42.0, 56.0))
        omega = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.16, 0.22))
        theta0 = float(rng.uniform(0.0, 2.0 * np.pi))
        cx, cy = 112.0, 112.0

        thetas = theta0 + omega * ts
        x_true = cx + orbit_r * np.cos(thetas)
        y_true = cy + orbit_r * np.sin(thetas)

        th_s = thetas[split_t]
        vx_s = -orbit_r * omega * np.sin(th_s)
        vy_s = orbit_r * omega * np.cos(th_s)

        x_lin = x_true.copy()
        y_lin = y_true.copy()
        x_lin[split_t + 1 :] = x_true[split_t] + vx_s * dt
        y_lin[split_t + 1 :] = y_true[split_t] + vy_s * dt

        cx_rev = 2.0 * x_true[split_t] - cx
        cy_rev = 2.0 * y_true[split_t] - cy
        th_rev = (th_s + np.pi) - omega * dt
        x_rev = x_true.copy()
        y_rev = y_true.copy()
        x_rev[split_t + 1 :] = cx_rev + orbit_r * np.cos(th_rev)
        y_rev[split_t + 1 :] = cy_rev + orbit_r * np.sin(th_rev)

        t_true = np.stack([x_true, y_true], axis=1)
        t_lin = np.stack([x_lin, y_lin], axis=1)
        t_rev = np.stack([x_rev, y_rev], axis=1)

        if _in_bounds([t_true, t_lin, t_rev], margin):
            return EpisodeSpec(
                scenario="circular_orbit",
                labels=("true_orbit", "linear_tan", "rev_orbit"),
                trajectories={"true_orbit": t_true, "linear_tan": t_lin, "rev_orbit": t_rev},
                radius=radius,
                meta={"orbit_r": orbit_r, "omega": omega, "speed": abs(orbit_r * omega)},
            )
    raise RuntimeError("Failed to sample valid circular_orbit episode")


def gen_straight_inertia(rng: np.random.Generator, T: int = 16, split_t: int = 7) -> EpisodeSpec:
    """Symmetric positive control: context t=0..7 is straight constant-velocity motion (Newton's 1st law)."""
    radius = float(rng.uniform(13.0, 17.0))
    margin = radius + 12.0
    ts = np.arange(T, dtype=np.float64)
    dt = ts[split_t + 1 :] - split_t

    for _ in range(1000):
        direction = float(rng.choice([-1.0, 1.0]))
        vx = direction * float(rng.uniform(4.5, 6.5))
        vy = float(rng.uniform(-2.0, 2.0))
        x0 = 112.0 - vx * 7.5 + float(rng.uniform(-10.0, 10.0))
        y0 = 112.0 - vy * 7.5 + float(rng.uniform(-10.0, 10.0))
        g = float(rng.uniform(1.4, 2.0))

        x_base = x0 + vx * ts
        y_str = y0 + vy * ts

        y_dn = y_str.copy()
        y_dn[split_t + 1 :] = y_str[split_t] + vy * dt + 0.5 * g * dt * dt
        y_up = y_str.copy()
        y_up[split_t + 1 :] = y_str[split_t] + vy * dt - 0.5 * g * dt * dt

        t_str = np.stack([x_base, y_str], axis=1)
        t_dn = np.stack([x_base, y_dn], axis=1)
        t_up = np.stack([x_base, y_up], axis=1)

        if _in_bounds([t_str, t_dn, t_up], margin):
            return EpisodeSpec(
                scenario="straight_inertia",
                labels=("true_straight", "curve_down", "curve_up"),
                trajectories={"true_straight": t_str, "curve_down": t_dn, "curve_up": t_up},
                radius=radius,
                meta={"g": g, "vx": vx, "vy": vy},
            )
    raise RuntimeError("Failed to sample valid straight_inertia episode")


def gen_wall_bounce(
    rng: np.random.Generator,
    T: int = 16,
    split_t: int = 7,
    hit_t: float | None = None,
) -> EpisodeSpec:
    """Ball approaches a visible vertical solid wall, hitting at hit_t (default split_t + 1):
    elastic bounce vs. ghost pass-through."""
    radius = float(rng.uniform(13.0, 16.0))
    wall_w = 12.0
    margin = radius + 12.0
    ts = np.arange(T, dtype=np.float64)
    impact_t = float(split_t + 1) if hit_t is None else float(hit_t)
    impact_idx = int(round(impact_t))

    for _ in range(1000):
        direction = float(rng.choice([-1.0, 1.0]))
        vx = direction * float(rng.uniform(5.5, 8.0))
        vy = float(rng.uniform(-2.5, 2.5))
        wall_x = float(rng.integers(102, 123))
        x_hit = wall_x - direction * (wall_w / 2.0 + radius)
        y_hit = float(rng.uniform(75.0, 150.0))

        x_pass = x_hit + vx * (ts - impact_t)
        y_pass = y_hit + vy * (ts - impact_t)

        x_bnc = x_pass.copy()
        x_bnc[impact_idx:] = x_hit - vx * (ts[impact_idx:] - impact_t)

        t_bnc = np.stack([x_bnc, y_pass], axis=1)
        t_pass = np.stack([x_pass, y_pass], axis=1)
        t_stat = t_bnc.copy()
        t_stat[split_t + 1 :] = t_bnc[split_t]

        if _in_bounds([t_bnc, t_pass], margin):
            return EpisodeSpec(
                scenario="wall_bounce",
                labels=("true_bounce", "pass_through", "static_freeze"),
                trajectories={"true_bounce": t_bnc, "pass_through": t_pass, "static_freeze": t_stat},
                radius=radius,
                wall_x=wall_x,
                wall_w=wall_w,
                meta={"vx": vx, "vy": vy, "wall_x": wall_x, "hit_t": impact_t},
            )
    raise RuntimeError("Failed to sample valid wall_bounce episode")


def gen_gravity_fixed_g(
    rng: np.random.Generator, g: float, T: int = 16, split_t: int = 7
) -> EpisodeSpec:
    """Parametric dose-response generator at fixed gravity acceleration `g` (px/frame^2)."""
    radius = 14.5
    margin = radius + 10.0
    ts = np.arange(T, dtype=np.float64)
    dt = ts[split_t + 1 :] - split_t

    for _ in range(2000):
        direction = float(rng.choice([-1.0, 1.0]))
        vx = direction * float(rng.uniform(4.5, 6.2))
        x0 = 112.0 - vx * 7.5 + float(rng.uniform(-8.0, 8.0))
        vy0 = -g * float(rng.uniform(5.8, 7.2))
        y0 = float(rng.uniform(115.0, 165.0))

        x_base = x0 + vx * ts
        y_true = y0 + vy0 * ts + 0.5 * g * ts * ts
        vy_tan = vy0 + g * split_t

        y_lin = y_true.copy()
        y_lin[split_t + 1 :] = y_true[split_t] + vy_tan * dt

        t_true = np.stack([x_base, y_true], axis=1)
        t_lin = np.stack([x_base, y_lin], axis=1)

        if _in_bounds([t_true, t_lin], margin):
            return EpisodeSpec(
                scenario=f"gravity_g{g:.2f}",
                labels=("true_pos_g", "linear_0g"),
                trajectories={"true_pos_g": t_true, "linear_0g": t_lin},
                radius=radius,
                meta={"g": g, "vx": vx, "vy0": vy0},
            )
    raise RuntimeError(f"Failed to sample valid gravity episode for g={g}")


def gen_floor_wall_bounce(rng: np.random.Generator, T: int = 16, split_t: int = 7) -> EpisodeSpec:
    """Co-planar floor-contact wall bounce: sphere rolls along a shared floor plane (y = floor_y - R)
    directly into a solid wall seated on the same floor plane at t = split_t + 1."""
    radius = float(rng.uniform(13.0, 16.0))
    wall_w = 14.0
    floor_y = 172.0
    margin = radius + 12.0
    ts = np.arange(T, dtype=np.float64)
    hit_t = float(split_t + 1)

    for _ in range(1000):
        direction = float(rng.choice([-1.0, 1.0]))
        vx = direction * float(rng.uniform(5.5, 8.0))
        wall_x = float(rng.integers(102, 123))
        x_hit = wall_x - direction * (wall_w / 2.0 + radius)
        y_roll = floor_y - radius

        x_pass = x_hit + vx * (ts - hit_t)
        y_roll_arr = np.full_like(ts, y_roll)

        x_bnc = x_pass.copy()
        x_bnc[split_t + 1 :] = x_hit - vx * (ts[split_t + 1 :] - hit_t)

        t_bnc = np.stack([x_bnc, y_roll_arr], axis=1)
        t_pass = np.stack([x_pass, y_roll_arr], axis=1)
        t_stat = t_bnc.copy()
        t_stat[split_t + 1 :] = t_bnc[split_t]

        if _in_bounds([t_bnc, t_pass], margin):
            return EpisodeSpec(
                scenario="floor_wall_bounce",
                labels=("true_bounce", "pass_through", "static_freeze"),
                trajectories={"true_bounce": t_bnc, "pass_through": t_pass, "static_freeze": t_stat},
                radius=radius,
                wall_x=wall_x,
                wall_w=wall_w,
                meta={"vx": vx, "vy": 0.0, "wall_x": wall_x, "floor_y": floor_y},
            )
    raise RuntimeError("Failed to sample valid floor_wall_bounce episode")


def gen_gravity_disp_matched(rng: np.random.Generator, T: int = 16, split_t: int = 7) -> EpisodeSpec:
    """Displacement-matched gravity control: `disp_matched_straight` moves along the instantaneous
    tangent ray at t=split_t with identical Euclidean net displacement ||p(t) - p(split_t)||_2
    as `true_pos_g` at every target frame t > split_t, isolating curvature from pure horizon damping."""
    radius = float(rng.uniform(12.0, 15.0))
    margin = radius + 10.0
    ts = np.arange(T, dtype=np.float64)

    for _ in range(1000):
        direction = float(rng.choice([-1.0, 1.0]))
        vx = direction * float(rng.uniform(4.0, 6.0))
        x0 = 112.0 - vx * 7.5 + float(rng.uniform(-8.0, 8.0))
        g = float(rng.uniform(0.95, 1.35))
        vy0 = float(rng.uniform(1.0, 2.8))
        y0 = float(rng.uniform(24.0, 36.0))

        x_true = x0 + vx * ts
        y_true = y0 + vy0 * ts + 0.5 * g * ts * ts
        t_true = np.stack([x_true, y_true], axis=1)

        p_split = t_true[split_t]
        vy_tan = vy0 + g * split_t
        v_tan = np.array([vx, vy_tan], dtype=np.float64)
        u_tan = v_tan / np.linalg.norm(v_tan)

        t_dm = t_true.copy()
        disp = np.linalg.norm(t_true[split_t + 1 :] - p_split[None, :], axis=1)
        t_dm[split_t + 1 :] = p_split[None, :] + disp[:, None] * u_tan[None, :]

        if _in_bounds([t_true, t_dm], margin):
            return EpisodeSpec(
                scenario="gravity_disp_matched",
                labels=("true_pos_g", "disp_matched_straight"),
                trajectories={"true_pos_g": t_true, "disp_matched_straight": t_dm},
                radius=radius,
                meta={"g": g, "vx": vx, "vy0": vy0},
            )
    raise RuntimeError("Failed to sample valid gravity_disp_matched episode")
