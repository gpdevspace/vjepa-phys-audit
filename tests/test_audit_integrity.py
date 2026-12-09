"""Integrity unit tests for kinematics, visual context invariance, union patch masks, and statistics."""

from __future__ import annotations

import math
import numpy as np

from vjepa_phys_audit.rendering import render_episode_tensors
from vjepa_phys_audit.scenarios import (
    CANONICAL_SIZE,
    gen_circular_orbit,
    gen_gravity_apex,
    gen_gravity_downward,
    gen_gravity_fixed_g,
    gen_straight_inertia,
    gen_wall_bounce,
)
from vjepa_phys_audit.stats import exact_binomial_two_sided_p, paired_comparison
from vjepa_phys_audit.surprise import build_union_patch_mask


def test_identical_context_frames_across_branches() -> None:
    """Frames 0..7 MUST be bit-for-bit identical across all branches of every scenario."""
    rng = np.random.default_rng(101)
    gens = [gen_gravity_apex, gen_gravity_downward, gen_circular_orbit, gen_straight_inertia, gen_wall_bounce]
    for gen_fn in gens:
        ep = gen_fn(rng)
        _, raw = render_episode_tensors(ep, rng, img_size=224, style="synthetic_shaded")
        ref = raw[ep.labels[0]][:8]
        for lb in ep.labels[1:]:
            assert np.array_equal(ref, raw[lb][:8]), f"Context mismatch on {ep.scenario} branch {lb}"


def test_circular_orbit_exact_speed_equality() -> None:
    """In circular_orbit, frame-to-frame chord speed ||p[t] - p[t-1]|| must match between +w and -w,
    and instantaneous arc speed r*|omega| must equal tangent speed."""
    rng = np.random.default_rng(202)
    for _ in range(30):
        ep = gen_circular_orbit(rng)
        p_true = ep.trajectories["true_orbit"]
        p_lin = ep.trajectories["linear_tan"]
        p_rev = ep.trajectories["rev_orbit"]

        # True orbit and reverse orbit have identical step lengths on every single frame 8..15
        step_true = np.linalg.norm(np.diff(p_true[7:], axis=0), axis=1)
        step_rev = np.linalg.norm(np.diff(p_rev[7:], axis=0), axis=1)
        np.testing.assert_allclose(step_true, step_rev, rtol=1e-10, atol=1e-10)

        # Linear tangent has exact constant speed equal to r * |omega|
        step_lin = np.linalg.norm(np.diff(p_lin[7:], axis=0), axis=1)
        assert ep.meta is not None
        np.testing.assert_allclose(step_lin, ep.meta["speed"], rtol=1e-10, atol=1e-10)


def test_wall_bounce_exact_speed_equality() -> None:
    """After t=8 impact, true_bounce and pass_through have identical speed at every step."""
    rng = np.random.default_rng(303)
    for _ in range(30):
        ep = gen_wall_bounce(rng)
        p_bnc = ep.trajectories["true_bounce"]
        p_pas = ep.trajectories["pass_through"]
        step_bnc = np.linalg.norm(np.diff(p_bnc[8:], axis=0), axis=1)
        step_pas = np.linalg.norm(np.diff(p_pas[8:], axis=0), axis=1)
        np.testing.assert_allclose(step_bnc, step_pas, rtol=1e-10, atol=1e-10)


def test_gravity_downward_has_no_apex_reversal() -> None:
    """In gravity_downward, vertical velocity dy > 0 for every step of true_pos_g and linear_0g."""
    rng = np.random.default_rng(404)
    for _ in range(40):
        ep = gen_gravity_downward(rng)
        dy_true = np.diff(ep.trajectories["true_pos_g"][:, 1])
        dy_lin = np.diff(ep.trajectories["linear_0g"][:, 1])
        assert np.all(dy_true > 0.0)
        assert np.all(dy_lin > 0.0)


def test_all_trajectories_strictly_in_bounds() -> None:
    """No trajectory point may clip the [radius, 224 - radius] safe boundary."""
    rng = np.random.default_rng(505)
    gens = [
        gen_gravity_apex,
        gen_gravity_downward,
        gen_circular_orbit,
        gen_straight_inertia,
        gen_wall_bounce,
        lambda r: gen_gravity_fixed_g(r, 0.5),
        lambda r: gen_gravity_fixed_g(r, 2.25),
    ]
    for gen_fn in gens:
        for _ in range(25):
            ep = gen_fn(rng)
            for lb, tr in ep.trajectories.items():
                assert tr.min() >= ep.radius, f"Out of bounds low in {ep.scenario}/{lb}"
                assert tr.max() <= CANONICAL_SIZE - ep.radius, f"Out of bounds high in {ep.scenario}/{lb}"


def test_union_patch_mask_permutation_invariance() -> None:
    """Union patch mask must be strictly symmetric with respect to branch ordering."""
    rng = np.random.default_rng(606)
    ep = gen_wall_bounce(rng)
    t_list = [ep.trajectories[lb] for lb in ep.labels]
    m1 = build_union_patch_mask(t_list, ep.radius, grid_size=16)
    m2 = build_union_patch_mask(list(reversed(t_list)), ep.radius, grid_size=16)
    assert np.array_equal(m1, m2)
    assert np.all(m1.sum(axis=(1, 2)) >= 4)


def test_exact_binomial_and_paired_stats() -> None:
    p_zero_20 = exact_binomial_two_sided_p(0, 20)
    assert math.isclose(p_zero_20, 2.0 * (0.5 ** 20), rel_tol=1e-12)
    assert exact_binomial_two_sided_p(10, 20) == 1.0

    ref = np.ones(20) * 0.58
    alt = np.ones(20) * 0.53
    st = paired_comparison(alt, ref)
    assert st["wins"] == 0
    assert st["win_rate"] == 0.0
    assert math.isclose(st["mean_diff"], -0.05, rel_tol=1e-12)
