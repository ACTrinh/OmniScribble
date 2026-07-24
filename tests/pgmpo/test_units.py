"""P0 — world frame, camera round-trip, gravity consensus."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from pgmpo.units import Camera, GravityWitness, solve_gravity


@pytest.fixture
def cam() -> Camera:
    return Camera(canvas_px=(256.0, 256.0), length_px=32.0)


# --- the camera is an exact involution ------------------------------------


def test_pixel_world_round_trip_is_exact(cam):
    p_px = np.array([[0.0, 0.0], [255.0, 12.5], [128.0, 256.0], [7.25, 199.75]])
    back = cam.to_pixels(cam.to_world(p_px))
    assert np.allclose(back, p_px, atol=1e-9)


def test_world_pixel_round_trip_is_exact(cam):
    p_w = np.array([[0.0, 0.0], [3.5, -1.25], [-2.0, 8.0]])
    back = cam.to_world(cam.to_pixels(p_w))
    assert np.allclose(back, p_w, atol=1e-9)


def test_origin_is_the_bottom_left_corner(cam):
    assert np.allclose(cam.to_world(np.array([0.0, 256.0])), [0.0, 0.0])


def test_y_axis_points_up(cam):
    """Pixel y grows downward; world y must grow upward."""
    low = cam.to_world(np.array([0.0, 200.0]))
    high = cam.to_world(np.array([0.0, 100.0]))
    assert high[1] > low[1]


def test_one_length_unit_is_length_px_pixels(cam):
    a = cam.to_world(np.array([0.0, 256.0]))
    b = cam.to_world(np.array([32.0, 256.0]))
    assert float(np.linalg.norm(b - a)) == pytest.approx(1.0)


def test_vector_maps_ignore_translation(cam):
    v_px = np.array([10.0, -4.0])
    direct = cam.vec_to_world(v_px)
    differenced = cam.to_world(np.array([100.0, 100.0]) + v_px) - cam.to_world(
        np.array([100.0, 100.0])
    )
    assert np.allclose(direct, differenced)


def test_scalar_length_maps_are_inverses(cam):
    assert cam.len_to_pixels(cam.len_to_world(48.0)) == pytest.approx(48.0)


def test_canvas_bounds_in_world(cam):
    x0, y0, x1, y1 = cam.canvas_world
    assert (x0, y0) == pytest.approx((0.0, 0.0))
    assert (x1, y1) == pytest.approx((8.0, 8.0))


# --- equivariance: the claim that the pipeline is scale-independent -------


def test_geometry_is_scale_equivariant():
    """The same sketch at two resolutions yields identical world coordinates."""
    small = Camera(canvas_px=(256.0, 256.0), length_px=32.0)
    large = Camera(canvas_px=(1024.0, 1024.0), length_px=128.0)
    p_small = np.array([[64.0, 192.0], [200.0, 40.0]])
    p_large = p_small * 4.0
    assert np.allclose(small.to_world(p_small), large.to_world(p_large))


# --- gravity consensus ----------------------------------------------------


def test_single_witness_is_reproduced_exactly():
    w = GravityWitness(source="ball#0", distance=2.0, frames=10)
    est = solve_gravity([w], default=0.1)
    assert est.g_hat == pytest.approx(2.0 * 2.0 / 100.0)
    assert est.n_witnesses == 1
    assert est.consistent


def test_agreeing_witnesses_give_confidence_one():
    ws = [
        GravityWitness(source="a", distance=2.0, frames=10),
        GravityWitness(source="b", distance=8.0, frames=20),
    ]
    est = solve_gravity(ws, default=0.1)
    assert est.log_spread == pytest.approx(0.0, abs=1e-12)
    assert est.confidence == pytest.approx(1.0)


def test_consensus_is_between_the_witnesses_not_the_maximum():
    """The regression this replaces: mpg.temporal._solve_gravity took max()."""
    ws = [
        GravityWitness(source="a", distance=1.0, frames=10),  # 0.02
        GravityWitness(source="b", distance=4.0, frames=10),  # 0.08
    ]
    est = solve_gravity(ws, default=0.1)
    assert 0.02 < est.g_hat < 0.08
    assert est.g_hat == pytest.approx(math.sqrt(0.02 * 0.08))


def test_weights_pull_the_consensus():
    ws = [
        GravityWitness(source="a", distance=1.0, frames=10, weight=9.0),
        GravityWitness(source="b", distance=4.0, frames=10, weight=1.0),
    ]
    est = solve_gravity(ws, default=0.1)
    assert est.g_hat < math.sqrt(0.02 * 0.08)


def test_incline_divides_the_driving_component():
    flat = GravityWitness(source="a", distance=1.0, frames=10, sin_incline=1.0)
    ramp = GravityWitness(source="b", distance=1.0, frames=10, sin_incline=0.5)
    assert ramp.g_hat == pytest.approx(2.0 * flat.g_hat)


def test_wildly_disagreeing_witnesses_are_flagged_inconsistent():
    ws = [
        GravityWitness(source="a", distance=0.1, frames=10),
        GravityWitness(source="b", distance=40.0, frames=10),
    ]
    est = solve_gravity(ws, default=0.1)
    assert not est.consistent
    assert est.confidence < 0.5


def test_no_witness_falls_back_with_low_confidence():
    est = solve_gravity([], default=0.037)
    assert est.g_hat == pytest.approx(0.037)
    assert est.n_witnesses == 0
    assert est.confidence < 1.0
