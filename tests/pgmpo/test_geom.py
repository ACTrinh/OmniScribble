"""P0 — computational geometry: hulls, mass integrals, exact convex distance.

The discriminating tests are the mass-property ones: they are what let the
system claim that a drawn disc gets ``I = m r^2 / 2`` and a drawn crate gets
``I = m (w^2 + h^2) / 12`` without any code branching on what was drawn.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from pgmpo import geom


def _disc(r: float = 1.0, n: int = 720, centre=(0.0, 0.0)) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([centre[0] + r * np.cos(a), centre[1] + r * np.sin(a)], axis=1)


def _rect(w: float, h: float, centre=(0.0, 0.0)) -> np.ndarray:
    cx, cy = centre
    return np.array(
        [
            [cx - w / 2, cy - h / 2],
            [cx + w / 2, cy - h / 2],
            [cx + w / 2, cy + h / 2],
            [cx - w / 2, cy + h / 2],
        ]
    )


# --- convex hull ----------------------------------------------------------


def test_hull_of_a_square_with_interior_noise_is_the_square():
    pts = np.vstack([_rect(2.0, 2.0), np.random.default_rng(0).uniform(-0.5, 0.5, (50, 2))])
    hull = geom.convex_hull(pts)
    assert hull.shape[0] == 4
    assert geom.polygon_area(hull) == pytest.approx(4.0)


def test_hull_is_counter_clockwise():
    assert geom.polygon_area(geom.convex_hull(_rect(3.0, 1.0))) > 0.0


def test_hull_is_deterministic_under_input_permutation():
    rng = np.random.default_rng(7)
    pts = rng.uniform(-1.0, 1.0, (40, 2))
    a = geom.convex_hull(pts)
    b = geom.convex_hull(rng.permutation(pts))
    assert np.allclose(a, b)


def test_hull_of_collinear_points_degrades_gracefully():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    hull = geom.convex_hull(pts)
    assert hull.shape[0] >= 2
    assert geom.polygon_area(hull) == pytest.approx(0.0, abs=1e-9)


# --- mass properties ------------------------------------------------------


def test_rectangle_area_and_centroid():
    r = _rect(4.0, 2.0, centre=(5.0, -3.0))
    assert geom.polygon_area(r) == pytest.approx(8.0)
    assert np.allclose(geom.polygon_centroid(r), [5.0, -3.0])


def test_disc_area_matches_pi_r_squared():
    assert geom.polygon_area(_disc(2.0)) == pytest.approx(math.pi * 4.0, rel=1e-4)


def test_disc_inertia_is_half_m_r_squared():
    """The headline no-branching claim: disc inertia falls out of the integral."""
    r = 1.7
    poly = _disc(r)
    area = geom.polygon_area(poly)
    j = geom.polygon_second_moment(poly)
    mass = area  # unit density
    assert j / mass == pytest.approx(0.5 * r * r, rel=1e-3)


def test_rectangle_inertia_is_m_over_twelve():
    w, h = 3.0, 5.0
    poly = _rect(w, h)
    j = geom.polygon_second_moment(poly)
    mass = geom.polygon_area(poly)
    assert j / mass == pytest.approx((w * w + h * h) / 12.0, rel=1e-9)


def test_second_moment_is_translation_invariant():
    a = geom.polygon_second_moment(_rect(2.0, 3.0))
    b = geom.polygon_second_moment(_rect(2.0, 3.0, centre=(100.0, -40.0)))
    assert a == pytest.approx(b, rel=1e-9)


def test_second_moment_is_rotation_invariant():
    """Polar second moment about the centroid does not depend on orientation."""
    poly = _rect(2.0, 5.0)
    rotated = poly @ geom.rotation(0.7).T
    assert geom.polygon_second_moment(poly) == pytest.approx(
        geom.polygon_second_moment(rotated), rel=1e-9
    )


def test_degenerate_polygon_has_zero_inertia_not_a_crash():
    line = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert geom.polygon_second_moment(line) == 0.0
    assert np.allclose(geom.polygon_centroid(line), [0.5, 0.0])


# --- transforms -----------------------------------------------------------


def test_transform_places_the_body_in_the_world():
    poly = _rect(2.0, 2.0)
    out = geom.transform(poly, np.array([10.0, 5.0]), math.pi / 2)
    assert np.allclose(geom.polygon_centroid(out), [10.0, 5.0], atol=1e-9)
    assert geom.polygon_area(out) == pytest.approx(4.0)


def test_aabb_of_a_rotated_square_grows_by_root_two():
    poly = geom.transform(_rect(2.0, 2.0), np.zeros(2), math.pi / 4)
    x0, y0, x1, y1 = geom.aabb(poly)
    assert (x1 - x0) == pytest.approx(2.0 * math.sqrt(2.0), rel=1e-9)


# --- distances ------------------------------------------------------------


def test_point_segment_distance_clamps_to_the_endpoints():
    d, t = geom.point_segment_distance(
        np.array([-1.0, 0.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0])
    )
    assert d == pytest.approx(1.0)
    assert t == pytest.approx(0.0)


def test_crossing_segments_have_zero_distance():
    d = geom.segment_segment_distance(
        np.array([-1.0, 0.0]), np.array([1.0, 0.0]),
        np.array([0.0, -1.0]), np.array([0.0, 1.0]),
    )
    assert d == pytest.approx(0.0)


def test_parallel_segments_distance():
    d = geom.segment_segment_distance(
        np.array([0.0, 0.0]), np.array([1.0, 0.0]),
        np.array([0.0, 3.0]), np.array([1.0, 3.0]),
    )
    assert d == pytest.approx(3.0)


# --- convex distance: the NoPenetrate residual ----------------------------


def test_disjoint_squares_report_the_true_gap():
    a = _rect(2.0, 2.0, centre=(0.0, 0.0))
    b = _rect(2.0, 2.0, centre=(5.0, 0.0))
    q = geom.convex_distance(a, b)
    assert q.distance == pytest.approx(3.0)
    assert np.allclose(q.normal, [1.0, 0.0], atol=1e-9)


def test_diagonal_gap_is_the_corner_distance_not_the_axis_gap():
    """AABB gap logic gets this wrong; an exact convex distance does not."""
    a = _rect(2.0, 2.0, centre=(0.0, 0.0))
    b = _rect(2.0, 2.0, centre=(4.0, 3.0))
    q = geom.convex_distance(a, b)
    assert q.distance == pytest.approx(math.hypot(2.0, 1.0))


def test_overlapping_squares_report_negative_penetration_depth():
    a = _rect(2.0, 2.0, centre=(0.0, 0.0))
    b = _rect(2.0, 2.0, centre=(1.5, 0.0))
    q = geom.convex_distance(a, b)
    assert q.distance == pytest.approx(-0.5)
    assert abs(q.normal[0]) == pytest.approx(1.0, abs=1e-9)


def test_touching_squares_report_zero():
    a = _rect(2.0, 2.0, centre=(0.0, 0.0))
    b = _rect(2.0, 2.0, centre=(2.0, 0.0))
    assert geom.convex_distance(a, b).distance == pytest.approx(0.0, abs=1e-9)


def test_normal_points_from_a_towards_b():
    a = _rect(2.0, 2.0, centre=(0.0, 0.0))
    b = _rect(2.0, 2.0, centre=(0.0, -6.0))
    q = geom.convex_distance(a, b)
    assert q.normal[1] < 0.0


def test_disc_to_disc_distance_matches_the_analytic_value():
    a = _disc(1.0, n=360, centre=(0.0, 0.0))
    b = _disc(2.0, n=360, centre=(10.0, 0.0))
    q = geom.convex_distance(a, b)
    assert q.distance == pytest.approx(10.0 - 3.0, rel=1e-3)


def test_convex_distance_is_symmetric_in_magnitude():
    a = _rect(2.0, 1.0, centre=(0.0, 0.0))
    b = _rect(1.0, 3.0, centre=(4.0, 1.0))
    assert geom.convex_distance(a, b).distance == pytest.approx(
        geom.convex_distance(b, a).distance
    )


# --- support function -----------------------------------------------------


def test_support_extent_of_a_square_along_an_axis():
    assert geom.support_extent(_rect(4.0, 2.0), np.array([1.0, 0.0])) == pytest.approx(2.0)


def test_support_extent_of_a_disc_is_the_radius_in_every_direction():
    poly = _disc(2.5)
    for angle in (0.0, 0.9, 2.2, 5.1):
        d = np.array([math.cos(angle), math.sin(angle)])
        assert geom.support_extent(poly, d) == pytest.approx(2.5, rel=1e-4)


def test_box_formula_is_exact_only_for_axis_aligned_rectangles():
    """For a rectangle the mpg box formula happens to be the support function."""
    poly = _rect(6.0, 1.0)
    d = np.array([1.0, 1.0]) / math.sqrt(2.0)
    box_approx = 0.5 * (abs(d[0]) * 6.0 + abs(d[1]) * 1.0)
    assert geom.support_extent(poly, d) == pytest.approx(box_approx)


def test_support_extent_beats_the_box_formula_on_a_disc():
    """The real cost of the box approximation: a disc's reach is overestimated
    by 41% on the diagonal, which is why mpg's contact tolerances had to be
    hand-tuned per scene."""
    r = 2.0
    poly = _disc(r)
    d = np.array([1.0, 1.0]) / math.sqrt(2.0)
    exact = geom.support_extent(poly, d)
    box_approx = 0.5 * (abs(d[0]) * 2 * r + abs(d[1]) * 2 * r)
    assert exact == pytest.approx(r, rel=1e-4)
    assert box_approx == pytest.approx(r * math.sqrt(2.0))
    assert box_approx > exact * 1.4


def test_support_extent_of_a_rotated_rectangle():
    """Rotation is where the box formula breaks down even for rectangles."""
    poly = geom.transform(_rect(6.0, 1.0), np.zeros(2), math.pi / 4)
    exact = geom.support_extent(poly, np.array([1.0, 0.0]))
    assert exact == pytest.approx(3.5 / math.sqrt(2.0))


# --- shape recovery: alpha-shape, triangulation, convex decomposition -----


def _sample_edges(verts, per: int = 16) -> np.ndarray:
    """Sample a polygon's boundary, as a stroke drawing would."""
    out = []
    n = len(verts)
    for i in range(n):
        a, b = np.array(verts[i], float), np.array(verts[(i + 1) % n], float)
        out.extend(a + t * (b - a) for t in np.linspace(0.0, 1.0, per, endpoint=False))
    return np.array(out)


_L_SHAPE = [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0)]


def test_alpha_shape_of_a_convex_sample_is_its_hull():
    pts = _sample_edges([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])
    ring = geom.alpha_shape(pts, 0.7)
    assert geom.polygon_area(ring) == pytest.approx(4.0, rel=1e-9)


def test_alpha_shape_recovers_a_concave_outline_the_hull_cannot():
    """The reason the decomposition exists: an L is not its hull.

    The L has area 5; its convex hull is the pentagon that bridges the notch,
    area 7. The alpha-shape must land far closer to the truth than the hull —
    it still bridges the very corner of the notch, which is the stated and
    bounded cost of using one global alpha.
    """
    pts = _sample_edges(_L_SHAPE)
    ring_area = abs(geom.polygon_area(geom.alpha_shape(pts, 0.6)))
    hull_area = abs(geom.polygon_area(geom.convex_hull(pts)))

    assert hull_area == pytest.approx(7.0, rel=1e-2)
    assert abs(ring_area - 5.0) < 0.5 * abs(hull_area - 5.0)


def test_alpha_shape_degrades_to_the_hull_on_too_few_points():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])
    assert geom.alpha_shape(pts, 0.5).shape[0] == 3


def test_alpha_shape_is_deterministic_under_input_permutation():
    pts = _sample_edges(_L_SHAPE)
    rng = np.random.default_rng(11)
    assert np.allclose(geom.alpha_shape(pts, 0.6), geom.alpha_shape(rng.permutation(pts), 0.6))


def test_ear_clip_triangulates_without_steiner_points():
    poly = np.array(_L_SHAPE)
    tris = geom.ear_clip(poly)
    assert len(tris) == poly.shape[0] - 2  # n-2 triangles for a simple polygon
    total = sum(abs(geom.polygon_area(poly[list(t)])) for t in tris)
    assert total == pytest.approx(abs(geom.polygon_area(poly)), rel=1e-9)


def test_hertel_mehlhorn_merges_a_convex_polygon_back_into_one_part():
    """Why decompose() needs no special case for convex bodies."""
    poly = _rect(4.0, 2.0)
    parts = geom.hertel_mehlhorn(poly, geom.ear_clip(poly))
    assert len(parts) == 1
    assert geom.polygon_area(parts[0]) == pytest.approx(8.0, rel=1e-9)


def test_decomposition_parts_are_convex_and_partition_the_outline():
    outline, parts = geom.decompose(_sample_edges(_L_SHAPE), 0.6)
    assert len(parts) >= 2
    for q in parts:
        assert geom._is_convex(q), "a decomposition part is not convex"
    covered = sum(geom.polygon_area(q) for q in parts)
    assert covered == pytest.approx(geom.polygon_area(outline), rel=1e-9)


def test_decomposition_of_a_disc_stays_a_single_convex_part():
    outline, parts = geom.decompose(_disc(2.0), 0.35 * math.sqrt(math.pi * 4.0))
    assert len(parts) == 1
    assert geom.polygon_area(outline) == pytest.approx(math.pi * 4.0, rel=1e-3)


def test_decomposition_is_deterministic_under_input_permutation():
    pts = _sample_edges(_L_SHAPE)
    rng = np.random.default_rng(5)
    a_out, a_parts = geom.decompose(pts, 0.6, 0.05)
    b_out, b_parts = geom.decompose(rng.permutation(pts), 0.6, 0.05)
    assert np.allclose(a_out, b_out)
    assert len(a_parts) == len(b_parts)
    assert all(np.allclose(x, y) for x, y in zip(a_parts, b_parts))


# --- simplification -------------------------------------------------------


def test_simplification_collapses_sampling_noise_but_keeps_the_corners():
    ring = geom.alpha_shape(_sample_edges(_L_SHAPE, per=32), 0.6)
    simple = geom.simplify_ring(ring, 0.05)
    assert simple.shape[0] < ring.shape[0] / 4
    assert abs(geom.polygon_area(simple)) == pytest.approx(
        abs(geom.polygon_area(ring)), rel=0.05
    )


def test_simplification_bounds_the_error_it_introduces():
    """Every discarded vertex stays within tol of the retained outline."""
    tol = 0.08
    ring = geom.alpha_shape(_sample_edges(_L_SHAPE, per=32), 0.6)
    simple = geom.simplify_ring(ring, tol)
    n = simple.shape[0]
    for q in ring:
        d = min(
            geom.point_segment_distance(q, simple[i], simple[(i + 1) % n])[0]
            for i in range(n)
        )
        assert d <= tol + 1e-9


def test_simplification_leaves_a_short_ring_alone():
    poly = _rect(2.0, 2.0)
    assert np.allclose(geom.simplify_ring(poly, 10.0), poly)


def test_simplified_disc_still_integrates_to_half_m_r_squared():
    """The tolerance that controls part count must not corrupt the physics."""
    r = 1.7
    outline, _ = geom.decompose(_disc(r), 0.35 * r * math.sqrt(math.pi), 0.02 * r * math.sqrt(math.pi))
    area = geom.polygon_area(outline)
    assert geom.polygon_second_moment(outline) / area == pytest.approx(
        0.5 * r * r, rel=0.05
    )


# --- part-wise contact ----------------------------------------------------


def test_body_distance_matches_convex_distance_for_single_part_bodies():
    a = [_rect(2.0, 2.0)]
    b = [_rect(2.0, 2.0, centre=(5.0, 0.0))]
    assert geom.body_distance(a, b).distance == pytest.approx(
        geom.convex_distance(a[0], b[0]).distance
    )


def test_body_distance_sees_the_gap_a_hull_would_fill():
    """The concavity payoff: a body nested in an L's notch is not in contact."""
    l_pts = _sample_edges(_L_SHAPE, per=24)
    _, l_parts = geom.decompose(l_pts, 0.45, 0.03)
    probe = _rect(1.2, 1.2, centre=(2.2, 2.2))  # sits inside the notch

    hull_d = geom.convex_distance(geom.convex_hull(l_pts), probe).distance
    parts_d = geom.body_distance(l_parts, [probe]).distance

    assert hull_d < 0.0, "the hull claims the probe is embedded in the body"
    assert parts_d > hull_d, "decomposition must recover part of that gap"


def test_body_distance_is_negative_exactly_when_bodies_overlap():
    a = [_rect(2.0, 2.0)]
    assert geom.body_distance(a, [_rect(2.0, 2.0, centre=(1.0, 0.0))]).distance < 0.0
    assert geom.body_distance(a, [_rect(2.0, 2.0, centre=(3.0, 0.0))]).distance == pytest.approx(1.0)


def test_body_distance_normal_points_from_a_to_b():
    q = geom.body_distance([_rect(2.0, 2.0)], [_rect(2.0, 2.0, centre=(6.0, 0.0))])
    assert q.normal[0] > 0.9


def test_body_distance_needs_parts():
    with pytest.raises(ValueError):
        geom.body_distance([], [_rect(1.0, 1.0)])


def test_aabb_distance_bounds_the_true_distance_for_disjoint_shapes():
    """The broad-phase bound must be admissible or body_distance would skip pairs.

    It bounds only the disjoint case: overlapping shapes score zero here while
    their true distance is negative, which is why body_distance stops using the
    bound as soon as it has found a penetration.
    """
    rng = np.random.default_rng(2)
    checked = 0
    for _ in range(200):
        a = _rect(*rng.uniform(0.5, 3.0, 2), centre=rng.uniform(-5, 5, 2))
        b = _rect(*rng.uniform(0.5, 3.0, 2), centre=rng.uniform(-5, 5, 2))
        true = geom.convex_distance(a, b).distance
        if true < 0.0:
            assert geom.aabb_distance(a, b) == 0.0
            continue
        assert geom.aabb_distance(a, b) <= true + 1e-9
        checked += 1
    assert checked > 20, "the sample produced too few disjoint pairs to be meaningful"


def test_body_distance_finds_the_deepest_overlap_not_merely_an_overlap():
    """Guards the broad-phase: a shallow overlap must not mask a deeper one.

    Part 1 is tested first and overlaps by 0.2; part 2 overlaps by 0.8. An AABB
    reject that stayed active after the first penetration would score every
    later overlapping pair at zero, skip part 2, and report the shallow answer.
    """
    a = [_rect(2.0, 2.0, centre=(0.0, 0.0)), _rect(2.0, 2.0, centre=(3.0, 0.0))]
    b = [_rect(2.0, 2.0, centre=(1.8, 0.0))]
    assert geom.body_distance(a, b).distance == pytest.approx(-0.8, abs=1e-9)
