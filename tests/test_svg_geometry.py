"""M1 gate: SVG geometry is the canonical source for boxes and support surfaces.

Everything downstream (Stages 5, 6, 7) bottoms out in these numbers, and none of
it needs a model, an API key or a network. If this file passes, the geometric
backbone of the pipeline is sound.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from mpg import io as mio  # noqa: E402
from mpg.perception.surfaces import extract_surfaces, find_support  # noqa: E402
from mpg.perception.svg_geometry import fit_line, load_strokes  # noqa: E402
from mpg.types import SurfaceKind  # noqa: E402


def _scene(name: str):
    strokes = load_strokes(BASE / "data" / name / f"{name}.svg")
    sem_path = BASE / "data" / name / f"{name}_semantic.txt"
    sem = mio.parse_semantic(sem_path.read_text()) if sem_path.exists() else {}
    claimed = {i for ids in sem.values() for i in ids}
    residual = [i for i in range(len(strokes)) if i not in claimed]
    return strokes, sem, residual


# --------------------------------------------------------------------------- #
# Coordinate space
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["physic", "physic2", "physic5", "newton"])
def test_svg_is_already_in_canvas_space(name):
    """The existing code divides stroke coords by 4; these files need no scaling.

    Pins the correction: every data/*/*.svg declares a 256 canvas and its path
    coordinates already measure in it.
    """
    strokes = load_strokes(BASE / "data" / name / f"{name}.svg")
    assert strokes.scale == 1.0
    assert float(strokes.points.max()) <= 300.0


# --------------------------------------------------------------------------- #
# Bounding boxes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["physic2", "physic5"])
def test_stroke_bboxes_reproduce_reference_files(name):
    """Stroke-derived AABBs match the checked-in _bbox.txt to file precision.

    This is what licenses treating SVG geometry as ground truth: it independently
    reproduces boxes the previous pipeline arrived at by another route. The 0.01
    tolerance is the reference files' own 2-decimal rounding.
    """
    strokes, sem, _ = _scene(name)
    ref = mio.parse_bbox((BASE / "data" / name / f"{name}_bbox.txt").read_text())

    checked = 0
    for obj, ids in sem.items():
        if obj not in ref or not ids:
            continue
        got, exp = strokes.bbox(ids), ref[obj]
        assert got == pytest.approx(exp, abs=0.01), f"{name}/{obj}"
        checked += 1
    assert checked >= 2


def test_analytic_extent_beats_sampling_on_curves():
    """The AABB uses analytic cubic extrema, not sampled points."""
    strokes, sem, _ = _scene("physic5")
    ids = sem["ball_2"]
    analytic = strokes.bbox(ids)
    pts = strokes.points[ids].reshape(-1, 2)
    sampled_w = float(pts[:, 0].max() - pts[:, 0].min())
    assert analytic[2] >= sampled_w - 1e-9


# --------------------------------------------------------------------------- #
# Straightness metric
# --------------------------------------------------------------------------- #
def test_flatness_survives_a_retraced_line_where_straightness_fails():
    """physic stroke 9 is the ground: dead straight, but hand-retraced.

    It scores ~0.48 on chord/arclength, which a naive gate rejects -- losing the
    single most important stroke in the scene. Perpendicular flatness sees it
    correctly.
    """
    strokes, _, _ = _scene("physic")
    ground = fit_line(strokes.points[9], [9])

    assert ground.straightness < 0.6, "expected a retraced stroke"
    assert ground.linearity > 0.95
    assert ground.flatness < 0.01, "perpendicular deviation should be tiny"
    assert ground.incline_deg < 5.0


def test_flatness_separates_structure_from_curved_objects():
    strokes, sem, residual = _scene("physic")
    claimed = sorted({i for ids in sem.values() for i in ids})

    def flat(ids):
        return [
            fit_line(strokes.points[i], [i]).flatness
            for i in ids
            if fit_line(strokes.points[i], [i]).length >= 20.0
        ]

    assert max(flat(residual)) < min(flat(claimed))


# --------------------------------------------------------------------------- #
# Surfaces — the core M1 gate
# --------------------------------------------------------------------------- #
def test_physic_recovers_ramp_and_ground():
    """The scene structure the old pipeline was blind to.

    Its trajectory drove the ball to y=215 against a ground at y~181. You cannot
    avoid that without first knowing the ground is there.
    """
    strokes, _, residual = _scene("physic")
    surfaces = extract_surfaces(strokes, residual)

    ramps = [s for s in surfaces if s.kind is SurfaceKind.RAMP]
    grounds = [s for s in surfaces if s.kind is SurfaceKind.GROUND]
    assert len(ramps) == 1 and len(grounds) == 1

    ramp = ramps[0]
    assert ramp.incline_deg == pytest.approx(51.9, abs=2.0)
    assert ramp.length_px > 200.0
    assert ramp.p1_px[0] == pytest.approx(146.0, abs=6.0)
    assert ramp.p1_px[1] == pytest.approx(181.0, abs=6.0)

    ground = grounds[0]
    assert ground.incline_deg < 5.0
    assert ground.p0_px[1] == pytest.approx(181.0, abs=4.0)


def test_physic_ball_on_ramp_box_on_ground():
    strokes, sem, residual = _scene("physic")
    surfaces = extract_surfaces(strokes, residual)

    ball_surface, _ = find_support(strokes.bbox(sem["ball"]), surfaces)
    box_surface, box_gap = find_support(strokes.bbox(sem["box"]), surfaces)

    assert ball_surface is not None and ball_surface.kind is SurfaceKind.RAMP
    assert box_surface is not None and box_surface.kind is SurfaceKind.GROUND
    assert box_gap < 5.0, "the box is resting, not floating"


def test_fragmented_ground_merges_into_one_surface():
    """physic7 draws its ground as ten separate dashes."""
    strokes, _, residual = _scene("physic7")
    surfaces = extract_surfaces(strokes, residual)

    grounds = [s for s in surfaces if s.kind is SurfaceKind.GROUND]
    assert len(grounds) == 1
    assert len(grounds[0].stroke_ids) >= 8
    assert grounds[0].length_px > 200.0


@pytest.mark.parametrize(
    "name,resting,airborne",
    [
        ("physic5", ["ball_2", "ball_3"], ["ball_1"]),
        ("physic3", ["car"], ["ball"]),
    ],
)
def test_support_detection_distinguishes_resting_from_airborne(name, resting, airborne):
    """Purely a distance test -- no object name is consulted anywhere."""
    strokes, sem, residual = _scene(name)
    surfaces = extract_surfaces(strokes, residual)

    for obj in resting:
        surface, gap = find_support(strokes.bbox(sem[obj]), surfaces)
        assert surface is not None and gap < 5.0, f"{obj} should be resting"

    for obj in airborne:
        _, gap = find_support(strokes.bbox(sem[obj]), surfaces)
        assert gap > 20.0, f"{obj} should be off the ground"


def test_support_normal_points_to_the_side_things_rest_on():
    """The normal marks the supporting side, so 'above the surface' is unambiguous.

    Regression guard: an away-from-the-ink rule inverts this for a floor, because
    a floor has most of the scene's ink above it.
    """
    strokes, sem, residual = _scene("physic")
    surfaces = extract_surfaces(strokes, residual)

    for surface in surfaces:
        if surface.kind is SurfaceKind.WALL:
            continue
        assert surface.normal_px[1] < 0, f"{surface.id} normal should point upward"

    # And it agrees with where the supported object actually sits.
    ground = [s for s in surfaces if s.kind is SurfaceKind.GROUND][0]
    box = strokes.bbox(sem["box"])
    box_centre_y = box[1] + box[3] / 2.0
    assert box_centre_y < ground.p0_px[1], "box sits on the normal's side"


def test_downhill_points_the_way_gravity_pulls():
    strokes, _, residual = _scene("physic")
    ramp = [s for s in extract_surfaces(strokes, residual) if s.kind is SurfaceKind.RAMP][0]
    assert ramp.downhill_px[1] > 0
