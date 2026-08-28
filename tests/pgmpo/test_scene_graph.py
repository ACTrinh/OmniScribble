"""P1 — scene graph extraction and bbox projection, on the real sketches.

These tests run against ``data/physic`` and friends, so they check the lift
against actual drawings rather than synthetic geometry. The discriminating
ones are:

* mass properties come out right for a *drawn* disc (no category branching),
* the world lift and the pixel projection are exact inverses,
* the projection reproduces the drawn boxes at frame 0, which is what keeps the
  OmniScribble contract intact.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from mpg import io as mio
from pgmpo import bbox_projection, geom, scene_graph
from pgmpo.config import PGConfig
from pgmpo.contracts import BodyState, StateTrajectory, WorldState
from pgmpo.types import SurfaceKind

SCENES = ("physic", "physic4", "newton", "butterfly")


def _cfg(sketch: str = "physic") -> PGConfig:
    return PGConfig(sketch=sketch, write=False)


def _assignment(cfg: PGConfig) -> dict[str, list[int]] | None:
    p = cfg.path("_semantic.txt")
    return mio.parse_semantic(p.read_text()) if p.exists() else None


@pytest.fixture(scope="module")
def physic():
    cfg = _cfg("physic")
    return scene_graph.build(cfg, _assignment(cfg), caption="A ball rolls down the ramp.")


def test_objects_come_from_the_semantic_map(physic):
    assert set(physic.objects) == {"ball", "box"}
    assert physic.provenance["objects"] == "semantic"


def test_surfaces_are_found_and_classified(physic):
    kinds = {s.kind for s in physic.surfaces}
    assert physic.surfaces
    assert kinds & {SurfaceKind.GROUND, SurfaceKind.RAMP}


def test_scene_graph_serialises(physic):
    from pgmpo.contracts import SceneGraph

    assert SceneGraph.model_validate_json(physic.model_dump_json()) == physic


def test_stage_one_carries_no_temporal_or_dynamic_field(physic):
    """The spec's hard requirement: no time, no physics at Stage 1."""
    banned = {"velocity", "acceleration", "time", "frame", "duration", "phase"}
    from pgmpo.contracts import SceneGraph, SceneObject, Surface

    for model in (SceneGraph, SceneObject, Surface):
        assert not (banned & set(model.model_fields)), model.__name__


def test_characteristic_length_is_the_median_object_extent(physic):
    ball = physic.objects["ball"]
    box = physic.objects["box"]
    extents = sorted(
        math.sqrt(o.bbox_px[2] * o.bbox_px[3]) for o in (ball, box)
    )
    assert physic.camera.length_px == pytest.approx(float(np.median(extents)))


def test_objects_sit_inside_the_world_canvas(physic):
    x0, y0, x1, y1 = physic.camera.canvas_world
    for obj in physic.objects.values():
        assert x0 <= obj.position[0] <= x1
        assert y0 <= obj.position[1] <= y1


def test_world_y_axis_points_up_for_surfaces(physic):
    """A ground surface's normal must point upward in world coordinates."""
    ground = [s for s in physic.surfaces if s.kind is SurfaceKind.GROUND]
    assert ground
    for s in ground:
        assert s.normal[1] > 0.0


def test_ramp_downhill_points_downward(physic):
    ramps = [s for s in physic.surfaces if s.kind is SurfaceKind.RAMP]
    for s in ramps:
        assert s.downhill[1] < 0.0, "downhill must descend in a y-up world"


def test_surface_normals_are_unit_length(physic):
    for s in physic.surfaces:
        assert float(np.linalg.norm(s.normal)) == pytest.approx(1.0)
        assert float(np.linalg.norm(s.downhill)) == pytest.approx(1.0)


def test_every_body_has_positive_mass(physic):
    for obj in physic.objects.values():
        assert obj.body.mass > 0.0
        assert obj.body.area > 0.0
        assert obj.body.radius > 0.0


def test_inertia_is_consistent_with_mass_and_radius(physic):
    """For any convex body, 0 < I/m < r^2. A category table cannot guarantee this."""
    for name, obj in physic.objects.items():
        ratio = obj.body.inertia / obj.body.mass
        assert 0.0 < ratio < obj.body.radius**2, name


def test_the_drawn_ball_gets_disc_inertia(physic):
    """The ball is drawn round, so I/m must land near r^2/2 -- derived from the
    polygon integral, never from a shape label."""
    ball = physic.objects["ball"]
    r = ball.body.radius
    assert ball.body.inertia / ball.body.mass == pytest.approx(0.5 * r * r, rel=0.25)


def test_mass_ratio_tracks_drawn_area_not_bounding_box(physic):
    ball, box = physic.objects["ball"], physic.objects["box"]
    assert ball.body.mass / box.body.mass == pytest.approx(
        ball.body.area / box.body.area
    )


def test_body_polygon_is_centred_on_the_centroid(physic):
    for obj in physic.objects.values():
        c = geom.polygon_centroid(obj.body.poly_array())
        assert np.allclose(c, [0.0, 0.0], atol=1e-9)


def test_body_polygon_is_counter_clockwise(physic):
    for obj in physic.objects.values():
        assert geom.polygon_area(obj.body.poly_array()) > 0.0


def test_orientation_is_zero_because_the_body_frame_is_the_drawn_pose(physic):
    for obj in physic.objects.values():
        assert obj.orientation == 0.0


def test_the_ball_rests_on_a_surface(physic):
    rel = next(r for r in physic.supports if r.object == "ball")
    assert rel.resting
    assert abs(rel.gap) < 0.1


def test_support_of_resolves_a_surface(physic):
    assert physic.support_of("ball") is not None


def test_surface_gap_is_zero_when_the_polygon_touches(physic):
    """Construct the exact touching configuration and check the measurement."""
    surf = next(s for s in physic.surfaces if s.kind is SurfaceKind.GROUND)
    n = np.asarray(surf.normal)
    square = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    centre = np.asarray(surf.p0) + n * geom.support_extent(square, -n)
    assert scene_graph.surface_gap(square + centre, surf) == pytest.approx(0.0, abs=1e-9)


def test_surface_gap_is_negative_when_sunk(physic):
    surf = next(s for s in physic.surfaces if s.kind is SurfaceKind.GROUND)
    n = np.asarray(surf.normal)
    square = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    centre = np.asarray(surf.p0) + n * (geom.support_extent(square, -n) - 0.3)
    assert scene_graph.surface_gap(square + centre, surf) == pytest.approx(-0.3, abs=1e-9)


def test_find_support_ignores_surfaces_that_are_far_away(physic):
    poly = np.array([[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]]) + np.array(
        [4.0, 50.0]
    )
    surface, gap = scene_graph.find_support(poly, physic.surfaces)
    assert surface is None
    assert gap == float("inf")


def test_interaction_candidates_are_geometric_only(physic):
    """No verb and no likelihood may appear: Stage 2 decides what happens."""
    from pgmpo.contracts import InteractionCandidate

    banned = {"score", "kind", "verb", "primitive", "likelihood"}
    assert not (banned & set(InteractionCandidate.model_fields))


def test_ball_and_box_are_interaction_candidates(physic):
    pairs = {frozenset({c.a, c.b}) for c in physic.interactions}
    assert frozenset({"ball", "box"}) in pairs


def test_interaction_gap_is_an_exact_convex_distance(physic):
    c = next(c for c in physic.interactions if {c.a, c.b} == {"ball", "box"})
    polys = [
        geom.transform(
            physic.objects[n].body.poly_array(),
            np.asarray(physic.objects[n].position),
            0.0,
        )
        for n in (c.a, c.b)
    ]
    assert c.gap == pytest.approx(geom.convex_distance(*polys).distance, abs=1e-6)


def test_interactions_are_sorted_by_proximity(physic):
    gaps = [c.gap for c in physic.interactions]
    assert gaps == sorted(gaps)


def _identity_trajectory(scene, num_frames: int = 40) -> StateTrajectory:
    """A trajectory in which nothing moves, for round-trip checks."""
    frames = [
        WorldState(
            time=float(t),
            bodies={
                n: BodyState(
                    object=n, position=list(o.position), orientation=o.orientation
                )
                for n, o in scene.objects.items()
            },
        )
        for t in range(num_frames)
    ]
    return StateTrajectory(sketch=scene.sketch, num_frames=num_frames, frames=frames)


def test_projection_reproduces_the_drawn_boxes(physic):
    """The lift and the projection must compose to the identity on frame 0."""
    plan = bbox_projection.project(_identity_trajectory(physic), physic, cfg=_cfg())
    for name, obj in physic.objects.items():
        assert np.allclose(plan[name][0], obj.bbox_px, atol=1e-6), name


def test_projection_satisfies_the_external_contract(physic):
    plan = bbox_projection.project(_identity_trajectory(physic), physic, cfg=_cfg())
    mio.check_traj_contract(plan, 40, required_names={"ball", "box"})


def test_unoriented_boxes_keep_a_constant_size(physic):
    """Guards tests/test_end_to_end_physic.py's size invariant."""
    traj = _identity_trajectory(physic)
    for t, frame in enumerate(traj.frames):
        frame.bodies["ball"].position = [
            physic.objects["ball"].position[0] + 0.1 * t,
            physic.objects["ball"].position[1],
        ]
    plan = bbox_projection.project(traj, physic, cfg=_cfg())
    sizes = {(round(b[2], 6), round(b[3], 6)) for b in plan["ball"]}
    assert len(sizes) == 1


def test_oriented_boxes_grow_when_the_body_rotates(physic):
    cfg = _cfg()
    cfg.oriented_bbox = True
    traj = _identity_trajectory(physic)
    traj.frames[5].bodies["box"].orientation = math.pi / 4
    plan = bbox_projection.project(traj, physic, cfg=cfg)
    assert plan["box"][5][2] > plan["box"][0][2]


def test_translation_in_world_becomes_translation_in_pixels(physic):
    traj = _identity_trajectory(physic)
    traj.frames[3].bodies["ball"].position = [
        physic.objects["ball"].position[0] + 1.0,
        physic.objects["ball"].position[1] + 2.0,
    ]
    plan = bbox_projection.project(traj, physic, cfg=_cfg())
    L = physic.camera.length_px
    assert plan["ball"][3][0] - plan["ball"][0][0] == pytest.approx(L)
    assert plan["ball"][3][1] - plan["ball"][0][1] == pytest.approx(-2.0 * L)


def test_every_scene_object_appears_in_the_plan(physic):
    plan = bbox_projection.project(_identity_trajectory(physic), physic, cfg=_cfg())
    assert set(plan) == set(physic.objects)


def test_empty_trajectory_is_rejected(physic):
    with pytest.raises(ValueError):
        bbox_projection.project(StateTrajectory(frames=[]), physic, cfg=_cfg())


@pytest.mark.parametrize("sketch", SCENES)
def test_every_scene_lifts_and_projects(sketch):
    cfg = _cfg(sketch)
    if not cfg.path(".svg").exists():
        pytest.skip(f"{sketch} has no svg")
    scene = scene_graph.build(cfg, _assignment(cfg))

    assert scene.objects
    for obj in scene.objects.values():
        assert obj.body.mass > 0.0
        assert np.isfinite(obj.position).all()

    plan = bbox_projection.project(_identity_trajectory(scene), scene, cfg=cfg)
    mio.check_traj_contract(plan, 40)
    for name, obj in scene.objects.items():
        assert np.allclose(plan[name][0], obj.bbox_px, atol=1e-6), f"{sketch}/{name}"


@pytest.mark.parametrize("sketch", SCENES)
def test_lift_is_deterministic(sketch):
    cfg = _cfg(sketch)
    if not cfg.path(".svg").exists():
        pytest.skip(f"{sketch} has no svg")
    a = scene_graph.build(cfg, _assignment(cfg))
    b = scene_graph.build(cfg, _assignment(cfg))
    assert a.model_dump_json() == b.model_dump_json()


def test_scene_without_a_semantic_map_falls_back_to_components():
    cfg = _cfg("physic")
    scene = scene_graph.build(cfg, assignment=None)
    assert scene.provenance["objects"] == "connected_components"
    assert scene.objects


@pytest.fixture(scope="module")
def physic4():
    cfg = _cfg("physic4")
    return scene_graph.build(cfg, _assignment(cfg), caption="A person kicks a ball.")


def test_every_body_carries_a_convex_decomposition(physic):
    for obj in physic.objects.values():
        parts = obj.body.parts_arrays()
        assert parts, f"{obj.name} has no parts"
        for q in parts:
            assert geom._is_convex(q), f"{obj.name}: a part is not convex"


def test_parts_partition_the_outline(physic):
    """The parts are a decomposition, not a cover: areas add up exactly."""
    for obj in physic.objects.values():
        covered = sum(geom.polygon_area(q) for q in obj.body.parts_arrays())
        assert covered == pytest.approx(obj.body.area, rel=1e-6)


def test_a_drawn_disc_needs_only_one_part(physic):
    """A convex body must not be split: Hertel-Mehlhorn merges it back."""
    assert len(physic.objects["ball"].body.parts) == 1


def test_a_concave_figure_is_split_into_several_parts(physic4):
    """physic4's person is the scene the hull was wrong about."""
    person = physic4.objects["person"]
    assert len(person.body.parts) > 1


def test_a_concave_figure_encloses_less_area_than_its_hull(physic4):
    """The measurable payoff: the outline is the drawing, not its hull."""
    person = physic4.objects["person"]
    hull = geom.convex_hull(person.body.poly_array())
    assert person.body.area < 0.8 * abs(geom.polygon_area(hull))


def test_mass_is_the_outline_integral_not_the_sum_of_hulls(physic4):
    """Mass follows the drawn outline, so a concave body is not overweighted."""
    person = physic4.objects["person"]
    outline_area = abs(geom.polygon_area(person.body.poly_array()))
    assert person.body.mass == pytest.approx(outline_area, rel=1e-6)


def test_part_contact_is_never_further_than_hull_contact(physic4):
    """Decomposition can only reveal gaps the hull filled in, never invent them."""
    a, b = physic4.objects["person"], physic4.objects["ball"]
    pa = [geom.transform(q, np.asarray(a.position), a.orientation) for q in a.body.parts_arrays()]
    pb = [geom.transform(q, np.asarray(b.position), b.orientation) for q in b.body.parts_arrays()]

    parts_d = geom.body_distance(pa, pb).distance
    hull_d = geom.convex_distance(
        geom.convex_hull(np.vstack(pa)), geom.convex_hull(np.vstack(pb))
    ).distance
    assert parts_d >= hull_d - 1e-9


def test_decomposition_stays_small_enough_for_contact_queries():
    """Part count is what makes contact affordable; guard it across all scenes."""
    for sketch in SCENES:
        cfg = _cfg(sketch)
        sg = scene_graph.build(cfg, _assignment(cfg))
        for obj in sg.objects.values():
            assert len(obj.body.parts) <= 12, f"{sketch}/{obj.name} has too many parts"


def test_parts_are_expressed_in_the_body_frame(physic):
    """Parts and outline share one frame, or transforms would desynchronise them."""
    for obj in physic.objects.values():
        stacked = np.vstack(obj.body.parts_arrays())
        assert np.all(np.abs(stacked) <= obj.body.radius + 1e-6)


def test_declaring_scenery_static_recovers_the_surfaces_it_would_otherwise_hide():
    """The invariant the "everything falls" bug broke.

    Surfaces are fitted from strokes nothing dynamic claims. A semantic map that
    leaves the ground unassigned and one that names it and declares it static
    must therefore describe the same physical scene: same surfaces, same
    supports. Without the static declaration the named ground swallows its own
    strokes, no surface is fitted, nothing rests on anything, and every body is
    planned as a free fall.
    """
    cfg = _cfg("physic")
    unassigned = _assignment(cfg)
    named = {**unassigned, "ground": [1, 9, 11, 13, 19, 24, 25, 28, 29, 30, 31, 32]}

    loose = scene_graph.build(cfg, unassigned)
    hidden = scene_graph.build(cfg, named)
    declared = scene_graph.build(cfg, named, static={"ground"})

    assert not hidden.surfaces, "naming the ground must be what hides the surfaces"
    assert not hidden.supports

    assert len(declared.surfaces) == len(loose.surfaces)
    assert {s.kind for s in declared.surfaces} == {s.kind for s in loose.surfaces}
    assert {r.object for r in declared.supports if r.resting} == {
        r.object for r in loose.supports if r.resting
    }


def test_declared_scenery_is_flagged_and_kept_out_of_the_interactions():
    """Scenery supports through its fitted lines, never through a filled outline.

    Its convex outline is a slab other bodies are drawn inside, so pairing it for
    non-penetration would project them out of the scene.
    """
    cfg = _cfg("physic")
    named = {**_assignment(cfg), "ground": [1, 9, 11, 13, 19, 24, 25, 28, 29, 30, 31, 32]}
    sg = scene_graph.build(cfg, named, static={"ground"})

    assert sg.static_names == {"ground"}
    assert sg.objects["ground"].static
    assert "ground" in sg.objects, "scenery still needs a trajectory row downstream"
    assert sorted(sg.dynamic_names) == ["ball", "box"]
    assert all("ground" not in (c.a, c.b) for c in sg.interactions)
    assert all(r.object != "ground" for r in sg.supports)
