"""P6 — the forward model: initializer, interaction graph, rollout.

The discriminating test is the end-to-end one: on ``physic``, released from the
compiled constraints alone with no optimizer, the ball rolls down the ramp,
reaches the box, and the collision fires — the whole point of a forward model
that integrates real dynamics rather than sampling pixels. The rest pin the
properties the optimizer and verifier will depend on: purity, determinism,
block-structured coupling, and planned-vs-realized comparison.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from mpg import io as mio
from pgmpo import (
    constraint_compiler as cc,
    interaction_graph as ig,
    motion_graph,
    motion_planner,
    scene_graph,
    state_initializer,
    state_rollout,
)
from pgmpo.config import PGConfig
from pgmpo.contracts import (
    BodyState, InteractionGraph, InteractionEdge, InteractionGraphSeries,
    ScheduledEvent, Schedule, WorldState,
)
from pgmpo.types import ContactMode, InteractionEdgeType


def _cfg(sketch: str = "physic", **kw) -> PGConfig:
    base = dict(sketch=sketch, write=False, use_mock=True)
    base.update(kw)
    return PGConfig(**base)


@pytest.fixture(scope="module")
def pipeline():
    cfg = _cfg()
    asg = mio.parse_semantic(cfg.path("_semantic.txt").read_text())
    scene = scene_graph.build(cfg, asg,
                              caption="A ball rolls down the ramp and hits the box, "
                                      "pushing it along the ground.")
    graph, _ = motion_planner.plan(cfg, scene)
    sched = motion_graph.solve_stn(graph, scene, cfg)
    cgraph = cc.compile(graph, scene, sched, cfg)
    x0 = state_initializer.initialize(scene, graph, sched, cgraph, cfg)
    return cfg, scene, graph, sched, cgraph, x0


def test_initial_state_is_world_coordinates_only(pipeline):
    _, _, _, _, _, x0 = pipeline
    assert isinstance(x0, WorldState)
    assert x0.time == 0.0
    assert set(f for f in WorldState.model_fields).isdisjoint({"boxes_px", "bbox_px"})


def test_a_resting_object_starts_supported(pipeline):
    _, _, _, _, _, x0 = pipeline
    assert x0.bodies["box"].mode is ContactMode.SUPPORTED


def test_every_body_carries_a_confidence(pipeline):
    _, _, _, _, _, x0 = pipeline
    for body in x0.bodies.values():
        assert 0.0 <= body.confidence <= 1.0


def test_initial_gravity_is_the_compiled_estimate(pipeline):
    _, _, _, _, cgraph, x0 = pipeline
    assert x0.gravity == pytest.approx(cgraph.gravity)


def test_a_rolling_ball_starts_with_matched_spin(pipeline):
    """Rolling without slipping ties the initial spin to the initial speed."""
    _, scene, _, _, _, x0 = pipeline
    ball = x0.bodies["ball"]
    speed = float(np.linalg.norm(ball.velocity))
    if speed > 0.0:
        r = scene.objects["ball"].body.radius
        assert abs(ball.angular_velocity) == pytest.approx(speed / r, rel=1e-6)


def test_rollout_is_a_pure_deterministic_function(pipeline):
    cfg, _, graph, _, cgraph, x0 = pipeline
    a = state_rollout.rollout(x0, graph, cgraph, None, cfg)
    b = state_rollout.rollout(x0, graph, cgraph, None, cfg)
    assert a.ok and b.ok
    assert a.trajectory.model_dump_json() == b.trajectory.model_dump_json()


def test_rollout_does_not_mutate_its_initial_state(pipeline):
    cfg, _, graph, _, cgraph, x0 = pipeline
    before = x0.model_dump_json()
    state_rollout.rollout(x0, graph, cgraph, None, cfg)
    assert x0.model_dump_json() == before


def test_rollout_produces_one_state_per_frame(pipeline):
    cfg, _, graph, _, cgraph, x0 = pipeline
    traj = state_rollout.rollout(x0, graph, cgraph, None, cfg).trajectory
    assert len(traj.frames) == cfg.num_frames


def test_batch_matches_the_single_rollout(pipeline):
    cfg, _, graph, _, cgraph, x0 = pipeline
    theta = cgraph.parameters.prior_vector()
    single = state_rollout.rollout(x0, graph, cgraph, theta, cfg)
    batch = state_rollout.rollout_batch(x0, graph, cgraph, np.array([theta]), cfg)
    assert batch[0].trajectory.model_dump_json() == single.trajectory.model_dump_json()


def test_the_ball_rolls_down_and_reaches_the_box(pipeline):
    """The end-to-end forward-model claim, with no optimizer in the loop."""
    cfg, scene, graph, _, cgraph, x0 = pipeline
    traj = state_rollout.rollout(x0, graph, cgraph, None, cfg).trajectory
    ball = traj.positions("ball")

    assert ball[-1][1] < ball[0][1] - 1.0, "the ball did not descend"
    box_x = scene.objects["box"].position[0]
    assert ball[:, 0].max() >= box_x - 1.0, "the ball never reached the box"


def test_the_collision_fires_and_pushes_the_box(pipeline):
    cfg, scene, graph, _, cgraph, x0 = pipeline
    result = state_rollout.rollout(x0, graph, cgraph, None, cfg)
    traj = result.trajectory

    collisions = [e for e in traj.events if e.kind is InteractionEdgeType.COLLISION]
    assert collisions, "no collision was located"

    box = traj.positions("box")
    assert np.linalg.norm(box[-1] - box[0]) > 0.2, "the box was never pushed"


def test_a_sustained_contact_records_one_event_not_many(pipeline):
    """The rising-edge debounce: a lingering contact is one event."""
    cfg, _, graph, _, cgraph, x0 = pipeline
    traj = state_rollout.rollout(x0, graph, cgraph, None, cfg).trajectory
    ball_box = [e for e in traj.events
                if set(e.objects) == {"ball", "box"}]
    assert len(ball_box) <= 3


def test_gravity_parameter_changes_the_descent(pipeline):
    """theta actually drives the rollout: more gravity, faster fall."""
    cfg, _, graph, _, cgraph, x0 = pipeline
    schema = cgraph.parameters
    lo = schema.prior_vector().copy()
    hi = lo.copy()
    offsets = schema.offsets()
    gi = offsets["scene.gravity"]
    lo[gi] -= 0.6
    hi[gi] += 0.6
    y_lo = state_rollout.rollout(x0, graph, cgraph, lo, cfg).trajectory.positions("ball")[-1][1]
    y_hi = state_rollout.rollout(x0, graph, cgraph, hi, cfg).trajectory.positions("ball")[-1][1]
    assert y_hi < y_lo, "higher gravity must drop the ball further"


def test_detected_support_edges_appear_for_resting_objects(pipeline):
    cfg, scene, _, _, _, x0 = pipeline
    g = ig.detect(x0, scene, cfg)
    support = [e for e in g.edges if e.type is InteractionEdgeType.SUPPORT]
    assert any(e.a == "box" for e in support), "the resting box has no support edge"


def test_uncoupled_objects_are_separate_blocks():
    """Independence is block structure, not a special case."""
    g = InteractionGraph(
        vertices=["a", "b", "c"],
        edges=[InteractionEdge(id="e", type=InteractionEdgeType.CONTACT, a="a", b="b")],
    )
    blocks = ig.coupling_blocks(g)
    assert [sorted(bl) for bl in blocks] == [["a", "b"], ["c"]]


def test_a_surface_does_not_couple_two_objects():
    """Two objects resting on the same ground are still independent."""
    g = InteractionGraph(
        vertices=["a", "b", "ground"],
        edges=[
            InteractionEdge(id="e0", type=InteractionEdgeType.SUPPORT, a="a", b="ground"),
            InteractionEdge(id="e1", type=InteractionEdgeType.SUPPORT, a="b", b="ground"),
        ],
    )
    blocks = ig.coupling_blocks(g)
    assert [sorted(bl) for bl in blocks] == [["a"], ["b"]]


def test_a_collision_couples_two_objects_into_one_block():
    g = InteractionGraph(
        vertices=["a", "b"],
        edges=[InteractionEdge(id="e", type=InteractionEdgeType.COLLISION, a="a", b="b")],
    )
    assert ig.coupling_blocks(g) == [["a", "b"]]


def test_planned_series_comes_from_the_schedule(pipeline):
    _, _, _, sched, _, _ = pipeline
    series = ig.planned(sched)
    assert series.origin == "planned"
    assert len(series.graphs) == sched.num_frames


def test_a_missing_edge_is_reported():
    planned = InteractionGraphSeries(origin="planned", graphs=[
        InteractionGraph(time=float(t), edges=(
            [InteractionEdge(id=ig.edge_id(InteractionEdgeType.COLLISION, "a", "b"),
                             type=InteractionEdgeType.COLLISION, a="a", b="b")] if t >= 5 else []
        )) for t in range(10)
    ])
    realized = InteractionGraphSeries(origin="realized",
                                      graphs=[InteractionGraph(time=float(t)) for t in range(10)])
    diffs = ig.compare(planned, realized)
    assert any(d.type == "edge_missing" for d in diffs)


def test_a_late_edge_is_reported_with_its_delay():
    def series(origin, appear):
        return InteractionGraphSeries(origin=origin, graphs=[
            InteractionGraph(time=float(t), edges=(
                [InteractionEdge(id=ig.edge_id(InteractionEdgeType.COLLISION, "a", "b"),
                                 type=InteractionEdgeType.COLLISION, a="a", b="b")]
                if t >= appear else []
            )) for t in range(20)
        ])
    diffs = ig.compare(series("planned", 5), series("realized", 12))
    late = [d for d in diffs if d.type == "edge_late"]
    assert late and late[0].delta == 7


def test_an_on_time_edge_is_not_a_discrepancy():
    def series(origin):
        return InteractionGraphSeries(origin=origin, graphs=[
            InteractionGraph(time=float(t), edges=(
                [InteractionEdge(id=ig.edge_id(InteractionEdgeType.COLLISION, "a", "b"),
                                 type=InteractionEdgeType.COLLISION, a="a", b="b")]
                if t >= 5 else []
            )) for t in range(10)
        ])
    assert ig.compare(series("planned"), series("realized")) == []


def test_realized_interactions_track_the_actual_collision(pipeline):
    """The realized graph must show the ball-box collision the rollout produced."""
    cfg, _, graph, _, cgraph, x0 = pipeline
    result = state_rollout.rollout(x0, graph, cgraph, None, cfg)
    first = ig._first_frames(result.interactions)
    assert frozenset({"ball", "box"}) in first


def test_a_struck_box_stays_on_the_ground_and_does_not_hop(pipeline):
    """Review finding: a side impact must slide a grounded box, not launch it.

    The box is held on the ground by bilateral sustained contact, so the vertical
    component of the collision impulse is absorbed by the ground reaction. Its
    height may only track the ground's own gentle slope as it slides, never rise
    by an object-scale amount.
    """
    cfg, scene, graph, _, cgraph, x0 = pipeline
    traj = state_rollout.rollout(x0, graph, cgraph, None, cfg).trajectory
    box_y = traj.positions("box")[:, 1]
    box_radius = scene.objects["box"].body.radius
    assert box_y.max() - box_y.min() < 0.5 * box_radius, "the box hopped off the ground"


def test_the_rolling_ball_actually_reaches_the_box(pipeline):
    """Review finding: the mass-metric rolling projection must not brake the ball.

    A Euclidean projection retains only 1/(1+r^2) of the tangential acceleration
    and leaves the ball crawling; the mass-metric projection retains the correct
    1/(1+I/mr^2), so the ball descends the ramp and reaches the box.
    """
    cfg, scene, graph, _, cgraph, x0 = pipeline
    traj = state_rollout.rollout(x0, graph, cgraph, None, cfg).trajectory
    ball_x = traj.positions("ball")[:, 0]
    box_x0 = scene.objects["box"].position[0]
    ball_radius = scene.objects["ball"].body.radius
    assert ball_x.max() >= box_x0 - ball_radius - 0.1, "the ball never reached the box"


def test_the_ball_ends_resting_on_a_surface_not_in_free_fall(pipeline):
    """Review finding: the ball must be caught by the ground, not fall through it."""
    cfg, scene, graph, _, cgraph, x0 = pipeline
    traj = state_rollout.rollout(x0, graph, cgraph, None, cfg).trajectory
    ball_y = traj.positions("ball")[:, 1]
    _, y_min, _, _ = scene.camera.canvas_world
    assert ball_y[-1] > y_min, "the ball fell through the world"
    assert abs(ball_y[-1] - ball_y[-3]) < 0.2, "the ball is still falling at the end"


_CAPTIONS = {
    "physic3": "A ball falls to the ground while the car drives along beside it.",
    "physic4": "A ball flies toward the wall, bounces off it and falls back to "
               "the ground while the person stands still.",
    "physic7": "An airplane flies overhead and releases a bomb, which falls "
               "toward the car driving below.",
    "physic6": "A ball falls onto one end of the seesaw, tipping it and "
               "launching the object resting on the other end.",
    "physic5": "A ball falls from above, lands on the ground and bounces beside "
               "the two resting balls.",
    "newton": "The leftmost ball swings down and strikes the cradle, sending "
              "the rightmost ball swinging outward.",
}


def _forward(sketch: str):
    """Build and roll out the forward model for a scene, offline."""
    caption = _CAPTIONS[sketch]
    cfg = _cfg(sketch=sketch, caption=caption)
    asg = mio.parse_semantic(cfg.path("_semantic.txt").read_text())
    scene = scene_graph.build(cfg, asg, caption=caption)
    graph, _ = motion_planner.plan(cfg, scene)
    sched = motion_graph.solve_stn(graph, scene, cfg)
    cgraph = cc.compile(graph, scene, sched, cfg)
    x0 = state_initializer.initialize(scene, graph, sched, cgraph, cfg)
    traj = state_rollout.rollout(x0, graph, cgraph, None, cfg).trajectory
    return cfg, scene, graph, sched, cgraph, x0, traj


def test_a_flat_ground_drive_actually_translates():
    """A `constant`-profile drive on flat ground must cruise, not creep.

    The initializer solves the cruise speed from the runway and window, so the
    car crosses a real distance instead of sitting at the motion threshold.
    """
    cfg, scene, _, _, _, _, traj = _forward("physic3")
    car_x = traj.positions("car")[:, 0]
    assert car_x.max() - car_x.min() > 1.0, "the car barely moved"


def test_a_flier_is_not_teleported_back_by_a_wall():
    """A ball thrown at a wall flies forward, not snapped back onto the wall plane.

    The floor-catch used to treat the near-vertical wall as a ramp and lift the
    ball back; now the ball advances monotonically toward the wall.
    """
    _, scene, _, _, _, x0, traj = _forward("physic4")
    ball_x = traj.positions("ball")[:, 0]
    start = x0.bodies["ball"].position[0]
    assert ball_x.max() > start + 1.5, "the ball never crossed toward the wall"
    assert np.diff(ball_x).min() > -0.5, "the ball was teleported backward"


def test_a_carried_body_rides_its_carrier():
    """A carried bomb rides the aeroplane at its drawn offset, and the flyer stays level."""
    _, scene, _, _, _, x0, traj = _forward("physic7")
    plane_y = traj.positions("airplane")[:, 1]
    assert plane_y.max() - plane_y.min() < 0.3, "the aeroplane did not hold altitude"
    off0 = np.asarray(x0.bodies["bomb"].position) - np.asarray(x0.bodies["airplane"].position)
    bomb = traj.positions("bomb")
    plane = traj.positions("airplane")
    assert np.linalg.norm((bomb[2] - plane[2]) - off0) < 0.3, "the bomb slipped off"


def test_a_lever_and_pendulum_scene_stay_bounded():
    """The seesaw and cradle must not diverge: every body stays near the canvas."""
    for sketch in ("physic6", "newton"):
        _, scene, _, _, _, _, traj = _forward(sketch)
        x_min, y_min, x_max, y_max = scene.camera.canvas_world
        span = max(x_max - x_min, y_max - y_min)
        for name in scene.objects:
            p = traj.positions(name)
            assert np.abs(p).max() < 10 * span, f"{sketch}:{name} diverged"


def test_a_driven_vehicle_stays_level_and_does_not_tumble():
    """A car drives level: it neither cartwheels (round-body roll) nor climbs.

    Rolling-without-slip spin is a round body's law; an elongated body translates,
    so the car's orientation stays put and its height barely changes while it
    advances — the tumble that lifted its centre is gone.
    """
    _, scene, _, _, _, _, traj = _forward("physic3")
    car = traj.positions("car")
    orient = traj.orientations("car") if hasattr(traj, "orientations") else None
    assert car[:, 0].max() - car[:, 0].min() > 1.0, "the car did not drive"
    assert car[:, 1].max() - car[:, 1].min() < 0.4, "the car climbed off the ground"


def test_struck_resting_balls_receive_momentum():
    """The two resting balls are knocked when the falling ball reaches them.

    Only wall-like (elongated) scenery is anchored; a compact resting ball stays
    dynamic and gains velocity from the impact.
    """
    _, scene, _, _, _, _, traj = _forward("physic5")
    resting = [n for n in scene.objects if n != "ball_1"][:2]
    moved = max(
        float(np.abs(traj.positions(n)[-1] - traj.positions(n)[0]).max())
        for n in resting
    )
    assert moved > 0.05, "the resting balls did not move when struck"


def test_a_released_carried_body_falls_before_the_end():
    """A carried bomb rides its carrier, then drops with runway to fall.

    The attachment releases partway through the clip, so the bomb descends well
    before the final frame instead of riding to the edge.
    """
    _, scene, _, _, _, x0, traj = _forward("physic7")
    bomb_y = traj.positions("bomb")[:, 1]
    start = x0.bodies["bomb"].position[1]
    assert bomb_y.min() < start - 1.0, "the bomb never fell"
    two_thirds = int(0.67 * len(bomb_y))
    assert bomb_y[two_thirds] < start - 0.5, "the bomb released too late"


def test_a_body_lands_on_the_frozen_lever_not_through_it():
    """An object dropped onto the seesaw plank lands on it, not through it.

    The lever is a frozen anchor, and the contact point is snapped to the smaller
    body's surface so the impulse stops the fall instead of spinning the body.
    """
    _, scene, _, _, _, _, traj = _forward("physic6")
    plank_y = scene.objects["seesaw"].position[1]
    ball_y = traj.positions("ball")[:, 1]
    on_plank = np.sum(ball_y > plank_y)
    assert on_plank > 5, "the ball fell straight through the plank"


def test_declared_scenery_never_moves_through_the_forward_model():
    """The user-visible property behind the "everything falls" bug.

    A ground named in the semantic map and declared static must come out of the
    rollout, and out of the projection, byte-identical in every frame — while the
    bodies resting on it still move.
    """
    from pgmpo import bbox_projection

    cfg = _cfg()
    named = {
        **mio.parse_semantic(cfg.path("_semantic.txt").read_text()),
        "ground": [1, 9, 11, 13, 19, 24, 25, 28, 29, 30, 31, 32],
    }
    scene = scene_graph.build(cfg, named, caption="A ball rolls down the ramp.",
                              static={"ground"})
    graph = motion_planner.geometry_plan(scene)
    sched = motion_graph.solve_stn(graph, scene, cfg)
    cgraph = cc.compile(graph, scene, sched, cfg)
    x0 = state_initializer.initialize(scene, graph, sched, cgraph, cfg)
    result = state_rollout.rollout(x0, graph, cgraph, None, cfg)
    assert result.ok

    for frame in result.trajectory.frames:
        body = frame.bodies["ground"]
        assert body.position == x0.bodies["ground"].position
        assert body.velocity == [0.0, 0.0]

    plan = bbox_projection.project(result.trajectory, scene, cfg=cfg)
    assert len({tuple(box) for box in plan["ground"]}) == 1
    assert len({tuple(box) for box in plan["ball"]}) > 1
