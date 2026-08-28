"""Regression invariants for the fifteen physical-mechanism sketches."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from mpg import io as mio
from pgmpo import (
    bbox_projection,
    constraint_compiler,
    motion_graph,
    motion_planner,
    scene_graph,
    state_initializer,
    state_rollout,
)
from pgmpo.config import PGConfig
from pgmpo.contracts import Schedule
from pgmpo.types import ConstraintKind, InteractionEdgeType, PrimitiveType

_DATA = Path(__file__).resolve().parents[2] / "data"


@pytest.fixture(scope="module")
def image_cases():
    captions = json.loads((_DATA / "captions.json").read_text())
    cases = {}
    for index in range(1, 16):
        name = f"image{index}"
        cfg = PGConfig(
            sketch=name,
            caption=captions[name],
            data_dir=_DATA,
            use_mock=True,
            write=False,
            stop_after=6,
            substeps=8,
        )
        semantic = mio.parse_semantic(cfg.path("_semantic.txt").read_text())
        static_path = cfg.path("_static.txt")
        static = mio.parse_static(static_path.read_text()) if static_path.exists() else set()
        scene = scene_graph.build(cfg, semantic, caption=cfg.caption, static=static)
        graph = motion_planner.geometry_plan(scene)
        schedule = motion_graph.solve_stn(graph, scene, cfg)
        assert isinstance(schedule, Schedule)
        constraints = constraint_compiler.compile(graph, scene, schedule, cfg)
        initial = state_initializer.initialize(scene, graph, schedule, constraints, cfg)
        result = state_rollout.rollout(initial, graph, constraints, None, cfg)
        plan = bbox_projection.project(
            result.trajectory, scene, cfg=cfg, constraints=constraints
        )
        cases[index] = (cfg, scene, graph, schedule, constraints, result, plan)
    return cases


def _body(cases, index: int, name: str, frame: int):
    return cases[index][5].trajectory.frames[frame].bodies[name]


def _events(cases, index: int, names: set[str]):
    return [
        event
        for event in cases[index][5].trajectory.events
        if event.kind is InteractionEdgeType.COLLISION and set(event.objects) == names
    ]


def test_all_fifteen_scenes_roll_out_finite(image_cases):
    for index, (cfg, scene, _, _, _, result, plan) in image_cases.items():
        assert result.ok, f"image{index}: {result.error}"
        assert len(result.trajectory.frames) == cfg.num_frames
        assert set(plan) == set(scene.objects)
        for boxes in plan.values():
            array = np.asarray(boxes, dtype=np.float64)
            assert array.shape == (cfg.num_frames, 4)
            assert np.isfinite(array).all()
            assert (array[:, 2:] > 0.0).all()
        for name in scene.static_names:
            positions = np.asarray(
                [frame.bodies[name].position for frame in result.trajectory.frames]
            )
            assert np.allclose(positions, positions[0])


def test_frame_count_only_resamples_image1_physics(image_cases):
    cfg40, scene, graph, _, constraints40, _, plan40 = image_cases[1]
    cfg20 = replace(cfg40, num_frames=20)
    schedule20 = motion_graph.solve_stn(graph, scene, cfg20)
    assert isinstance(schedule20, Schedule)
    constraints20 = constraint_compiler.compile(graph, scene, schedule20, cfg20)
    initial20 = state_initializer.initialize(
        scene, graph, schedule20, constraints20, cfg20
    )
    result20 = state_rollout.rollout(
        initial20, graph, constraints20, None, cfg20
    )
    plan20 = bbox_projection.project(
        result20.trajectory, scene, cfg=cfg20, constraints=constraints20
    )

    assert cfg20.frame_dt == pytest.approx(1.0)
    assert cfg40.frame_duration(cfg40.num_frames - 1) == pytest.approx(19.0)
    for name in ("block", "ball"):
        movement = np.linalg.norm(
            np.asarray(plan40[name][-1][:2]) - np.asarray(plan40[name][0][:2])
        )
        assert movement > 8.0
        assert np.allclose(plan40[name][-1], plan20[name][-1], atol=0.15)

    cable = next(
        c for c in constraints20.constraints if c.kind is ConstraintKind.CABLE
    )
    a, b = (initial20.bodies[name] for name in cable.scope[:2])
    pa = np.asarray(a.position) + np.asarray(cable.params["attach_a"])
    pb = np.asarray(b.position) + np.asarray(cable.params["attach_b"])
    ua = pa - np.asarray(cable.params["guide_a"])
    ub = pb - np.asarray(cable.params["guide_b"])
    ua /= np.linalg.norm(ua)
    ub /= np.linalg.norm(ub)
    cable_rate = ua @ np.asarray(a.velocity) + ub @ np.asarray(b.velocity)
    assert abs(cable_rate) < 1e-9
    assert initial20.bodies["block"].velocity[1] < 0.0
    assert initial20.bodies["ball"].velocity[1] > 0.0

    slide = next(
        c for c in constraints40.constraints
        if c.kind is ConstraintKind.FRICTION_CONE and c.scope == ["block"]
    )
    assert float(slide.params["friction"]) < cfg40.friction


@pytest.mark.parametrize(
    ("index", "falling", "rising"),
    [(1, "block", "ball"), (2, "black_box", "white_box")],
)
def test_pulley_loads_move_oppositely_at_constant_cable_length(
    image_cases, index, falling, rising
):
    _, _, _, _, constraints, result, plan = image_cases[index]
    cable = next(c for c in constraints.constraints if c.kind is ConstraintKind.CABLE)
    residuals = [
        abs(constraints.residual(cable, frame)) for frame in result.trajectory.frames
    ]
    assert max(residuals) <= 0.06
    assert _body(image_cases, index, falling, -1).position[1] < _body(
        image_cases, index, falling, 0
    ).position[1]
    assert _body(image_cases, index, rising, -1).position[1] > _body(
        image_cases, index, rising, 0
    ).position[1]
    for connector in ("connector_a", "connector_b"):
        name = cable.params[connector]
        assert not np.allclose(plan[name][0], plan[name][-1])


@pytest.mark.parametrize(
    ("index", "left", "right"),
    [(3, "ball", "ball_2"), (9, "cart_2", "cart")],
)
def test_head_on_pairs_collide_once_and_bounce(image_cases, index, left, right):
    events = _events(image_cases, index, {left, right})
    assert len(events) == 1
    left_initial = _body(image_cases, index, left, 0).velocity[0]
    right_initial = _body(image_cases, index, right, 0).velocity[0]
    assert left_initial > 0.0 and right_initial < 0.0
    after_impact = range(int(np.ceil(events[0].time)), image_cases[index][0].num_frames)
    assert any(_body(image_cases, index, left, t).velocity[0] < 0.0 for t in after_impact)
    assert any(_body(image_cases, index, right, t).velocity[0] > 0.0 for t in after_impact)


def test_launch_fall_and_table_edge_cases(image_cases):
    assert _body(image_cases, 4, "rocket", -1).position[1] > _body(
        image_cases, 4, "rocket", 0
    ).position[1]
    projectile_delta = np.asarray(_body(image_cases, 12, "projectile", -1).position) - np.asarray(
        _body(image_cases, 12, "projectile", 0).position
    )
    assert np.linalg.norm(projectile_delta) > 0.5
    for name in ("ball", "ball_2", "ball_3", "ball_4"):
        assert _body(image_cases, 11, name, -1).position[1] < _body(
            image_cases, 11, name, 0
        ).position[1]
    edge_start = _body(image_cases, 10, "ball", 0).position
    edge_end = _body(image_cases, 10, "ball", -1).position
    assert edge_end[0] > edge_start[0]
    assert edge_end[1] < edge_start[1] - 0.2


@pytest.mark.parametrize(
    ("index", "name", "scale_field"),
    [
        (3, "ball", "collision_speed_scale"),
        (3, "ball_2", "collision_speed_scale"),
        (12, "projectile", "cannon_launch_speed_scale"),
        (14, "ball", "fast_ramp_exit_speed_scale"),
    ],
)
def test_energetic_prompts_boost_initial_speed(
    image_cases, index, name, scale_field
):
    cfg, scene, graph, schedule, constraints, result, _ = image_cases[index]
    baseline_cfg = replace(cfg, **{scale_field: 1.0})
    baseline = state_initializer.initialize(
        scene, graph, schedule, constraints, baseline_cfg
    )
    boosted_speed = np.linalg.norm(result.trajectory.frames[0].bodies[name].velocity)
    baseline_speed = np.linalg.norm(baseline.bodies[name].velocity)
    assert boosted_speed > 1.25 * baseline_speed
    if index == 3:
        event = _events(image_cases, 3, {"ball", "ball_2"})[0]
        assert event.time < 25.0


@pytest.mark.parametrize("index", [5, 7, 13])
def test_pendulums_preserve_pivot_radius_without_teleporting(image_cases, index):
    _, _, _, _, constraints, result, _ = image_cases[index]
    pivot = next(c for c in constraints.constraints if c.kind is ConstraintKind.PIVOT)
    residuals = [
        abs(constraints.residual(pivot, frame)) for frame in result.trajectory.frames
    ]
    assert max(residuals) <= 0.08
    positions = np.asarray(
        [frame.bodies[pivot.scope[0]].position for frame in result.trajectory.frames]
    )
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    assert steps.max() < 0.3 * float(pivot.params["length"])


def test_vehicle_pendulum_and_nail_blocker_interactions(image_cases):
    assert abs(
        _body(image_cases, 5, "car", -1).position[0]
        - _body(image_cases, 5, "car", 0).position[0]
    ) > 0.5
    assert len(_events(image_cases, 13, {"pendulum", "nail"})) == 1


def test_dominoes_are_contact_driven_without_overlap(image_cases):
    cfg, _, _, schedule, constraints, result, plan = image_cases[6]
    scheduled_starts = [
        schedule.window(f"domino_{index}#0").t0 for index in range(1, 7)
    ]
    assert scheduled_starts == sorted(scheduled_starts)
    assert len(set(scheduled_starts)) >= 4

    frames = result.trajectory.frames
    actual_starts = [
        next(
            frame_index
            for frame_index, frame in enumerate(frames)
            if abs(frame.bodies[f"domino_{index}"].orientation) > 0.05
        )
        for index in range(1, 7)
    ]
    assert actual_starts == sorted(actual_starts)
    assert len(set(actual_starts)) == 6

    contacts = [
        constraint
        for constraint in constraints.constraints
        if constraint.kind is ConstraintKind.NO_PENETRATE
        and float(constraint.params.get("causal_tip_contact", 0.0)) > 0.5
    ]
    assert {frozenset(constraint.scope) for constraint in contacts} == {
        frozenset((f"domino_{index}", f"domino_{index + 1}"))
        for index in range(1, 6)
    }
    assert min(
        constraints.residual(constraint, frame)
        for constraint in contacts
        for frame in frames
    ) >= -2e-6

    gravity_loads = [
        constraint
        for constraint in constraints.constraints
        if constraint.kind is ConstraintKind.GRAVITY_LOAD
        and constraint.scope
        and constraint.scope[0].startswith("domino_")
    ]
    assert all(constraint.support.t1 == cfg.num_frames - 1 for constraint in gravity_loads)

    for index in range(1, 7):
        assert abs(frames[-1].bodies[f"domino_{index}"].orientation) > 0.2
        assert not np.isclose(
            plan[f"domino_{index}"][0][2], plan[f"domino_{index}"][-1][2]
        )


def test_table_ball_lands_on_ground_instead_of_falling_through(image_cases):
    result = image_cases[10][5]
    start = result.trajectory.frames[0].bodies["ball"]
    penultimate = result.trajectory.frames[-2].bodies["ball"]
    end = result.trajectory.frames[-1].bodies["ball"]
    assert end.position[1] < start.position[1] - 1.0
    assert abs(end.velocity[1]) < 0.02
    assert abs(end.position[1] - penultimate.position[1]) < 0.05


def test_four_balls_rebound_repeatedly_with_decay_and_settle(image_cases):
    result = image_cases[11][5]
    for name in ("ball", "ball_2", "ball_3", "ball_4"):
        velocities = np.asarray(
            [frame.bodies[name].velocity[1] for frame in result.trajectory.frames]
        )
        peaks = []
        in_rebound = False
        for velocity in velocities:
            if velocity > 0.005:
                if not in_rebound:
                    peaks.append(float(velocity))
                    in_rebound = True
                else:
                    peaks[-1] = max(peaks[-1], float(velocity))
            else:
                in_rebound = False
        assert len(peaks) >= 2
        assert all(later < earlier for earlier, later in zip(peaks, peaks[1:]))
        assert abs(velocities[-1]) < 0.01


def test_spring_stretches_with_its_load(image_cases):
    _, _, _, _, constraints, _, plan = image_cases[8]
    spring = next(c for c in constraints.constraints if c.kind is ConstraintKind.SPRING)
    load = spring.scope[0]
    assert _body(image_cases, 8, load, -1).position[1] < _body(
        image_cases, 8, load, 0
    ).position[1]
    connector = spring.params["connector"]
    assert plan[connector][-1][3] > plan[connector][0][3]


def test_curved_track_launch_and_halfway_fall(image_cases):
    _, _, graph14, schedule14, _, result14, _ = image_cases[14]
    assert [node.primitive for node in graph14.nodes_of("ball")] == [
        PrimitiveType.ROLL,
        PrimitiveType.FALL,
    ]
    takeoff = schedule14.window("ball#1").t0
    frames14 = result14.trajectory.frames
    before14 = frames14[takeoff].bodies["ball"]
    end14 = frames14[-1].bodies["ball"]
    assert np.linalg.norm(frames14[0].bodies["ball"].velocity) > 0.12
    assert end14.position[0] > before14.position[0] + 0.4
    assert end14.position[1] > before14.position[1] + 0.25

    _, _, graph15, schedule15, constraints15, result15, _ = image_cases[15]
    assert [node.primitive for node in graph15.nodes_of("ball")] == [
        PrimitiveType.ROLL,
        PrimitiveType.FALL,
    ]
    release = schedule15.window("ball#1").t0
    frames15 = result15.trajectory.frames
    before15 = frames15[release - 1].bodies["ball"]
    released15 = frames15[release].bodies["ball"]
    end15 = frames15[-1].bodies["ball"]
    assert released15.position[0] > frames15[0].bodies["ball"].position[0] + 1.0
    assert released15.position[1] > frames15[0].bodies["ball"].position[1] + 0.1
    assert np.linalg.norm(released15.velocity) < 0.25 * np.linalg.norm(before15.velocity)
    assert end15.position[0] < released15.position[0] - 0.1
    assert end15.position[1] < released15.position[1] - 0.05
    release_constraint = next(
        constraint
        for constraint in constraints15.constraints
        if constraint.provenance.node == "ball#1"
        and "release_speed_scale" in constraint.params
    )
    assert release_constraint.params["release_speed_scale"] == pytest.approx(
        image_cases[15][0].halfway_release_speed_scale
    )
