"""P0 — contracts: every stage boundary must serialise and round-trip.

A stage is replayable iff its inputs are fully serialisable. These tests make
that a checked property rather than an intention.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from pgmpo import contracts as C
from pgmpo.types import (
    ConstraintKind,
    EdgeKind,
    Hardness,
    InteractionEdgeType,
    PrimitiveType,
    Relation,
    Status,
    VerdictClass,
    coerce_primitive,
)
from pgmpo.units import Camera


def _round_trip(model):
    """Serialise and re-validate; the result must equal the original."""
    return type(model).model_validate_json(model.model_dump_json())


# --- the vocabulary -------------------------------------------------------


def test_every_legacy_verb_maps_to_a_primitive():
    """The 22 mpg verbs must all survive the collapse to ~13 primitives."""
    from mpg.types import MotionVerb

    unmapped = [v.value for v in MotionVerb if coerce_primitive(v.value) is None]
    assert unmapped == []


def test_coerce_rejects_nonsense_rather_than_guessing():
    assert coerce_primitive("teleport") is None
    assert coerce_primitive("") is None


def test_coerce_is_case_and_separator_insensitive():
    assert coerce_primitive("ROLL") is PrimitiveType.ROLL
    assert coerce_primitive(" Rolling ") is PrimitiveType.ROLL


# --- scene layer ----------------------------------------------------------


@pytest.fixture
def body() -> C.BodyProperties:
    return C.BodyProperties(
        polygon=[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        mass=4.0,
        inertia=2.667,
        area=4.0,
        radius=1.414,
    )


@pytest.fixture
def scene(body) -> C.SceneGraph:
    return C.SceneGraph(
        sketch="unit",
        camera=Camera(canvas_px=(256.0, 256.0), length_px=32.0),
        objects={
            "ball": C.SceneObject(name="ball", position=[2.0, 3.0], body=body),
            "box": C.SceneObject(name="box", position=[5.0, 3.0], body=body),
        },
        surfaces=[
            C.Surface(
                id="surf_0",
                p0=[0.0, 2.0],
                p1=[8.0, 2.0],
                normal=[0.0, 1.0],
                downhill=[1.0, 0.0],
                length=8.0,
            )
        ],
        supports=[C.SupportRelation(object="ball", surface="surf_0", resting=True, gap=0.0)],
    )


def test_scene_graph_round_trips(scene):
    assert _round_trip(scene) == scene


def test_scene_graph_rejects_unknown_fields(body):
    with pytest.raises(ValidationError):
        C.SceneObject(name="x", position=[0.0, 0.0], body=body, velocity=[1.0, 0.0])


def test_support_lookup_resolves_the_surface(scene):
    assert scene.support_of("ball").id == "surf_0"
    assert scene.support_of("box") is None


def test_body_polygon_is_an_array(body):
    assert body.poly_array().shape == (4, 2)


def test_mass_must_be_positive():
    with pytest.raises(ValidationError):
        C.BodyProperties(polygon=[[0.0, 0.0]], mass=0.0, inertia=1.0, area=1.0, radius=1.0)


# --- motion graph ---------------------------------------------------------


@pytest.fixture
def graph() -> C.MotionGraph:
    return C.MotionGraph(
        sketch="unit",
        nodes=[
            C.MotionNode(id="ball#0", object="ball", index=0, primitive=PrimitiveType.ROLL),
            C.MotionNode(
                id="ball#1",
                object="ball",
                index=1,
                primitive=PrimitiveType.COLLIDE,
                target="box",
            ),
            C.MotionNode(id="box#0", object="box", index=0, primitive=PrimitiveType.REST),
            C.MotionNode(id="box#1", object="box", index=1, primitive=PrimitiveType.SLIDE),
        ],
        edges=[
            C.MotionEdge(id="e0", kind=EdgeKind.SEQUENCE, src="ball#0", dst="ball#1"),
            C.MotionEdge(
                id="e1",
                kind=EdgeKind.CAUSAL,
                src="ball#1",
                dst="box#1",
                relation="transfers_momentum",
            ),
        ],
    )


def test_motion_graph_round_trips(graph):
    assert _round_trip(graph) == graph


def test_nodes_of_returns_plan_order(graph):
    assert [n.id for n in graph.nodes_of("ball")] == ["ball#0", "ball#1"]


def test_objects_preserves_first_appearance_order(graph):
    assert graph.objects == ["ball", "box"]


def test_node_id_convention_is_stable():
    assert C.MotionNode.make_id("ball", 2) == "ball#2"


def test_motion_graph_carries_no_coordinate_field():
    """The IR must have nowhere for a pixel to hide."""
    banned = {"x", "y", "w", "h", "bbox", "position", "px", "frame", "t0", "t1"}
    for model in (C.MotionNode, C.MotionEdge, C.MotionGraph):
        assert not (banned & set(model.model_fields)), model.__name__


def test_relative_duration_must_be_positive():
    with pytest.raises(ValidationError):
        C.MotionNode(
            id="a#0", object="a", index=0, primitive=PrimitiveType.REST, relative_duration=0.0
        )


# --- schedule -------------------------------------------------------------


def test_schedule_lookup_by_node():
    s = C.Schedule(
        num_frames=20,
        windows=[C.NodeWindow(node="ball#0", t0=0, t1=9, t_lo=0.0, t_hi=2.0)],
    )
    assert s.window("ball#0").t1 == 9
    assert s.window("nope") is None


def test_temporal_support_frames_are_clipped():
    sup = C.TemporalSupport(t0=-3, t1=99)
    assert sup.frames(20) == list(range(20))


def test_event_support_is_a_single_frame():
    assert C.TemporalSupport(instant=7.4).frames(20) == [7]


# --- constraints ----------------------------------------------------------


def test_constraint_round_trips():
    c = C.Constraint(
        id="c0",
        kind=ConstraintKind.CONTINUOUS_SUPPORT,
        scope=["ball"],
        reference="surf_0",
        relation=Relation.EQ,
        hardness=Hardness.HARD,
        tolerance=0.05,
        projectable=True,
    )
    assert _round_trip(c) == c


def test_constraint_tolerance_must_be_positive():
    with pytest.raises(ValidationError):
        C.Constraint(id="c", kind=ConstraintKind.NO_PENETRATE, tolerance=0.0)


# --- state ----------------------------------------------------------------


def test_body_state_generalised_coordinates():
    b = C.BodyState(
        object="ball",
        position=[1.0, 2.0],
        velocity=[0.5, -0.25],
        orientation=0.3,
        angular_velocity=-0.1,
    )
    assert np.allclose(b.q(), [1.0, 2.0, 0.3])
    assert np.allclose(b.qdot(), [0.5, -0.25, -0.1])


def test_state_has_no_acceleration_in_its_generalised_coordinates():
    """Acceleration is derived, not integrated. It must not enter q or qdot."""
    b = C.BodyState(object="ball", position=[0.0, 0.0], acceleration=[9.0, 9.0])
    assert np.allclose(b.qdot(), [0.0, 0.0, 0.0])


def test_state_trajectory_positions():
    traj = C.StateTrajectory(
        num_frames=2,
        frames=[
            C.WorldState(time=0.0, bodies={"a": C.BodyState(object="a", position=[0.0, 0.0])}),
            C.WorldState(time=1.0, bodies={"a": C.BodyState(object="a", position=[1.0, 2.0])}),
        ],
    )
    assert traj.positions("a").shape == (2, 2)
    assert traj.objects == ["a"]
    assert traj.body("a", 1).position == [1.0, 2.0]
    assert traj.body("a", 9) is None


def test_confidence_is_bounded():
    with pytest.raises(ValidationError):
        C.BodyState(object="a", position=[0.0, 0.0], confidence=1.5)


# --- interaction graph ----------------------------------------------------


def test_first_frame_with_edge_finds_the_collision():
    series = C.InteractionGraphSeries(
        graphs=[
            C.InteractionGraph(time=0.0),
            C.InteractionGraph(
                time=1.0,
                edges=[
                    C.InteractionEdge(
                        id="x", type=InteractionEdgeType.COLLISION, a="ball", b="box"
                    )
                ],
            ),
        ]
    )
    assert series.first_frame_with(InteractionEdgeType.COLLISION, "box", "ball") == 1
    assert series.first_frame_with(InteractionEdgeType.PUSH, "box", "ball") is None


def test_neighbours_are_symmetric():
    g = C.InteractionGraph(
        vertices=["a", "b"],
        edges=[C.InteractionEdge(id="e", type=InteractionEdgeType.CONTACT, a="a", b="b")],
    )
    assert g.neighbours("a") == ["b"]
    assert g.neighbours("b") == ["a"]


# --- violation report -----------------------------------------------------


def _violation(vid: str, status: Status, severity: float, hard: bool) -> C.ConstraintViolation:
    return C.ConstraintViolation(
        constraint_id=vid,
        constraint=ConstraintKind.CONTINUOUS_SUPPORT,
        status=status,
        severity=severity,
        hardness=Hardness.HARD if hard else Hardness.SOFT,
    )


def test_report_separates_hard_failures():
    r = C.ViolationReport(
        violations=[
            _violation("c0", Status.FAIL, 0.7, True),
            _violation("c1", Status.FAIL, 0.2, False),
            _violation("c2", Status.PASS, 0.0, True),
        ]
    )
    assert [v.constraint_id for v in r.failing()] == ["c0", "c1"]
    assert [v.constraint_id for v in r.hard_failures()] == ["c0"]


def test_acceptance_key_is_lexicographic():
    worse = C.ViolationReport(violations=[_violation("c0", Status.FAIL, 0.1, True)])
    better = C.ViolationReport(
        violations=[_violation("c0", Status.FAIL, 0.9, False)]
    )
    assert better.key() < worse.key()


def test_report_round_trips():
    r = C.ViolationReport(
        sketch="unit", violations=[_violation("c0", Status.FAIL, 0.5, True)]
    )
    assert _round_trip(r) == r


# --- failure report -------------------------------------------------------


def test_failure_report_round_trips():
    f = C.FailureReport(
        failure_type=VerdictClass.SEMANTIC_CONFLICT,
        primitive=PrimitiveType.PUSH,
        node="box#0",
        reason="collision occurs before contact",
        certificate=C.CertificateBlock(
            kind=__import__("pgmpo.types", fromlist=["DetectorKind"]).DetectorKind.IIS,
            constraints=[{"id": "c31", "constraint": "pre_contact_rest"}],
        ),
        scope={"editable_nodes": ["box#0"], "frozen_nodes": ["ball#0"]},
    )
    assert _round_trip(f) == f


# --- parameter schema -----------------------------------------------------


@pytest.fixture
def schema() -> C.ParameterSchema:
    return C.ParameterSchema(
        specs=[
            C.ParameterSpec(
                name="ball#0.impulse",
                group="impulse",
                node="ball#0",
                size=2,
                lower=[-3.0, -3.0],
                upper=[3.0, 3.0],
                prior=[0.0, 0.0],
                sigma=[0.3, 0.3],
            ),
            C.ParameterSpec(
                name="scene.gravity",
                group="scene",
                size=1,
                lower=[0.001],
                upper=[1.0],
                prior=[0.04],
                sigma=[0.01],
            ),
        ]
    )


def test_schema_dimension_and_offsets(schema):
    assert schema.dim == 3
    assert schema.offsets() == {"ball#0.impulse": 0, "scene.gravity": 2}


def test_schema_packs_and_unpacks(schema):
    theta = np.array([0.1, -0.2, 0.05])
    blocks = schema.unpack(theta)
    assert np.allclose(blocks["ball#0.impulse"], [0.1, -0.2])
    assert np.allclose(blocks["scene.gravity"], [0.05])


def test_schema_bounds_and_priors_are_aligned(schema):
    lo, hi = schema.bounds()
    assert lo.shape == hi.shape == (3,)
    assert np.all(lo <= schema.prior_vector())
    assert np.all(schema.prior_vector() <= hi)


def test_empty_schema_is_well_defined():
    empty = C.ParameterSchema()
    assert empty.dim == 0
    assert empty.prior_vector().shape == (0,)
