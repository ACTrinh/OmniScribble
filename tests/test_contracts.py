from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from mpg import contracts as C
from mpg import io as mio
from mpg.types import (
    ConstraintKind,
    DynamicType,
    EventKind,
    ExpectedOutcome,
    MotionVerb,
    coerce_verb,
)

def test_box_centre_roundtrip():
    box = [10.0, 20.0, 30.0, 40.0]
    cx, cy = C.box_centre(box)
    assert (cx, cy) == (25.0, 40.0)
    assert C.box_from_centre(cx, cy, 30.0, 40.0) == box

def test_box_centre_matches_utils_read_traj_convention():
    import utils

    traj = utils.read_traj("[10.00,20.00,30.00,40.00],[10.00,20.00,30.00,40.00]")
    assert traj.shape == (2, 6)
    assert float(traj[0, 0]) == pytest.approx(25.0)
    assert float(traj[0, 1]) == pytest.approx(40.0)

def test_box_gap_separated_touching_overlapping():
    a = [0.0, 0.0, 10.0, 10.0]
    assert C.box_gap(a, [20.0, 0.0, 10.0, 10.0]) == pytest.approx(10.0)
    assert C.box_gap(a, [10.0, 0.0, 10.0, 10.0]) == pytest.approx(0.0)
    assert C.box_gap(a, [5.0, 0.0, 10.0, 10.0]) == pytest.approx(-5.0)
    assert C.box_gap(a, a) == pytest.approx(-10.0)

def test_box_gap_is_symmetric():
    a, b = [0.0, 0.0, 10.0, 10.0], [17.0, 3.0, 4.0, 4.0]
    assert C.box_gap(a, b) == pytest.approx(C.box_gap(b, a))

def test_traj_format_parse_roundtrip():
    plan = {
        "ball": [[float(i), float(i) * 2, 30.0, 40.0] for i in range(20)],
        "box": [[100.0, 165.0, 34.0, 34.0]] * 20,
    }
    assert mio.parse_traj(mio.format_traj(plan)) == plan


def test_write_traj_preserves_subpixel_motion(tmp_path):
    plan = {
        "ball": [
            [10.0 + 0.0025 * frame, 20.0, 30.0, 40.0]
            for frame in range(40)
        ]
    }
    path = tmp_path / "subpixel_traj.txt"

    mio.write_traj(path, plan, num_frames=40)
    written = mio.read_traj_file(path)["ball"]

    assert len(written) == 40
    assert len({tuple(box) for box in written}) == 40
    assert written[-1][0] - written[0][0] == pytest.approx(0.0975)


LEGACY_TRAJ = BASE / "tests" / "fixtures" / "physic_traj_legacy.txt"

def test_real_traj_file_roundtrips_losslessly():
    original = LEGACY_TRAJ.read_text(encoding="utf-8")
    reparsed = mio.format_traj(mio.parse_traj(original))
    assert reparsed == original.rstrip("\n")

def test_legacy_trajectory_is_a_known_bad_regression_fixture():
    plan = mio.read_traj_file(LEGACY_TRAJ)

    assert max(b[0] + b[2] for b in plan["box"]) > 256.0, "box leaves the canvas"
    assert max(b[1] + b[3] for b in plan["ball"]) > 201.0, "ball passes below the ground"

    assert {(b[2], b[3]) for b in plan["ball"]} == {(50.0, 50.0)}

def test_emitted_traj_is_readable_by_downstream_consumer():
    import utils

    plan = {"ball": [[float(i), 50.0, 30.0, 40.0] for i in range(20)]}
    line = mio.format_traj(plan).split("\t", 1)[1]
    traj = utils.read_traj(line)
    assert traj.shape == (20, 6)

def test_contract_guard_rejects_wrong_frame_count():
    with pytest.raises(ValueError, match="frames"):
        mio.check_traj_contract({"a": [[0.0, 0.0, 1.0, 1.0]] * 19}, 20)

def test_contract_guard_rejects_nonfinite_and_degenerate():
    with pytest.raises(ValueError, match="non-finite"):
        mio.check_traj_contract({"a": [[float("nan"), 0.0, 1.0, 1.0]] * 20}, 20)
    with pytest.raises(ValueError, match="non-positive"):
        mio.check_traj_contract({"a": [[0.0, 0.0, 0.0, 1.0]] * 20}, 20)

def test_contract_guard_rejects_missing_semantic_object():
    plan = {"ball": [[0.0, 0.0, 1.0, 1.0]] * 20}
    with pytest.raises(ValueError, match="missing objects"):
        mio.check_traj_contract(plan, 20, required_names={"ball", "box"})

def test_contract_guard_accepts_valid_plan():
    plan = {"ball": [[0.0, 0.0, 1.0, 1.0]] * 20, "box": [[5.0, 5.0, 2.0, 2.0]] * 20}
    mio.check_traj_contract(plan, 20, required_names={"ball", "box"})

def _sample_scene() -> C.SceneGraph:
    return C.SceneGraph(
        sketch="physic",
        objects={
            "ball": C.SceneObject(
                name="ball", bbox_px=[64.0, 56.0, 29.0, 26.0], centroid_px=[78.5, 69.0]
            )
        },
        surfaces=[
            C.SupportSurface(
                id="surf_0", p0_px=[2.0, 2.0], p1_px=[146.0, 181.0],
                length_px=229.0, incline_deg=51.9,
                normal_px=[-0.78, 0.63], downhill_px=[0.63, 0.78],
            )
        ],
        caption="a ball rolls down a ramp",
    )

def _sample_program() -> C.MotionProgram:
    return C.MotionProgram(
        sketch="physic",
        programs={
            "ball": C.ObjectProgram(
                object="ball",
                phases=[
                    C.MotionPhase(
                        index=0, motion_type=MotionVerb.ROLL,
                        dynamic_type=DynamicType.CONSTRAINED,
                        expected_outcome=ExpectedOutcome.DISPLACEMENT,
                        relative_duration=0.35,
                        required_constraints=[ConstraintKind.ON_SURFACE],
                    )
                ],
            )
        },
    )

@pytest.mark.parametrize(
    "model",
    [
        _sample_scene(),
        _sample_program(),
        C.Timeline(sketch="physic", scale=C.SceneScale(unit_px=30.0)),
        C.GeometryConstraints(sketch="physic"),
        C.TrajectoryProposal(sketch="physic"),
        C.ValidationReport(sketch="physic"),
    ],
    ids=["SceneGraph", "MotionProgram", "Timeline", "GeometryConstraints",
         "TrajectoryProposal", "ValidationReport"],
)
def test_every_contract_json_roundtrips(model):
    assert type(model).model_validate_json(model.model_dump_json()) == model

def test_motion_program_schema_has_no_coordinate_fields():
    props = C.MotionPhase.model_json_schema()["properties"]
    numeric = {
        k for k, v in props.items()
        if "number" in str(v.get("type", "")) or "integer" in str(v.get("type", ""))
    }
    assert numeric <= {"index", "relative_duration", "priority"}, (
        f"unexpected numeric field(s) in MotionPhase: {numeric - {'index', 'relative_duration', 'priority'}}"
    )

def test_motion_phase_rejects_nonpositive_duration():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        C.MotionPhase(
            index=0, motion_type=MotionVerb.ROLL,
            dynamic_type=DynamicType.PASSIVE, relative_duration=0.0,
        )

def test_unknown_field_is_rejected_not_silently_dropped():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        C.SceneObject(
            name="x", bbox_px=[0, 0, 1, 1], centroid_px=[0, 0], colour="red"
        )

def test_verification_report_program_resolves_selection():
    prog = _sample_program()
    rep = C.VerificationReport(
        sketch="physic", k=1,
        candidates=[C.CandidateReport(sample_id=7, program=prog)],
        selected_sample_id=7,
    )
    assert rep.program == prog

def test_trajectory_proposal_to_motion_plan_matches_external_contract():
    prop = C.TrajectoryProposal(
        sketch="physic", boxes_px={"ball": [[1.0, 2.0, 3.0, 4.0]] * 20}
    )
    plan = prop.to_motion_plan()
    mio.check_traj_contract(plan, 20)
    assert plan["ball"][0] == [1.0, 2.0, 3.0, 4.0]

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("roll", MotionVerb.ROLL),
        ("Rolling", MotionVerb.ROLL),
        ("  FALLING ", MotionVerb.FALL),
        ("sway", MotionVerb.SWING),
        ("transfers-momentum", None),
        ("", None),
        ("teleport", None),
    ],
)
def test_coerce_verb(raw, expected):
    assert coerce_verb(raw) is expected

def test_dynamic_type_is_closed_and_total():
    assert {d.value for d in DynamicType} == {"PASSIVE", "ACTIVE", "CONSTRAINED"}

def test_event_kinds_cover_stage4_and_stage8():
    assert {"contact", "landing", "peak", "rest"} <= {e.value for e in EventKind}
