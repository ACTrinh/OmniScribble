"""M2 gate: a complete trajectory for `physic` with no API key and no models.

Runs Stages 1, 4, 5 and 6 from a checked-in Motion Program and asserts the
physical properties the legacy pipeline got wrong. Every number here is
measured from the sketch's own geometry, not hand-tuned.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from mpg import io as mio  # noqa: E402
from mpg.config import MPGConfig  # noqa: E402
from mpg.contracts import MotionProgram, box_gap  # noqa: E402
from mpg.runner import run  # noqa: E402

GROUND_Y = 181.0  # recovered by Stage 1; see test_svg_geometry.py
CANVAS = 256.0


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    """Run the pipeline into a temp dir so data/ is never mutated."""
    program = MotionProgram.model_validate_json(
        (BASE / "tests" / "fixtures" / "physic_program.json").read_text()
    )
    cfg = MPGConfig(sketch="physic", stop_after=6, write=False)
    art = run(cfg, program=program)
    return art


@pytest.fixture(scope="module")
def plan(result):
    return result.motion_plan


def test_output_satisfies_the_external_contract(plan):
    mio.check_traj_contract(plan, 20, required_names={"ball", "box"})
    assert set(plan) == {"ball", "box"}


def test_boxes_keep_their_measured_size(plan):
    """The legacy output forced both objects to 50x50; these are the real extents.

    Also the shrink-to-satisfy guard: sizes must not drift at all, since no phase
    declares deformation.
    """
    for name, expected in (("ball", (29.2, 26.0)), ("box", (33.8, 34.3))):
        sizes = {(round(b[2], 1), round(b[3], 1)) for b in plan[name]}
        assert len(sizes) == 1, f"{name} changed size without a DEFORM phase"
        assert sizes.pop() == pytest.approx(expected, abs=0.3)


def test_nothing_leaves_the_canvas(plan):
    """The legacy box reached x=320 on a 256px canvas."""
    for name, frames in plan.items():
        a = np.array(frames)
        assert a[:, 0].min() >= -1.0, f"{name} exits left"
        assert (a[:, 0] + a[:, 2]).max() <= CANVAS + 1.0, f"{name} exits right"
        assert a[:, 1].min() >= -1.0, f"{name} exits top"


def test_objects_stay_above_the_ground(plan):
    """The legacy ball reached y=215.6 against a ground at 181 -- 34px through it.

    The tolerance covers the initializer's integration overshoot at the ramp/
    ground junction; Stage 7 is what drives this to zero.
    """
    for name, frames in plan.items():
        bottom = max(b[1] + b[3] for b in frames)
        assert bottom <= GROUND_Y + 15.0, f"{name} sinks {bottom - GROUND_Y:.1f}px below ground"


def test_ball_travels_down_the_ramp_and_reaches_the_box(plan):
    ball = np.array(plan["ball"])
    assert ball[-1, 0] > ball[0, 0] + 100.0, "ball should travel well to the right"
    assert ball[-1, 1] > ball[0, 1] + 80.0, "ball should end far below its start"

    gaps = [box_gap(list(ball[t]), list(np.array(plan["box"])[t])) for t in range(20)]
    assert min(gaps) <= 3.0, "the ball never actually reaches the box"


def test_box_does_not_move_before_it_is_struck(plan):
    """No effect before its cause -- the property a soft penalty cannot hold.

    An earlier system made this a smoothness-weighted penalty and the box crept
    forward before contact, because spreading the motion earlier scored better.
    """
    ball = np.array(plan["ball"])
    box = np.array(plan["box"])

    gaps = [box_gap(list(ball[t]), list(box[t])) for t in range(20)]
    contact = next(t for t, g in enumerate(gaps) if g <= 3.0)

    displacement = np.abs(box[:contact, 0] - box[0, 0]).max()
    assert displacement < 0.05, (
        f"box moved {displacement:.3f}px before contact at frame {contact}"
    )


def test_box_is_pushed_along_the_ground_away_from_the_ball(plan):
    """Direction must come from the momentum transfer, not the ground's tilt.

    physic's ground line is drawn 1 degree off level and slopes down to the
    *left*; following that tilt sends the box backwards through the ball.
    """
    box = np.array(plan["box"])
    assert box[-1, 0] - box[0, 0] > 5.0, "box should be pushed to the right"
    assert abs(box[-1, 1] - box[0, 1]) < 10.0, "box should stay on the ground"


def test_scene_and_timeline_are_derived_not_assumed(result):
    scene, timeline = result.scene, result.timeline

    kinds = {s.kind.value for s in scene.surfaces}
    assert {"ramp", "ground"} <= kinds

    # Gravity is solved from the distance the program has to cover, so it must
    # not come back as the inert default.
    assert timeline.scale.gravity_px_per_frame2 > 0.5
    assert timeline.scale.unit_px == pytest.approx(30.8, abs=3.0)


def test_phase_windows_tile_the_clip(result):
    by_object: dict[str, list] = {}
    for w in result.timeline.windows:
        by_object.setdefault(w.object, []).append(w)

    for name, windows in by_object.items():
        windows.sort(key=lambda w: w.t0)
        assert windows[0].t0 == 0, f"{name} does not start at frame 0"
        assert windows[-1].t1 == 19, f"{name} does not reach the last frame"
        for a, b in zip(windows, windows[1:]):
            assert b.t0 == a.t1, f"{name} has a gap or overlap between phases"
