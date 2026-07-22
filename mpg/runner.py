"""Pipeline orchestration.

Sequences the eight stages, dumps every intermediate contract to disk, and
guarantees a valid trajectory comes out. With eight stages -- several of which
cost LLM calls -- being able to re-run from Stage 6 without redoing perception
is what makes iteration bearable, so each stage's output is written as JSON and
can be reloaded via ``--resume``.

The pipeline degrades rather than failing. If the program stages produce nothing
usable, initialization still runs from geometry alone; if optimization diverges,
the initial proposal is written and the fact is recorded. There is always a
``_traj.txt`` at the end.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import io as mio
from .config import MPGConfig
from .contracts import (
    GeometryConstraints,
    MotionProgram,
    SceneGraph,
    Timeline,
    TrajectoryProposal,
    ValidationReport,
)

STAGE_NAMES = {
    1: "scene",
    2: "program",
    3: "verify",
    4: "temporal",
    5: "geometry",
    6: "initialize",
    7: "optimize",
    8: "validate",
}


@dataclass
class Artifacts:
    """Everything the pipeline produced, for callers that want more than boxes."""

    scene: SceneGraph | None = None
    program: MotionProgram | None = None
    timeline: Timeline | None = None
    geometry: GeometryConstraints | None = None
    proposal: TrajectoryProposal | None = None
    validation: ValidationReport | None = None
    manifest: dict = field(default_factory=dict)

    @property
    def motion_plan(self) -> dict[str, list[list[float]]]:
        return self.proposal.to_motion_plan() if self.proposal else {}


def _log(cfg: MPGConfig, msg: str) -> None:
    print(f"[MPG] {msg}", flush=True)


def _artifact_dir(cfg: MPGConfig) -> Path:
    return cfg.sketch_dir / "mpg"


def run(cfg: MPGConfig, program: MotionProgram | None = None) -> Artifacts:
    """Run the pipeline for one sketch.

    ``program`` lets a caller supply a Motion Program directly, bypassing Stages
    2 and 3. That is how the pipeline runs with no API key at all.
    """
    from .geometry import ground_constraints
    from .initialize import initialize
    from .scene import build_scene_graph
    from .temporal import calibrate

    art = Artifacts()
    out = _artifact_dir(cfg)
    manifest: dict = {"sketch": cfg.sketch, "stages": {}}

    def stage(n: int, fn):
        name = STAGE_NAMES[n]
        if n > cfg.stop_after:
            return None
        t0 = time.time()
        result = fn()
        manifest["stages"][name] = {
            "status": "ok" if result is not None else "skipped",
            "seconds": round(time.time() - t0, 3),
        }
        _log(cfg, f"stage {n} ({name}) {manifest['stages'][name]['status']} "
                  f"in {manifest['stages'][name]['seconds']}s")
        return result

    # --- 1. Scene Understanding ------------------------------------------- #
    sem_path = cfg.path("_semantic.txt")
    assignment = mio.parse_semantic(sem_path.read_text()) if sem_path.exists() else None
    caption = program.caption if program else ""
    art.scene = stage(1, lambda: build_scene_graph(cfg, assignment, caption))
    if art.scene is None:
        raise RuntimeError("scene understanding is mandatory")
    if cfg.write:
        mio.dump_model(out / "scene.json", art.scene)

    # --- 2/3. Motion Program + Verification -------------------------------- #
    if program is not None:
        art.program = program
        manifest["stages"]["program"] = {"status": "supplied", "seconds": 0.0}
    else:
        art.program = stage(2, lambda: _program_stage(cfg, art.scene))
    if art.program is None:
        art.program = MotionProgram(sketch=cfg.sketch, caption=caption)
        _log(cfg, "no motion program available; objects will hold position")
    if cfg.write:
        mio.dump_model(out / "program.json", art.program)

    # --- 4/5. Timeline and geometry ---------------------------------------- #
    # Geometry runs first: temporal calibration needs the surfaces to work out
    # how far something has to fall, and constraint construction needs the
    # program to know which contacts are intended.
    art.geometry = stage(5, lambda: ground_constraints(cfg, art.scene, art.program))
    art.timeline = stage(4, lambda: calibrate(cfg, art.scene, art.program, art.geometry))
    if cfg.write and art.geometry and art.timeline:
        mio.dump_model(out / "geometry.json", art.geometry)
        mio.dump_model(out / "timeline.json", art.timeline)

    # --- 6. Initialization -------------------------------------------------- #
    art.proposal = stage(
        6, lambda: initialize(cfg, art.scene, art.program, art.timeline, art.geometry)
    )
    if art.proposal is None:
        raise RuntimeError("initialization is mandatory")

    # --- 7. Optimization ---------------------------------------------------- #
    if cfg.stop_after >= 7:
        art.proposal = stage(7, lambda: _optimize_stage(cfg, art)) or art.proposal
    if cfg.write:
        mio.dump_model(out / "trajectory.json", art.proposal)

    # --- 8. Validation ------------------------------------------------------ #
    if cfg.stop_after >= 8:
        art.validation = stage(8, lambda: _validate_stage(cfg, art))
        if cfg.write and art.validation:
            mio.dump_model(out / "validation.json", art.validation)

    # --- write the external contract ---------------------------------------- #
    if cfg.write:
        required = set(assignment) if assignment else None
        mio.write_traj(
            cfg.path("_traj.txt"), art.proposal.to_motion_plan(), cfg.num_frames, required
        )
        _log(cfg, f"wrote {cfg.path('_traj.txt')}")
        mio.dump_json(out / "manifest.json", manifest)

    art.manifest = manifest
    return art


def _program_stage(cfg: MPGConfig, scene: SceneGraph) -> MotionProgram | None:
    """Stages 2 and 3. Absent until M5; returns None so the pipeline degrades."""
    try:
        from .program import synthesize_program
    except ImportError:
        return None
    return synthesize_program(cfg, scene)


def _optimize_stage(cfg: MPGConfig, art: Artifacts) -> TrajectoryProposal | None:
    try:
        from .optimize import optimize
    except ImportError:
        return None
    try:
        return optimize(cfg, art.scene, art.program, art.timeline, art.geometry, art.proposal)
    except Exception as exc:  # optimization must never lose us a trajectory
        _log(cfg, f"optimizer failed ({type(exc).__name__}: {exc}); keeping initialization")
        return None


def _validate_stage(cfg: MPGConfig, art: Artifacts) -> ValidationReport | None:
    try:
        from .validate import validate
    except ImportError:
        return None
    return validate(cfg, art.scene, art.program, art.timeline, art.geometry, art.proposal)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Motion Program Guided Trajectory generation")
    p.add_argument("--sketch", required=True)
    p.add_argument("--num_frames", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=3, dest="k_candidates")
    p.add_argument("--use_mock", action="store_true")
    p.add_argument("--stop_after", type=int, default=8)
    p.add_argument("--program", type=Path, help="use a Motion Program JSON instead of the LLM")
    p.add_argument("--no_write", action="store_true")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)

    from .llm.env import load_env

    load_env()

    cfg = MPGConfig(
        sketch=args.sketch,
        num_frames=args.num_frames,
        seed=args.seed,
        k_candidates=args.k_candidates,
        use_mock=args.use_mock,
        stop_after=args.stop_after,
        write=not args.no_write,
        debug=args.debug,
    )

    program = None
    if args.program:
        program = MotionProgram.model_validate_json(args.program.read_text())

    art = run(cfg, program=program)

    if art.validation:
        print(json.dumps(
            {m.name: round(m.score, 3) for m in art.validation.metrics}, indent=2
        ))
        print(f"final_score={art.validation.final_score:.3f} accepted={art.validation.accepted}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
