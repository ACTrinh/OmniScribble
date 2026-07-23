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
    return cfg.out_dir / "mpg"

def run(cfg: MPGConfig, program: MotionProgram | None = None) -> Artifacts:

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

    sem_path = cfg.path("_semantic.txt")
    assignment = mio.parse_semantic(sem_path.read_text()) if sem_path.exists() else None
    caption = program.caption if program else cfg.caption
    art.scene = stage(1, lambda: build_scene_graph(cfg, assignment, caption))
    if art.scene is None:
        raise RuntimeError("scene understanding is mandatory")
    if cfg.write:
        mio.dump_model(out / "scene.json", art.scene)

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

    art.geometry = stage(5, lambda: ground_constraints(cfg, art.scene, art.program))
    art.timeline = stage(4, lambda: calibrate(cfg, art.scene, art.program, art.geometry))
    if cfg.write and art.geometry and art.timeline:
        mio.dump_model(out / "geometry.json", art.geometry)
        mio.dump_model(out / "timeline.json", art.timeline)

    art.proposal = stage(
        6, lambda: initialize(cfg, art.scene, art.program, art.timeline, art.geometry)
    )
    if art.proposal is None:
        raise RuntimeError("initialization is mandatory")

    if cfg.stop_after >= 7:
        art.proposal = stage(7, lambda: _optimize_stage(cfg, art)) or art.proposal
    if cfg.write:
        mio.dump_model(out / "trajectory.json", art.proposal)

    if cfg.stop_after >= 8:
        art.validation = stage(8, lambda: _validate_stage(cfg, art))
        if cfg.write and art.validation:
            mio.dump_model(out / "validation.json", art.validation)

    if cfg.write:
        required = set(assignment) if assignment else None
        traj_path = cfg.out_path("_traj.txt")
        mio.write_traj(
            traj_path, art.proposal.to_motion_plan(), cfg.num_frames, required
        )
        _log(cfg, f"wrote {traj_path}")
        mio.dump_json(out / "manifest.json", manifest)

    art.manifest = manifest
    return art

def _program_stage(cfg: MPGConfig, scene: SceneGraph) -> MotionProgram | None:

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
    except Exception as exc:
        _log(cfg, f"optimizer failed ({type(exc).__name__}: {exc}); keeping initialization")
        return None

def _validate_stage(cfg: MPGConfig, art: Artifacts) -> ValidationReport | None:
    try:
        from .validate import validate
    except ImportError:
        return None
    client = None
    if not cfg.use_mock:
        from .config import MOCK_RESPONSE_DIR
        from .llm.cache import ResponseCache
        from .llm.client import GeminiClient
        client = GeminiClient(cfg, ResponseCache(MOCK_RESPONSE_DIR, cfg.sketch,
                                                 read_only=cfg.use_mock))
    return validate(cfg, art.scene, art.program, art.timeline, art.geometry,
                    art.proposal, client=client)

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Motion Program Guided Trajectory generation")
    p.add_argument("--sketch", required=True)
    p.add_argument("--caption", default="")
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
        caption=args.caption,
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
