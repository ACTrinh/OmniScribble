"""Orchestration for PG-MPO — the forward-model path (Stages 1-5 + projection).

This runs the pipeline up to and including the state rollout and the bounding-box
projection, dumping every stage boundary as replayable JSON under
``outputs/<sketch>/pgmpo/``. It preserves the external contract exactly: the
``<sketch>_traj.txt`` file OmniScribble consumes is written through
``mpg.io.write_traj``, unchanged.

The closed reasoning loop — verification, constraint-aware optimization and
adaptive replanning (Stages 6-8) — is deliberately **not** wired here yet; those
are the next milestones. Until then this orchestrator produces the *unoptimised*
forward model, which is exactly what is wanted for reviewing the physics core:
what the compiled constraints and the one dynamics law produce on their own,
before any optimizer touches them.

CLI::

    python -m pgmpo.pipeline --sketch physic --use_mock --stop_after 6
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from mpg import io as mio

from . import (
    adaptive_replanner,
    bbox_projection,
    constraint_compiler,
    constraint_optimizer,
    constraint_verifier,
    motion_graph,
    motion_planner,
    scene_graph,
    state_initializer,
    state_rollout,
)
from .config import PGConfig
from .constraint_graph import ConstraintGraph
from .contracts import (
    MotionGraph,
    MotionPlan,
    OptimizeResult,
    RolloutResult,
    Schedule,
    SceneGraph,
    TemporalConflict,
    Verdict,
    ViolationReport,
    WorldState,
)
from .types import VerdictClass

__all__ = ["Artifacts", "run", "main"]

_STAGES = {
    1: "scene",
    2: "plan",
    3: "schedule",
    4: "compile",
    5: "initialize",
    6: "rollout",
    7: "reason",
    9: "project",
}


@dataclass
class Artifacts:
    """Every stage boundary of one forward-model run, held together.

    Each field is a serialisable contract, so a run can be inspected, replayed
    from disk, or diffed against another run stage by stage.
    """

    scene: SceneGraph | None = None
    graph: MotionGraph | None = None
    schedule: Schedule | TemporalConflict | None = None
    constraints: ConstraintGraph | None = None
    initial: WorldState | None = None
    rollout: RolloutResult | None = None
    report: ViolationReport | None = None
    verdict: Verdict | None = None
    optimize: OptimizeResult | None = None
    motion_plan: MotionPlan | None = None
    manifest: dict | None = None


def run(cfg: PGConfig) -> Artifacts:
    """Run the forward-model pipeline and return every intermediate contract.

    Args:
        cfg: The run configuration; ``cfg.stop_after`` truncates the pipeline and
            ``cfg.write`` toggles artifact dumping.

    Returns:
        The populated :class:`Artifacts`.

    Raises:
        RuntimeError: If scene extraction fails, since nothing downstream can run
            without it.
    """
    art = Artifacts()
    manifest: dict = {"sketch": cfg.sketch, "stages": {}, "stop_after": cfg.stop_after}

    def note(stage: int, status: str, **extra: object) -> None:
        manifest["stages"][_STAGES[stage]] = {"status": status, **extra}
        print(f"[PG-MPO] stage {stage} ({_STAGES[stage]}): {status}", flush=True)

    sem = cfg.path("_semantic.txt")
    assignment = mio.parse_semantic(sem.read_text()) if sem.exists() else None
    stat = cfg.path("_static.txt")
    static = (
        mio.parse_static(stat.read_text())
        if stat.exists() and not cfg.ignore_static
        else set()
    )
    art.scene = scene_graph.build(
        cfg, assignment, caption=cfg.caption, static=static
    )
    note(1, "ok", objects=len(art.scene.objects), surfaces=len(art.scene.surfaces),
         static=sorted(art.scene.static_names))
    _warn_if_unsupported(art.scene, manifest)

    if cfg.stop_after >= 2:
        art.graph, plan_report = motion_planner.plan(cfg, art.scene)
        note(2, plan_report.source, nodes=len(art.graph.nodes), chosen=plan_report.chosen)
    else:
        return _finish(cfg, art, manifest)

    if cfg.stop_after >= 3:
        art.schedule = motion_graph.solve_stn(art.graph, art.scene, cfg)
        if isinstance(art.schedule, TemporalConflict):
            note(3, "temporal_conflict", cycle=art.schedule.cycle)
            return _finish(cfg, art, manifest)
        note(3, "ok", gravity=round(art.schedule.gravity.g_hat, 4))
    else:
        return _finish(cfg, art, manifest)

    if cfg.stop_after >= 4:
        art.constraints = constraint_compiler.compile(
            art.graph, art.scene, art.schedule, cfg
        )
        note(4, "ok", constraints=len(art.constraints),
             params=art.constraints.parameters.dim)
    else:
        return _finish(cfg, art, manifest)

    if cfg.stop_after >= 5:
        art.initial = state_initializer.initialize(
            art.scene, art.graph, art.schedule, art.constraints, cfg
        )
        note(5, "ok")
    else:
        return _finish(cfg, art, manifest)

    if cfg.stop_after >= 6:
        art.rollout = state_rollout.rollout(
            art.initial, art.graph, art.constraints, None, cfg
        )
        note(6, "ok" if art.rollout.ok else "failed",
             events=len(art.rollout.trajectory.events))
    else:
        return _finish(cfg, art, manifest)

    if cfg.stop_after >= 7:
        _reason(cfg, art, note)
    else:
        art.report = constraint_verifier.verify(
            art.constraints, art.rollout, art.schedule, cfg
        )

    trajectory = (
        art.optimize.trajectory if art.optimize is not None else art.rollout.trajectory
    )
    art.motion_plan = bbox_projection.project(
        trajectory, art.scene, cfg=cfg, constraints=art.constraints
    )
    note(9, "ok")

    return _finish(cfg, art, manifest)


def _warn_if_unsupported(scene: SceneGraph, manifest: dict) -> None:
    """Say so loudly when nothing in the scene can hold anything up.

    A scene with objects but no surfaces makes every body unsupported, so the
    planner gives every one of them ``FALL`` and the whole drawing free-falls
    together. That used to happen silently whenever a semantic map named the
    ground as an object, because surfaces were fitted only to *unclaimed*
    strokes. The fix is to declare it in ``_static.txt``; this is the check that
    tells you to.
    """
    self_supported = any(token in scene.caption.lower() for token in ("domino", "pendulum"))
    if not scene.objects or scene.surfaces or self_supported:
        return
    undeclared = sorted(set(scene.objects) - scene.static_names)
    warning = (
        "no support surface was found, so every body is unsupported and will "
        "free-fall. If this sketch draws a ground/table/ramp, name it in "
        f"{scene.sketch}_static.txt — candidates: {undeclared}"
    )
    manifest["stages"]["scene"]["warning"] = warning
    print(f"[PG-MPO] WARNING: {warning}", flush=True)


def _reason(cfg: PGConfig, art: Artifacts, note) -> None:
    """Run the closed loop: verify, triage, and repair by the matching path.

    This is the fixed-point step the design's outer loop realises. A rollout is
    verified into a structured report; the report is triaged deterministically;
    and the verdict selects the repair — projection for geometry, constraint-
    aware optimization for physics, a bounded surgical LLM patch for a semantic
    contradiction. A semantic patch re-enters the deterministic stages
    (schedule, compile, initialize, rollout) so the whole thing is a fixed point,
    not a one-shot. Every path keeps only what improves the violation report.
    """
    art.report = constraint_verifier.verify(
        art.constraints, art.rollout, art.schedule, cfg
    )
    art.verdict = adaptive_replanner.triage(
        art.report, art.constraints, art.graph, art.schedule
    )
    cls = art.verdict.verdict
    note(7, cls.value, hard_failures=len(art.report.hard_failures()),
         total_severity=round(art.report.total_severity(), 3))

    if cls is VerdictClass.CLEAN:
        return

    if cls in (VerdictClass.PHYSICAL, VerdictClass.GEOMETRIC):
        art.optimize = constraint_optimizer.optimize(
            art.initial, art.graph, art.constraints, art.schedule, cfg
        )
        note(7, "optimized",
             before=round(art.report.total_severity(), 3),
             after=round(art.optimize.report.total_severity(), 3))
        art.report = art.optimize.report
        return

    for attempt in range(1, cfg.max_replans + 1):
        patched, failure, changed = adaptive_replanner.replan(
            cfg, art.scene, art.graph, art.report, art.verdict, attempt=attempt
        )
        if not changed:
            break
        art.graph = patched
        art.schedule = motion_graph.solve_stn(art.graph, art.scene, cfg)
        if isinstance(art.schedule, TemporalConflict):
            break
        art.constraints = constraint_compiler.compile(
            art.graph, art.scene, art.schedule, cfg
        )
        art.initial = state_initializer.initialize(
            art.scene, art.graph, art.schedule, art.constraints, cfg
        )
        art.rollout = state_rollout.rollout(
            art.initial, art.graph, art.constraints, None, cfg
        )
        art.report = constraint_verifier.verify(
            art.constraints, art.rollout, art.schedule, cfg
        )
        art.verdict = adaptive_replanner.triage(
            art.report, art.constraints, art.graph, art.schedule
        )
        note(7, f"replanned:{attempt}", total_severity=round(art.report.total_severity(), 3))
        if art.verdict.verdict is not VerdictClass.SEMANTIC_CONFLICT:
            break


def _finish(cfg: PGConfig, art: Artifacts, manifest: dict) -> Artifacts:
    """Dump artifacts and write the external trajectory file, if enabled."""
    art.manifest = manifest
    if not cfg.write:
        return art

    out = cfg.out_dir / "pgmpo"
    out.mkdir(parents=True, exist_ok=True)

    _dump(out / "scene.json", art.scene)
    _dump(out / "graph.json", art.graph)
    _dump(out / "schedule.json", art.schedule)
    _dump_constraints(out / "constraints.json", art.constraints)
    _dump(out / "x0.json", art.initial)
    _dump(
        out / "trajectory.json",
        art.rollout.trajectory if art.rollout is not None else None,
    )
    _dump(
        out / "interactions.json",
        art.rollout.interactions if art.rollout is not None else None,
    )
    _dump(out / "report.json", art.report)
    _dump(out / "verdict.json", art.verdict)
    _dump(
        out / "optimized.json",
        art.optimize.trajectory if art.optimize is not None else None,
    )

    if art.motion_plan is not None:
        required = set(art.scene.objects) if art.scene else None
        traj_path = cfg.out_path("_traj.txt")
        mio.write_traj(traj_path, art.motion_plan, cfg.num_frames, required)
        print(f"[PG-MPO] wrote {traj_path}", flush=True)
    else:
        cfg.out_path("_traj.txt").unlink(missing_ok=True)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return art


def _dump(path: Path, model) -> None:
    """Write one contract, removing a stale artifact when the stage did not run."""
    if model is None:
        path.unlink(missing_ok=True)
        return
    path.write_text(model.model_dump_json(indent=2), encoding="utf-8")


def _dump_constraints(path: Path, cg: ConstraintGraph | None) -> None:
    """Serialise a constraint graph, or remove a stale one from an older run."""
    if cg is None:
        path.unlink(missing_ok=True)
        return
    payload = {
        "gravity": cg.gravity,
        "constraints": [c.model_dump() for c in cg.constraints],
        "parameters": cg.parameters.model_dump(),
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for a forward-model run."""
    p = argparse.ArgumentParser(description="PG-MPO forward-model pipeline")
    p.add_argument("--sketch", required=True)
    p.add_argument("--caption", default="")
    p.add_argument("--data_dir", default=None,
                   help="folder holding <sketch>/ (default: data)")
    p.add_argument("--output_dir", default=None,
                   help="where artifacts and <sketch>_traj.txt are written "
                        "(default: alongside the inputs)")
    p.add_argument("--ignore_static", action="store_true",
                   help="ignore <sketch>_static.txt, to show what it prevents")
    p.add_argument("--num_frames", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=3, dest="k_candidates")
    p.add_argument("--use_mock", action="store_true")
    p.add_argument("--stop_after", type=int, default=9)
    p.add_argument("--no_write", action="store_true")
    p.add_argument("--oriented_bbox", action="store_true")
    args = p.parse_args(argv)

    from mpg.llm.env import load_env

    load_env()

    extra: dict = {}
    if args.data_dir:
        extra["data_dir"] = Path(args.data_dir)
    if args.output_dir:
        extra["output_dir"] = Path(args.output_dir)

    cfg = PGConfig(
        sketch=args.sketch,
        caption=args.caption,
        num_frames=args.num_frames,
        seed=args.seed,
        k_candidates=args.k_candidates,
        use_mock=args.use_mock,
        stop_after=args.stop_after,
        write=not args.no_write,
        oriented_bbox=args.oriented_bbox,
        ignore_static=args.ignore_static,
        **extra,
    )
    art = run(cfg)
    print(json.dumps(art.manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
