from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from mpg import io as mio
from mpg.config import MPGConfig
from mpg.contracts import TrajectoryProposal
from mpg.llm.env import load_env
from mpg.render_debug import render
from mpg.runner import run
from mpg.validate import validate

CAPTIONS = json.loads((BASE / "scripts" / "captions.json").read_text())

def _compare_sheet(new_gif: Path, old_gif: Path, out: Path,
                   old_label: str, new_label: str, frames=(0, 6, 10, 14, 19)) -> None:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    new = imageio.mimread(new_gif)
    old = imageio.mimread(old_gif)
    w, h = Image.fromarray(new[0]).size
    sheet = Image.new("RGB", (w * len(frames), h * 2 + 60), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for k, i in enumerate(frames):
        sheet.paste(Image.fromarray(old[min(i, len(old) - 1)][:, :, :3]), (k * w, 30))
        sheet.paste(Image.fromarray(new[min(i, len(new) - 1)][:, :, :3]), (k * w, h + 60))
        d.text((k * w + 8, 12), f"frame {i}", fill=(0, 0, 0))
    d.text((8, 2), old_label, fill=(200, 0, 0))
    d.text((8, h + 44), new_label, fill=(0, 130, 0))
    sheet.save(out)

def _program_source(program) -> str:
    phases = [p for pr in program.programs.values() for p in pr.phases]
    if phases and all(p.rationale == "geometry fallback" for p in phases):
        return "geometry-fallback"
    return "LLM"

def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(BASE))
    except ValueError:
        return str(path)

def scenes_with_semantic(data_dir: Path) -> list[str]:
    out = []
    for d in sorted(data_dir.iterdir()):
        if d.is_dir() and (d / f"{d.name}_semantic.txt").exists():
            out.append(d.name)
    return out

def score_baseline(cfg: MPGConfig, art, baseline_path: Path):
    plan = mio.read_traj_file(baseline_path)
    n = max(len(v) for v in plan.values())
    prop = TrajectoryProposal(
        sketch=cfg.sketch, num_frames=n,
        boxes_px={k: [list(b) for b in v] for k, v in plan.items()}, stage="init",
    )
    return validate(cfg, art.scene, art.program, art.timeline, art.geometry, prop)

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Full-flow sweep over sketches")
    p.add_argument("--out", type=Path, default=BASE / "outputs" / "mpg_run")
    p.add_argument("--scenes", nargs="*", default=None)
    p.add_argument("--use_mock", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=8)
    args = p.parse_args(argv)

    load_env()
    data_dir = BASE / "data"
    scenes = args.scenes or scenes_with_semantic(data_dir)
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in scenes:
        print(f"\n{'=' * 62}\n{name}\n{'=' * 62}", flush=True)
        cfg = MPGConfig(
            sketch=name, caption=CAPTIONS.get(name, ""), output_dir=args.out,
            use_mock=args.use_mock, mppi_device=args.device,
            mppi_samples=args.samples, mppi_iters=args.iters, seed=args.seed,
        )
        row = {"scene": name, "caption": cfg.caption}
        try:
            art = run(cfg)
            v = art.validation
            row["status"] = "ok"
            row["objects"] = list(art.motion_plan)
            row["program"] = {
                o: [ph.motion_type.value for ph in pr.phases]
                for o, pr in art.program.programs.items()
            }
            row["program_source"] = _program_source(art.program)
            row["new"] = {m.name: round(m.score, 3) for m in v.metrics}
            row["new"]["final"] = v.final_score
            row["accepted"] = v.accepted

            gif = cfg.out_dir / f"{name}_mpg.gif"
            render(cfg, gif, fps=args.fps)
            row["gif"] = _rel(gif)

            baseline = data_dir / name / f"{name}_traj.txt"
            if baseline.exists():
                bv = score_baseline(cfg, art, baseline)
                row["baseline"] = {m.name: round(m.score, 3) for m in bv.metrics}
                row["baseline"]["final"] = bv.final_score
                row["baseline_accepted"] = bv.accepted
                bgif = cfg.out_dir / f"{name}_baseline.gif"
                render(cfg, bgif, fps=args.fps, traj_path=baseline)
                row["baseline_gif"] = _rel(bgif)
                sheet = cfg.out_dir / f"{name}_compare.png"
                _compare_sheet(gif, bgif, sheet,
                               f"LEGACY baseline - {'accepted' if row['baseline_accepted'] else 'rejected'}, "
                               f"final {row['baseline']['final']:.2f}",
                               f"NEW mpg pipeline - {'accepted' if row['accepted'] else 'rejected'}, "
                               f"final {row['new']['final']:.2f}")
                row["compare_sheet"] = _rel(sheet)
        except Exception as exc:
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        rows.append(row)

    (args.out / "sweep.json").write_text(json.dumps(rows, indent=2))
    _write_report(args.out / "REPORT.md", rows)
    print(f"\nwrote {args.out / 'sweep.json'} and {args.out / 'REPORT.md'}")
    return 0

def _write_report(path: Path, rows: list[dict]) -> None:
    L = []
    L.append("# Motion Program Guided Trajectory — sweep results\n")
    ok = [r for r in rows if r.get("status") == "ok"]
    L.append(f"{len(ok)}/{len(rows)} scenes completed.\n")

    L.append("\n## Scores (higher is better, 0-1)\n")
    L.append("| scene | final | boundary | geometry | ordering | physics | temporal | smooth | accepted |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in ok:
        n = r["new"]
        L.append(
            f"| {r['scene']} | **{n['final']:.3f}** | {n['boundary']:.2f} | {n['geometry']:.2f} "
            f"| {n['interaction_ordering']:.2f} | {n['physical_plausibility']:.2f} "
            f"| {n['temporal_consistency']:.2f} | {n['smoothness']:.2f} | {r['accepted']} |"
        )

    comp = [r for r in ok if "baseline" in r]
    if comp:
        L.append("\n## Versus the legacy baseline\n")
        L.append("Both trajectories scored by the same validator.\n")
        L.append("| scene | metric | legacy | new | change |")
        L.append("|---|---|---|---|---|")
        for r in comp:
            for k in ["final", "boundary", "geometry", "interaction_ordering",
                      "physical_plausibility", "temporal_consistency", "smoothness"]:
                b, n = r["baseline"][k], r["new"][k]
                d = n - b
                arrow = "better" if d > 0.01 else ("worse" if d < -0.01 else "same")
                L.append(f"| {r['scene']} | {k} | {b:.3f} | {n:.3f} | {d:+.3f} ({arrow}) |")
            L.append(f"| {r['scene']} | accepted | {r['baseline_accepted']} | {r['accepted']} | |")

    L.append("\n## Motion programs\n")
    for r in ok:
        L.append(f"**{r['scene']}** ({r.get('program_source','?')}) — _{r['caption'] or 'no caption'}_\n")
        for o, verbs in r["program"].items():
            L.append(f"- `{o}`: " + " to ".join(verbs))
        L.append("")

    bad = [r for r in rows if r.get("status") != "ok"]
    if bad:
        L.append("\n## Failures\n")
        for r in bad:
            L.append(f"- {r['scene']}: {r.get('error')}")

    path.write_text("\n".join(L) + "\n")

if __name__ == "__main__":
    sys.exit(main())
