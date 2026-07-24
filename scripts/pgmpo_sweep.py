"""Run PG-MPO across every scene and tabulate the violation report.

Runs the pipeline offline (``use_mock``) for each scene, records whether the
output satisfies the external OmniScribble contract, and aggregates the
constraint-violation report by constraint class and by hardness. Writes a
Markdown REPORT so the per-constraint-class rates the paper reports can be read
straight off a run.

Usage::

    python scripts/pgmpo_sweep.py                 # forward model + verify (fast)
    python scripts/pgmpo_sweep.py --optimize      # run the closed loop too
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from mpg import io as mio  # noqa: E402
from pgmpo import pipeline  # noqa: E402
from pgmpo.config import PGConfig  # noqa: E402
from pgmpo.types import Status  # noqa: E402

CAPTIONS = json.loads((BASE / "scripts" / "captions.json").read_text())


def run_one(sketch: str, caption: str, optimize: bool, num_frames: int) -> dict:
    """Run the pipeline on one scene and summarise its report."""
    stop_after = 9 if optimize else 6
    cfg = PGConfig(
        sketch=sketch, caption=caption, use_mock=True, num_frames=num_frames,
        write=True, stop_after=stop_after,
    )
    t0 = time.time()
    art = pipeline.run(cfg)
    seconds = time.time() - t0

    contract_ok = True
    try:
        mio.check_traj_contract(art.motion_plan, num_frames, set(art.motion_plan))
    except Exception as exc:  # noqa: BLE001
        contract_ok = False
        contract_err = str(exc)
    else:
        contract_err = ""

    report = art.report
    per_kind: dict[str, dict] = defaultdict(lambda: {"n": 0, "fail": 0, "severity": 0.0})
    for v in report.violations:
        rec = per_kind[v.constraint.value]
        rec["n"] += 1
        rec["severity"] += v.severity
        if v.status is Status.FAIL:
            rec["fail"] += 1

    return {
        "sketch": sketch,
        "source": art.manifest["stages"].get("plan", {}).get("status", "?"),
        "verdict": art.verdict.verdict.value if art.verdict else "n/a",
        "objects": len(art.scene.objects),
        "constraints": len(report.violations),
        "hard_failures": len(report.hard_failures()),
        "total_severity": round(report.total_severity(), 3),
        "contract_ok": contract_ok,
        "contract_err": contract_err,
        "seconds": round(seconds, 1),
        "per_kind": {k: dict(v) for k, v in per_kind.items()},
    }


def write_report(rows: list[dict], out: Path, optimize: bool) -> None:
    """Write the sweep results as a Markdown table."""
    lines = [
        "# PG-MPO sweep",
        "",
        f"Mode: {'closed loop (verify + repair)' if optimize else 'forward model + verify'}.",
        "All runs offline (`use_mock`). Contract = the OmniScribble "
        "`{name: [[x,y,w,h]]}` output validates.",
        "",
        "| scene | plan | objects | constraints | hard fails | total severity | verdict | contract | s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['sketch']} | {r['source']} | {r['objects']} | {r['constraints']} "
            f"| {r['hard_failures']} | {r['total_severity']} | {r['verdict']} "
            f"| {'ok' if r['contract_ok'] else 'FAIL'} | {r['seconds']} |"
        )

    # per-constraint-class aggregate across scenes
    agg: dict[str, dict] = defaultdict(lambda: {"n": 0, "fail": 0, "severity": 0.0})
    for r in rows:
        for kind, rec in r["per_kind"].items():
            a = agg[kind]
            a["n"] += rec["n"]
            a["fail"] += rec["fail"]
            a["severity"] += rec["severity"]

    lines += [
        "",
        "## Per-constraint-class, across all scenes",
        "",
        "| constraint | instances | failing | mean severity |",
        "|---|---|---|---|",
    ]
    for kind in sorted(agg):
        a = agg[kind]
        mean = a["severity"] / a["n"] if a["n"] else 0.0
        lines.append(f"| {kind} | {a['n']} | {a['fail']} | {mean:.3f} |")

    accepted = sum(1 for r in rows if r["contract_ok"] and r["hard_failures"] == 0)
    lines += [
        "",
        f"**Accepted (contract ok, no hard failures): {accepted}/{len(rows)}.**",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PG-MPO sweep")
    p.add_argument("--optimize", action="store_true", help="run the closed loop")
    p.add_argument("--num_frames", type=int, default=30)
    p.add_argument("--out", type=Path, default=BASE / "docs" / "PGMPO-REPORT.md")
    p.add_argument("--only", nargs="*", help="restrict to these scenes")
    args = p.parse_args(argv)

    scenes = args.only or list(CAPTIONS)
    rows: list[dict] = []
    for sketch in scenes:
        caption = CAPTIONS.get(sketch, "")
        print(f"[sweep] {sketch} ...", flush=True)
        try:
            rows.append(run_one(sketch, caption, args.optimize, args.num_frames))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            rows.append({
                "sketch": sketch, "source": "error", "verdict": "error", "objects": 0,
                "constraints": 0, "hard_failures": 99, "total_severity": 0.0,
                "contract_ok": False, "contract_err": "exception", "seconds": 0.0,
                "per_kind": {},
            })
        r = rows[-1]
        print(f"[sweep] {sketch}: contract={'ok' if r['contract_ok'] else 'FAIL'} "
              f"hard={r['hard_failures']} sev={r['total_severity']} ({r['seconds']}s)", flush=True)

    write_report(rows, args.out, args.optimize)
    print(f"[sweep] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
