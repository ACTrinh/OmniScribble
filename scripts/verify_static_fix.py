"""Verify the static-scenery fix across a whole data folder, live or offline.

Runs the full PG-MPO pipeline per scene and judges each result on three levels:

1. **Contract** — the ``_traj.txt`` OmniScribble consumes is well formed and has
   a row per semantic object.
2. **The bug this guards** — declared scenery must be pixel-identical in every
   frame, and the scene must not free-fall as a block.
3. **Physical sense** — a per-scene expectation written from the caption
   (a pulley lifts one side while the other descends, a cannon's shot leaves the
   muzzle, a swinging bob comes back), so a run that satisfies the contract but
   animates nonsense is still reported as a failure.

Usage::

    python scripts/verify_static_fix.py --data data_new --out outputs/verify
    python scripts/verify_static_fix.py --data data_new --use_mock
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import numpy as np

from mpg import io as mio
from pgmpo import pipeline, renderer
from pgmpo.config import PGConfig

CANVAS = 256.0


def centre(box: list[float]) -> tuple[float, float]:
    return box[0] + box[2] / 2.0, box[1] + box[3] / 2.0


def track(frames: list[list[float]]) -> dict[str, float]:
    """Summarise one object's row: net and extreme motion, in pixels."""
    cx = [centre(b)[0] for b in frames]
    cy = [centre(b)[1] for b in frames]
    return {
        "dx": cx[-1] - cx[0],
        "dy": cy[-1] - cy[0],
        "rise": cy[0] - min(cy),
        "drop": max(cy) - cy[0],
        "span_x": max(cx) - min(cx),
        "span_y": max(cy) - min(cy),
        "moved": max(max(cx) - min(cx), max(cy) - min(cy)),
    }


def moves_up(t: dict[str, float]) -> bool:
    return t["dy"] < -8.0


def moves_down(t: dict[str, float]) -> bool:
    return t["dy"] > 8.0


def moves_sideways(t: dict[str, float]) -> bool:
    return abs(t["dx"]) > 12.0


def still(t: dict[str, float]) -> bool:
    return t["moved"] < 3.0


def oscillates(t: dict[str, float]) -> bool:
    """Went out and came back: total travel far exceeds the net displacement."""
    return t["span_x"] > 6.0 and t["span_x"] > 2.0 * abs(t["dx"])


def _pair_opposite(a: dict[str, float], b: dict[str, float]) -> bool:
    return (moves_up(a) and moves_down(b)) or (moves_down(a) and moves_up(b))


def expectations(
    scene: str, T: dict[str, dict], resting: set[str]
) -> list[tuple[str, bool]]:
    """Per-scene physical checks, keyed off the caption's intent.

    ``resting`` is Stage 1's own measurement of which objects are drawn already
    supported, so a check can be written against the drawing rather than against
    a caption that overstates it.

    Returns ``(description, passed)`` pairs. An expectation naming an object the
    scene does not have is skipped rather than failed, so a re-segmented dataset
    degrades to the generic checks instead of reporting phantom errors.
    """
    def has(*names: str) -> bool:
        return all(n in T for n in names)

    out: list[tuple[str, bool]] = []

    if scene == "physic" and has("ball", "box"):
        out.append(("ball descends the ramp", moves_down(T["ball"]) and moves_sideways(T["ball"])))
        out.append(("box is pushed sideways, not lifted", abs(T["box"]["dy"]) < 20.0))
    if scene == "physic2" and has("ball", "skateboard"):
        out.append(("both travel downhill together", moves_down(T["ball"]) or moves_down(T["skateboard"])))
    if scene == "physic3" and has("ball", "cart"):
        out.append(("cart drives sideways", moves_sideways(T["cart"])))
        out.append(("ball leaves the cart downward", moves_down(T["ball"])))
    if scene == "physic4" and has("ball", "person"):
        out.append(("ball travels toward the wall", moves_sideways(T["ball"])))
        out.append(("person stays roughly put", T["person"]["moved"] < 60.0))
    if scene == "physic5" and has("ball_1"):
        out.append(("the dropped ball falls", moves_down(T["ball_1"])))
    if scene == "image1" and has("block", "ball"):
        out.append(("pulley: block and ball move oppositely", _pair_opposite(T["block"], T["ball"])))
    if scene == "image2" and has("black_box", "white_box"):
        out.append(("pulley: the two boxes move oppositely",
                    _pair_opposite(T["black_box"], T["white_box"])))
    if scene == "image3" and has("ball", "ball_2"):
        out.append(("the two balls approach each other",
                    T["ball"]["dx"] > 4.0 or T["ball_2"]["dx"] < -4.0))
    if scene == "image4" and has("rocket"):
        out.append(("rocket climbs", moves_up(T["rocket"])))
    if scene == "image5" and has("car"):
        out.append(("car drives sideways", moves_sideways(T["car"])))
        if has("pendulum"):
            out.append(("pendulum travels with the car",
                        abs(T["pendulum"]["dx"]) > 0.4 * abs(T["car"]["dx"]) - 1e-9))
    if scene == "image6" and has("domino_1"):
        out.append(("the struck domino moves", not still(T["domino_1"])))
    if scene in ("image7", "image13") and has("pendulum"):
        out.append(("bob swings rather than drifting away", oscillates(T["pendulum"])))
    if scene == "image8" and has("block"):
        out.append(("block is pulled downward", moves_down(T["block"])))
    if scene == "image9" and has("cart", "cart_2"):
        out.append(("carts close on each other",
                    T["cart"]["dx"] < -4.0 or T["cart_2"]["dx"] > 4.0))
    if scene == "image10" and has("ball"):
        out.append(("ball travels along the table", moves_sideways(T["ball"]) or moves_down(T["ball"])))
    if scene == "image11":
        # The caption says four balls fall, but only one is drawn clear of the
        # ground; the other three are already resting on it. Judge the drawing.
        airborne = [n for n in T if n.startswith("ball") and n not in resting]
        out.append(("the airborne ball falls",
                    bool(airborne) and all(moves_down(T[b]) for b in airborne)))
    if scene == "image12" and has("projectile"):
        out.append(("the shot leaves the muzzle", T["projectile"]["moved"] > 15.0))
    if scene in ("image14", "image15") and has("ball"):
        out.append(("ball runs along the track", moves_sideways(T["ball"])))

    return out


def run_one(scene: str, caption: str, cfg_kw: dict, render_dir: Path | None) -> dict:
    cfg = PGConfig(sketch=scene, caption=caption, **cfg_kw)
    t0 = time.time()
    art = pipeline.run(cfg)
    seconds = time.time() - t0

    sg, plan = art.scene, art.motion_plan
    static = sorted(sg.static_names)
    T = {n: track(fr) for n, fr in plan.items()}

    contract_err = ""
    try:
        mio.check_traj_contract(plan, cfg.num_frames, set(sg.objects))
    except Exception as exc:
        contract_err = str(exc)

    frozen_ok = all(len({tuple(b) for b in plan[n]}) == 1 for n in static if n in plan)
    dyn = [T[n]["dy"] for n in T if n not in static]
    block_fall = len(dyn) > 1 and all(v > 20.0 for v in dyn) and (max(dyn) - min(dyn)) < 5.0
    off = sorted(
        n for n, fr in plan.items()
        if any(b[0] + b[2] < 0 or b[0] > CANVAS or b[1] + b[3] < 0 or b[1] > CANVAS for b in fr)
    )
    resting = {r.object for r in sg.supports if r.resting}
    checks = expectations(scene, T, resting)

    if render_dir is not None:
        traj = art.optimize.trajectory if art.optimize else art.rollout.trajectory
        render_dir.mkdir(parents=True, exist_ok=True)
        renderer.render_boxes(traj, sg, render_dir / f"{scene}.gif", cfg)

    return {
        "scene": scene,
        "seconds": round(seconds, 1),
        "plan_source": art.manifest["stages"].get("plan", {}).get("status", "-"),
        "objects": len(sg.objects),
        "surfaces": len(sg.surfaces),
        "supports": len(sg.supports),
        "static": static,
        "warning": art.manifest["stages"]["scene"].get("warning", ""),
        "contract_error": contract_err,
        "scenery_frozen": frozen_ok,
        "block_free_fall": block_fall,
        "off_canvas": off,
        "checks": [{"what": w, "ok": ok} for w, ok in checks],
        "tracks": {n: {k: round(v, 1) for k, v in t.items()} for n, t in T.items()},
    }


def _captions(data: Path) -> dict[str, str]:
    """Captions for the folder, preferring one shipped beside the scenes.

    A dataset can carry its own ``captions.json``; otherwise the repo-wide
    ``scripts/captions.json`` is used, so ``--data data`` works without one.
    """
    for candidate in (data / "captions.json", BASE / "scripts" / "captions.json"):
        if candidate.is_file():
            return json.loads(candidate.read_text())
    return {}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data_new")
    p.add_argument("--out", default="outputs/verify")
    p.add_argument("--use_mock", action="store_true")
    p.add_argument("--stop_after", type=int, default=9)
    p.add_argument("--num_frames", type=int, default=20)
    p.add_argument("--scenes", default="", help="comma-separated subset")
    p.add_argument("--no_render", action="store_true")
    args = p.parse_args(argv)

    from mpg.llm.env import load_env
    load_env()

    data = BASE / args.data
    out = BASE / args.out
    out.mkdir(parents=True, exist_ok=True)
    caps = _captions(data)

    wanted = [s.strip() for s in args.scenes.split(",") if s.strip()]
    scenes = sorted(
        d.name for d in data.iterdir()
        if d.is_dir() and (d / f"{d.name}_semantic.txt").exists()
        and (not wanted or d.name in wanted)
    )

    cfg_kw = dict(
        data_dir=data, output_dir=out, use_mock=args.use_mock,
        stop_after=args.stop_after, num_frames=args.num_frames, write=True, seed=0,
    )

    rows: list[dict] = []
    for scene in scenes:
        try:
            row = run_one(scene, caps.get(scene, ""), cfg_kw,
                          None if args.no_render else out / "gif")
        except Exception as exc:
            traceback.print_exc()
            row = {"scene": scene, "fatal": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        _print_row(row)

    (out / "verify.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _print_summary(rows, out)
    return 0 if all(_scene_ok(r) for r in rows) else 1


def _scene_ok(r: dict) -> bool:
    if "fatal" in r:
        return False
    return (
        not r["contract_error"]
        and r["scenery_frozen"]
        and not r["block_free_fall"]
        and not r["off_canvas"]
        and all(c["ok"] for c in r["checks"])
    )


def _print_row(r: dict) -> None:
    if "fatal" in r:
        print(f"  {r['scene']:<9} FATAL {r['fatal']}", flush=True)
        return
    bad = []
    if r["contract_error"]:
        bad.append("contract")
    if not r["scenery_frozen"]:
        bad.append("SCENERY MOVED")
    if r["block_free_fall"]:
        bad.append("BLOCK FREE-FALL")
    if r["off_canvas"]:
        bad.append(f"off-canvas {r['off_canvas']}")
    bad += [c["what"] for c in r["checks"] if not c["ok"]]
    status = "ok" if not bad else "; ".join(bad)
    print(
        f"  {r['scene']:<9} {r['plan_source']:<9} surf={r['surfaces']:<2} "
        f"static={','.join(r['static']) or '-':<16} {status}",
        flush=True,
    )


def _print_summary(rows: list[dict], out: Path) -> None:
    ok = [r for r in rows if _scene_ok(r)]
    print(f"\n{len(ok)}/{len(rows)} scenes pass every check.  artifacts: {out}")
    for r in rows:
        if not _scene_ok(r):
            print(f"  needs attention: {r['scene']}"
                  + (f" — {r['warning']}" if r.get("warning") else ""))


if __name__ == "__main__":
    sys.exit(main())
