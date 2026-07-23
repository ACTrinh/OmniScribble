from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import io as mio
from .config import MPGConfig
from .perception.svg_geometry import load_strokes
from .perception.surfaces import extract_surfaces

_COLORS = [(220, 50, 50), (50, 110, 220), (40, 170, 80), (210, 140, 30), (150, 60, 200)]

def _sketch_base(sketch_dir: Path, name: str, canvas: int) -> Image.Image:
    png = sketch_dir / f"{name}.png"
    if png.exists():
        return Image.open(png).convert("RGB").resize((canvas, canvas))
    return Image.new("RGB", (canvas, canvas), (255, 255, 255))

def render(cfg: MPGConfig, out_path: Path, scale: int = 2, fps: int = 8,
           traj_path: Path | None = None) -> Path:
    canvas = int(cfg.canvas[0])
    plan = mio.read_traj_file(traj_path or cfg.out_path("_traj.txt"))
    strokes = load_strokes(cfg.sketch_dir / f"{cfg.sketch}.svg", canvas=cfg.canvas)
    sem_path = cfg.path("_semantic.txt")
    sem = mio.parse_semantic(sem_path.read_text()) if sem_path.exists() else {}
    claimed = {i for ids in sem.values() for i in ids}
    surfaces = extract_surfaces(strokes, [i for i in range(len(strokes)) if i not in claimed])

    base = _sketch_base(cfg.sketch_dir, cfg.sketch, canvas)
    names = list(plan)
    n_frames = max(len(v) for v in plan.values())
    frames = []
    for t in range(n_frames):
        img = base.copy().resize((canvas * scale, canvas * scale))
        d = ImageDraw.Draw(img)
        for s in surfaces:
            d.line([tuple(np.array(s.p0_px) * scale), tuple(np.array(s.p1_px) * scale)],
                   fill=(180, 180, 180), width=2)
        for i, name in enumerate(names):
            x, y, w, h = plan[name][min(t, len(plan[name]) - 1)]
            color = _COLORS[i % len(_COLORS)]
            d.rectangle([x * scale, y * scale, (x + w) * scale, (y + h) * scale],
                        outline=color, width=3)
            d.text((x * scale + 2, y * scale + 2), name, fill=color)
        frames.append(np.array(img))

    import imageio.v2 as imageio

    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, frames, duration=1.0 / fps, loop=0)
    return out_path

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sketch", required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--fps", type=int, default=8)
    args = p.parse_args(argv)
    cfg = MPGConfig(sketch=args.sketch)
    out = args.out or (cfg.sketch_dir / "mpg" / f"{args.sketch}_mpg.gif")
    path = render(cfg, out, fps=args.fps)
    print(f"wrote {path}")

if __name__ == "__main__":
    main()
