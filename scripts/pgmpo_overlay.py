"""Debug overlay for a PG-MPO forward-model run.

Renders the projected bounding boxes over the original sketch, frame by frame,
into a GIF — so the rollout can be inspected visually. This is a review aid, not
part of the pipeline; the principled renderer with a constraint overlay is a
later milestone. Standalone by design, so it carries none of the package's
architecture constraints.

Usage::

    python scripts/pgmpo_overlay.py --sketch physic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from mpg import io as mio  # noqa: E402


def render(sketch: str, data_dir: Path, out: Path) -> Path:
    """Draw the projected boxes over the sketch PNG for every frame."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    sketch_dir = data_dir / sketch
    plan = mio.read_traj_file(sketch_dir / f"{sketch}_traj.txt")

    png = sketch_dir / f"{sketch}.png"
    if png.exists():
        base = Image.open(png).convert("RGB").resize((256, 256))
    else:
        base = Image.new("RGB", (256, 256), (255, 255, 255))

    colours = [(220, 40, 40), (40, 120, 220), (30, 170, 80), (200, 140, 20)]
    num_frames = max(len(v) for v in plan.values())
    frames = []
    for t in range(num_frames):
        img = base.copy()
        d = ImageDraw.Draw(img)
        for k, (name, boxes) in enumerate(sorted(plan.items())):
            x, y, w, h = boxes[min(t, len(boxes) - 1)]
            colour = colours[k % len(colours)]
            d.rectangle([x, y, x + w, y + h], outline=colour, width=2)
            d.text((x + 1, y - 9), name, fill=colour)
        d.text((4, 4), f"frame {t}", fill=(0, 0, 0))
        frames.append(np.asarray(img))

    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, duration=0.12, loop=0)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PG-MPO forward-model overlay")
    p.add_argument("--sketch", required=True)
    p.add_argument("--data_dir", type=Path, default=BASE / "data")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    out = args.out or (BASE / "outputs" / "pgmpo" / f"{args.sketch}_forward.gif")
    path = render(args.sketch, args.data_dir, out)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
