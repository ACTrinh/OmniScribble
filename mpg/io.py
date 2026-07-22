"""File I/O for the pipeline, and the guard that protects the external contract.

The trajectory format is the one hard boundary in this project: whatever we emit
is consumed by ``paint_omniscribble.py`` through ``utils.read_traj``, and that
consumer indexes ``semantic_traj_dict[name]`` for every name in its semantic map.
A missing key is a KeyError deep inside the animation run, so ``write_traj``
checks the contract *before* writing rather than letting it fail later.

Coordinate convention: ``x, y`` is the **top-left corner**. This is not a free
choice -- ``utils.py::read_traj`` recovers the centre by adding w/2. Note that
two other readers in this repo disagree (``animate.py::read_traj`` and
``utils/parsers.py::_parse_traj`` both treat the pair as a centre); reconciling
them is a separate, deliberate change.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from pydantic import BaseModel


# --------------------------------------------------------------------------- #
# Trajectory
# --------------------------------------------------------------------------- #
def format_traj(motion_plan: dict[str, list[list[float]]]) -> str:
    """{name: [[x,y,w,h], ...]} -> the tab-separated on-disk format."""
    lines = []
    for name, frames in motion_plan.items():
        pts = ",".join(
            f"[{f[0]:.2f},{f[1]:.2f},{f[2]:.2f},{f[3]:.2f}]" for f in frames
        )
        lines.append(f"{name}\t{pts}")
    return "\n".join(lines)


def parse_traj(text: str) -> dict[str, list[list[float]]]:
    """Inverse of :func:`format_traj`. Top-left convention, no re-centring."""
    out: dict[str, list[list[float]]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "\t" not in line:
            continue
        name, rest = line.split("\t", 1)
        frames = []
        for m in re.finditer(r"\[([^\]]+)\]", rest):
            vals = [float(v) for v in m.group(1).split(",") if v.strip()]
            if len(vals) >= 4:
                frames.append(vals[:4])
        if frames:
            out[name.strip()] = frames
    return out


def check_traj_contract(
    motion_plan: dict[str, list[list[float]]],
    num_frames: int,
    required_names: set[str] | None = None,
) -> None:
    """Raise before writing if the plan would break the downstream consumer."""
    if not motion_plan:
        raise ValueError("trajectory is empty; downstream animation needs >=1 object")

    for name, frames in motion_plan.items():
        if len(frames) != num_frames:
            raise ValueError(
                f"object {name!r} has {len(frames)} frames, expected {num_frames}"
            )
        for i, box in enumerate(frames):
            if len(box) != 4:
                raise ValueError(f"{name!r} frame {i}: expected 4 values, got {len(box)}")
            if not all(np.isfinite(box)):
                raise ValueError(f"{name!r} frame {i}: non-finite value in {box}")
            if box[2] <= 0 or box[3] <= 0:
                raise ValueError(f"{name!r} frame {i}: non-positive size {box[2]}x{box[3]}")

    if required_names is not None:
        missing = required_names - set(motion_plan)
        if missing:
            # paint_omniscribble.py indexes by every semantic name; a missing one
            # is a KeyError partway through an expensive animation run.
            raise ValueError(
                f"trajectory is missing objects present in the semantic map: {sorted(missing)}"
            )


def write_traj(
    path: Path,
    motion_plan: dict[str, list[list[float]]],
    num_frames: int,
    required_names: set[str] | None = None,
) -> None:
    check_traj_contract(motion_plan, num_frames, required_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_traj(motion_plan) + "\n", encoding="utf-8")


def read_traj_file(path: Path | str) -> dict[str, list[list[float]]]:
    return parse_traj(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Bounding boxes and stroke assignment
# --------------------------------------------------------------------------- #
def format_bbox(boxes: dict[str, list[float]]) -> str:
    return "\n".join(
        f"{n}\t[{b[0]:.2f},{b[1]:.2f},{b[2]:.2f},{b[3]:.2f}]" for n, b in boxes.items()
    )


def parse_bbox(text: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        vals = [float(v) for v in re.findall(r"-?(?:\d*\.\d+|\d+)", parts[1])]
        if len(vals) >= 4:
            out[parts[0].strip()] = vals[:4]
    return out


def format_semantic(assignment: dict[str, list[int]]) -> str:
    return "\n".join(
        f"{n}\t{','.join(str(i) for i in ids)}" for n, ids in assignment.items()
    )


def parse_semantic(text: str) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "\t" not in line:
            continue
        name, ids = line.split("\t", 1)
        out[name.strip()] = [
            int(x) for x in ids.split(",") if x.strip().lstrip("-").isdigit()
        ]
    return out


# --------------------------------------------------------------------------- #
# Contract artifacts
# --------------------------------------------------------------------------- #
def dump_model(path: Path, model: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=2), encoding="utf-8")


def load_model(path: Path, cls: type[BaseModel]) -> BaseModel:
    return cls.model_validate_json(path.read_text(encoding="utf-8"))


def dump_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
