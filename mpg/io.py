
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from pydantic import BaseModel

def format_traj(
    motion_plan: dict[str, list[list[float]]], precision: int = 2
) -> str:

    lines = []
    for name, frames in motion_plan.items():
        pts = ",".join(
            f"[{f[0]:.{precision}f},{f[1]:.{precision}f},"
            f"{f[2]:.{precision}f},{f[3]:.{precision}f}]"
            for f in frames
        )
        lines.append(f"{name}\t{pts}")
    return "\n".join(lines)

def parse_traj(text: str) -> dict[str, list[list[float]]]:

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

            raise ValueError(
                f"trajectory is missing objects present in the semantic map: {sorted(missing)}"
            )

def write_traj(
    path: Path,
    motion_plan: dict[str, list[list[float]]],
    num_frames: int,
    required_names: set[str] | None = None,
    precision: int = 4,
) -> None:
    check_traj_contract(motion_plan, num_frames, required_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        format_traj(motion_plan, precision=precision) + "\n", encoding="utf-8"
    )

def read_traj_file(path: Path | str) -> dict[str, list[list[float]]]:
    return parse_traj(Path(path).read_text(encoding="utf-8"))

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

def format_static(names: set[str] | list[str]) -> str:
    return "\n".join(sorted(names))

def parse_static(text: str) -> set[str]:
    """Object names declared as immovable scenery, one per line.

    Kept in its own file rather than as a marker inside ``_semantic.txt`` because
    that format is parsed in several places that would break on a new sigil.
    ``#`` starts a comment so a generated file can explain itself.
    """
    out: set[str] = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line)
    return out

def dump_model(path: Path, model: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=2), encoding="utf-8")

def load_model(path: Path, cls: type[BaseModel]) -> BaseModel:
    return cls.model_validate_json(path.read_text(encoding="utf-8"))

def dump_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
