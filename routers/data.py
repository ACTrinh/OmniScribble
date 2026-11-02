from __future__ import annotations

import json
import re
import mimetypes
from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from config import VALID_SKETCH, OMNISCRIBBLE_PROCESSED_DIR
from utils.parsers import _parse_semantic, _parse_traj
from utils.files import _load_sketch_data_v2, _build_sketch_response, _load_variant_data

router = APIRouter()

@router.get("/api/check_auto")
def check_auto(sketch_name: str):
    if not VALID_SKETCH.match(sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / sketch_name
    if not sketch_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Not found: {sketch_name}")

    auto_dir = sketch_dir / "auto"

    def _in_auto(stem: str) -> Path | None:
        for cand in [stem, f"{stem}.txt", f"{stem}.json"]:
            p = auto_dir / cand
            if p.is_file():
                return p
        return None

    prompts_path = _in_auto("prompts.json")
    sem_path = _in_auto(f"{sketch_name}_semantic")
    traj_path = _in_auto(f"{sketch_name}_traj")

    gif_candidates = [
        auto_dir / "HQ_gif2.gif",
        auto_dir / f"{sketch_name}.gif",
        auto_dir / "auto.gif",
        sketch_dir / "HQ_gif2.gif",
        sketch_dir / f"{sketch_name}.gif",
        sketch_dir / "auto.gif",
    ]
    gif_path = next((p for p in gif_candidates if p.is_file()), None)

    gif_url = None
    if gif_path:
        gif_rel = gif_path.resolve().relative_to(OMNISCRIBBLE_PROCESSED_DIR.resolve())
        gif_url = f"/static/processed/{gif_rel.as_posix()}"

    has_auto = bool(auto_dir.is_dir() and prompts_path and sem_path and traj_path)
    has_gif = bool(gif_path)

    return {
        "has_auto": has_auto,
        "has_gif": has_gif,
        "gif_url": gif_url,
    }


@router.get("/api/auto_file")
def auto_file(sketch_name: str, file: str):
    if not VALID_SKETCH.match(sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / sketch_name
    if not sketch_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Not found: {sketch_name}")

    auto_dir = sketch_dir / "auto"
    safe_name = Path((file or "").strip()).name
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid file")
    if not re.match(r"^[\w\-.]+$", safe_name):
        raise HTTPException(status_code=400, detail="Invalid filename")
    candidates = [safe_name]
    if "." not in safe_name:
        candidates.extend([f"{safe_name}.txt", f"{safe_name}.json"])
    path = next((auto_dir / c for c in candidates if (auto_dir / c).is_file()), None)
    if not path:
        raise HTTPException(status_code=404, detail=f"Auto file not found: {file}")

    lower_name = path.name.lower()
    text = path.read_text(encoding="utf-8", errors="replace")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    def _parse_tsv_like(raw: str) -> dict:
        import ast
        out: dict = {}
        for line in raw.strip().splitlines():
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            key, val = parts[0].strip(), parts[1].strip()
            if not key:
                continue
            try:
                out[key] = json.loads(val)
                continue
            except Exception:
                pass
            try:
                out[key] = ast.literal_eval(val)
                continue
            except Exception:
                out[key] = val
        return out

    tsv_data = _parse_tsv_like(text)
    if tsv_data:
        return tsv_data

    if "semantic" in lower_name:
        return _parse_semantic(text)

    if "traj" in lower_name:
        parsed = _parse_traj(text)
        compact = {
            obj: [[f.get("cx", 0.0), f.get("cy", 0.0)] for f in frames]
            for obj, frames in parsed.items()
        }
        return compact

    mime, _ = mimetypes.guess_type(str(path))
    if mime and not mime.startswith("text/"):
        return FileResponse(path=str(path), media_type=mime)

    return {"content": text}

@router.get("/api/processed_load")
def processed_load(name: str, prompt_id: str | None = None):
    if not VALID_SKETCH.match(name):
        raise HTTPException(status_code=400, detail="Invalid sketch name")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / name
    if not sketch_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Not found: {name}")

    try:
        pd, active_sub = _load_sketch_data_v2(sketch_dir, name, None)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        "status": "success",
        "sketch_name": name,
        "sub_folders": [],
        "active_prompt": "default",
        "variants": [],
        "parsed_data": pd,
    }


@router.get("/api/load_variant")
def load_variant(sketch_name: str, prompt_id: str):
    if not VALID_SKETCH.match(sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")
    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / sketch_name
    if not sketch_dir.is_dir():
        raise HTTPException(status_code=404, detail="Sketch not found")
    base_url = f"/omniscribble_processed/{sketch_name}"

    pd = _load_variant_data(sketch_dir, sketch_name, None, base_url)

    return {"status": "ok", "sketch_name": sketch_name,
            "active_prompt": "default", "parsed_data": pd}
