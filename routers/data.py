from __future__ import annotations

import json
import re
import mimetypes
from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from typing import Optional

from config import VALID_SKETCH, OMNISCRIBBLE_PROCESSED_DIR
from utils.parsers import _parse_semantic, _parse_traj
from utils.files import _load_sketch_data_v2, _build_sketch_response, _load_variant_data

router = APIRouter()


@router.get("/api/fixtures/{name}/final")
def fixture_final(name: str):
    if not VALID_SKETCH.match(name):
        raise HTTPException(status_code=400, detail="Invalid sketch name")
    gif_path = OMNISCRIBBLE_PROCESSED_DIR / name / "HQ_gif.gif"
    if not gif_path.is_file():
        raise HTTPException(status_code=404, detail="Fixture animation not found")
    return FileResponse(gif_path, media_type="image/gif", filename=f"{name}_HQ.gif")



@router.get("/api/processed_load")
def processed_load(name: str, prompt_id: Optional[str] = None):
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
