from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
import subprocess
from pathlib import Path
from config import OMNISCRIBBLE_PROCESSED_DIR
from utils.parsers import _parse_svg, _parse_semantic, _parse_traj, _parse_decomp

def _prompts_json_path(sketch_dir: Path) -> Path:
    return sketch_dir / "prompts.json"

def _read_prompts_json(sketch_dir: Path) -> list[dict]:
    p = _prompts_json_path(sketch_dir)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data.get("prompts", [])
    except Exception:
        return []

def _write_prompts_json(sketch_dir: Path, prompts: list[dict]) -> None:
    _prompts_json_path(sketch_dir).write_text(
        json.dumps({"prompts": prompts}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

def _upsert_prompt_entry(sketch_dir: Path, prompt_id: str, label: str) -> list[dict]:
    prompts = _read_prompts_json(sketch_dir)
    existing = next((p for p in prompts if p["id"] == prompt_id), None)
    if existing:
        existing["label"] = label
    else:
        prompts.append({"id": prompt_id, "label": label, "folder": prompt_id})
    _write_prompts_json(sketch_dir, prompts)
    return prompts

def _next_prompt_id(sketch_dir: Path) -> str:
    existing_ids = {p["id"] for p in _read_prompts_json(sketch_dir)}
    i = 1
    while f"p{i}" in existing_ids:
        i += 1
    return f"p{i}"

def _prompt_dir(sketch_dir: Path, prompt_id: str) -> Path:
    return sketch_dir

def _svg_to_png(svg_path: str, png_path: str, size: int = 250) -> str:
    try:
        import cairosvg
        cairosvg.svg2png(url=svg_path, write_to=png_path, scale=1, background_color="white")
    except ImportError:
        r = subprocess.run(
            ["rsvg-convert", "-w", str(size), "-h", str(size), svg_path, "-o", png_path],
            capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("cairosvg not installed and rsvg-convert failed")
    return png_path

def _recompute_bbox(svg_content: str, semantic: dict[str, list[int]]) -> dict[str, list[float]]:
    clean = re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', "", svg_content)
    stroke_paths: list[str] = []
    try:
        root = ET.fromstring(clean)
        for p in root.iter("path"):
            stroke_paths.append(p.get("d", ""))
    except ET.ParseError:
        for m in re.finditer(r'<path[^>]+>', svg_content):
            d = re.search(r'\bd="([^"]+)"', m.group(0))
            stroke_paths.append(d.group(1) if d else "")

    def _bbox(d: str):
        nums = re.findall(r"-?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?", d)
        if len(nums) < 2:
            return None
        xs, ys = [], []
        for i in range(0, len(nums) - 1, 2):
            try:
                xs.append(float(nums[i]))
                ys.append(float(nums[i + 1]))
            except ValueError:
                pass
        return (min(xs), min(ys), max(xs), max(ys)) if xs else None

    result: dict[str, list[float]] = {}
    for obj_name, stroke_ids in semantic.items():
        min_x, min_y = float("inf"),  float("inf")
        max_x, max_y = float("-inf"), float("-inf")
        for sid in stroke_ids:
            if sid >= len(stroke_paths):
                continue
            bb = _bbox(stroke_paths[sid])
            if bb is None:
                continue
            x0, y0, x1, y1 = bb
            min_x = min(min_x, x0); min_y = min(min_y, y0)
            max_x = max(max_x, x1); max_y = max(max_y, y1)
        if min_x == float("inf"):
            continue
        scale = 4.0
        result[obj_name] = [
            round(min_x / scale, 2),
            round(min_y / scale, 2),
            round((max_x - min_x) / scale, 2),
            round((max_y - min_y) / scale, 2),
        ]
    return result

def _scan_processed_folders() -> list[dict]:
    folders: list[dict] = []
    if not OMNISCRIBBLE_PROCESSED_DIR.exists():
        return folders
    for subdir in sorted(OMNISCRIBBLE_PROCESSED_DIR.iterdir()):
        if not subdir.is_dir():
            continue
        name = subdir.name
        thumb = subdir / f"{name}.png"
        folders.append({
            "name": name,
            "thumbnail_path": f"/omniscribble_processed/{name}/{name}.png"
                               if thumb.exists() else None,
        })
    return folders

def _processed_prompt_folders(sketch_dir: Path) -> list[str]:
    return []

def _load_variant_data(
    sketch_dir: Path,
    sketch_name: str,
    prompt_id: str | None,
    base_url: str,
) -> dict:
    svg_path = sketch_dir / f"{sketch_name}.svg"
    svg_text = svg_path.read_text(encoding="utf-8", errors="replace")
    cW, cH, strokes = _parse_svg(svg_text)
    vdir = sketch_dir

    def _read(fname: str) -> str:
        p = vdir / fname
        return p.read_text(encoding="utf-8") if p.exists() else ""

    semantic: dict[str, list[int]] = {}
    sem_txt = _read(f"{sketch_name}_semantic.txt")
    if sem_txt:
        semantic = _parse_semantic(sem_txt)

    trajectories: dict[str, list[dict]] = {}
    traj_txt = _read(f"{sketch_name}_traj.txt")
    if traj_txt:
        trajectories = _parse_traj(traj_txt)

    decomp_list: list[dict] = []
    decomp_txt = _read(f"{sketch_name}_decomp.txt")
    if decomp_txt:
        decomp_list = _parse_decomp(decomp_txt)

    total_frames = max((len(v) for v in trajectories.values()), default=20)
    png_path = sketch_dir / f"{sketch_name}.png"
    bbox_exists = (vdir / f"{sketch_name}_bbox.txt").exists()

    return {
        "canvasW":      cW,
        "canvasH":      cH,
        "totalFrames":  total_frames,
        "strokes":      strokes,
        "objects":      [{"name": n} for n in semantic],
        "assignments":  semantic,
        "trajectories": trajectories,
        "prompts":      decomp_list,
        "urls": {
            "svg":  f"{base_url}/{sketch_name}.svg",
            "png":  f"{base_url}/{sketch_name}.png" if png_path.exists() else None,
            "bbox": f"{base_url}/{sketch_name}_bbox.txt" if bbox_exists else None,
        },
    }

def _load_sketch_data_v2(
    sketch_dir: Path,
    sketch_name: str,
    sub_folder: str | None = None,
) -> tuple[dict, str | None]:
    active_sub = None
    target_path = sketch_dir
    prefix = f"{sketch_name}_"

    def _read_file(suffix: str) -> str:
        p = target_path / f"{prefix}{suffix}"
        if p.exists():
            return p.read_text(encoding="utf-8")
        p_alt = target_path / suffix
        if p_alt.exists():
            return p_alt.read_text(encoding="utf-8")
        return ""

    svg_path = target_path / f"{sketch_name}.svg"
    if not svg_path.exists():
        svg_path = sketch_dir / f"{sketch_name}.svg"
    if not svg_path.exists():
        raise FileNotFoundError("SVG not found")

    svg_text = svg_path.read_text(encoding="utf-8", errors="replace")
    cW, cH, strokes = _parse_svg(svg_text)

    semantic = _parse_semantic(_read_file("semantic.txt"))
    traj_text = _read_file("traj.txt")
    if not traj_text:
        traj_text = _read_file("traj_1.txt")
    trajectories = _parse_traj(traj_text)
    decomp = _parse_decomp(_read_file("decomp.txt"))

    base_root = f"/omniscribble_processed/{sketch_name}"
    base_url = base_root

    bbox_pref = target_path / f"{prefix}bbox.txt"
    bbox_plain = target_path / "bbox.txt"
    bbox_url = None
    if bbox_pref.exists():
        bbox_url = f"{base_url}/{prefix}bbox.txt"
    elif bbox_plain.exists():
        bbox_url = f"{base_url}/bbox.txt"

    pd = {
        "canvasW": cW,
        "canvasH": cH,
        "totalFrames": max((len(v) for v in trajectories.values()), default=20),
        "strokes": strokes,
        "objects": [{"name": n} for n in semantic],
        "assignments": semantic,
        "trajectories": trajectories,
        "prompts": decomp,
        "urls": {
            "svg": f"{base_url}/{sketch_name}.svg",
            "png": f"{base_root}/{sketch_name}.png" if (sketch_dir / f"{sketch_name}.png").exists() else None,
            "bbox": bbox_url,
        },
    }
    return pd, active_sub

def _find_auto_file(sketch_dir: Path, file_name: str) -> Path | None:
    safe_name = Path((file_name or "").strip()).name
    if not safe_name:
        return None

    candidates: list[str] = [safe_name]
    if "." not in safe_name:
        candidates.extend([f"{safe_name}.txt", f"{safe_name}.json"])

    search_dirs = [sketch_dir / "auto", sketch_dir]
    for base in search_dirs:
        for cand in candidates:
            p = base / cand
            if p.is_file():
                return p
    return None

def _build_sketch_response(
    sketch_dir: Path,
    sketch_name: str,
    base_url: str,
    prompt_id: str | None = None,
) -> dict:
    pd = _load_variant_data(sketch_dir, sketch_name, None, base_url)
    return {
        "status":        "success",
        "sketch_name":   sketch_name,
        "active_prompt": "default",
        "variants":      [],
        "parsed_data":   pd,
    }
