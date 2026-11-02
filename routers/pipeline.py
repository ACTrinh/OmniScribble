from __future__ import annotations

import base64
import json
import re
import shutil
import traceback
from typing import List, Optional
from pathlib import Path
from fastapi import APIRouter, HTTPException, Form, File, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from config import VALID_SKETCH, VALID_PROMPT_ID, OMNISCRIBBLE_PROCESSED_DIR, BASE_DIR
from utils.parsers import (
    _parse_svg, _parse_semantic, _parse_decomp, parse_decomp_objects,
    _parse_bbox_text, _parse_traj, parse_segment_output,
    assign_strokes_to_segment_boxes,
)
from utils.files import _svg_to_png, _recompute_bbox
from utils.models import _run_clipasso, _run_segment_on_processed
from utils.llm import (
    _run_gemini_decomp, _run_gemini, _run_gemini_prompt_suggestions,
    extract_reasoning, get_instruction, parse_traj_output, traj_to_txt,
    TRAJ_SYSTEM,
)

router = APIRouter()

def _auto_sketch_paths(sketch_name: str) -> tuple[Path, Path, Path]:
    if not VALID_SKETCH.match(sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")
    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / sketch_name
    if not sketch_dir.is_dir():
        raise HTTPException(status_code=404, detail="Sketch directory not found")
    svg_path = sketch_dir / f"{sketch_name}.svg"
    png_path = sketch_dir / f"{sketch_name}.png"
    if not svg_path.exists():
        raise HTTPException(status_code=404, detail="Sketch SVG not found")
    if not png_path.exists():
        try:
            _svg_to_png(str(svg_path), str(png_path))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Could not create sketch PNG: {exc}") from exc
    return sketch_dir, svg_path, png_path

def _normalized_object_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())

class AutoPromptsRequest(BaseModel):
    sketch_name: str
    feedback: str = ""

class AutoObjectsRequest(BaseModel):
    sketch_name: str
    prompt: str = Field(..., min_length=1)
    revision: int = Field(default=1, ge=1, le=20)
    feedback: str = ""
    use_fixture: bool = False

class AutoTrajectoryRequest(BaseModel):
    sketch_name: str
    prompt: str = Field(..., min_length=1)
    revision: int = Field(default=1, ge=1, le=20)
    feedback: str = ""
    use_fixture: bool = False

@router.post("/api/auto/prompts")
async def auto_prompts(payload: AutoPromptsRequest):
    sketch_dir, _, png_path = _auto_sketch_paths(payload.sketch_name)
    try:
        raw_output, suggestions = await run_in_threadpool(
            _run_gemini_prompt_suggestions,
            str(png_path), payload.sketch_name, payload.feedback.strip()
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini prompt generation failed: {exc}") from exc

    (sketch_dir / f"{payload.sketch_name}_stage2_prompt_raw.txt").write_text(raw_output, encoding="utf-8")
    (sketch_dir / f"{payload.sketch_name}_prompt_suggestions.json").write_text(
        json.dumps({"suggestions": suggestions}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "status": "ok",
        "suggestions": suggestions,
        "reasoning": extract_reasoning(raw_output),
    }

@router.post("/api/auto/objects")
async def auto_objects(payload: AutoObjectsRequest):
    sketch_dir, svg_path, png_path = _auto_sketch_paths(payload.sketch_name)
    prompt = payload.prompt.strip()
    if payload.use_fixture:
        semantic_path = sketch_dir / f"{payload.sketch_name}_semantic.txt"
        bbox_path = sketch_dir / f"{payload.sketch_name}_bbox.txt"
        decomp_path = sketch_dir / f"{payload.sketch_name}_decomp.txt"
        if not all(path.is_file() for path in (semantic_path, bbox_path, decomp_path)):
            raise HTTPException(status_code=404, detail="Prepared Stage 3 fixture files are missing")
        assignments = _parse_semantic(semantic_path.read_text(encoding="utf-8"))
        bbox_text = bbox_path.read_text(encoding="utf-8").strip()
        boxes = _parse_bbox_text(bbox_text)
        decomp_text = decomp_path.read_text(encoding="utf-8").strip()
        return {
            "status": "ok",
            "revision": payload.revision,
            "objects": [{"name": name, "strokeIds": ids} for name, ids in assignments.items()],
            "assignments": assignments,
            "bbox_data": boxes,
            "bbox_text": bbox_text,
            "decomp_text": decomp_text,
            "prompts": _parse_decomp(decomp_text),
            "reasoning": "AI đã nhận diện người ném, chiếc phi tiêu và bảng mục tiêu, đồng thời gán các nét tương ứng cho từng đối tượng.",
        }
    feedback = payload.feedback.strip()
    decomposition_prompt = prompt
    if feedback:
        decomposition_prompt += (
            "\n\nRevise the object decomposition using this user feedback: " + feedback
        )
    try:
        decomp_text = await run_in_threadpool(
            _run_gemini_decomp, str(png_path), decomposition_prompt
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini decomposition failed: {exc}") from exc

    objects = list(dict.fromkeys(parse_decomp_objects(decomp_text)))
    if not objects:
        raise HTTPException(status_code=502, detail="Gemini decomposition did not contain any objects")

    segment_prompt = (
        f'Input:\nsketch: "{payload.sketch_name}.png"\n'
        f"objects: [{', '.join(objects)}].\nOutput:\n\n"
        "Use the requested objects exactly as written. For bounding box coordinates, use "
        "[y_min, x_min, y_max, x_max], normalized to [0, 1000]."
    )
    if feedback:
        segment_prompt += f"\nUser correction for this revision: {feedback}"
    try:
        segment_raw = await run_in_threadpool(
            _run_gemini, str(png_path), segment_prompt, get_instruction("segment"), 16384
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini segmentation failed: {exc}") from exc

    parsed_segment = parse_segment_output(segment_raw)
    if not parsed_segment:
        raise HTTPException(status_code=502, detail="Could not parse object boxes from Gemini segmentation")

    parsed_by_name = {_normalized_object_name(name): data for name, data in parsed_segment.items()}
    unused_segment = list(parsed_segment.values())
    boxes: dict[str, list[float]] = {}
    for index, object_name in enumerate(objects):
        data = parsed_by_name.get(_normalized_object_name(object_name))
        if data is None and index < len(unused_segment):
            data = unused_segment[index]
        if data and data.get("bbox"):
            boxes[object_name] = data["bbox"]

    if not boxes:
        raise HTTPException(status_code=502, detail="Gemini segmentation returned no usable bounding boxes")

    svg_text = svg_path.read_text(encoding="utf-8", errors="replace")
    assignments = assign_strokes_to_segment_boxes(svg_text, boxes)
    assignments = {name: ids for name, ids in assignments.items() if ids}
    boxes = {name: box for name, box in boxes.items() if name in assignments}
    if not assignments:
        raise HTTPException(status_code=502, detail="No SVG strokes matched the Gemini object boxes")

    semantic_text = "\n".join(
        f"{name}\t{','.join(str(stroke_id) for stroke_id in ids)}"
        for name, ids in assignments.items()
    )
    bbox_text = "\n".join(
        f"{name}\t[{','.join(f'{value:.2f}' for value in boxes[name])}]"
        for name in assignments
    )
    # Drop decomposed rows that only reference objects which could not be assigned.
    accepted_names = set(assignments)
    decomp_rows = []
    for item in _parse_decomp(decomp_text):
        names = [name for name in item["names"] if name in accepted_names]
        if names:
            decomp_rows.append(f"{item['text']}\t{','.join(names)}")
    if not decomp_rows:
        decomp_rows = [f"{prompt}\t{','.join(assignments)}"]
    decomp_text = "\n".join(decomp_rows)

    (sketch_dir / f"{payload.sketch_name}_selected_prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    (sketch_dir / f"{payload.sketch_name}_decomp.txt").write_text(decomp_text + "\n", encoding="utf-8")
    (sketch_dir / f"{payload.sketch_name}_semantic.txt").write_text(semantic_text + "\n", encoding="utf-8")
    (sketch_dir / f"{payload.sketch_name}_bbox.txt").write_text(bbox_text + "\n", encoding="utf-8")
    (sketch_dir / f"{payload.sketch_name}_stage3_segment_raw_r{payload.revision}.txt").write_text(
        segment_raw, encoding="utf-8"
    )

    return {
        "status": "ok",
        "revision": payload.revision,
        "objects": [{"name": name, "strokeIds": ids} for name, ids in assignments.items()],
        "assignments": assignments,
        "bbox_data": boxes,
        "bbox_text": bbox_text,
        "decomp_text": decomp_text,
        "prompts": _parse_decomp(decomp_text),
        "reasoning": extract_reasoning(segment_raw),
    }

@router.post("/api/auto/trajectory")
async def auto_trajectory(payload: AutoTrajectoryRequest):
    sketch_dir, _, png_path = _auto_sketch_paths(payload.sketch_name)
    bbox_path = sketch_dir / f"{payload.sketch_name}_bbox.txt"
    semantic_path = sketch_dir / f"{payload.sketch_name}_semantic.txt"
    if not bbox_path.exists() or not semantic_path.exists():
        raise HTTPException(status_code=400, detail="Run Stage 3 object segmentation first")

    if payload.use_fixture:
        traj_path = sketch_dir / f"{payload.sketch_name}_traj.txt"
        if not traj_path.is_file():
            traj_path = sketch_dir / f"{payload.sketch_name}_traj_1.txt"
        if not traj_path.is_file():
            raise HTTPException(status_code=404, detail="Prepared Stage 4 fixture file is missing")
        traj_text = traj_path.read_text(encoding="utf-8").strip()
        trajectories = _parse_traj(traj_text)
        return {
            "status": "ok",
            "revision": payload.revision,
            "trajectories": trajectories,
            "total_frames": max((len(frames) for frames in trajectories.values()), default=20),
            "traj_txt": traj_text,
            "reasoning": "AI đã tạo chuyển động ném tay và quỹ đạo chiếc phi tiêu bay thẳng đến hồng tâm; bảng mục tiêu được giữ cố định.",
        }

    bbox_text = bbox_path.read_text(encoding="utf-8")
    boxes = _parse_bbox_text(bbox_text)
    if not boxes:
        raise HTTPException(status_code=400, detail="Stage 3 bounding boxes are empty")
    bbox_lines = "\n".join(f"{name}: [{','.join(str(value) for value in box)}]" for name, box in boxes.items())
    feedback = payload.feedback.strip()
    feedback_text = f"\nRevision request: {feedback}" if feedback else ""
    user_text = (
        f'Input:\nsketch: "{payload.sketch_name}.png"\n'
        f"instruction: {payload.prompt.strip()}{feedback_text}\n"
        f"objects with bounding boxes:\n{bbox_lines}\nOutput:\n"
        "Return exactly 20 [x, y, w, h] frames for every listed object."
    )
    try:
        raw_output = await run_in_threadpool(
            _run_gemini, str(png_path), user_text, get_instruction("traj") or TRAJ_SYSTEM, 16384
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini trajectory generation failed: {exc}") from exc

    parsed_plan = parse_traj_output(raw_output)
    parsed_by_name = {_normalized_object_name(name): frames for name, frames in parsed_plan.items()}
    motion_plan: dict[str, list[list[float]]] = {}
    for name, box in boxes.items():
        frames = parsed_by_name.get(_normalized_object_name(name), [])
        frames = [list(map(float, frame[:4])) for frame in frames if len(frame) >= 4]
        if not frames:
            frames = [box.copy()]
        while len(frames) < 20:
            frames.append(frames[-1].copy())
        motion_plan[name] = frames[:20]

    traj_text = traj_to_txt(motion_plan)
    traj_path = sketch_dir / f"{payload.sketch_name}_traj.txt"
    traj_path.write_text(traj_text + "\n", encoding="utf-8")
    (sketch_dir / f"{payload.sketch_name}_stage4_traj_raw_r{payload.revision}.txt").write_text(raw_output, encoding="utf-8")

    trajectories = {
        name: [
            {
                "frame": index, "cx": frame[0] + frame[2] / 2, "cy": frame[1] + frame[3] / 2,
                "w": frame[2], "h": frame[3],
                "x": frame[0], "y": frame[1],
            }
            for index, frame in enumerate(frames)
        ]
        for name, frames in motion_plan.items()
    }
    return {
        "status": "ok",
        "revision": payload.revision,
        "trajectories": trajectories,
        "total_frames": 20,
        "traj_txt": traj_text,
        "reasoning": extract_reasoning(raw_output),
    }

class CreateSketchRequest(BaseModel):
    name:        str
    image_b64:   str
    num_strokes: int = 16

@router.post("/api/create_sketch")
async def create_sketch(payload: CreateSketchRequest):
    print(f"\n[🚀 BẮT ĐẦU] Đã nhận yêu cầu CLIPasso cho sketch: '{payload.name}' - Vui lòng đợi vài phút...\n")
    name = payload.name.strip()
    if not VALID_SKETCH.match(name):
        raise HTTPException(status_code=400, detail="Invalid sketch name")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / name
    sketch_dir.mkdir(parents=True, exist_ok=True)

    b64 = payload.image_b64
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    (sketch_dir / f"{name}_drawing.png").write_bytes(base64.b64decode(b64))

    clipasso_out = sketch_dir / "clipasso_output"
    clipasso_out.mkdir(exist_ok=True)
    try:
        best_svg = await run_in_threadpool(
            _run_clipasso, str(sketch_dir / f"{name}_drawing.png"),
            str(clipasso_out), name, payload.num_strokes)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CLIPasso failed: {exc}") from exc

    shutil.copy2(best_svg, sketch_dir / f"{name}.svg")

    try:
        await run_in_threadpool(_svg_to_png,
                                str(sketch_dir / f"{name}.svg"),
                                str(sketch_dir / f"{name}.png"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SVG→PNG failed: {exc}") from exc

    svg_text = (sketch_dir / f"{name}.svg").read_text(encoding="utf-8", errors="replace")
    cW, cH, strokes = _parse_svg(svg_text)

    return {
        "status":      "ok",
        "sketch_name": name,
        "variants":    [],
        "parsed_data": {
            "canvasW": cW, "canvasH": cH, "totalFrames": 20,
            "strokes": strokes, "objects": [], "assignments": {},
            "trajectories": {}, "prompts": [],
            "urls": {
                "svg": f"/omniscribble_processed/{name}/{name}.svg",
                "png": f"/omniscribble_processed/{name}/{name}.png",
                "bbox": None,
            },
        },
    }

@router.post("/api/gen_decomp")
async def gen_decomp(
    sketch_name: str = Form(...),
    prompt:      str = Form(...),
    prompt_id:   str = Form(""),
):
    if not VALID_SKETCH.match(sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / sketch_name
    png_path   = sketch_dir / f"{sketch_name}.png"
        
    if not png_path.exists():
        raise HTTPException(status_code=404, detail="PNG not found")

    pid = "default"

    max_retries = 3
    decomp_text = None
    last_exc = None
    
    for attempt in range(max_retries):
        try:
            print(f"[GEMINI] Attempt {attempt + 1}/{max_retries}: Requesting decomposition from Gemini...")
            decomp_text = await run_in_threadpool(_run_gemini_decomp, str(png_path), prompt)
            print(f"[GEMINI] ✅ Success on attempt {attempt + 1}")
            break
        except Exception as exc:
            last_exc = exc
            print(f"[GEMINI] ❌ Error on attempt {attempt + 1}: {str(exc)[:200]}")
            if attempt < max_retries - 1:
                print(f"[GEMINI] Retrying in 2 seconds...")
                import asyncio
                await asyncio.sleep(2)
            else:
                print(f"[GEMINI] ❌ Failed after {max_retries} attempts: {exc}")
                raise HTTPException(status_code=503, detail=f"Gemini (decomp) failed after {max_retries} attempts: {str(exc)[:200]}") from exc

    (sketch_dir / f"{sketch_name}_decomp.txt").write_text(decomp_text + "\n", encoding="utf-8")

    objects = parse_decomp_objects(decomp_text)
    prompts = _parse_decomp(decomp_text)

    return {
        "status":    "ok",
        "prompt_id": pid,
        "variants":  [],
        "decomp_text": decomp_text,
        "objects":   objects,
        "prompts":   prompts,
    }

@router.post("/api/gen_bbox_semantic")
async def gen_bbox_semantic(
    sketch_name: str = Form(...),
    prompt_id:   str = Form(...),
):
    print(f"\n[🚀 BẮT ĐẦU] gen_bbox_semantic (Auto) | sketch: {sketch_name} | variant: {prompt_id}")
    if not VALID_SKETCH.match(sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")
    if not VALID_PROMPT_ID.match(prompt_id):
        raise HTTPException(status_code=400, detail="Invalid prompt_id")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / sketch_name

    decomp_path = sketch_dir / f"{sketch_name}_decomp.txt"
    if not decomp_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file decomp.txt")

    decomp_text = decomp_path.read_text(encoding="utf-8")
    objects = parse_decomp_objects(decomp_text)
    if not objects:
        raise HTTPException(status_code=400, detail="No objects in decomp.txt")

    text_prompt = ",".join(objects)
    print(f"[DEBUG] Đã parse objects, text_prompt: {text_prompt}")
    image_name = f"{sketch_name}.png"
    try:
        print("[DEBUG] Đang chạy Grounded-SAM ở thư mục gốc...")
        sem_path, bbox_path, output = await run_in_threadpool(
            _run_segment_on_processed,
            sketch_name,
            image_name,
            text_prompt,
        )
    except Exception as exc:
        print(f"\n[❌ CRASH SAM] Grounded-SAM bị lỗi: {exc}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Grounded-SAM failed: {exc}") from exc

    sem_text = sem_path.read_text(encoding="utf-8").strip()
    bbox_text = bbox_path.read_text(encoding="utf-8").strip()

    (sketch_dir / f"{sketch_name}_semantic.txt").write_text(sem_text + "\n", encoding="utf-8")
    (sketch_dir / f"{sketch_name}_bbox.txt").write_text(bbox_text + "\n", encoding="utf-8")

    semantic = _parse_semantic(sem_text)

    print("[✅ THÀNH CÔNG] Đã áp dụng thành công Bbox & Semantic cho Variant!")

    return {
        "status":    "ok",
        "prompt_id": prompt_id,
        "objects":   list(semantic.keys()),
        "semantic":  semantic,
        "bbox_text": bbox_text,
    }

class UpdateDecompObjectsRequest(BaseModel):
    sketch_name: str
    prompt_id: str
    objects: list[str] = Field(default_factory=list)

@router.post("/api/update_decomp_objects")
async def update_decomp_objects(payload: UpdateDecompObjectsRequest):
    if not VALID_SKETCH.match(payload.sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")
    if not VALID_PROMPT_ID.match(payload.prompt_id):
        raise HTTPException(status_code=400, detail="Invalid prompt_id")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / payload.sketch_name
    if not sketch_dir.exists():
        raise HTTPException(status_code=404, detail="Sketch not found")

    decomp_path = sketch_dir / f"{payload.sketch_name}_decomp.txt"
    if not decomp_path.exists():
        raise HTTPException(status_code=404, detail="decomp.txt not found")

    objects: list[str] = []
    for raw_name in payload.objects:
        name = raw_name.strip()
        if not name:
            continue
        objects.append(name)

    if not objects:
        raise HTTPException(status_code=400, detail="At least one object is required")

    old_text = decomp_path.read_text(encoding="utf-8")
    obj_csv = ",".join(objects)
    new_lines: list[str] = []
    for line in old_text.splitlines():
        s = line.strip()
        if not s:
            continue
        instruction = s.split("\t", 1)[0].strip()
        if instruction:
            new_lines.append(f"{instruction}\t{obj_csv}")

    if not new_lines:
        new_lines = [f"{payload.sketch_name}\t{obj_csv}"]

    new_text = "\n".join(new_lines)
    decomp_path.write_text(new_text + "\n", encoding="utf-8")

    return {
        "status": "ok",
        "prompt_id": payload.prompt_id,
        "objects": objects,
        "decomp_text": new_text,
        "prompts": _parse_decomp(new_text),
    }

class DecompPromptItem(BaseModel):
    text: str
    objects: list[str] = Field(default_factory=list)

class SaveDecompPromptsRequest(BaseModel):
    sketch_name: str
    prompts: list[DecompPromptItem]

@router.post("/api/save_decomp_prompts")
async def save_decomp_prompts(payload: SaveDecompPromptsRequest):
    if not VALID_SKETCH.match(payload.sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / payload.sketch_name
    if not sketch_dir.exists():
        sketch_dir.mkdir(parents=True, exist_ok=True)

    new_lines: list[str] = []
    for p in payload.prompts:
        obj_csv = ",".join(p.objects)
        new_lines.append(f"{p.text}\t{obj_csv}")

    new_text = "\n".join(new_lines)
    decomp_path = sketch_dir / f"{payload.sketch_name}_decomp.txt"
    decomp_path.write_text(new_text + "\n", encoding="utf-8")

    return {
        "status": "ok",
        "decomp_text": new_text,
        "prompts": _parse_decomp(new_text),
    }

class SegmentRunRequest(BaseModel):
    folder_id: str
    image_name: str
    text_prompt: str

class SegmentAcceptRequest(BaseModel):
    sketch_name: str
    folder_id: str
    image_name: Optional[str] = None
    prompt_id: Optional[str] = None
    prompt_label: str = "Segmentation"

@router.post("/api/segment/run")
async def run_segment(payload: SegmentRunRequest):
    try:
        sem_path, bbox_path, output = await run_in_threadpool(
            _run_segment_on_processed,
            payload.folder_id,
            payload.image_name,
            payload.text_prompt,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {exc}") from exc

    sem_text = sem_path.read_text(encoding="utf-8").strip()
    bbox_text = bbox_path.read_text(encoding="utf-8").strip()
    semantic = _parse_semantic(sem_text)
    bbox_data = _parse_bbox_text(bbox_text)

    preview_filename = f"{payload.folder_id}_gdino_sam_output.jpg"
    preview_path = (OMNISCRIBBLE_PROCESSED_DIR / payload.folder_id / preview_filename)
    preview_url = None
    if preview_path.exists():
        cache_bust = int(preview_path.stat().st_mtime)
        preview_url = f"/omniscribble_processed/{payload.folder_id}/{preview_filename}?v={cache_bust}"

    return {
        "status": "ok",
        "folder_id": payload.folder_id,
        "image_name": payload.image_name,
        "semantic": semantic,
        "bbox_data": bbox_data,
        "semantic_text": sem_text,
        "bbox_text": bbox_text,
        "preview_url": preview_url,
        "output": output,
    }

@router.post("/api/segment/accept")
async def accept_segment(payload: SegmentAcceptRequest):
    if not VALID_SKETCH.match(payload.sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")
    if not VALID_SKETCH.match(payload.folder_id):
        raise HTTPException(status_code=400, detail="Invalid folder_id")

    processed_dir = OMNISCRIBBLE_PROCESSED_DIR / payload.folder_id
    if not processed_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Processed folder not found: {payload.folder_id}")

    image_stem = (Path(payload.image_name).stem if payload.image_name else payload.sketch_name)
    if not VALID_SKETCH.match(image_stem):
        raise HTTPException(status_code=400, detail="Invalid image_name")

    sem_path = processed_dir / f"{image_stem}_semantic.txt"
    bbox_path = processed_dir / f"{image_stem}_bbox.txt"
    if not sem_path.exists() or not bbox_path.exists():
        raise HTTPException(status_code=404, detail="Run segmentation first to generate semantic.txt and bbox.txt")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / payload.sketch_name
    sketch_dir.mkdir(parents=True, exist_ok=True)

    sem_text = sem_path.read_text(encoding="utf-8").strip()
    bbox_text = bbox_path.read_text(encoding="utf-8").strip()
    (sketch_dir / f"{payload.sketch_name}_semantic.txt").write_text(sem_text + "\n", encoding="utf-8")
    (sketch_dir / f"{payload.sketch_name}_bbox.txt").write_text(bbox_text + "\n", encoding="utf-8")

    semantic = _parse_semantic(sem_text)
    bbox_data = _parse_bbox_text(bbox_text)
    return {
        "status": "ok",
        "prompt_id": "default",
        "variants": [],
        "semantic": semantic,
        "bbox_data": bbox_data,
        "semantic_text": sem_text,
        "bbox_text": bbox_text,
    }

class SaveSemanticRequest(BaseModel):
    sketch_name: str
    prompt_id:   str
    semantic:    dict[str, list[int]]

@router.post("/api/save_semantic")
async def save_semantic(payload: SaveSemanticRequest):
    if not VALID_SKETCH.match(payload.sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")
    if payload.prompt_id != "__legacy__" and not VALID_PROMPT_ID.match(payload.prompt_id):
        raise HTTPException(status_code=400, detail="Invalid prompt_id")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / payload.sketch_name
    svg_path   = sketch_dir / f"{payload.sketch_name}.svg"
    
    sem_out = sketch_dir / f"{payload.sketch_name}_semantic.txt"
    bbox_out = sketch_dir / f"{payload.sketch_name}_bbox.txt"

    if not svg_path.exists():
        raise HTTPException(status_code=404, detail="SVG not found")

    sem_out.parent.mkdir(parents=True, exist_ok=True)

    lines = [f"{name}\t{','.join(str(i) for i in ids)}"
             for name, ids in payload.semantic.items() if ids]
    sem_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    svg_text  = svg_path.read_text(encoding="utf-8", errors="replace")
    bbox_data = _recompute_bbox(svg_text, payload.semantic)
    bbox_lines = [f"{name}\t[{','.join(str(v) for v in vals)}]"
                  for name, vals in bbox_data.items()]
    bbox_out.write_text("\n".join(bbox_lines) + "\n", encoding="utf-8")

    return {
        "status":    "ok",
        "prompt_id": payload.prompt_id,
        "semantic":  payload.semantic,
        "bbox_data": bbox_data,
        "bbox_text": "\n".join(bbox_lines),
    }

class SaveTrajRequest(BaseModel):
    sketch_name: str
    prompt_id:   str
    trajectories: dict[str, list[dict]] = Field(default=None)
    traj_data:   str = Field(default=None)

@router.post("/api/save_traj")
async def save_traj(payload: SaveTrajRequest):
    if not VALID_SKETCH.match(payload.sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")
    if payload.prompt_id != "__legacy__" and not VALID_PROMPT_ID.match(payload.prompt_id):
        raise HTTPException(status_code=400, detail="Invalid prompt_id")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / payload.sketch_name

    traj_out = sketch_dir / f"{payload.sketch_name}_traj.txt"
    traj_out.parent.mkdir(parents=True, exist_ok=True)
    
    if payload.traj_data is not None:
        traj_out.write_text(payload.traj_data.strip() + "\n", encoding="utf-8")
        return {"status": "ok", "prompt_id": payload.prompt_id, "trajectories": _parse_traj(payload.traj_data)}
    else:
        lines = []
        for obj_name, frames in payload.trajectories.items():
            frames_sorted = sorted(frames, key=lambda f: f.get("frame", 0))
            pts = ",".join([
                f"[{f.get('x', f.get('cx', 0) - f.get('w', 0) / 2):.2f},"
                f"{f.get('y', f.get('cy', 0) - f.get('h', 0) / 2):.2f},"
                f"{f.get('w', 0):.2f},{f.get('h', 0):.2f}]"
                for f in frames_sorted
            ])
            lines.append(f"{obj_name}\t{pts}")
            
        traj_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"status": "ok"}

@router.post("/api/gen_traj")
async def gen_traj(
    sketch_name: str = Form(...),
    prompt_id:   str = Form(""),
    animation_instruction: str = Form(""),
    fallback_prompt_id: str = Form(""),
):
    if not VALID_SKETCH.match(sketch_name):
        raise HTTPException(400, "Invalid sketch_name")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / sketch_name

    if prompt_id and prompt_id not in {"__new__", "default", "__legacy__"} and not VALID_PROMPT_ID.match(prompt_id):
        raise HTTPException(400, "Invalid prompt_id")
    prompt_id = "default"

    print(f"\n[🚀 BẮT ĐẦU] gen_traj | sketch={sketch_name} | prompt_id={prompt_id}")

    vdir = sketch_dir

    png_path = sketch_dir / f"{sketch_name}.png"
        
    def find_fallback_file(root_dir, filename_variant, filename_root):
        p = root_dir / filename_variant
        if p.exists():
            return p
        p = root_dir / filename_root
        if p.exists():
            return p
        return None

    bbox_path = find_fallback_file(sketch_dir, f"{sketch_name}_bbox.txt", "bbox.txt")
    sem_path = find_fallback_file(sketch_dir, f"{sketch_name}_semantic.txt", "semantic.txt")

    if not png_path.exists():
        raise HTTPException(404, f"PNG not found at {png_path} — run SVG→PNG first")
    if not bbox_path:
        raise HTTPException(404, f"bbox.txt not found in any variant or root directory — run segmentation first")
        
    vdir.mkdir(parents=True, exist_ok=True)

    bbox_text = bbox_path.read_text(encoding="utf-8")
    bbox_dict = _parse_bbox_text(bbox_text)
    
    bbox_str_lines = []
    for obj_name, box in bbox_dict.items():
        bbox_str_lines.append(f"{obj_name}: [{box[0]},{box[1]},{box[2]},{box[3]}]")
    bbox_str_formatted = "\n".join(bbox_str_lines)

    system_prompt = get_instruction("traj")
    if not system_prompt:
        system_prompt = TRAJ_SYSTEM
        print("[WARNING] Không tìm thấy traj_instruction.txt, đang dùng TRAJ_SYSTEM fallback.")

    instruction = animation_instruction.strip()
    if not instruction:
        decomp_path = vdir / f"{sketch_name}_decomp.txt"
        if not decomp_path.exists():
            decomp_path = sketch_dir / f"{sketch_name}_decomp.txt"
            
        if decomp_path.exists():
            instruction = decomp_path.read_text(encoding="utf-8").split("\n")[0]
        else:
            instruction = "Animate the objects naturally."

    user_text = (
        f"Input:\n"
        f"sketch: \"{sketch_name}.png\"\n"
        f"instruction: {instruction}\n"
        f"objects with bounding boxes:\n"
        f"{bbox_str_formatted}\n"
        f"Output:\n"
    )
    print("\n" + "="*60)
    print("🚀 [MESSAGE GỬI CHO GEMINI]")
    print("--- SYSTEM PROMPT ---")
    print(system_prompt)
    print("\n--- USER PROMPT ---")
    print(user_text)
    print("="*60 + "\n")

    print(f"[DEBUG] Đã build xong prompt. Gửi cho Gemini...")

    try:
        raw_output = await run_in_threadpool(
            _run_gemini,
            str(png_path),
            user_text,
            system_prompt,
            16384,
        )
        print(f"[DEBUG] Gemini OK. Output length: {len(raw_output)} chars.")
        print("\n" + "="*60)
        print("🤖 [CÂU TRẢ LỜI CỦA GEMINI]")
        print(raw_output)
        print("="*60 + "\n")
    except Exception as exc:
        print(f"\n[❌ CRASH GEMINI] Lỗi: {exc}")
        raise HTTPException(500, f"Gemini inference failed: {exc}") from exc

    motion_plan = {}
    
    if "motion plan:" in raw_output.lower():
        plan_text = re.split(r"motion plan:\s*", raw_output, flags=re.IGNORECASE)[-1]
    else:
        plan_text = raw_output
        
    matches = re.findall(r'([a-zA-Z0-9_-]+)\s*:\s*(\[\[.*?\]\])', plan_text, flags=re.DOTALL)
    
    for obj_name, array_str in matches:
        obj_name = obj_name.strip()
        clean_array_str = array_str.replace('\n', '').replace(' ', '')
        
        try:
            boxes = json.loads(clean_array_str)
            if isinstance(boxes, list) and len(boxes) > 0:
                motion_plan[obj_name] = boxes[:20]
        except Exception as e:
            print(f"[WARNING] Không thể parse mảng của {obj_name}. Lỗi: {e}")
            continue

    if not motion_plan:
        print("[WARNING] Không parse được motion plan, fallback về BBox gốc (đứng yên).")
        for name, vals in bbox_dict.items():
            motion_plan[name] = [vals for _ in range(20)]

    traj_lines = []
    for obj, frames in motion_plan.items():
        frames_str = ",".join([f"[{f[0]},{f[1]},{f[2]},{f[3]}]" for f in frames])
        traj_lines.append(f"{obj}\t{frames_str}")
        
    traj_txt = "\n".join(traj_lines)
    
    vdir.mkdir(parents=True, exist_ok=True)
    traj_out = vdir / f"{sketch_name}_traj.txt"
    traj_out.write_text(traj_txt + "\n", encoding="utf-8")
    print(f"[DEBUG] Đã ghi file Trajectory -> {traj_out}")

    trajectories: dict[str, list[dict]] = {}
    for name, frames in motion_plan.items():
        trajectories[name] = [
            {
                "frame": i,
                "cx": f[0] + f[2] / 2,
                "cy": f[1] + f[3] / 2,
                "w":  f[2], 
                "h":  f[3],
                "x":  f[0],
                "y":  f[1],
            }
            for i, f in enumerate(frames)
        ]

    total_frames = max((len(v) for v in trajectories.values()), default=20)
    print(f"[✅ THÀNH CÔNG] Đã gen Trajectory. Objects: {list(trajectories.keys())}")

    variants = []

    return {
        "status":       "ok",
        "prompt_id":    prompt_id,
        "traj_txt":     traj_txt,
        "raw_output":   raw_output,
        "trajectories": trajectories,
        "total_frames": total_frames,
        "variants":     variants,
    }


@router.post("/api/upload_folder")
async def upload_folder(files: List[UploadFile] = File(...), prompt: str = Form("")):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    file_map = {f.filename: f for f in files if f.filename}
    sketch_name = next(
        (n[:-4] for n in file_map if n.endswith(".svg") and not n.endswith("_color.svg")),
        None)
    if not sketch_name:
        raise HTTPException(status_code=400, detail="No SVG file found")
    if f"{sketch_name}.svg" not in file_map:
        raise HTTPException(status_code=400, detail=f"Missing: {sketch_name}.svg")
    if f"{sketch_name}.png" not in file_map:
        raise HTTPException(status_code=400, detail=f"Missing: {sketch_name}.png")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / sketch_name
    sketch_dir.mkdir(parents=True, exist_ok=True)

    async def _save(fname: str) -> str:
        content = await file_map[fname].read()
        dest = sketch_dir / fname
        dest.write_bytes(content)
        return str(dest)

    svg_path = await _save(f"{sketch_name}.svg")
    png_path = await _save(f"{sketch_name}.png")
    for suf in ["_bbox.txt", "_semantic.txt", "_traj.txt", "_decomp.txt"]:
        if f"{sketch_name}{suf}" in file_map:
            await _save(f"{sketch_name}{suf}")

    svg_text = Path(svg_path).read_text(encoding="utf-8", errors="replace")
    cW, cH, strokes = _parse_svg(svg_text)

    return {
        "status":      "success",
        "sketch_name": sketch_name,
        "variants":    [],
        "parsed_data": {
            "canvasW": cW, "canvasH": cH, "totalFrames": 20,
            "strokes": strokes, "objects": [], "assignments": {},
            "trajectories": {}, "prompts": [],
            "urls": {
                "svg": f"/omniscribble_processed/{sketch_name}/{sketch_name}.svg",
                "png": f"/omniscribble_processed/{sketch_name}/{sketch_name}.png",
                "bbox": None,
            },
        },
    }
