import json
import shutil
import time
import traceback
import subprocess
import sys
from pathlib import Path
from fastapi import APIRouter, HTTPException, Form
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from typing import Optional

from config import VALID_SKETCH, OMNISCRIBBLE_PROCESSED_DIR, BASE_DIR, OUTPUT_DIR
from utils.parsers import infer_frame_num
from svg2gif import render_animation

router = APIRouter()

active_jobs = {}

@router.post("/api/preview_traj")
async def api_preview_traj(
    sketch_name: str = Form(...),
    prompt_id:   str = Form(...),
):
    if not VALID_SKETCH.match(sketch_name):
        raise HTTPException(400, "Invalid sketch_name")
    if not caption.strip():
        raise HTTPException(400, "caption is required")
    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / sketch_name
    base_url_path = "/omniscribble_processed"

    vdir = sketch_dir

    for suffix in [".svg", "_color.svg"]:
        src = sketch_dir / f"{sketch_name}{suffix}"
        dst = vdir / f"{sketch_name}{suffix}"
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
            
    sem_dst = vdir / f"{sketch_name}_semantic.txt"
    if not sem_dst.exists():
        sem_plain = sketch_dir / "semantic.txt"
        if sem_plain.exists():
            shutil.copy2(sem_plain, sem_dst)

    try:
        gif_path = await run_in_threadpool(render_animation, str(vdir), sketch_name, 20)
        rel_path = Path(gif_path).resolve().relative_to(sketch_dir.parent.resolve())
        url = f"{base_url_path}/{rel_path.as_posix()}"
        return {"status": "ok", "url": url}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Preview generation failed: {str(e)}")

@router.post("/api/animate")
async def api_animate(
    sketch_name: str = Form(...),
    caption: str = Form(...),
    num_iter: int = Form(500),
    num_frames: int = Form(20),
    prompt_id: str = Form(""),
    decomp_data: Optional[str] = Form(None),
    semantic_data: Optional[str] = Form(None),
    bbox_data: Optional[str] = Form(None),
    traj_data: Optional[str] = Form(None),
):
    if not VALID_SKETCH.match(sketch_name):
        raise HTTPException(400, "Invalid sketch_name")


    if not 1 <= num_iter <= 10000:
        raise HTTPException(400, "num_iter must be between 1 and 10000")
    if not 1 <= num_frames <= 200:
        raise HTTPException(400, "num_frames must be between 1 and 200")

    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / sketch_name
    if not sketch_dir.is_dir():
        raise HTTPException(404, "Sketch directory not found")
    required_source = sketch_dir / f"{sketch_name}.svg"
    if not required_source.exists():
        raise HTTPException(404, "Selected sketch SVG not found")

    stage_files = {
        f"{sketch_name}_decomp.txt": decomp_data,
        f"{sketch_name}_semantic.txt": semantic_data,
        f"{sketch_name}_bbox.txt": bbox_data,
        f"{sketch_name}_traj.txt": traj_data,
    }
    for filename, content in stage_files.items():
        if content is not None:
            if not content.strip():
                raise HTTPException(400, f"Current stage result is empty: {filename}")
            (sketch_dir / filename).write_text(content.strip() + "\n", encoding="utf-8")

    for suffix in ("_decomp.txt", "_semantic.txt", "_bbox.txt", "_traj.txt"):
        if not (sketch_dir / f"{sketch_name}{suffix}").exists():
            raise HTTPException(400, f"Missing Stage 2-4 result: {sketch_name}{suffix}")

    script_path = BASE_DIR / "animate_omniscribble.py"
    job_id = f"job_{sketch_name}_{int(time.time())}"
    job_dir = OUTPUT_DIR / sketch_name
    job_dir.mkdir(parents=True, exist_ok=True)
    progress_path = job_dir / f"{job_id}_progress.json"
    
    cmd = [
        sys.executable,
        str(script_path),
        "--input_dir", str(OMNISCRIBBLE_PROCESSED_DIR),
        "--output_dir", str(OUTPUT_DIR),
        "--sketch", sketch_name,
        "--caption", caption,
        "--num_iter", str(num_iter),
        "--mu_0", "0.02",
        "--alpha", "0.7",
        "--ema_beta", "0.95",
        "--bern_degree", "6",
        "--residual_weight", "0.1",
        "--n_fourier_freqs", "2",
        "--seed", "130",
        "--num_frames", str(num_frames),
        "--progress_file", str(progress_path),
    ]
    
    print(f"[DEBUG] Starting animate process [Job: {job_id}]: {' '.join(cmd)}")
    process = subprocess.Popen(cmd, cwd=str(BASE_DIR))
    
    active_jobs[job_id] = {
        "type": "real",
        "process": process,
        "start_time": time.time(),
        "sketch_name": sketch_name,
        "progress_path": progress_path,
        "num_iter": num_iter,
    }
    
    return {"status": "ok", "job_id": job_id}

@router.get("/api/animate_progress")
def api_animate_progress(job_id: str):
    parts = job_id.split('_')
    sketch_name = "_".join(parts[1:-1]) if len(parts) > 2 else (parts[1] if len(parts) > 1 else "unknown")
    
    try:
        start_time = int(parts[-1])
    except ValueError:
        start_time = int(time.time())

    elapsed = time.time() - start_time

    if job_id not in active_jobs:
        try:
            target_gif_path = OUTPUT_DIR / sketch_name / "HQ_gif.gif"
            if target_gif_path.exists() and target_gif_path.stat().st_mtime > start_time:
                gif_url = f"/output/{sketch_name}/HQ_gif.gif?t={int(time.time())}"
                return {"progress": 100, "status": "Done!", "done": True, "gif_url": gif_url}
        except Exception:
            pass
        
        simulated_progress = int((elapsed / 600.0) * 90) + 10
        current_progress = min(95, simulated_progress)
        return {
            "progress": current_progress, 
            "status": f"Rendering animation... {current_progress}%", 
            "done": False
        }
        
    job_data = active_jobs[job_id]
    process = job_data["process"]
    retcode = process.poll()

    progress_path = job_data.get("progress_path")
    reported_progress = None
    if progress_path and progress_path.exists():
        try:
            reported_progress = json.loads(progress_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            reported_progress = None

    if retcode is None:
        current_progress = int((reported_progress or {}).get("progress", 0))
        current_progress = max(1, min(99, current_progress))
        return {
            "progress": current_progress, 
            "status": (reported_progress or {}).get("status", f"Rendering animation... {current_progress}%"),
            "done": False
        }
    elif retcode == 0:
        del active_jobs[job_id]
        gif_path = OUTPUT_DIR / sketch_name / "HQ_gif.gif"
        if not gif_path.exists():
            return {"progress": 100, "error": "Render completed but HQ_gif.gif was not created.", "done": True}
        gif_url = f"/output/{sketch_name}/HQ_gif.gif?t={int(time.time())}"
        return {"progress": 100, "status": "Done!", "done": True, "gif_url": gif_url}
    else:
        del active_jobs[job_id]
        return {"progress": 100, "error": f"Render process failed (exit code {retcode}).", "done": True}

class GenerateAnimationRequest(BaseModel):
    sketch_name:   str = Field(..., min_length=1)
    prompt_id:     str = Field(..., min_length=1)
    semantic_data: str
    traj_data:     str
    frame_num:     Optional[int] = Field(default=None, ge=1)

@router.post("/api/generate_animation")
async def generate_animation(payload: GenerateAnimationRequest):
    if not VALID_SKETCH.match(payload.sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")
    sketch_dir = OMNISCRIBBLE_PROCESSED_DIR / payload.sketch_name
    if not sketch_dir.is_dir():
        raise HTTPException(status_code=404, detail="Sketch dir not found")

    (sketch_dir / f"{payload.sketch_name}_semantic.txt").write_text(payload.semantic_data.strip() + "\n", encoding="utf-8")
    (sketch_dir / f"{payload.sketch_name}_traj.txt").write_text(payload.traj_data.strip() + "\n", encoding="utf-8")

    frame_num = payload.frame_num or infer_frame_num(payload.traj_data)
    try:
        gif_path = await run_in_threadpool(
            render_animation, str(sketch_dir), payload.sketch_name, frame_num)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Animation failed: {exc}") from exc

    gif_rel = Path(gif_path).resolve().relative_to(BASE_DIR.resolve())
    gif_url = "/" + str(gif_rel).replace("\\", "/")

    return {"status": "ok", "sketch_name": payload.sketch_name,
            "prompt_id": payload.prompt_id,
            "frame_num": frame_num, "gif_url": gif_url}
