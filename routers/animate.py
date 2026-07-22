from __future__ import annotations

import shutil
import time
import traceback
import subprocess
import sys
from pathlib import Path
from fastapi import APIRouter, HTTPException, Form
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from config import VALID_SKETCH, MOSKETCH_PROCESSED_DIR, BASE_DIR, OUTPUT_DIR
from utils.files import _find_auto_file
from utils.parsers import infer_frame_num
from view_plan import render_animation

router = APIRouter()

active_jobs = {}

@router.post("/api/preview_traj")
async def api_preview_traj(
    sketch_name: str = Form(...),
    prompt_id:   str = Form(...),
):
    if not VALID_SKETCH.match(sketch_name):
        raise HTTPException(400, "Invalid sketch_name")
    sketch_dir = MOSKETCH_PROCESSED_DIR / sketch_name
    base_url_path = "/mosketch_processed"

    vdir = sketch_dir
    auto_dir = sketch_dir / "auto"
    
    traj_auto = auto_dir / f"{sketch_name}_traj.txt"
    traj_dst = vdir / f"{sketch_name}_traj.txt"
    if traj_auto.exists():
        shutil.copy2(traj_auto, traj_dst)

    for suffix in [".svg", "_color.svg"]:
        src = sketch_dir / f"{sketch_name}{suffix}"
        dst = vdir / f"{sketch_name}{suffix}"
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
            
    sem_dst = vdir / f"{sketch_name}_semantic.txt"
    sem_auto = auto_dir / f"{sketch_name}_semantic.txt"
    
    if sem_auto.exists():
        shutil.copy2(sem_auto, sem_dst)
    elif not sem_dst.exists():
        if (sketch_dir / f"{sketch_name}_semantic.txt").exists():
            shutil.copy2(sketch_dir / f"{sketch_name}_semantic.txt", sem_dst)
        elif (sketch_dir / "semantic.txt").exists():
            shutil.copy2(sketch_dir / "semantic.txt", sem_dst)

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
    num_iter: int = Form(200),
    prompt_id: str = Form(""),
    mu_0: float = Form(0.02),
    alpha: float = Form(0.7),
    ema_beta: float = Form(0.95),
    bern_degree: int = Form(6),
    residual_weight: float = Form(0.1),
    n_fourier_freqs: int = Form(2),
):
    if not VALID_SKETCH.match(sketch_name):
        raise HTTPException(400, "Invalid sketch_name")

    if prompt_id == "auto":
        sketch_dir = MOSKETCH_PROCESSED_DIR / sketch_name
        auto_dir = sketch_dir / "auto"
        if auto_dir.is_dir():
            sem_src = _find_auto_file(sketch_dir, f"{sketch_name}_semantic")
            traj_src = _find_auto_file(sketch_dir, f"{sketch_name}_traj")
            if sem_src and traj_src:
                shutil.copy2(sem_src, sketch_dir / f"{sketch_name}_semantic.txt")
                shutil.copy2(traj_src, sketch_dir / f"{sketch_name}_traj.txt")
    
    target_gif_path = OUTPUT_DIR / sketch_name / "HQ_gif2.gif"
    
    if target_gif_path.exists():
        job_id = f"fakejob_{sketch_name}_{int(time.time())}"
        active_jobs[job_id] = {
            "type": "fake",
            "start_time": time.time()
        }
        print(f"[DEBUG] Found existing animation for {sketch_name}. Starting 1-min simulation.")
        return {"status": "ok", "job_id": job_id}

    script_path = BASE_DIR / "MoSketch" / "animate_mosketch.py"
    job_id = f"job_{sketch_name}_{int(time.time())}"
    
    cmd = [
        sys.executable,
        str(script_path),
        "--sketch", sketch_name,
        "--caption", caption,
        "--num_iter", str(num_iter),
        "--mu_0", str(mu_0),
        "--alpha", str(alpha),
        "--ema_beta", str(ema_beta),
        "--bern_degree", str(bern_degree),
        "--residual_weight", str(residual_weight),
        "--n_fourier_freqs", str(n_fourier_freqs),
        "--seed", "130",
        "--num_frames", "20"
    ]
    
    print(f"[DEBUG] Starting animate process [Job: {job_id}]: {' '.join(cmd)}")
    process = subprocess.Popen(cmd, cwd=str(BASE_DIR))
    
    active_jobs[job_id] = {
        "type": "real",
        "process": process,
        "start_time": time.time()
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

    if job_id.startswith("fakejob_"):
        if elapsed < 60:
            current_progress = int((elapsed / 60.0) * 100)
            return {"progress": current_progress, "status": "", "done": False}
        else:
            if job_id in active_jobs:
                del active_jobs[job_id]
            gif_url = f"/output/{sketch_name}/HQ_gif2.gif?t={int(time.time())}"
            return {"progress": 100, "status": "Done!", "done": True, "gif_url": gif_url}

    if job_id not in active_jobs:
        try:
            target_gif_path = OUTPUT_DIR / sketch_name / "HQ_gif2.gif"
            if target_gif_path.exists() and target_gif_path.stat().st_mtime > start_time:
                gif_url = f"/output/{sketch_name}/HQ_gif2.gif?t={int(time.time())}"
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

    if retcode is None:
        simulated_progress = int((elapsed / 600.0) * 90) + 10
        current_progress = min(95, simulated_progress)
        return {
            "progress": current_progress, 
            "status": f"Rendering animation... {current_progress}%", 
            "done": False
        }
    elif retcode == 0:
        del active_jobs[job_id]
        gif_url = f"/output/{sketch_name}/HQ_gif2.gif?t={int(time.time())}"
        return {"progress": 100, "status": "Done!", "done": True, "gif_url": gif_url}
    else:
        del active_jobs[job_id]
        return {"progress": 100, "error": f"Render process failed (exit code {retcode}).", "done": True}

class GenerateAnimationRequest(BaseModel):
    sketch_name:   str = Field(..., min_length=1)
    prompt_id:     str = Field(..., min_length=1)
    semantic_data: str
    traj_data:     str
    frame_num:     int | None = Field(default=None, ge=1)

@router.post("/api/generate_animation")
async def generate_animation(payload: GenerateAnimationRequest):
    if not VALID_SKETCH.match(payload.sketch_name):
        raise HTTPException(status_code=400, detail="Invalid sketch_name")
    sketch_dir = MOSKETCH_PROCESSED_DIR / payload.sketch_name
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
