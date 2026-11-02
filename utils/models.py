from __future__ import annotations

import sys
import os
import shutil
import subprocess
from pathlib import Path
from config import CLIPASSO_RUN, CLIPASSO_DIR, STROKE_ASSIGN, GSA_DIR, GDINO_CONFIG, GDINO_CHECKPOINT, SAM_CHECKPOINT, OMNISCRIBBLE_PROCESSED_DIR

def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False

def _run_clipasso(image_path: str, output_dir: str, sketch_name: str, num_strokes: int = 16) -> str:
    if not CLIPASSO_RUN.exists():
        raise FileNotFoundError(f"CLIPasso not found at {CLIPASSO_RUN}")

    src_image = Path(image_path)
    if not src_image.exists():
        raise FileNotFoundError(f"Input image not found: {src_image}")

    target_images_dir = CLIPASSO_DIR / "target_images"
    target_images_dir.mkdir(parents=True, exist_ok=True)
    target_image = target_images_dir / src_image.name
    shutil.copy2(src_image, target_image)

    cmd = [
        sys.executable, str(CLIPASSO_RUN),
        "--target_file", target_image.name, 
        "--num_strokes", str(max(1, int(num_strokes))),
        "--num_sketches", "1",
        "--num_iter", "500",
        "--fix_scale", "0",
        "--mask_object", "0",
    ]

    if not _cuda_available():
        cmd.append("--cpu")

    print(f"\n[DEBUG] Đang chạy lệnh: {' '.join(cmd)}\n")

    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800,
                       cwd=str(CLIPASSO_DIR))
                       
    if r.returncode != 0:
        err = (r.stderr or "")[-2000:]
        out = (r.stdout or "")[-1000:]
        print(f"\n[CRASH STDOUT]:\n{out}")
        print(f"\n[CRASH STDERR]:\n{err}")
        raise RuntimeError(f"CLIPasso Crash: {err}")

    clipasso_result_dir = CLIPASSO_DIR / "output_sketches" / target_image.stem
    candidates = sorted(clipasso_result_dir.glob("*_best.svg"))
    if not candidates:
        candidates = sorted(clipasso_result_dir.glob("**/*_best.svg"))
        
    if not candidates:
        raise FileNotFoundError(f"Chạy CLIPasso thành công nhưng không tìm thấy file *_best.svg nào trong folder: {clipasso_result_dir}")
        
    return str(candidates[0])


def _run_stroke_assignment(
    out_dir: str,
    image_path: str,
    text_prompt: str,
) -> tuple[str, str]:
    if not STROKE_ASSIGN.exists():
        raise FileNotFoundError(f"stroke_assignment.py not found at {STROKE_ASSIGN}")

    sketch_name = Path(image_path).stem
    cmd = [
        sys.executable, str(STROKE_ASSIGN),
        "--sketch_img",          Path(image_path).name,
        "--sketch_dir",          out_dir,
        "--text_prompt",         text_prompt,
        "--config",              str(GDINO_CONFIG),
        "--grounded_checkpoint", str(GDINO_CHECKPOINT),
        "--sam_version",         "vit_h",
        "--sam_checkpoint",      str(SAM_CHECKPOINT),
        "--device",              "cuda" if _cuda_available() else "cpu",
    ]
    
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"
    
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                       cwd=str(GSA_DIR), env=env)
    if r.returncode != 0:
        err_msg = r.stderr[-2000:] if r.stderr else r.stdout[-2000:] if r.stdout else "stroke_assignment.py failed"
        raise RuntimeError(err_msg)

    produced_dir = OMNISCRIBBLE_PROCESSED_DIR / sketch_name
    produced_sem  = produced_dir / f"{sketch_name}_semantic.txt"
    produced_bbox = produced_dir / f"{sketch_name}_bbox.txt"

    if not produced_sem.exists() or not produced_bbox.exists():
        produced_sem  = Path(out_dir) / f"{sketch_name}_semantic.txt"
        produced_bbox = Path(out_dir) / f"{sketch_name}_bbox.txt"

    if not produced_sem.exists() or not produced_bbox.exists():
        tail = ((r.stdout or "") + "\n" + (r.stderr or ""))[-2000:]
        raise FileNotFoundError(
            f"stroke_assignment outputs not found for {sketch_name}. Details: {tail}"
        )

    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    sem_path = out_dir_p / f"{sketch_name}_semantic.txt"
    bbox_path = out_dir_p / f"{sketch_name}_bbox.txt"
    shutil.copy2(produced_sem, sem_path)
    shutil.copy2(produced_bbox, bbox_path)

    return str(bbox_path), str(sem_path)


def _run_segment_on_processed(folder_id: str, image_name: str, text_prompt: str) -> tuple[Path, Path, str]:
    from config import VALID_SKETCH
    if not VALID_SKETCH.match(folder_id):
        raise ValueError("Invalid folder_id")
    if not text_prompt.strip():
        raise ValueError("text_prompt is required")

    image_file = Path(image_name).name
    image_stem, image_ext = image_file.rsplit(".", 1) if "." in image_file else (image_file, "")
    if not VALID_SKETCH.match(image_stem):
        raise ValueError("Invalid image_name")
    if image_ext and image_ext.lower() not in {"png", "jpg", "jpeg", "webp"}:
        raise ValueError("Unsupported image extension")

    processed_dir = OMNISCRIBBLE_PROCESSED_DIR / folder_id
    if not processed_dir.is_dir():
        raise FileNotFoundError(f"Processed folder not found: {folder_id}")
    image_path = processed_dir / image_file
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_file}")
    if not STROKE_ASSIGN.exists():
        raise FileNotFoundError(f"stroke_assignment.py not found at {STROKE_ASSIGN}")

    cmd = [
        sys.executable,
        str(STROKE_ASSIGN),
        "--config", str(GDINO_CONFIG),
        "--grounded_checkpoint", str(GDINO_CHECKPOINT),
        "--sam_checkpoint", str(SAM_CHECKPOINT),
        "--sketch_dir", str(processed_dir),
        "--sketch_img", image_file,
        "--text_prompt", text_prompt,
        "--box_threshold", "0.2",
        "--text_threshold", "0.2",
        "--iou_w", "1.0",
        "--device", "cuda" if _cuda_available() else "cpu",
    ]

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"

    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=str(GSA_DIR), env=env)
    if r.returncode != 0:
        err_msg = r.stderr[-2000:] if r.stderr else r.stdout[-2000:] if r.stdout else "stroke_assignment.py failed"
        raise RuntimeError(err_msg)
    sem_path = processed_dir / f"{image_stem}_semantic.txt"
    bbox_path = processed_dir / f"{image_stem}_bbox.txt"
    if not sem_path.exists() or not bbox_path.exists():
        raise RuntimeError("stroke_assignment.py did not produce semantic.txt and bbox.txt")

    return sem_path, bbox_path, r.stdout.strip()
