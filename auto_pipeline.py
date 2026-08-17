from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import subprocess
from pathlib import Path
import cairosvg

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from utils.llm import _run_gemini, get_instruction, parse_traj_output, traj_to_txt
from utils.files import _svg_to_png
from utils.parsers import _parse_bbox_text
from utils import parse_vlm_output_with_grid, save_bbox_to_txt

def read_svg(svg_path: str | Path):
    """
    Parse SVG paths with format:
    <path d="M x0 y0 C x1 y1 x2 y2 x3 y3" .../>
    Returns array of shape (N, 8): [x0,y0, x1,y1, x2,y2, x3,y3] per stroke.
    Borrowed from stroke_assignment.py to avoid GroundingDINO import errors.
    """
    import numpy as np
    points_xy = []
    with open(svg_path, 'r', encoding='utf-8') as f:
        content = f.read()

    path_pattern = re.compile(r'<path\s+d="([^"]+)"', re.IGNORECASE)
    matches = path_pattern.findall(content)

    for d in matches:
        numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', d)
        numbers = [float(n) for n in numbers]

        if len(numbers) >= 8:
            point_xy = numbers[:8]
        elif len(numbers) >= 4:
            x0, y0, x1, y1 = numbers[:4]
            point_xy = [x0, y0, x1, y1, x1, y1, x1, y1]
        else:
            continue

        points_xy.append(np.expand_dims(np.array(point_xy), axis=0))

    if not points_xy:
        raise ValueError(f"No valid paths found in {svg_path}")

    return np.concatenate(points_xy, axis=0)

def assign_strokes_to_bboxes(stroke_points, bboxes):
    """
    Assign SVG strokes to bounding boxes using containment checks
    and a nearest centroid fallback. This matches the fallback logic in stroke_assignment.py
    but does not rely on SAM masks.
    """
    seg_stroke_dict = {name: [] for name in bboxes}
    
    bbox_areas = {name: (w * h) for name, (x, y, w, h) in bboxes.items()}
    sorted_names = sorted(bboxes.keys(), key=lambda n: bbox_areas[n])
    
    for i in range(stroke_points.shape[0]):
        x0, y0 = stroke_points[i][0], stroke_points[i][1]
        x3, y3 = stroke_points[i][6], stroke_points[i][7]
        cx = (stroke_points[i][0] + stroke_points[i][2] + stroke_points[i][4] + stroke_points[i][6]) / 4
        cy = (stroke_points[i][1] + stroke_points[i][3] + stroke_points[i][5] + stroke_points[i][7]) / 4
        
        assigned = None
        
        for name in sorted_names:
            bx, by, bw, bh = bboxes[name]
            
            if (bx <= cx <= bx + bw) and (by <= cy <= by + bh):
                assigned = name
                break
            if (bx <= x0 / 4 <= bx + bw) and (by <= y0 / 4 <= by + bh):
                assigned = name
                break
            if (bx <= x3 / 4 <= bx + bw) and (by <= y3 / 4 <= by + bh):
                assigned = name
                break
                
        if assigned is None:
            min_dist = float('inf')
            for name in sorted_names:
                bx, by, bw, bh = bboxes[name]
                cx_bbox = bx + bw / 2
                cy_bbox = by + bh / 2
                dist = math.sqrt((cx - cx_bbox) ** 2 + (cy - cy_bbox) ** 2)
                if dist < min_dist:
                    min_dist = dist
                    assigned = name
                    
        if assigned is not None:
            seg_stroke_dict[assigned].append(i)
            
    return seg_stroke_dict

def get_llm_response(step_num: int, sketch_name: str, use_mock: bool, image_path: str, prompt: str, system_prompt: str, max_tokens: int) -> str:
    """
    Retrieves Gemini response either from local cache file in 'mock-response' folder
    or by making an active API call (saving the result in the cache folder for future runs).
    """
    mock_dir = BASE_DIR / "mock-response"
    mock_file = mock_dir / f"{sketch_name}_step{step_num}.txt"
    
    if use_mock:
        if mock_file.exists():
            print(f"[MOCK] Reading response for Step {step_num} from {mock_file.name}")
            return mock_file.read_text(encoding="utf-8")
        else:
            print(f"[MOCK WARNING] Mock file {mock_file.name} not found. Falling back to calling Gemini API...")
            
    response = _run_gemini(image_path, prompt, system_prompt, max_tokens)
    
    try:
        mock_dir.mkdir(parents=True, exist_ok=True)
        mock_file.write_text(response, encoding="utf-8")
        print(f"[INFO] Saved Gemini response to mock file: {mock_file.name}")
    except Exception as e:
        print(f"[WARNING] Could not save response to mock file: {e}")
        
    return response

def main():
    parser = argparse.ArgumentParser(description="Auto Pipeline for OmniScribble Animation")
    parser.add_argument("--sketch", type=str, required=True, help="Name of the sketch (e.g. butterfly)")
    parser.add_argument("--num_iter", type=int, default=500, help="Number of animation optimization iterations")
    parser.add_argument("--seed", type=int, default=130, help="Random seed for optimization")
    parser.add_argument("--num_frames", type=int, default=20, help="Number of animation frames")
    parser.add_argument("--debug", action="store_true", help="Print detailed LLM responses and debug logs")
    parser.add_argument("--skip_animate", action="store_true", help="Skip running the final animate_omniscribble.py optimization")
    parser.add_argument("--use_mock", action="store_true", help="Use pre-generated mock files in mock-response/ directory")
    args = parser.parse_args()

    sketch_name = args.sketch.strip()
    sketch_dir = BASE_DIR / "data" / sketch_name
    
    if not sketch_dir.exists():
        print(f"[ERROR] Directory for sketch '{sketch_name}' does not exist: {sketch_dir}")
        sys.exit(1)

    svg_path = sketch_dir / f"{sketch_name}.svg"
    png_path = sketch_dir / f"{sketch_name}.png"
    
    if not svg_path.exists():
        print(f"[ERROR] SVG file not found at: {svg_path}")
        sys.exit(1)

    if not png_path.exists():
        print(f"[INFO] PNG missing. Converting {svg_path.name} to PNG...")

        try:
            _svg_to_png(str(svg_path), str(png_path))
            print(f"[INFO] PNG successfully created at {png_path}")

        except Exception as e:
            print(f"[WARNING] _svg_to_png failed: {e}")
            print("[INFO] Falling back to CairoSVG...")

            try:
                cairosvg.svg2png(
                    url=str(svg_path),
                    write_to=str(png_path),
                    scale=1,
                    background_color="white"
                )
                print(f"[INFO] PNG successfully created with CairoSVG at {png_path}")

            except Exception as cairo_error:
                print(f"[ERROR] Failed to convert SVG to PNG with CairoSVG: {cairo_error}")
                sys.exit(1)

    if not args.use_mock and not os.environ.get("GEMINI_API_KEY"):
        print("[WARNING] GEMINI_API_KEY environment variable is not set. API calls might fail if not configured otherwise.")

    print(f"\n==================================================")
    print(f"🚀 [STEP 1] Generating scene description & decomposition...")
    print(f"==================================================")
    
    prompt_inst_path = BASE_DIR / "prompts" / "prompt_instruction.txt"
    if not prompt_inst_path.exists():
        print(f"[ERROR] prompt_instruction.txt not found at: {prompt_inst_path}")
        sys.exit(1)
        
    system_prompt_1 = prompt_inst_path.read_text(encoding="utf-8")
    user_prompt_1 = (
        f"Input:\n"
        f"sketch: \"{sketch_name}.png\"\n"
        f"Output:\n\n"
        f"Please ensure that the lines under the 'decompose instructions:' section are strictly formatted as:\n"
        f"<simple instruction>\\t<object1,object2,...>\n"
        f"using a literal tab character (\\t) to separate the instruction text and the comma-separated objects. E.g. 'Pianist moves both hands.\\tpianist'"
    )
    
    print("[INFO] Loading scene analysis...")
    try:
        response_1 = get_llm_response(
            step_num=1,
            sketch_name=sketch_name,
            use_mock=args.use_mock,
            image_path=str(png_path),
            prompt=user_prompt_1,
            system_prompt=system_prompt_1,
            max_tokens=4096
        )
    except Exception as e:
        print(f"[ERROR] Step 1 API call failed: {e}")
        sys.exit(1)
        
    if args.debug:
        print(f"\n[DEBUG] Response Step 1:\n{response_1}\n")

    caption = ""
    objects = []
    decomp_lines = []
    
    instruction_match = re.search(r"instruction:\s*(.*?)(?=\n\s*(?:objects:|decompose instructions:|$))", response_1, re.DOTALL | re.IGNORECASE)
    if instruction_match:
        caption = instruction_match.group(1).strip()
    else:
        print("[WARNING] Could not parse global coherent instruction. Falling back to default.")
        caption = "Animate the sketch naturally."

    objects_match = re.search(r"objects:\s*\[(.*?)\]", response_1, re.IGNORECASE)
    if objects_match:
        objects = [o.strip() for o in objects_match.group(1).split(",") if o.strip()]
    else:
        objects_match = re.search(r"objects:\s*(.*)", response_1, re.IGNORECASE)
        if objects_match:
            objects = [o.strip() for o in objects_match.group(1).split(",") if o.strip()]

    objects = [o.rstrip(".") for o in objects]

    decomp_match = re.search(r"decompose instructions:\s*\n(.*)", response_1, re.DOTALL | re.IGNORECASE)
    if decomp_match:
        section_text = decomp_match.group(1).strip()
        for line in section_text.splitlines():
            line = line.strip()
            if not line:
                continue
            
            line = re.sub(r"^[-*•\d+\.\s]+", "", line).strip()
            
            if "\t" in line:
                decomp_lines.append(line)
            else:
                parts = re.split(r"\.\s+", line)
                if len(parts) >= 2:
                    desc = ". ".join(parts[:-1]).strip() + "."
                    objs = parts[-1].strip()
                    decomp_lines.append(f"{desc}\t{objs}")
                else:
                    parts = line.rsplit(None, 1)
                    if len(parts) == 2:
                        decomp_lines.append(f"{parts[0].strip()}\t{parts[1].strip()}")
                    else:
                        decomp_lines.append(line)
                        
    if not objects:
        objects = ["object"]
    if not decomp_lines:
        decomp_lines = [f"{caption}\t{','.join(objects)}"]

    print(f"[INFO] Parsed Caption: '{caption}'")
    print(f"[INFO] Parsed Objects: {objects}")
    print(f"[INFO] Parsed Decomposed Instructions count: {len(decomp_lines)}")

    decomp_path = sketch_dir / f"{sketch_name}_decomp.txt"
    decomp_path.write_text("\n".join(decomp_lines) + "\n", encoding="utf-8")
    print(f"[SUCCESS] Saved decomposition to {decomp_path.name}")

    print(f"\n==================================================")
    print(f"🚀 [STEP 2] Generating bounding boxes & semantic stroke assignment...")
    print(f"==================================================")
    
    segment_inst_path = BASE_DIR / "prompts" / "segment_instruction.txt"
    if not segment_inst_path.exists():
        print(f"[ERROR] segment_instruction.txt not found at: {segment_inst_path}")
        sys.exit(1)
        
    system_prompt_2 = segment_inst_path.read_text(encoding="utf-8")
    objects_str = ", ".join(objects)
    user_prompt_2 = (
        f"Input:\n"
        f"sketch: \"{sketch_name}.png\"\n"
        f"objects: [{objects_str}].\n"
        f"Output:\n"
    )

    print(f"[INFO] Loading bounding box localization...")
    try:
        response_2 = get_llm_response(
            step_num=2,
            sketch_name=sketch_name,
            use_mock=args.use_mock,
            image_path=str(png_path),
            prompt=user_prompt_2,
            system_prompt=system_prompt_2,
            max_tokens=16384
        )
    except Exception as e:
        print(f"[ERROR] Step 2 API call failed: {e}")
        sys.exit(1)

    if args.debug:
        print(f"\n[DEBUG] Response Step 2:\n{response_2}\n")

    parsed_data = parse_vlm_output_with_grid(response_2)
    bbox_path = sketch_dir / f"{sketch_name}_bbox.txt"
    save_bbox_to_txt(parsed_data, str(bbox_path))
    print(f"[SUCCESS] Saved scaled bounding boxes to {bbox_path.name}")

    print("[INFO] Re-assigning SVG strokes to predicted bounding boxes...")
    try:
        bboxes = {}
        for name, data in parsed_data.items():
            if 'bbox' in data:
                ymin, xmin, ymax, xmax = data['bbox']
                x_min = xmin / 4.0
                y_min = ymin / 4.0
                w = (xmax - xmin) / 4.0
                h = (ymax - ymin) / 4.0
                bboxes[name] = [x_min, y_min, w, h]
                
        if not bboxes:
            print("[WARNING] No bounding boxes parsed from VLM. Creating a single fallback box.")
            bboxes = {objects[0]: [0.0, 0.0, 256.0, 256.0]}

        stroke_points = read_svg(svg_path)
        seg_stroke_dict = assign_strokes_to_bboxes(stroke_points, bboxes)
        
        semantic_path = sketch_dir / f"{sketch_name}_semantic.txt"
        with open(semantic_path, 'w', encoding='utf-8') as f:
            for name, ids in seg_stroke_dict.items():
                ids_str = ",".join(str(idx) for idx in ids)
                f.write(f"{name}\t{ids_str}\n")
        print(f"[SUCCESS] Saved semantic stroke assignments to {semantic_path.name}")
        
    except Exception as e:
        print(f"[ERROR] Failed to perform stroke assignment: {e}")
        sys.exit(1)

    print(f"\n==================================================")
    print(f"🚀 [STEP 3] Generating object motion trajectories (20 frames)...")
    print(f"==================================================")

    traj_inst_path = BASE_DIR / "prompts" / "traj_instruction.txt"
    if not traj_inst_path.exists():
        print(f"[ERROR] traj_instruction.txt not found at: {traj_inst_path}")
        sys.exit(1)
        
    system_prompt_3 = traj_inst_path.read_text(encoding="utf-8")
    
    bbox_text = bbox_path.read_text(encoding="utf-8")
    bbox_dict = _parse_bbox_text(bbox_text)
    
    bbox_str_lines = []
    for obj_name, box in bbox_dict.items():
        bbox_str_lines.append(f"{obj_name}: [{box[0]},{box[1]},{box[2]},{box[3]}]")
    bbox_str_formatted = "\n".join(bbox_str_lines)
    
    user_prompt_3 = (
        f"Input:\n"
        f"sketch: \"{sketch_name}.png\"\n"
        f"instruction: {caption}\n"
        f"objects with bounding boxes:\n"
        f"{bbox_str_formatted}\n"
        f"Output:\n"
    )

    print("[INFO] Loading motion trajectory planning...")
    try:
        response_3 = get_llm_response(
            step_num=3,
            sketch_name=sketch_name,
            use_mock=args.use_mock,
            image_path=str(png_path),
            prompt=user_prompt_3,
            system_prompt=system_prompt_3,
            max_tokens=16384
        )
    except Exception as e:
        print(f"[ERROR] Step 3 API call failed: {e}")
        sys.exit(1)

    if args.debug:
        print(f"\n[DEBUG] Response Step 3:\n{response_3}\n")

    motion_plan = parse_traj_output(response_3)
    
    if not motion_plan:
        print("[WARNING] Could not parse motion plan from LLM output. Creating static trajectory fallback.")
        for name, vals in bbox_dict.items():
            motion_plan[name] = [vals for _ in range(20)]

    traj_txt = traj_to_txt(motion_plan)
    traj_path = sketch_dir / f"{sketch_name}_traj.txt"
    traj_path.write_text(traj_txt + "\n", encoding="utf-8")
    print(f"[SUCCESS] Saved trajectories to {traj_path.name}")

    print(f"\n==================================================")
    print(f"🚀 [STEP 4] Launching OmniScribble animation process...")
    print(f"==================================================")
    
    skip_animate = args.skip_animate
    try:
        import pydiffvg
        if pydiffvg is None:
            raise ImportError
    except ImportError:
        print("[WARNING] pydiffvg is not installed in the current environment. Animation step (Step 4) will be skipped.")
        skip_animate = True

    if skip_animate:
        print("[INFO] Skipping animation training step. Generated files are ready.")
        print(f"\n[SUCCESS] Pipeline completed successfully!")
        return

    cmd = [
        sys.executable,
        "animate_omniscribble.py",
        "--sketch", sketch_name,
        "--caption", f"{caption}.",
        "--num_iter", str(args.num_iter),
        "--seed", str(args.seed),
        "--num_frames", str(args.num_frames)
    ]
    
    print(f"[INFO] Running command: {' '.join(cmd)}")
    
    try:
        subprocess.run(cmd, check=True)
        print(f"\n[SUCCESS] Pipeline completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] animate_omniscribble.py optimization process crashed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
