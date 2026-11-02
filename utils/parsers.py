from __future__ import annotations

import re
import math
import xml.etree.ElementTree as ET

def _parse_svg(content: str) -> tuple[int, int, list[dict]]:
    vb = re.search(r'viewBox="([^"]+)"', content)
    cW, cH = 256, 256
    if vb:
        parts = vb.group(1).strip().split()
        if len(parts) >= 4:
            try:
                cW, cH = int(float(parts[2])), int(float(parts[3]))
            except ValueError:
                pass
    strokes: list[dict] = []
    clean = re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', "", content)
    try:
        root = ET.fromstring(clean)
        for i, p in enumerate(root.iter("path")):
            strokes.append({
                "id": i, "d": p.get("d", ""),
                "sw": p.get("stroke-width", "1"),
                "sc": p.get("stroke", "#000000"),
            })
    except ET.ParseError:
        for i, m in enumerate(re.finditer(r"<path[^>]+>", content)):
            tag = m.group(0)
            d  = re.search(r'\bd="([^"]+)"', tag)
            sw = re.search(r'stroke-width="([^"]+)"', tag)
            sc = re.search(r'stroke="([^"]+)"', tag)
            strokes.append({
                "id": i,
                "d":  d.group(1)  if d  else "",
                "sw": sw.group(1) if sw else "1",
                "sc": sc.group(1) if sc else "#000000",
            })
    return cW, cH, strokes

def _parse_semantic(content: str) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.split(r'\t|:\s+|\s{2,}', line, maxsplit=1)
        if len(parts) != 2:
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                continue
                
        name = parts[0].strip().strip(':')
        ids_str = parts[1]
        ids = [int(x.strip()) for x in ids_str.split(",")
               if x.strip().lstrip("-").isdigit()]
        if ids:
            result[name] = ids
    return result

def _parse_traj(content: str) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = {}
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        idx = line.find('[')
        if idx == -1:
            continue
            
        name = line[:idx].strip().strip(':')
        frames_part = line[idx:]
        
        frames = []
        for fi, m in enumerate(re.finditer(r"\[([^\]]+)\]", frames_part)):
            try:
                vals = [float(v.strip()) for v in m.group(1).split(",")]
                if len(vals) >= 4:
                    x, y, w, h = vals[0], vals[1], vals[2], vals[3]
                    frames.append({
                        "frame": fi,
                        "x": x, "y": y,
                        "w": w, "h": h, "cx": x + w / 2, "cy": y + h / 2,
                    })
            except ValueError:
                continue
        if frames:
            result[name] = frames
    return result

def _parse_decomp(content: str) -> list[dict]:
    result = []
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.split(r'\t|:\s+', line, maxsplit=1)
        if len(parts) < 2:
            continue
        text  = parts[0].strip()
        names = [n.strip() for n in parts[1].split(",") if n.strip()]
        ptype = "global" if not names else ("node" if len(names) == 1 else "edge")
        result.append({"type": ptype, "text": text, "names": names})
    return result

def infer_frame_num(traj_data: str, fallback: int = 20) -> int:
    lines = [l for l in traj_data.splitlines() if l.strip()]
    if not lines:
        return fallback
    parts = lines[0].split("\t", 1)
    if len(parts) != 2:
        return fallback
    chunks = re.findall(r"\[[^\]]+\]", parts[1])
    return len(chunks) if chunks else fallback

def parse_decomp_objects(decomp_text: str) -> list[str]:
    objects: list[str] = []
    for line in decomp_text.splitlines():
        line = line.strip()
        if not line or "\t" not in line:
            continue
        _, names_part = line.split("\t", 1)
        for name in names_part.split(","):
            name = name.strip()
            if name:
                objects.append(name)
    return objects

def _parse_bbox_text(content: str) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        name = parts[0].strip()
        vals = [float(v) for v in re.findall(r"-?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?", parts[1])]
        if len(vals) >= 4:
            result[name] = [round(vals[0], 2), round(vals[1], 2), round(vals[2], 2), round(vals[3], 2)]
    return result

def parse_segment_output(content: str, image_size: float = 256.0) -> dict[str, dict]:
    """Parse segment_instruction output into cells and pixel-space [x, y, w, h]."""
    text = content or ""
    result: dict[str, dict] = {}

    cells_match = re.search(
        r"identified\s+cells\s*:\s*(.*?)(?=\n\s*bounding[_ ]?box\s*:|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if cells_match:
        for line in cells_match.group(1).splitlines():
            match = re.match(r"\s*[-*]?\s*([^:\[]+?)\s*:?[\s]*(\[.*\])\s*[,.]?\s*$", line)
            if not match:
                continue
            name = match.group(1).strip().strip("()")
            cells = [(int(x), int(y)) for x, y in re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", match.group(2))]
            if name and cells:
                result.setdefault(name, {})["cells"] = cells

    bbox_match = re.search(r"bounding[_ ]?box\s*:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
    if bbox_match:
        for line in bbox_match.group(1).splitlines():
            match = re.match(r"\s*[-*]?\s*([^:\[]+?)\s*:?[\s]*\[([^\]]+)\]", line)
            if not match:
                continue
            name = match.group(1).strip().strip("()")
            values = [float(value) for value in re.findall(r"-?(?:\d*\.\d+|\d+)", match.group(2))]
            if not name or len(values) < 4:
                continue

            # The supplied examples use [y_min, x_min, y_max, x_max], while the prose
            # names x first. Identified grid cells disambiguate the two conventions.
            a, b, c, d = values[:4]
            candidates = [
                [b, a, d, c],  # example convention: y, x, y, x
                [a, b, c, d],  # documented convention: x, y, x, y
            ]
            cells = result.get(name, {}).get("cells", [])
            if cells:
                cell_box = [
                    min(x for x, _ in cells) / 16 * 1000,
                    min(y for _, y in cells) / 16 * 1000,
                    (max(x for x, _ in cells) + 1) / 16 * 1000,
                    (max(y for _, y in cells) + 1) / 16 * 1000,
                ]
                xyxy = min(candidates, key=lambda box: sum(abs(box[i] - cell_box[i]) for i in range(4)))
            else:
                xyxy = candidates[0]

            x0, y0, x1, y1 = [max(0.0, min(1000.0, value)) for value in xyxy]
            if x1 < x0:
                x0, x1 = x1, x0
            if y1 < y0:
                y0, y1 = y1, y0
            scale = image_size / 1000.0
            result.setdefault(name, {})["bbox"] = [
                round(x0 * scale, 2),
                round(y0 * scale, 2),
                round(max(1.0, (x1 - x0) * scale), 2),
                round(max(1.0, (y1 - y0) * scale), 2),
            ]

    # A cell-only answer is still useful and can be converted to a bounding box.
    for data in result.values():
        if "bbox" in data or not data.get("cells"):
            continue
        cells = data["cells"]
        x0 = min(x for x, _ in cells) * image_size / 16
        y0 = min(y for _, y in cells) * image_size / 16
        x1 = (max(x for x, _ in cells) + 1) * image_size / 16
        y1 = (max(y for _, y in cells) + 1) * image_size / 16
        data["bbox"] = [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)]

    return {name: data for name, data in result.items() if data.get("bbox")}

def _stroke_geometry(svg_content: str, image_size: float = 256.0) -> list[dict]:
    view_box = re.search(r'viewBox="([^\"]+)"', svg_content)
    width = height = image_size
    if view_box:
        values = [float(value) for value in view_box.group(1).split()[:4]]
        if len(values) == 4:
            width, height = values[2] or image_size, values[3] or image_size

    clean = re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', "", svg_content)
    paths: list[str] = []
    try:
        root = ET.fromstring(clean)
        paths = [path.get("d", "") for path in root.iter("path")]
    except ET.ParseError:
        paths = [match.group(1) for match in re.finditer(r'<path[^>]+\bd="([^"]*)"', svg_content)]

    geometry: list[dict] = []
    for stroke_id, path_data in enumerate(paths):
        numbers = [float(value) for value in re.findall(r"-?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?", path_data, re.IGNORECASE)]
        if len(numbers) < 2:
            continue
        xs = [numbers[index] * image_size / width for index in range(0, len(numbers) - 1, 2)]
        ys = [numbers[index] * image_size / height for index in range(1, len(numbers), 2)]
        if not xs or not ys:
            continue
        geometry.append({
            "id": stroke_id,
            "bbox": [min(xs), min(ys), max(xs), max(ys)],
            "center": [sum(xs) / len(xs), sum(ys) / len(ys)],
        })
    return geometry

def assign_strokes_to_segment_boxes(svg_content: str, boxes: dict[str, list[float]]) -> dict[str, list[int]]:
    """Assign each SVG stroke to at most one Gemini-localized object."""
    strokes = _stroke_geometry(svg_content)
    assignments = {name: [] for name in boxes}
    if not strokes or not boxes:
        return assignments

    def score(stroke: dict, box: list[float]) -> float:
        bx, by, bw, bh = box
        bx1, by1 = bx + bw, by + bh
        sx0, sy0, sx1, sy1 = stroke["bbox"]
        overlap_w = max(0.0, min(sx1, bx1) - max(sx0, bx))
        overlap_h = max(0.0, min(sy1, by1) - max(sy0, by))
        stroke_area = max(1.0, (sx1 - sx0) * (sy1 - sy0))
        overlap = overlap_w * overlap_h / stroke_area
        cx, cy = stroke["center"]
        inside = bx <= cx <= bx1 and by <= cy <= by1
        distance = math.hypot(cx - (bx + bw / 2), cy - (by + bh / 2)) / max(1.0, image_size_diagonal)
        return (2.0 if inside else 0.0) + overlap - 0.15 * distance

    image_size_diagonal = math.hypot(256.0, 256.0)
    unassigned: set[int] = set()
    for stroke in strokes:
        ranked = sorted(((score(stroke, box), name) for name, box in boxes.items()), reverse=True)
        best_score, best_name = ranked[0]
        if best_score > 0.0:
            assignments[best_name].append(stroke["id"])
        else:
            unassigned.add(stroke["id"])

    # Guarantee a usable semantic group for each localized object when possible.
    for name, ids in assignments.items():
        if ids:
            continue
        candidates = [stroke for stroke in strokes if stroke["id"] in unassigned]
        if not candidates:
            continue
        bx, by, bw, bh = boxes[name]
        nearest = min(candidates, key=lambda stroke: math.hypot(
            stroke["center"][0] - (bx + bw / 2),
            stroke["center"][1] - (by + bh / 2),
        ))
        ids.append(nearest["id"])
        unassigned.discard(nearest["id"])

    return assignments
