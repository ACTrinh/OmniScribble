from __future__ import annotations

import re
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
                    cx, cy, w, h = vals[0], vals[1], vals[2], vals[3]
                    frames.append({
                        "frame": fi,
                        "x": cx - w / 2, "y": cy - h / 2,
                        "w": w, "h": h, "cx": cx, "cy": cy,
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
