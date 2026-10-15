import os
import json
import numpy as np
import cairosvg
import argparse

def read_traj(traj_txt, all_point, semantic_index_dict, frame_num):
    import torch
    points_allframe = all_point.unsqueeze(0).repeat(frame_num, 1, 1, 1)
    with open(traj_txt, 'r') as file:
        for line in file:
            if len(line.strip()) != 0:
                line_list = line.strip().split('\t')
                semantic = line_list[0]
                index = semantic_index_dict[semantic]
                object_xywh_list = line_list[1][1:-1].replace(' ', '').replace('\n', '').split('],[')
                origin_object_w = float(object_xywh_list[0].split(',')[2])
                origin_object_h = float(object_xywh_list[0].split(',')[3])
                origin_object_x = float(object_xywh_list[0].split(',')[0]) + origin_object_w / 2  # trajectory uses top-left x
                origin_object_y = float(object_xywh_list[0].split(',')[1]) + origin_object_h / 2  # trajectory uses top-left y
                object_origin_center = torch.tensor([origin_object_x, origin_object_y]).unsqueeze(0)  # 1, 2
                obj_centers = []
                obj_scales = []
                for i in range(frame_num):
                    object_w = float(object_xywh_list[i].split(',')[2])
                    object_h = float(object_xywh_list[i].split(',')[3])
                    object_x = float(object_xywh_list[i].split(',')[0]) + object_w / 2
                    object_y = float(object_xywh_list[i].split(',')[1]) + object_h / 2
                    obj_centers.append(torch.Tensor([object_x, object_y]).unsqueeze(0))
                    obj_scale_w = object_w / origin_object_w
                    obj_scale_h = object_h / origin_object_h
                    obj_scales.append(torch.Tensor([obj_scale_w, obj_scale_h]).unsqueeze(0))
                obj_centers = torch.cat(obj_centers, dim=0)  # frame_num, 2
                obj_scales = torch.cat(obj_scales, dim=0)  # frame_num, 2
                # 计算
                object_delta = all_point[index] - object_origin_center.unsqueeze(0)  # group_size, 4, 2
                object_delta_strike = object_delta.unsqueeze(0).repeat(frame_num, 1, 1, 1) \
                                      * obj_scales.unsqueeze(1).unsqueeze(1)  # frame, group_size, 4, 2
                object_strike = object_delta_strike + obj_centers.unsqueeze(1).unsqueeze(1)  # strike, group_size, 4, 2
                points_allframe[:, index] = object_strike

    return points_allframe


def render_animation(sketch_dir, sketch_name, frame_num=40):
    """Render the native top-left xywh trajectory by moving SVG cubic paths."""
    import io
    import re
    import xml.etree.ElementTree as ET
    from PIL import Image

    sketch_dir = os.fspath(sketch_dir)
    svg_path = os.path.join(sketch_dir, sketch_name + '_color.svg')
    semantic_path = os.path.join(sketch_dir, sketch_name + '_semantic.txt')
    traj_path = os.path.join(sketch_dir, sketch_name + '_traj.txt')
    for path in (svg_path, semantic_path, traj_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
    semantic = read_semantic_file(semantic_path)
    trajectories = {}
    box_pattern = re.compile(r'\[([^]\n]+)\]')
    with open(traj_path, encoding='utf-8') as file:
        for line in file:
            if not line.strip():
                continue
            name, boxes = line.rstrip('\n').split('\t', 1)
            trajectory = np.array([[float(v) for v in box.split(',')]
                                   for box in box_pattern.findall(boxes)], dtype=float)
            if trajectory.shape != (frame_num, 4):
                raise ValueError(f'{name}: expected {frame_num} xywh boxes, got {trajectory.shape}')
            trajectories[name] = trajectory
    if set(semantic) != set(trajectories):
        raise ValueError('trajectory and semantic object names differ')

    root = ET.parse(svg_path).getroot()
    paths = [node for node in root.iter() if node.tag.rsplit('}', 1)[-1] == 'path']
    number_pattern = re.compile(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?')
    original_points = []
    for path in paths:
        numbers = [float(v) for v in number_pattern.findall(path.get('d', ''))]
        if len(numbers) != 8:
            raise ValueError('GIF renderer requires one cubic segment per path')
        original_points.append(np.array(numbers).reshape(4, 2))
    for name, ids in semantic.items():
        if any(i < 0 or i >= len(paths) for i in ids):
            raise ValueError(f'{name}: semantic stroke index outside SVG')

    attachment_path = os.path.join(sketch_dir, 'rope_attachments.json')
    rope_attachments = (json.loads(open(attachment_path, encoding='utf-8').read())
                        if os.path.isfile(attachment_path) else {})
    rope_warps = {}
    for connector, load in rope_attachments.items():
        if connector not in semantic or load not in trajectories:
            raise ValueError(f'invalid rope attachment: {connector} to {load}')
        x0, y0, w0, h0 = trajectories[load][0]
        load_center = np.array([x0 + w0 / 2, y0 + h0 / 2])
        endpoints = [original_points[i][j] for i in semantic[connector] for j in (0, 3)]
        attached = min(endpoints, key=lambda point: np.linalg.norm(point - load_center))
        guide = max(endpoints, key=lambda point: np.linalg.norm(point - load_center))
        direction = attached - guide
        denominator = max(float(direction @ direction), 1e-9)
        for i in semantic[connector]:
            offsets = original_points[i] - guide
            weights = np.clip((offsets @ direction) / denominator, 0.0, 1.0)
            rope_warps[i] = (load, attached, weights)

    images = []
    for frame in range(frame_num):
        for name, ids in semantic.items():
            x0, y0, w0, h0 = trajectories[name][0]
            x, y, w, h = trajectories[name][frame]
            if w0 <= 0 or h0 <= 0:
                raise ValueError(f'{name}: invalid initial bbox')
            origin = np.array([x0 + w0 / 2, y0 + h0 / 2])
            center = np.array([x + w / 2, y + h / 2])
            scales = np.array([w / w0, h / h0])
            for i in ids:
                if i in rope_warps:
                    load, attached, weights = rope_warps[i]
                    load_x0, load_y0, load_w0, load_h0 = trajectories[load][0]
                    load_x, load_y, load_w, load_h = trajectories[load][frame]
                    load_origin = np.array([load_x0 + load_w0 / 2, load_y0 + load_h0 / 2])
                    load_center = np.array([load_x + load_w / 2, load_y + load_h / 2])
                    load_scales = np.array([load_w / load_w0, load_h / load_h0])
                    new_attachment = load_center + (attached - load_origin) * load_scales
                    p = original_points[i] + weights[:, None] * (new_attachment - attached)
                else:
                    p = center + (original_points[i] - origin) * scales
                paths[i].set('d', f'M{p[0,0]:.4f} {p[0,1]:.4f}C{p[1,0]:.4f} {p[1,1]:.4f} {p[2,0]:.4f} {p[2,1]:.4f} {p[3,0]:.4f} {p[3,1]:.4f}')
        png = cairosvg.svg2png(bytestring=ET.tostring(root, encoding='utf-8'),
                               background_color='white')
        images.append(Image.open(io.BytesIO(png)).convert('RGB'))
    gif_path = os.path.join(sketch_dir, sketch_name + '_color.gif')
    # Pillow's high-level GIF save coalesces identical frames. Write each
    # trajectory sample explicitly, including stationary poses.
    from PIL import GifImagePlugin
    indexed = [im.convert('P', palette=Image.Palette.ADAPTIVE) for im in images]
    with open(gif_path, 'wb') as output:
        for block in GifImagePlugin.getheader(indexed[0])[0]:
            output.write(block)
        for frame in indexed:
            for block in GifImagePlugin.getdata(
                frame, duration=125, disposal=2, include_color_table=True
            ):
                output.write(block)
        output.write(b';')
    return gif_path

import re

COLOR_LIST = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8",
    "#f58231", "#911eb4", "#46f0f0", "#f032e6",
    "#bcf60c", "#fabebe", "#008080", "#e6beff",
    "#9a6324", "#fffac8", "#800000", "#aaffc3",
    "#808000", "#ffd8b1", "#000075", "#808080"
]

def read_semantic_file(path):
    semantic = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            name, ids = line.split("\t")
            id_list = list(map(int, ids.split(",")))
            semantic[name] = id_list
    return semantic


def colorize_svg(svg_in, semantic_txt, svg_out):
    semantic = read_semantic_file(semantic_txt)

    object_colors = {}
    for i, obj in enumerate(semantic):
        object_colors[obj] = COLOR_LIST[i % len(COLOR_LIST)]

    stroke_color_map = {}
    for obj, ids in semantic.items():
        for idx in ids:
            stroke_color_map[idx] = object_colors[obj]

    with open(svg_in, "r", encoding="utf-8") as f:
        svg = f.read()

    paths = re.findall(r'<path[^>]+>', svg)

    new_paths = []
    for i, p in enumerate(paths):
        color = stroke_color_map.get(i, "#000000")  

        new_p = re.sub(r'stroke="[^"]+"', f'stroke="{color}"', p)
        new_paths.append(new_p)

    svg_new = svg
    for old, new in zip(paths, new_paths):
        svg_new = svg_new.replace(old, new)

    with open(svg_out, "w", encoding="utf-8") as f:
        f.write(svg_new)

    print("Generated Color Image:", svg_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Colorize a sketch SVG and animate its trajectory as a GIF.")
    parser.add_argument("--name", required=True, help="Sketch/question ID and filename stem")
    parser.add_argument("--sketch-dir", help="Directory containing the modified SVG, semantic file, and trajectory")
    parser.add_argument("--num-frames", type=int, default=40, help="Frames to render (default: legacy 40)")
    args = parser.parse_args()
    name = args.name
    base_dir = args.sketch_dir or f"/workspace/Animation/data/{name}"
    svg_in = os.path.join(base_dir, f"{name}.svg")
    semantic_txt = os.path.join(base_dir, f"{name}_semantic.txt")
    svg_out = os.path.join(base_dir, f"{name}_color.svg")
    colorize_svg(svg_in, semantic_txt, svg_out)
    gif_path = render_animation(base_dir, name, frame_num=args.num_frames)
    print(f"Generated GIF: {gif_path}")
