import os
import numpy as np
import torch
import shutil
import pydiffvg
import cairosvg
import argparse
import imageio.v2 as imageio
import tempfile

def read_traj(traj_txt, all_point, semantic_index_dict, frame_num):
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
                origin_object_x = float(object_xywh_list[0].split(',')[0])  # already center_x
                origin_object_y = float(object_xywh_list[0].split(',')[1])  # already center_y
                object_origin_center = torch.tensor([origin_object_x, origin_object_y]).unsqueeze(0)  # 1, 2
                obj_centers = []
                obj_scales = []
                for i in range(frame_num):
                    object_w = float(object_xywh_list[i].split(',')[2])
                    object_h = float(object_xywh_list[i].split(',')[3])
                    object_x = float(object_xywh_list[i].split(',')[0])  # already center_x
                    object_y = float(object_xywh_list[i].split(',')[1])  # already center_y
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
    start_svg_path = os.path.join(sketch_dir, sketch_name + '_color.svg')
    semantic_index_txt = os.path.join(sketch_dir, sketch_name + '_semantic.txt')
    traj_txt = os.path.join(sketch_dir, sketch_name + '_traj.txt')

    if not os.path.exists(start_svg_path):
        raise FileNotFoundError(f"SVG file not found: {start_svg_path}")
    if not os.path.exists(semantic_index_txt):
        raise FileNotFoundError(f"Semantic file not found: {semantic_index_txt}")
    if not os.path.exists(traj_txt):
        raise FileNotFoundError(f"Trajectory file not found: {traj_txt}")

    semantic_index_dict = {}
    with open(semantic_index_txt, 'r') as file:
        for line in file:
            if len(line.strip()) != 0:
                semantic = line.strip().split('\t')[0]
                index = line.strip().split('\t')[1].split(',')
                semantic_index_dict[semantic] = []
                for i in index:
                    semantic_index_dict[semantic].append(int(i))

    # init the canvas_width, canvas_height
    canvas_width, canvas_height, shapes_init_, shape_groups_init = pydiffvg.svg_to_scene(start_svg_path)

    # init the canvas_width, canvas_height
    canvas_width, canvas_height, shapes_init_, shape_groups_init = pydiffvg.svg_to_scene(start_svg_path)
    
    stroke_num = len(shapes_init_)
    all_points_ = []
    
    for idx, s_ in enumerate(shapes_init_):
        pts = s_.points 
        num_pts = pts.shape[0]
        
        if num_pts == 4:
            all_points_.append(pts)
        else:
            pts_np = pts.detach().cpu().numpy()
            
            dx = np.diff(pts_np[:, 0])
            dy = np.diff(pts_np[:, 1])
            dist = np.sqrt(dx**2 + dy**2)
            cumulative_dist = np.concatenate(([0], np.cumsum(dist)))
            
            total_dist = cumulative_dist[-1]
            if total_dist == 0: 
                resampled_pts = np.repeat(pts_np[:1, :], 4, axis=0)
            else:
                target_dist = np.linspace(0, total_dist, 4)
                
                new_x = np.interp(target_dist, cumulative_dist, pts_np[:, 0])
                new_y = np.interp(target_dist, cumulative_dist, pts_np[:, 1])
                resampled_pts = np.stack((new_x, new_y), axis=1)
            
            s_.points = torch.from_numpy(resampled_pts).to(pts.device).float()
            s_.num_control_points = torch.tensor([2], dtype=torch.int32) 
            
            all_points_.append(s_.points)


    all_points_ = torch.vstack(all_points_).reshape(-1, 4, 2) 

    # read traj
    points_allframe = read_traj(traj_txt, all_points_, semantic_index_dict, frame_num)  # frame, num, 4, 2
    frames_init, frames_svg = [], []
    for i in range(frame_num):
        new_shapes, new_shape_groups = [], []
        for j in range(len(shapes_init_)):
            shape, shapes_group = shapes_init_[j], shape_groups_init[j]
            path = pydiffvg.Path(
                num_control_points=shape.num_control_points, points=points_allframe[i, j],
                stroke_width=shape.stroke_width, is_closed=shape.is_closed)
            new_shapes.append(path)
            path_group = pydiffvg.ShapeGroup(
                shape_ids=torch.tensor([len(new_shapes) - 1]),
                fill_color=shapes_group.fill_color,
                stroke_color=shapes_group.stroke_color)
            new_shape_groups.append(path_group)
        scene_args = pydiffvg.RenderFunction.serialize_scene(canvas_width, canvas_height, new_shapes,
                                                             new_shape_groups)
        cur_im = pydiffvg.RenderFunction.apply(canvas_width, canvas_height, 2, 2, 0, None, *scene_args)
        cur_im = cur_im[:, :, 3:4] * cur_im[:, :, :3] + \
                 torch.ones(cur_im.shape[0], cur_im.shape[1], 3).type_as(cur_im) * (1 - cur_im[:, :, 3:4])
        cur_im = cur_im[:, :, :3]
        frames_init.append(cur_im)
        frames_svg.append((new_shapes, new_shape_groups))
    frames_output = []
    for i in range(frame_num):
        cur_im = frames_init[i]
        cur_im = cur_im[:, :, :3].detach().cpu().numpy()
        cur_im = (cur_im * 255).astype(np.uint8)
        frames_output.append(cur_im)

    # save
    temp_dir = tempfile.mkdtemp(prefix='render_', dir=sketch_dir)
    try:
        for i in range(len(frames_svg)):
            svg_path = os.path.join(temp_dir, f"frame{i:03d}.svg")
            png_path = os.path.join(temp_dir, f"frame{i:03d}.png")
            pydiffvg.save_svg(svg_path, canvas_width, canvas_height, frames_svg[i][0], frames_svg[i][1])
            cairosvg.svg2png(url=svg_path, write_to=png_path, scale=1, background_color="white")

        gif_dest_path = os.path.join(sketch_dir, sketch_name + '_color.gif')
        png_filenames = sorted([k for k in os.listdir(temp_dir) if k.endswith('.png')])
        images = []
        for filename in png_filenames:
            im = imageio.imread(os.path.join(temp_dir, filename))
            images.append(im)
        imageio.mimsave(gif_dest_path, images, 'GIF', loop=0, fps=8)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return gif_dest_path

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
    parser = argparse.ArgumentParser(description="Colorize SVG and render animation GIF.")
    
    parser.add_argument(
        "--name", 
        type=str, 
        required=True, 
        help="Name of the object/sketch folder"
    )

    args = parser.parse_args()
    name = args.name

    base_dir = f"/workspace/Animation/data/{name}"
    svg_in = os.path.join(base_dir, f"{name}.svg")
    semantic_txt = os.path.join(base_dir, f"{name}_semantic.txt")
    svg_out = os.path.join(base_dir, f"{name}_color.svg")

    colorize_svg(svg_in, semantic_txt, svg_out)
    
    gif_path = render_animation(base_dir, name, frame_num=40)
    print(f"Generated GIF: {gif_path}")

# if __name__ == "__main__":
#     data_dir = "/workspace/Animation/data"

#     for name in sorted(os.listdir(data_dir)):
#         base_dir = os.path.join(data_dir, name)

#         # Chỉ xử lý folder
#         if not os.path.isdir(base_dir):
#             continue

#         svg_in = os.path.join(base_dir, f"{name}.svg")
#         semantic_txt = os.path.join(base_dir, f"{name}_semantic.txt")
#         svg_out = os.path.join(base_dir, f"{name}_color.svg")

#         print("=" * 80)
#         print(f"Processing: {name}")
#         print(f"SVG:      {svg_in}")
#         print(f"Semantic: {semantic_txt}")
#         print("=" * 80)

#         # Kiểm tra input
#         if not os.path.exists(svg_in):
#             print(f"[SKIP] SVG not found: {svg_in}")
#             continue

#         if not os.path.exists(semantic_txt):
#             print(f"[SKIP] Semantic file not found: {semantic_txt}")
#             continue

#         try:
#             # Colorize SVG
#             colorize_svg(
#                 svg_in,
#                 semantic_txt,
#                 svg_out
#             )

#             # Render GIF
#             gif_path = render_animation(
#                 base_dir,
#                 name,
#                 frame_num=30
#             )

#             print(f"[DONE] {name}")
#             print(f"Generated GIF: {gif_path}")

#         except Exception as e:
#             print(f"[ERROR] Failed to process {name}: {e}")
#             continue

#     print("=" * 80)
#     print("All folders processed.")
#     print("=" * 80)
