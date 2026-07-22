from __future__ import annotations

import torch
try:
    import pydiffvg
except ImportError:
    pydiffvg = None
import numpy as np
import imageio
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
try:
    import cairosvg
except ImportError:
    cairosvg = None
from torchvision import transforms
import xml.etree.ElementTree as ET
import re
import shutil

# Let this module act as a package so `utils.files` imports resolve alongside the helper functions below.
__path__ = [str(Path(__file__).with_name("utils"))]

def get_ln_rpe_check(alpha, beta, gamma, regionum):
    node_rpe_check = np.zeros(regionum+1)
    node_rpe_check[1:alpha] = np.arange(1, alpha)
    for i in range(alpha, gamma+1):
        node_rpe_check[i] = alpha + np.floor((beta - alpha) * np.log(i / alpha) / np.log(gamma / alpha))
    for i in range(gamma+1, regionum+1):
        node_rpe_check[i] = beta

    return node_rpe_check


def read_traj(traj_str):
    object_xywh_list = traj_str[1:-1].replace(' ', '').split('],[')
    frame_num = len(object_xywh_list)
    # pdb.set_trace()
    origin_object_w = float(object_xywh_list[0].split(',')[2])
    origin_object_h = float(object_xywh_list[0].split(',')[3])
    obj_centers = []
    obj_scales = []
    obj_whs = []
    for i in range(frame_num):
        object_w = float(object_xywh_list[i].split(',')[2])
        object_h = float(object_xywh_list[i].split(',')[3])
        object_x = float(object_xywh_list[i].split(',')[0]) + object_w / 2
        object_y = float(object_xywh_list[i].split(',')[1]) + object_h / 2
        obj_centers.append(torch.Tensor([object_x, object_y]).unsqueeze(0))
        obj_scale_w = object_w / origin_object_w
        obj_scale_h = object_h / origin_object_h
        obj_scales.append(torch.Tensor([obj_scale_w, obj_scale_h]).unsqueeze(0))
        obj_whs.append(torch.Tensor([object_w, object_h]).unsqueeze(0))
    obj_centers = torch.cat(obj_centers, dim=0)  # frame_num, 2
    obj_scales = torch.cat(obj_scales, dim=0)  # frame_num, 2
    obj_whs = torch.cat(obj_whs, dim=0)  # frame_num, 2

    return torch.cat((obj_centers, obj_scales, obj_whs), dim=1)


def get_polar_rpe(src_nodes, tgt_nodes, rpr_dis_alpha, rpr_dis_beta, rpr_dis_gamma, rpr_dis_regionnum, rpr_angle):
    """
        positional encodings in Transformer in Motion Refinement Network.
        ref paper: "Transformer-based stroke relation encoding for online handwriting and sketches"
        this encoding scheme replace spatial encodings in Cartesian Coordinates (x, y) to Polar Coordinates (angle, distance)
    """
    num_1 = src_nodes.shape[0]
    num_2 = tgt_nodes.shape[0]
    src_nodes_repeat = np.repeat(np.expand_dims(src_nodes, axis=1), num_2, axis=1)
    tgt_nodes_repeat = np.repeat(np.expand_dims(tgt_nodes, axis=0), num_1, axis=0)
    rpe_mat = tgt_nodes_repeat - src_nodes_repeat  # num1, num2, 2
    rpe_mat_x = rpe_mat[:, :, 0]
    rpe_mat_y = rpe_mat[:, :, 1]
    # angle
    rpe_mat_angle = np.arctan2(rpe_mat_y, rpe_mat_x)
    rpe_mat_angle_norm = (rpe_mat_angle + np.pi) * rpr_angle / (2 * np.pi)
    rpe_angle_int = rpe_mat_angle_norm.astype(int) # num1, num2
    rpe_angle_int = np.where(rpe_angle_int > rpr_angle-1, rpr_angle-1, rpe_angle_int)
    # distance
    rpe_mat_dis = np.linalg.norm(rpe_mat, axis=2, keepdims=False)
    rpe_mat_dis_region = rpe_mat_dis * rpr_dis_regionnum
    rpe_dis_check = get_ln_rpe_check(rpr_dis_alpha, rpr_dis_beta, rpr_dis_gamma, rpr_dis_regionnum)
    rpe_mat_dis_positive = np.where(rpe_mat_dis_region > 0, 1, 0)
    rpe_mat_dis_region_ = rpe_mat_dis_region.astype(int) + rpe_mat_dis_positive
    rpe_mat_dis_region_ = np.where(rpe_mat_dis_region_ > rpr_dis_regionnum, rpr_dis_regionnum, rpe_mat_dis_region_)
    rpe_dis_int = rpe_dis_check[rpe_mat_dis_region_]

    return rpe_angle_int, rpe_dis_int


def get_augmentations(cfg):
    augemntations = []
    augemntations.append(transforms.RandomPerspective(
        fill=1, p=1.0, distortion_scale=0.5))
    augemntations.append(transforms.RandomResizedCrop(
        size=(cfg.render_size_h, cfg.render_size_w), scale=(0.4, 1), ratio=(1.0, 1.0)))
    augment_trans = transforms.Compose(augemntations)
    return augment_trans


def frames_to_vid(video_frames, output_vid_path):
    """
    Saves an mp4 file from the given frames
    """
    writer = imageio.get_writer(output_vid_path, fps=8)
    for im in video_frames:
        writer.append_data(im)
    writer.close()

def render_frames_to_tensor(frames_shapes, frames_shapes_grous, w, h, render, device):
    """
    Given a list with the points parameters, render them frame by frame and return a tensor of the rasterized frames ([16, 256, 256, 3])
    """
    frames_init = []
    for i in range(len(frames_shapes)):
        shapes = frames_shapes[i]
        shape_groups = frames_shapes_grous[i]
        scene_args = pydiffvg.RenderFunction.serialize_scene(w, h, shapes, shape_groups)
        cur_im = render(w, h, 2, 2, 0, None, *scene_args)
    
        cur_im = cur_im[:, :, 3:4] * cur_im[:, :, :3] + \
               torch.ones(cur_im.shape[0], cur_im.shape[1], 3, device=device) * (1 - cur_im[:, :, 3:4])
        cur_im = cur_im[:, :, :3]
        frames_init.append(cur_im)
    return torch.stack(frames_init)

def save_mp4_from_tensor(frames_tensor, output_vid_path):
    # input is a [16, 256, 256, 3] video
    frames_copy = frames_tensor.clone()
    frames_output = []
    for i in range(frames_copy.shape[0]):
        cur_im = frames_copy[i]
        cur_im = cur_im[:, :, :3].detach().cpu().numpy()
        cur_im = (cur_im * 255).astype(np.uint8)
        frames_output.append(cur_im)
    frames_to_vid(frames_output, output_vid_path=output_vid_path)
    
def save_vid_svg(frames_svg, output_folder, step, w, h):
    if not os.path.exists(f"{output_folder}/svg_step{step}"):
        os.mkdir(f"{output_folder}/svg_step{step}")
    for i in range(len(frames_svg)):
        pydiffvg.save_svg(f"{output_folder}/svg_step{step}/frame{i:03d}.svg", w, h, frames_svg[i][0], frames_svg[i][1])

def svg_to_png(path_to_svg_files, dest_path):
    svgs = sorted(os.listdir(path_to_svg_files))
    filenames = [k for k in svgs if "svg" in k]
    for filename in filenames:        
        dest_path_ = f"{dest_path}/{os.path.splitext(filename)[0]}.png"
        cairosvg.svg2png(url=f"{path_to_svg_files}/{filename}", write_to=dest_path_, scale=4, background_color="white")
  
def save_gif_from_pngs(path_to_png_files, gif_dest_path):
    pngs = sorted(os.listdir(path_to_png_files))
    filenames = [k for k in pngs if "png" in k]
    images = []
    for filename in filenames:
        im = imageio.imread(f"{path_to_png_files}/{filename}")
        images.append(im)
    imageio.mimsave(f"{gif_dest_path}", images, 'GIF', loop=0, fps=8)

def save_hq_video(path_to_outputs, iter_=1000):
    dest_path_png = f"{path_to_outputs}/png_files_ite{iter_}"
    os.makedirs(dest_path_png, exist_ok=True)

    svg_to_png(f"{path_to_outputs}/svg_logs/svg_step{iter_}", dest_path_png)

    gif_dest_path = f"{path_to_outputs}/HQ_gif.gif"
    save_gif_from_pngs(dest_path_png, gif_dest_path)
    print(f"GIF saved to [{gif_dest_path}]")
    
def save_hq_video2(path_to_outputs, iter_=1000):
    dest_path_png = f"{path_to_outputs}/png_files_ite{iter_}"
    os.makedirs(dest_path_png, exist_ok=True)

    svg_to_png(f"{path_to_outputs}/svg_logs/svg_step{iter_}", dest_path_png)

    gif_dest_path = f"{path_to_outputs}/HQ_gif2.gif"
    save_gif_from_pngs(dest_path_png, gif_dest_path)
    print(f"GIF saved to [{gif_dest_path}]")


def parse_semantic_txt(txt_path):
    """Analyze the semantic txt file to create a mapping from stroke indices to object names and a list of unique object names."""
    stroke_mapping = {}
    object_names = []
    
    if not os.path.exists(txt_path):
        print(f"Warning: Semantic file not found at {txt_path}. Skipping semantic GIF creation.")
        return {}, []

    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                
                parts = line.split('\t')
                if len(parts) < 2: parts = line.split()
                if len(parts) < 2: continue
                    
                obj_name = parts[0]
                if obj_name not in object_names:
                    object_names.append(obj_name)
                
                indices_str = parts[1].rstrip('.')
                try:
                    indices = [int(idx) for idx in indices_str.split(',')]
                    for idx in indices:
                        stroke_mapping[idx] = obj_name
                except ValueError:
                    print(f"Skipping line with invalid index format: {line}")
                    
        return stroke_mapping, object_names
    except Exception as e:
        print(f"Error reading semantic file: {e}")
        return {}, []

def save_semantic_gif_from_svgs(path_to_svg_files, semantic_txt_path, output_gif_path, w, h, fps=8):
    """
    Read SVGs, change colors based on semantics, render to temporary PNGs, combine into GIF, delete temporaries.
    """
    
    stroke_mapping, object_names = parse_semantic_txt(semantic_txt_path)
    if not stroke_mapping:
        return

    colors = [
        '#BD114A', '#09637E', '#408A71', '#FE9EC7', '#FF00FF', '#00FFFF',
        '#FFA500', '#800080', '#008080', '#A52A2A', '#FF1493'
    ]
    color_map = {name: colors[i % len(colors)] for i, name in enumerate(object_names)}

    base_dir = os.path.dirname(output_gif_path)
    temp_svg_dir = os.path.join(base_dir, "temp_semantic_svg")
    temp_png_dir = os.path.join(base_dir, "temp_semantic_png")
    os.makedirs(temp_svg_dir, exist_ok=True)
    os.makedirs(temp_png_dir, exist_ok=True)

    svgs = sorted([k for k in os.listdir(path_to_svg_files) if "svg" in k])
    
    ET.register_namespace('', "http://www.w3.org/2000/svg")
    shape_tags = {'path', 'line', 'polyline', 'polygon', 'circle', 'ellipse', 'rect'}

    print(f"Processing {len(svgs)} SVG frames to semantic colors...")
    
    for filename in svgs:
        in_path = os.path.join(path_to_svg_files, filename)
        out_path = os.path.join(temp_svg_dir, filename)
        
        try:
            tree = ET.parse(in_path)
            root = tree.getroot()
            
            stroke_idx = 0 
            
            for elem in root.iter():
                tag_name = elem.tag.split('}')[-1]
                if tag_name in shape_tags:
                    if stroke_idx in stroke_mapping:
                        obj_name = stroke_mapping[stroke_idx]
                        target_color = color_map[obj_name]
                        
                        if 'style' in elem.attrib:
                            style_str = elem.attrib['style']
                            style_str = re.sub(r'stroke\s*:\s*[^;]+;?', '', style_str)
                            elem.set('style', style_str)
                        
                        elem.set('stroke', target_color)
                        elem.set('stroke-width', '3.0') 
                    else:
                        elem.set('stroke', '#DDDDDD') 
                        elem.set('stroke-width', '0.5')
                        
                    stroke_idx += 1
            
            tree.write(out_path, encoding='utf-8', xml_declaration=True)
            
        except Exception as e:
            print(f"Error handling {filename}: {e}")

    print("Generating raster semantic PNGs (scale=4)...")
    svg_to_png(temp_svg_dir, temp_png_dir)
    save_gif_from_pngs(temp_png_dir, output_gif_path)

    shutil.rmtree(temp_svg_dir)
    shutil.rmtree(temp_png_dir)
    
    print(f"Congrats! Generated GIF: [{output_gif_path}]")

# Parse generated content from VLM

def parse_vlm_output_with_grid(vlm_text):
    parsed_data = {}
    
    # 1. Parse Identified Cells
    cells_section = re.search(r"Identified Cells:\s*\n(.*?)(?=\n\n|\nBounding[_ ]Box:)", vlm_text, re.DOTALL | re.IGNORECASE)
    if cells_section:
        for line in cells_section.group(1).strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            match = re.match(r"^([a-zA-Z0-9_\-\(\)]+)\s+\[(.*)\]", line)
            if match:
                obj_name = match.group(1)
                coords_str = match.group(2)
                
                coords = re.findall(r"\((\d+),\s*(\d+)\)", coords_str)
                coords = [(int(x), int(y)) for x, y in coords]
                
                if obj_name not in parsed_data:
                    parsed_data[obj_name] = {}
                parsed_data[obj_name]['cells'] = coords

    # 2. Parse Bounding Box
    bbox_section = re.search(r"Bounding[_ ]Box:\s*\n(.*)", vlm_text, re.DOTALL | re.IGNORECASE)
    if bbox_section:
        for line in bbox_section.group(1).strip().split('\n'):
            line = line.strip()
            if not line:
                continue

            match = re.match(r"^([a-zA-Z0-9_\-\(\)]+)\s+\[(.*)\]", line)
            if match:
                obj_name = match.group(1)
                bbox_str = match.group(2)
                
                bbox_num = re.findall(r"\d+", bbox_str)
                if len(bbox_num) == 4:
                    ymin, xmin, ymax, xmax = map(int, bbox_num)
                    if obj_name not in parsed_data:
                        parsed_data[obj_name] = {}
                    parsed_data[obj_name]['bbox'] = [ymin, xmin, ymax, xmax]
                    
    return parsed_data

def visualize_sketch_grounding(image_path_or_array, parsed_data, save_path=None, img_size=256, grid_dim=16):
    """
    Draw a grid of size grid_dim x grid_dim, color the cells, and draw bounding boxes on the image.
    Supports the save_path parameter to save the image directly to disk.
    """
    if image_path_or_array is None:
        img = Image.new('RGB', (img_size, img_size), color='white')
    elif isinstance(image_path_or_array, str):
        if not os.path.exists(image_path_or_array):
            print(f"[Error] Could not find the original image at: {image_path_or_array}")
            return
        img = Image.open(image_path_or_array).convert('RGB').resize((img_size, img_size))
    else:
        img = image_path_or_array

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img)
    
    cell_w = img_size / grid_dim
    cell_h = img_size / grid_dim
    
    for i in range(grid_dim + 1):
        ax.axhline(i * cell_h, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax.axvline(i * cell_w, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        
    fixed_colors = [
        '#e41a1c',  
        '#377eb8',  
        '#4daf4a',  
        '#984ea3', 
        '#ff7f00',  
        '#ffff33',  
        '#a65628',  
        '#f781bf', 
        '#999999',  
        '#1b9e77',  
        '#d95f02', 
        '#7570b3',  
        '#e7298a', 
        '#66a61e',  
        '#e6ab02', 
        '#a6761d'   
    ]
    
    for idx, (obj_name, data) in enumerate(parsed_data.items()):
        color = fixed_colors[idx % len(fixed_colors)]
        
        if 'cells' in data:
            for (cx, cy) in data['cells']:
                rect_cell = patches.Rectangle(
                    (cx * cell_w, cy * cell_h), cell_w, cell_h, 
                    linewidth=0, edgecolor='none', facecolor=color, alpha=0.15
                )
                ax.add_patch(rect_cell)
                
        if 'bbox' in data:
            ymin_1000, xmin_1000, ymax_1000, xmax_1000 = data['bbox']
            
            xmin_px = (xmin_1000 * img_size) / 1000.0
            ymin_px = (ymin_1000 * img_size) / 1000.0
            w_px = ((xmax_1000 - xmin_1000) * img_size) / 1000.0
            h_px = ((ymax_1000 - ymin_1000) * img_size) / 1000.0
            
            rect_box = patches.Rectangle(
                (xmin_px, ymin_px), w_px, h_px, 
                linewidth=2, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect_box)
            
            ax.text(
                xmin_px + 3, ymin_px + 15, f"{obj_name}", 
                bbox=dict(facecolor=color, alpha=0.8, edgecolor='none', boxstyle='round,pad=0.2'),
                color='white', fontsize=10, weight='bold'
            )
    ax.axis('off') 
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    plt.axis('on')
    plt.tight_layout()
    
    if save_path:
        output_dir = os.path.dirname(save_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"[SUCCESS] Saved result at: {save_path}")
    else:
        plt.show()
        
    plt.close(fig)

def save_bbox_to_txt(parsed_data, save_path):
    """
    Scale bounding box from [ymin, xmin, ymax, xmax] to [x, y, w, h] (divide by 4) 
    and save as a text file in the format: object\t[x, y, w, h]
    """
    # Automatically create directory if it doesn't exist
    output_dir = os.path.dirname(save_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        
    try:
        with open(save_path, 'w', encoding='utf-8') as f:
            for obj_name, data in parsed_data.items():
                if 'bbox' in data:
                    ymin, xmin, ymax, xmax = data['bbox']
                    
                    per_points_x = xmin / 4
                    per_points_y = ymin / 4
                    per_points_w = (xmax - xmin) / 4
                    per_points_h = (ymax - ymin) / 4
                    
                    xywh = [
                        str(per_points_x),
                        str(per_points_y),
                        str(per_points_w),
                        str(per_points_h)
                    ]
                    
                    # Format string '[x,y,w,h]'
                    bbox_str = '[' + ','.join(xywh) + ']'
                    
                    # Write to file in the format object\t[x, y, w, h]
                    f.write(f"{obj_name}\t{bbox_str}\n")
                    
        # print(f"[SUCCESS] Saved scaled bounding box file at: {save_path}")
    except Exception as e:
        print(f"[Error] {e}")
