from __future__ import annotations

# Our code is based on MoSketch (https://github.com/jyliu-98/MoSketch), we really thank them for their codes.
from paint_omniscribble import Painter, PainterOptimizer
from losses import SDSVideoLoss
import utils
import os
import torch
import pydiffvg
from tqdm import tqdm
from pytorch_lightning import seed_everything
import argparse
import shutil
import json
from bernstein_smooth import (
    arap_loss, endpoint_preservation_loss, get_lambda_arap,
    shape_preservation_loss, trajectory_preservation_loss,
)
from vuds_loss import TWGADPLoss

def parse_arguments():
    parser = argparse.ArgumentParser()

    # General
    parser.add_argument("--input_dir", type=str, default="./data/processed")
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--sketch", type=str, default="physic")
    parser.add_argument("--caption", type=str, default="A ball rolls down the ramp, strikes the box and pushes it along the ground before both stop.")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--num_frames", type=int, default=20)
    parser.add_argument("--num_iter", type=int, default=500, help="Number of training iterations")
    parser.add_argument("--prompt_id", type=str, default="", help="Prompt variant subfolder (e.g. p1, p2).")

    # Motion Refinement Network
    # Transformer
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--head_num", type=int, default=4)
    parser.add_argument("--att_dim", type=int, default=64)
    parser.add_argument("--layer_num", type=int, default=2)
    # positional encodings in Transformer in Motion Refinement Network.
    # ref paper: "Transformer-based stroke relation encoding for online handwriting and sketches"
    # this encoding scheme replace spatial encodings in Cartesian Coordinates (x, y) to Polar Coordinates (angle, distance)
    parser.add_argument("--rpr_dis_alpha", type=int, default=5, help="parameter of distance")
    parser.add_argument("--rpr_dis_beta", type=int, default=20, help="parameter of distance")
    parser.add_argument("--rpr_dis_gamma", type=int, default=40, help="parameter of distance")
    parser.add_argument("--rpr_dis_regionnum", type=int, default=50, help="number of distance position")
    parser.add_argument("--rpr_angle", type=int, default=40, help="number of angle position")
    # MLP architecture (points)
    parser.add_argument("--predict_global_frame_deltas", type=float, default=1,
                        help="whether to predict a global delta per frame, the value is the weight of the output")
    parser.add_argument("--predict_only_global", action='store_true', help="whether to predict only global deltas")
    parser.add_argument("--inter_dim", type=int, default=128)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--normalize_input", type=int, default=0)
    parser.add_argument("--translation_layer_norm_weight", type=int, default=0)
    # transformation parameter scale weight
    parser.add_argument("--rotation_weight", type=float, default=0.01,
                        help="Scale factor for global transform matrix 'rotation' terms")
    parser.add_argument("--scale_weight", type=float, default=0.05,
                        help="Scale factor for global transform matrix 'scale' terms")
    parser.add_argument("--shear_weight", type=float, default=0.1,
                        help="Scale factor for global transform matrix 'shear' terms")
    parser.add_argument("--max_refinement_px", type=float, default=6.0,
                        help="Maximum learned displacement from the planned trajectory")
    parser.add_argument("--max_line_refinement_px", type=float, default=0.75,
                        help="Maximum displacement for rope/string/cable/wire strokes")
    parser.add_argument("--translation_weight", type=float, default=1,
                        help="Scale factor for global transform matrix 'translation' terms")
    parser.add_argument("--move_scale", type=float, default=1, help="Scale factor for glob")

    # Diffusion related & Losses
    parser.add_argument(
        "--model_name",
        type=str,
        default=os.environ.get("OMNISCRIBBLE_MODEL_PATH", "./text-to-video-ms-1.7b"),
    )
    parser.add_argument("--guidance_scale", type=float, default=30)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--render_size_h", type=int, default=256)
    parser.add_argument("--render_size_w", type=int, default=256)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--sds_timestep_low", type=int, default=50) 
    parser.add_argument("--same_noise_for_frames", action="store_true", help="sample noise for one frame and repeat across all frames")
    parser.add_argument("-augment_frames", type=bool, default=True, help="whether to randomely augment the frames to prevent adversarial results")
    parser.add_argument("--use_xformers", action="store_true", help="Enable xformers for unet")
    parser.add_argument("--del_text_encoders", action="store_true", help="delete text encoder and tokenizer after encoding the prompts")
    parser.add_argument("--loss_node_weight", type=float, default=1.0,
                        help="loss weight for decomposed instructions with one object")
    parser.add_argument("--loss_edge_weight", type=float, default=1.0,
                        help="loss weight for decomposed instructions with at least two objects")

    # Optimization related
    parser.add_argument("--lr_base_global", type=float, default=0.0001, help="Base learning rate for the global path")
    parser.add_argument("--lr_local", type=float, default=0.005)
    parser.add_argument("--lr_init", type=float, default=0.002)
    parser.add_argument("--lr_final", type=float, default=0.0008)
    parser.add_argument("--lr_delay_mult", type=float, default=0.1)
    parser.add_argument("--lr_delay_steps", type=float, default=100)
    parser.add_argument("--free_motion_floor", type=float, default=0.2)
    
    
    parser.add_argument("--lambda_arap", type=float, default=0.05)
    parser.add_argument("--arap_warmup_steps", type=float, default=0.1,
                        help="ARAP warmup: fraction of num_iter in [0,1], otherwise absolute steps")
    parser.add_argument("--lambda_traj", type=float, default=50.0,
                        help="Weight for direct control-point trajectory preservation")
    parser.add_argument("--lambda_endpoint", type=float, default=200.0,
                        help="Additional weight for rope/string endpoint preservation")
    parser.add_argument("--arap_ramp_steps", type=float, default=0.15,
                        help="ARAP ramp: fraction of num_iter in [0,1], otherwise absolute steps")
    parser.add_argument("--lambda_shape", type=float, default=0.05,
                        help="Weight for semantic-object shape preservation")

    # Display related
    parser.add_argument("--display_iter", type=int, default=50)
    parser.add_argument("--save_vid_iter", type=int, default=100)

    # Annealing
    parser.add_argument("--mu_0",            type=float, default=0.05)
    parser.add_argument("--reference_decay_floor", type=float, default=1.0)
    parser.add_argument("--alpha",           type=float, default=0.7)
    parser.add_argument("--ema_beta",        type=float, default=0.95)
    parser.add_argument("--bern_degree",     type=int,   default=6)
    parser.add_argument("--residual_weight", type=float, default=0.1)
    parser.add_argument("--n_fourier_freqs", type=int,   default=2)
    parser.add_argument("--progress_file",   type=str,   default=None, help="Path to write JSON progress (optional)")
    parser.add_argument("--anneal_warmup_frac", type=float, default=0.1, help="Fraction of total iterations to warmup annealing (3.1)")
    
    args = parser.parse_args()
    seed_everything(args.seed)
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pydiffvg.set_use_gpu(torch.cuda.is_available())

    return args


if __name__ == "__main__":
    cfg = parse_arguments()

    def write_progress(progress, status):
        if not cfg.progress_file:
            return
        progress_path = os.path.abspath(cfg.progress_file)
        os.makedirs(os.path.dirname(progress_path), exist_ok=True)
        temp_path = progress_path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as progress_file:
            json.dump({"progress": int(progress), "status": status}, progress_file)
        os.replace(temp_path, progress_path)

    write_progress(1, "Loading animation model and Stage 2-4 results...")
    sketch_name = cfg.sketch
    cfg.input_folder = os.path.join(cfg.input_dir, sketch_name)
    # ── Resolve prompt variant subfolder ──────────────────────────────
    if cfg.prompt_id:
        variant_dir = os.path.join(cfg.input_folder, cfg.prompt_id)
        if not os.path.isdir(variant_dir):
            raise FileNotFoundError(
                f"Prompt variant folder not found: {variant_dir}"
            )
        cfg.variant_folder = variant_dir   # where semantic/traj/decomp live
    else:
        cfg.variant_folder = cfg.input_folder  # legacy flat layout

    cfg.output_folder = os.path.join(cfg.output_dir, sketch_name)
    os.makedirs(cfg.output_folder, exist_ok=True)
    os.makedirs(f"{cfg.output_folder}/svg_logs", exist_ok=True)
    os.makedirs(f"{cfg.output_folder}/mp4_logs", exist_ok=True)

    print("=" * 50)
    print("caption:", cfg.caption)
    print("=" * 50)

    # Everything about rasterization and curves is defined in the Painter class
    painter = Painter(cfg, num_frames=cfg.num_frames, device=cfg.device)
    optimizer = PainterOptimizer(cfg, painter)
    data_augs = utils.get_augmentations(cfg)

    # Save the static input separately from the planned motion preview.
    frames_tensor, frames_svg, points_init_frame = painter.render_frames_to_tensor_direct_optim()
    output_vid_path = f"{cfg.output_folder}/input_vid.mp4"
    utils.save_mp4_from_tensor(frames_tensor, output_vid_path)

    sds_loss = TWGADPLoss(
        cfg,
        device   = cfg.device,
        mu_0     = cfg.mu_0,
        alpha    = cfg.alpha,
        reference_decay_floor = cfg.reference_decay_floor,
        ema_beta = cfg.ema_beta,
    )
    print(f"[DEBUG] TWGADPLoss mu_0={cfg.mu_0} alpha={cfg.alpha} ema_beta={cfg.ema_beta}")
    def to_model_frames(video):
        frames = video.unsqueeze(0).permute(0, 1, 4, 2, 3)
        return frames.repeat(cfg.batch_size, 1, 1, 1, 1)

    with torch.no_grad():
        reference_vid, _, reference_points = painter.render_frames_to_tensor(
            use_refinement=False)
        node_reference_frames = {
            prompt: to_model_frames(painter.render_frames_to_tensor(
                stroke_ids, use_refinement=False)[0])
            for prompt, stroke_ids in painter.node_prompt_index.items()
        }
        edge_reference_frames = {
            prompt: to_model_frames(painter.render_frames_to_tensor(
                stroke_ids, use_refinement=False)[0])
            for prompt, stroke_ids in painter.edge_prompt_index.items()
        }
    reference_frames = to_model_frames(reference_vid)

    t_range = tqdm(range(cfg.num_iter + 1))
    utils.save_mp4_from_tensor(reference_vid, f"{cfg.output_folder}/init_vid.mp4")
    for step in t_range:
        logs = {}
        optimizer.zero_grad_()
        loss = 0

        # global ================================================================================================
        vid_tensor_g, frames_svg_g, new_points_g = painter.render_frames_to_tensor(
            step=step, num_iter=cfg.num_iter)
        x = vid_tensor_g.unsqueeze(0).permute(0, 1, 4, 2, 3).repeat(cfg.batch_size, 1, 1, 1, 1)
        if cfg.augment_frames:
            augmented_pair = data_augs(torch.cat([x.squeeze(0), reference_frames.squeeze(0)]))
            x_aug = augmented_pair[:cfg.num_frames].unsqueeze(0)
            reference_frames_aug = augmented_pair[cfg.num_frames:].unsqueeze(0)
        else:
            x_aug = x
            reference_frames_aug = reference_frames
            
        lambda_now = get_lambda_arap(step, cfg)
        loss_sds = sds_loss(
            x_aug, cfg.caption, step=step,
            reference_x=reference_frames_aug, ema_key="global")
        loss += loss_sds.detach()
        backward_loss = loss_sds

        if lambda_now > 0:
            loss_arap = arap_loss(new_points_g, reference_points) * lambda_now
            loss += loss_arap.detach()
            backward_loss = backward_loss + loss_arap

        if cfg.lambda_shape > 0:
            loss_shape = shape_preservation_loss(
                new_points_g, painter.semanticinput_index,
                reference_points=reference_points) * cfg.lambda_shape
            loss += loss_shape.detach()
            backward_loss = backward_loss + loss_shape

        if cfg.lambda_traj > 0:
            loss_traj = trajectory_preservation_loss(
                new_points_g, reference_points, painter.canvas_height
            ) * cfg.lambda_traj
            loss += loss_traj.detach()
            backward_loss = backward_loss + loss_traj

        if cfg.lambda_endpoint > 0:
            loss_endpoint = endpoint_preservation_loss(
                new_points_g, reference_points, painter.semanticinput_index,
                painter.semantic_names, painter.canvas_height
            ) * cfg.lambda_endpoint
            loss += loss_endpoint.detach()
            backward_loss = backward_loss + loss_endpoint

        backward_loss.backward()

        # node ================================================================================================
        # SDS for decomposed instructions with one object.
        for k, v in painter.node_prompt_index.items():
            vid_tensor, frames_svg, new_points = painter.render_frames_to_tensor(
                v, step=step, num_iter=cfg.num_iter)
            x = to_model_frames(vid_tensor)
            node_reference = node_reference_frames[k]
            if cfg.augment_frames:
                augmented_pair = data_augs(torch.cat([
                    x.squeeze(0), node_reference.squeeze(0)]))
                x_aug = augmented_pair[:cfg.num_frames].unsqueeze(0)
                node_reference_aug = augmented_pair[cfg.num_frames:].unsqueeze(0)
            else:
                x_aug = x
                node_reference_aug = node_reference

            loss_sds = sds_loss(
                x_aug, k, step=step, reference_x=node_reference_aug,
                ema_key=f"node:{k}")
            loss_sds = loss_sds * cfg.loss_node_weight / len(painter.node_prompt_index)
            loss += loss_sds.detach()
            loss_sds.backward()

        # edge ================================================================================================
        # SDS for decomposed instructions with at least two objects.
        for k, v in painter.edge_prompt_index.items():
            vid_tensor, frames_svg, new_points = painter.render_frames_to_tensor(
                v, step=step, num_iter=cfg.num_iter)
            x = to_model_frames(vid_tensor)
            edge_reference = edge_reference_frames[k]
            if cfg.augment_frames:
                augmented_pair = data_augs(torch.cat([
                    x.squeeze(0), edge_reference.squeeze(0)]))
                x_aug = augmented_pair[:cfg.num_frames].unsqueeze(0)
                edge_reference_aug = augmented_pair[cfg.num_frames:].unsqueeze(0)
            else:
                x_aug = x
                edge_reference_aug = edge_reference

            loss_sds = sds_loss(
                x_aug, k, step=step, reference_x=edge_reference_aug,
                ema_key=f"edge:{k}")
            loss_sds = loss_sds * cfg.loss_edge_weight / len(painter.edge_prompt_index)
            loss += loss_sds.detach()
            loss_sds.backward()
            

        t_range.set_postfix({'loss': loss.item()})

        # step ================================================================================================
        optimizer.step_()
        logs.update({loss: loss.detach().cpu().item()})
        optimizer.update_lr()
        logs.update({"lr_points": optimizer.get_lr("points"), "step": step})
        write_progress(
            min(98, 2 + round(96 * step / max(1, cfg.num_iter))),
            f"Optimizing animation ({step}/{cfg.num_iter})...",
        )

        if step % cfg.save_vid_iter == 0:
            utils.save_mp4_from_tensor(vid_tensor_g, f"{cfg.output_folder}/mp4_logs/{step}.mp4")
            utils.save_vid_svg(frames_svg_g, f"{cfg.output_folder}/svg_logs", step, painter.canvas_width, painter.canvas_height)

            if step > 0:
                painter.log_state(f"{cfg.output_folder}/models/")
        
    # Saves a high quality .gif from the final SVG frames
    shutil.rmtree(f"{cfg.output_folder}/models")
    utils.save_hq_video(cfg.output_folder, iter_=cfg.num_iter)
    write_progress(100, "Animation complete")
