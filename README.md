<div align="center">

# Multi-Object Vector Sketch Animation via Occlusion Resolution and Motion Planning Choreography

**Hien Trinh** · **Trung-Nghia Le**

[![Project Page](https://img.shields.io/badge/Project_Page-Visit-6C5CE7?style=for-the-badge&logo=githubpages&logoColor=white)](https://actrinh.github.io/OmniScribble/)
[![Code](https://img.shields.io/badge/Code-GitHub-111827?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ACTrinh/OmniScribble)

<img src="figure/teaser.png" alt="OmniScribble teaser showing multi-object vector sketch animations" width="100%">

</div>

## Abstract

Automatically animating multi-object vector sketches requires simultaneously understanding scene structure, resolving occlusions, and coordinating the motion of multiple interacting elements. We present **OmniScribble**, a framework that reconstructs complete, layer-wise vector objects from a single sketch and choreographs their motion from a natural-language instruction. Our approach first performs instruction-conditioned scene reasoning, object localization, layer decomposition, and occlusion-aware completion. It then combines object-level trajectory planning with a hybrid motion representation that supports both rigid transformations and non-rigid stroke deformation. Reference-based drift control, trajectory smoothing, and acceleration regularization preserve the identity and visual quality of the original drawing while producing coherent, temporally stable animation. OmniScribble turns a static multi-object sketch into an editable vector animation while retaining the sparse, expressive character of hand-drawn input.

## Highlights

- **Occlusion-aware reconstruction** recovers complete vector objects before motion is introduced.
- **Motion planning choreography** coordinates multiple objects from a natural-language prompt.
- **Hybrid motion representation** combines rigid object transforms with non-rigid stroke deformation.
- **Sketch-preserving optimization** reduces visual drift and promotes smooth, stable motion.

## Methodology

<p align="center">
  <img src="figure/pipeline.png" alt="OmniScribble methodology pipeline" width="100%">
</p>

OmniScribble has two stages. Stage 1 reasons about the scene, decomposes it into layers, and completes regions hidden by occlusion. Stage 2 initializes object trajectories, models rigid and non-rigid motion, then optimizes the full animation with composition-aware and temporal objectives.

## Installation

Clone the repository and create a dedicated **conda environment**:

```bash
git clone https://github.com/ACTrinh/OmniScribble.git
cd OmniScribble

conda create -n omniscribble python=3.10 -y
conda activate omniscribble
pip install -r requirements.txt
```

For GPU acceleration, install the PyTorch build that matches your CUDA driver. The current development setup uses CUDA 12.4:

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
```

Live scene reasoning requires a Gemini API key. Place it in your environment before running a non-cached pipeline:

```bash
export GEMINI_API_KEY="your_api_key"
```

On Windows PowerShell, use `$env:GEMINI_API_KEY="your_api_key"` instead.

## Quick Start

Launch the interactive interface:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Then open [http://localhost:8000](http://localhost:8000). To run the command-line pipeline on a bundled example:

```bash
python auto_pipeline.py --sketch image1 --num_frames 20 --num_iter 500
```

Use `--skip_animate` to stop after scene decomposition and trajectory generation, or `--use_mock` when matching cached model responses are available.

## Project Page & Comparison Gallery

The project page is published at **[actrinh.github.io/OmniScribble](https://actrinh.github.io/OmniScribble/)**. Its galleries are data-driven: media is grouped by filename prefix and added to the site at build time.

```text
project-site/
├── comparisons/          # sketch-based models
│   ├── park.svg
│   ├── park_livesketch.gif
│   ├── park_flipsketch.gif
│   └── park_ours.gif
├── comparisons_video/    # video generation models
│   ├── balloon.svg
│   ├── balloon_dynami.mp4
│   ├── balloon_cogvideo.mp4
│   └── balloon_ours.gif
└── occlusion/            # occluded-object comparisons
    ├── traffic.svg
    ├── traffic_mosketch.gif
    └── traffic_ours.gif
```

Run `node scripts/build-project-page.mjs` after adding media. New filename prefixes create new samples, and every discovered result is displayed without HTML changes.

## Acknowledgements

This repository contains the reference implementation and project page for OmniScribble. More pretrained assets, comparison animations, and evaluation material will be released here.

