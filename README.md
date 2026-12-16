<div align="center">

# Multi-Object Vector Sketch Animation via Occlusion Resolution and Motion Planning Choreography

**Hien Trinh**<sup>1,2</sup> · **[Trung-Nghia Le](https://ltnghia.github.io/)**<sup>1,2,*</sup>

<sup>1</sup> University of Science, Ho Chi Minh City, Vietnam
<sup>2</sup> Vietnam National University, Ho Chi Minh City, Vietnam  
<sup>*</sup> Corresponding author

[![Project Page](https://img.shields.io/badge/Project_Page-Visit-6C5CE7?style=for-the-badge&logo=githubpages&logoColor=white)](https://actrinh.github.io/OmniScribble/)
[![Code](https://img.shields.io/badge/Code-GitHub-111827?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ACTrinh/OmniScribble)
[![Paper](https://img.shields.io/badge/Paper-arXiv-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.05301)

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
### Install PyDiffVG

```bash
git clone https://github.com/BachiLi/diffvg.git
cd diffvg
git submodule update --init --recursive
python setup.py install
```

### Download Checkpoint

Download the pre-trained model weights from Hugging Face before running the pipeline:

```bash
pip install -U "huggingface_hub[cli]"
hf download ali-vilab/text-to-video-ms-1.7b --local-dir ./text-to-video-ms-1.7b
```

## Quick Start

Launch the interactive interface:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Then open [http://localhost:8000](http://localhost:8000). 
Run this command to get the animation of one sketch:

```bash
python animate_omniscribble.py \
    --sketch 'physic' \
    --caption 'A ball rolls down the ramp, strikes the box and pushes it along the ground before both stop.' \
    --num_frames 20
```

## Acknowledgements

This project builds upon and takes inspiration from wonderful open-source works in vector sketch reasoning and generation:

* [MoSketch](https://www.google.com/search?q=https://github.com/example/mosketch)
* [Live-Sketch](https://www.google.com/search?q=https://github.com/example/live-sketch)
* [FlipSketch](https://www.google.com/search?q=https://github.com/example/flipsketch)
* [ModelScope Text-to-Video](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b) for providing the foundational video model checkpoint.

We thank all authors for sharing their open-source implementations and model weights.
