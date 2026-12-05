<div align="center">
<div style="text-align: center;">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="./assets/matanyone_e_logo_dark.png">
        <img src="./assets/matanyone_e_logo.png" alt="MatAnyone-E Logo" width="433">
    </picture>
    <h2>Sparse Memory Propagation for Efficient High-Resolution Video Matting</h2>
</div>

<div>
    <a href='https://shuyun-wang.github.io/' target='_blank'>Shuyun Wang</a><sup>1,2</sup>&emsp;
    <a href='https://shangchenzhou.com/' target='_blank'>Shangchen Zhou</a><sup>2†</sup>&emsp;
    <a href='https://pq-yang.github.io/' target='_blank'>Peiqing Yang</a><sup>2</sup>&emsp;
    <a href='https://ykdai.github.io/' target='_blank'>Yuekun Dai</a><sup>2</sup>&emsp;
    <a href='https://xinyu-au.github.io/' target='_blank'>Xin Yu</a><sup>3*</sup>&emsp;
    <a href='https://www.mmlab-ntu.com/person/ccloy/' target='_blank'>Chen Change Loy</a><sup>2*</sup>
</div>
<div>
    <sup>1</sup>The University of Queensland&emsp;
    <sup>2</sup>S-Lab, Nanyang Technological University&emsp;
    <sup>3</sup>University of Adelaide
    <br>
    <sup>†</sup>Project lead&emsp;<sup>*</sup>Corresponding authors
</div>

<h4>
    <a href="https://shuyun-wang.github.io/projects/MatAnyone-E/" target='_blank'><img src="https://img.shields.io/badge/😈-Project%20Page-blue"></a>
    <a href="https://arxiv.org/abs/2610.35724" target='_blank'><img src="https://img.shields.io/badge/arXiv-2610.35724-b31b1b.svg"></a>
    <a href="https://shuyun-wang.github.io/projects/MatAnyone-E/#demo" target='_blank'><img src="https://img.shields.io/badge/Demo%20Video-%23FF0000.svg?logo=YouTube&logoColor=white"></a>
    <img src="https://img.shields.io/badge/Demo-%F0%9F%A4%97%20Hugging%20Face%20(coming%20soon)-blue">
    <img src="https://visitor-badge.laobi.icu/badge?page_id=Shuyun-Wang.MatAnyone-E&left_text=Visitors&left_color=%23555555&right_color=%233977dd">
</h4>

<img width="100%" src="assets/teaser.webp" alt="4K speed race: MatAnyone 2 at 2.4 FPS vs MatAnyone-E(C.) at 33.9 FPS on one H200">

<strong>MatAnyone-E achieves a 6.1× speedup and a 13.1× reduction in peak GPU memory usage over MatAnyone 2 at 4K. It can matte native 4K video at 33.9 FPS on a single H200 (with torch.compile) using only 3.2 GB of GPU memory, while preserving fine details such as hair strands.</strong>

:movie_camera: More results on the <a href="https://shuyun-wang.github.io/projects/MatAnyone-E/" target="_blank">project page</a>.

---
</div>

## 📮 Update
- [2026.12] Released inference code and checkpoints.
- [2026.10] Launched the project page and repository.

## 🏄🏻‍♀️ TODO
- [x] Paper on arXiv
- [x] Inference code and checkpoints
- [ ] Hugging Face demo
- [ ] ComfyUI custom node

## 🔎 Overview
![overview](assets/overview.jpg)

MatAnyone-E builds upon MatAnyone 2 and improves efficiency through two key designs:
- **Sparse Memory Propagation.** A low-resolution matching pass identifies uncertain query locations (*query pruning*) and their relevant memory locations (*memory pruning*). High-resolution matching is then performed only between the selected queries and retained memory locations.
- **Lightweight decoder.** Designed based on stage-wise latency profiling and trained through feature distillation from the original decoder.

## 🔧 Installation

### Conda
1. Clone Repo
```bash
git clone https://github.com/Shuyun-Wang/MatAnyone-E
cd MatAnyone-E
```
2. Create Conda Environment and Install Dependencies
```bash
# create new conda env
conda create -n matanyone_e python=3.10 -y
conda activate matanyone_e
# install python dependencies
pip install -e .
```

### uv
You may also install via [uv](https://docs.astral.sh/uv/).
```bash
# create a new project and add matanyone_e
uv init my-matting-project && cd my-matting-project
uv add matanyone_e@git+https://github.com/Shuyun-Wang/MatAnyone-E.git
```

## 🔥 Inference

### Download Model
Download [matanyone_e.pth](https://github.com/Shuyun-Wang/MatAnyone-E/releases/download/v1.0.0/matanyone_e.pth) to the `pretrained_models` folder (it is also downloaded automatically on the first run):
```
pretrained_models
   |- matanyone_e.pth
```

### Quick Test
We provide some examples in the [`inputs`](./inputs) folder. **For each run, we take a video and its first-frame segmentation mask as input.** <u>The segmentation mask could be obtained from interactive segmentation models such as [SAM2 demo](https://huggingface.co/spaces/fffiloni/SAM2-Image-Predictor)</u>. For example, the directory structure can be arranged as:
```
inputs
   |- video
      |- test-sample1          # folder containing all frames
      |- test-sample2.mp4      # .mp4, .mov, .avi
   |- mask
      |- test-sample1.png      # mask for target person(s)
      |- test-sample2.png    
```
Run the following command to try it out:
```shell
# input format: video folder
python inference_matanyone_e.py -i inputs/video/test-sample1 -m inputs/mask/test-sample1.png

# input format: mp4
python inference_matanyone_e.py -i inputs/video/test-sample2.mp4 -m inputs/mask/test-sample2.png
```
- The results will be saved in the `results` folder, including the foreground output video and the alpha output video.
- If you want to save the results as per-frame images, you can set `--save_image`.
- By default, inference runs with `torch.compile` (**Ours (C.)** in the table below). The initial frames may take longer due to compilation overhead. Add `--no_compile` (CLI: `--no-compile`) to run inference in eager mode.

Or you may directly run via CLI command:
```shell
uv run matanyone_e -i inputs/video/test-sample2.mp4 -m inputs/mask/test-sample2.png
```
Run `matanyone_e --help` for a full list of options.

## 📊 Evaluation
Please refer to the [evaluation documentation](docs/EVAL.md).


## ⚡ Efficiency
Inference speed (FPS) and peak GPU memory usage on a single NVIDIA H200 NVL GPU. (C.) denotes inference with `torch.compile`.

| Resolution | MatAnyone 2 (FPS) | **Ours (FPS)** | **Ours (C.) (FPS)** | MatAnyone 2 (GB) | **Ours (GB)** | **Ours (C.) (GB)** |
|:--|--:|--:|--:|--:|--:|--:|
| 1024×1024 | 51.9 | 69.9 | **131.2** | 1.60 | 0.90 | **0.52** |
| 1920×1080 | 23.3 | 45.8 | **97.2** | 5.50 | 1.65 | **1.09** |
| 2560×1440 | 10.1 | 29.4 | **62.2** | 16.20 | 2.78 | **1.74** |
| 3840×2160 | 2.4 | 14.5 | **33.9** | 79.69 | 6.07 | **3.18** |

With `torch.compile`, MatAnyone-E achieves **97.2 FPS at 1080p** and **33.9 FPS at 4K** on a single H200 GPU.

## 📑 Citation
If you find our repo useful for your research, please consider citing our paper:

```bibtex
@article{wang2026matanyone,
  title={{MatAnyone-E}: Sparse Memory Propagation for Efficient High-Resolution Video Matting},
  author={Wang, Shuyun and Zhou, Shangchen and Yang, Peiqing and Dai, Yuekun and Yu, Xin and Loy, Chen Change},
  journal={arXiv preprint arXiv:2610.35724},
  year={2026}
}
```

## 📝 License
This project is licensed under <a rel="license" href="./LICENSE.txt">NTU S-Lab License 1.0</a>. Redistribution and use should follow this license.

## 👏 Acknowledgement
This project is built upon [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) and [MatAnyone](https://github.com/pq-yang/MatAnyone). Thanks for their excellent work!

## 📧 Contact
If you have any questions, please feel free to contact us at `shuyun.wang@uq.edu.au`.
