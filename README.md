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
    <a href="https://huggingface.co/spaces/PeiqingYang/MatAnyone" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-yellow"></a>
    <img src="https://visitor-badge.laobi.icu/badge?page_id=Shuyun-Wang.MatAnyone-E&left_text=Visitors&left_color=%23555555&right_color=%233977dd">
</h4>

<img width="100%" src="assets/teaser.webp" alt="4K speed race: MatAnyone 2 at 2.4 FPS vs MatAnyone-E at 52.6 FPS on one H200">

<strong>MatAnyone-E</strong> achieves a <strong>21.9×</strong> speedup and a <strong>30.3×</strong> reduction in peak GPU memory usage over MatAnyone 2 at 4K. It can matte <strong>native 4K</strong> video at <strong>52.6 FPS</strong> on a single H200 GPU using only <strong>2.63 GB</strong> of GPU memory, while preserving fine details.

:movie_camera: More results on the <a href="https://shuyun-wang.github.io/projects/MatAnyone-E/" target="_blank">project page</a>.

---
</div>

## 📮 Update
- [2026.12] We further accelerated inference with engineering optimizations. Pull the latest code to try it out!
- [2026.12] TensorRT-optimized MatAnyone-E achieves 71.7 FPS at 1080p on an RTX 3080. Thanks, Jonathan! See [MatAnyone-E-Fast](https://github.com/jonadshead/MatAnyone-E-Fast).
- [2026.12] 🎉 MatAnyone-E is accepted by ICLR 2027. 
- [2026.12] Launched the Hugging Face demo.
- [2026.12] Released the inference code and checkpoints.
- [2026.10] Launched the project page and repository.

## 🏄🏻‍♀️ TODO
- [x] Paper on arXiv
- [x] Inference code and checkpoints
- [x] Hugging Face demo
- [ ] ComfyUI custom node

## 🔎 Overview
![overview](assets/overview.jpg)

MatAnyone-E builds upon MatAnyone 2 and improves efficiency through three key designs:
- **Sparse Memory Propagation.** A low-resolution matching pass identifies uncertain query locations (*query pruning*) and their relevant memory locations (*memory pruning*). High-resolution matching is then performed only between the selected queries and retained memory locations.
- **Lightweight decoder.** Designed based on stage-wise latency profiling and trained through feature distillation from the original decoder.
- **Agentic Execution Optimization.** A coding agent finds, implements, and tests faster ways to execute the model on the GPU, such as operator fusion and layout optimization, and we select the changes to adopt.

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
Download [matanyone_e.pth](https://github.com/Shuyun-Wang/MatAnyone-E/releases/download/v1.0.0/matanyone_e.pth) to the `pretrained_models` folder (pretrained model can also be automatically downloaded during the first inference).

The directory structure will be arranged as:
```
pretrained_models
   |- matanyone_e.pth
```

### Quick Test
We provide some examples in the [`inputs`](./inputs) folder. **For each run, we take a video and its first-frame segmentation mask as input.** The segmentation mask could be obtained from interactive segmentation models such as [SAM2 demo](https://huggingface.co/spaces/fffiloni/SAM2-Image-Predictor). For example, the directory structure can be arranged as:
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
- Use `--max-size` to limit the shorter side of the input video. By default, no resolution limit is applied.

Or you may directly run via CLI command:
```shell
uv run matanyone_e -i inputs/video/test-sample2.mp4 -m inputs/mask/test-sample2.png
```
Run `matanyone_e --help` for a full list of options.

## 📊 Evaluation
Please refer to the [evaluation documentation](docs/EVAL.md) for details.

## ⚡ Efficiency
Inference speed (FPS) and peak GPU memory usage on a single NVIDIA H200 NVL GPU.

| Resolution | MatAnyone 2 (FPS) | **MatAnyone-E (FPS)** | MatAnyone 2 (GB) | **MatAnyone-E (GB)** |
|:--|--:|--:|--:|--:|
| 1024×1024 | 51.9 | **172.0** | 1.64 | **0.48** |
| 1920×1080 | 23.3 | **134.0** | 5.50 | **0.79** |
| 2560×1440 | 10.1 | **94.0** | 16.23 | **1.33** |
| 3840×2160 | 2.4 | **52.6** | 79.69 | **2.63** |

MatAnyone-E achieves **134.0 FPS at 1080p** and **52.6 FPS at native 4K** on a single H200 GPU.

## 📑 Citation
If you find our repo useful for your research, please consider citing our paper:

```bibtex
@inproceedings{wang2026matanyonee,
  title={{MatAnyone-E}: Sparse Memory Propagation for Efficient High-Resolution Video Matting},
  author={Wang, Shuyun and Zhou, Shangchen and Yang, Peiqing and Dai, Yuekun and Yu, Xin and Loy, Chen Change},
  booktitle={International Conference on Learning Representations},
  year={2027}
}
```

## 📝 License
This project is licensed under <a rel="license" href="./LICENSE">NTU S-Lab License 1.0</a>. Redistribution and use should follow this license.

## 👏 Acknowledgement
This project is built upon [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) and [MatAnyone](https://github.com/pq-yang/MatAnyone). Thanks for their excellent work!

## 📧 Contact
If you have any questions, please feel free to contact us at `shuyun.wang@uq.edu.au`.
