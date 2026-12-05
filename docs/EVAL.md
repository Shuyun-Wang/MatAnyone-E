# Evaluation Documentation

This document shows the way to reproduce the quantitative results in our paper on two synthetic benchmarks ([YouTubeMatte](https://github.com/pq-yang/MatAnyone/tree/main?tab=readme-ov-file#youtubematte-dataset) and [VideoMatte](https://github.com/PeterL1n/RobustVideoMatting/blob/master/documentation/training.md#evaluation)) and one real benchmark ([CRGNN](https://github.com/TiantianWang/VideoMatting-CRGNN)). *If the link for CRGNN expires, we save a local copy for research purposes [here](https://drive.google.com/drive/folders/1OGIOcPwCekp26F2crQ8sx370crJSOtKN?usp=drive_link).*

The batch inference scripts run the eager model (`--no_compile`), so no `torch.compile` warm-up is needed for every video. Remove `--no_compile` in the scripts to evaluate the compiled model (C.).

## YouTubeMatte

### Preparation
* [YouTubeMatte.zip (6.24G)](https://drive.google.com/file/d/1IEH0RaimT_hSp38AWF6wuwNJzzNSHpJ4/view?usp=drive_link)
* [YouTubeMatte_first_frame_seg_mask.zip (310K)](https://drive.google.com/file/d/1Zpa7SB7VZmkvRDiehVC-c_0dmFWXdfzK/view?usp=drive_link)

To run the inference scripts, your files should be arranged as:
```
data
   |- YouTubeMatte_first_frame_seg_mask   # for inference only
   |- YouTubeMatte
        |- youtubematte_1920x1080
```

### Batch Inference

```shell
# hr: youtubematte_1920x1080
bash evaluation/infer_batch_hr_yt.sh
```

### Evaluation
To run the evaluation scripts, your files should be arranged as:

```
data
   |- YouTubeMatte
        |- youtubematte_1920x1080

   |- results
        |- youtubematte_1920x1080
```

```shell

# hr: youtubematte_1920x1080
python evaluation/eval_hr.py \
    --pred-dir ./data/results/youtubematte_1920x1080 \
    --true-dir ./data/YouTubeMatte/youtubematte_1920x1080 
```

## VideoMatte

### Preparation
* [videomatte_1920x1080.tar (2.2G)](https://robustvideomatting.blob.core.windows.net/eval/videomatte_1920x1080.tar)
* [VideoMatte_first_frame_seg_mask.zip (416K)](https://drive.google.com/file/d/1kN5gX4NAEa4HG-k2ir8kPcEp_18DbDHt/view?usp=drive_link)

To run the inference scripts, your files should be arranged as:
```
data
   |- VideoMatte_first_frame_seg_mask   # for inference only
   |- VideoMatte
        |- videomatte_1920x1080
```

### Batch Inference

```shell
# hr: videomatte_1920x1080
bash evaluation/infer_batch_hr_vm.sh
```

### Evaluation
To run the evaluation scripts, your files should be arranged as:

```
data
   |- VideoMatte
        |- videomatte_1920x1080

   |- results
        |- videomatte_1920x1080
```

```shell
# hr: videomatte_1920x1080
python evaluation/eval_hr.py \
    --pred-dir ./data/results/videomatte_1920x1080 \
    --true-dir ./data/VideoMatte/videomatte_1920x1080 
```

## CRGNN

### Preparation
* [real_human_data](https://www.dropbox.com/sh/23uvsue5we7e7b5/AAB4GSSWIaKiSouvN3wuWiwWa?dl=0)
* [CRGNN_first_frame_seg_mask.zip (151K)](https://drive.google.com/file/d/1cDSf1kO_tdWy-q3CuX4IfuZ16ZYEER-d/view?usp=sharing)

To run the inference scripts, your files should be arranged as:
```
data
   |- crgnn   
     |- alpha
     |- image_allframe
     |- mask              # first frame seg mask
```

### Batch Inference

```shell
bash evaluation/infer_batch_crgnn.sh
```

### Evaluation
To run the evaluation scripts, your files should be arranged as:

```
data
   |- crgnn
        |- alpha

   |- results
        |- crgnn
```

```shell
python evaluation/eval_crgnn.py \
    --pred-dir ./data/results/crgnn \
    --true-dir ./data/crgnn/alpha 
```
