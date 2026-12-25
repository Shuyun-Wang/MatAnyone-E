import os
import cv2
import tqdm
import time
import imageio
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

from matanyone_e.utils.download_util import load_file_from_url
from matanyone_e.utils.inference_utils import gen_dilate, gen_erosion, read_frame_from_videos

from matanyone_e.inference.inference_core import InferenceCore
from matanyone_e.utils.get_default_model import get_matanyone_e_model
from matanyone_e.utils.fuse_encoders import fuse_encoders
from matanyone_e.utils.device import get_default_device, safe_autocast_decorator

import warnings
warnings.filterwarnings("ignore")

device = get_default_device()
COMPILED_MODULES = ['pixel_encoder', 'mask_decoder', 'mask_encoder',                 
                    'pix_feat_proj', 'key_proj', 'object_transformer', 'object_summarizer',
                    'pixel_fuser', 'temp_sparity'] 

_interpolate = F.interpolate
def _interpolate_area_as_avgpool(input, size=None, scale_factor=None, mode='nearest', align_corners=None,
                                 recompute_scale_factor=None, antialias=False):
    if mode == 'area' and input.dim() == 4 and not recompute_scale_factor:
        H, W = input.shape[-2:]
        if size is not None and scale_factor is None:
            h, w = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        elif scale_factor is not None and size is None:  # as F.interpolate: out = floor(in * scale)
            sh, sw = (scale_factor, scale_factor) if isinstance(scale_factor, (int, float)) else scale_factor
            h, w = int(H * sh), int(W * sw)
        else:
            h = w = 0
        if 0 < h <= H and 0 < w <= W and (H > h or W > w):
            if H % h == 0 and W % w == 0:  # integer ratio: average pooling with that kernel
                return F.avg_pool2d(input, kernel_size=(H // h, W // w))
            x = F.adaptive_avg_pool2d(input, (H, w)) if W != w else input
            return F.adaptive_avg_pool2d(x, (h, w)) if H != h else x
    return _interpolate(input, size=size, scale_factor=scale_factor, mode=mode, align_corners=align_corners,
                        recompute_scale_factor=recompute_scale_factor, antialias=antialias)


def compile_speed_up(model):
    torch.set_float32_matmul_precision('high')        
    torch.backends.cudnn.benchmark = True             
    F.interpolate = _interpolate_area_as_avgpool     
    for name in COMPILED_MODULES:                     
        setattr(model, name, torch.compile(getattr(model, name), dynamic=False))
    return model

@torch.inference_mode()
@safe_autocast_decorator()
def main(input_path, mask_path, output_path, ckpt_path, n_warmup=10, r_erode=10, r_dilate=10, suffix="", save_image=False, max_size=-1, compile=True):

    # download ckpt for the first inference
    pretrain_model_url = "https://github.com/Shuyun-Wang/MatAnyone-E/releases/download/v1.0.0/matanyone_e.pth"
    if not os.path.exists(ckpt_path):
        ckpt_path = load_file_from_url(pretrain_model_url, 'pretrained_models')
    
    # load MatAnyone-E model
    matanyone_e = get_matanyone_e_model(ckpt_path, device)
    fuse_encoders(matanyone_e)
    if compile:
        compile_speed_up(matanyone_e)

    # init inference processor
    processor = InferenceCore(matanyone_e, cfg=matanyone_e.cfg)

    # inference parameters
    r_erode = int(r_erode)
    r_dilate = int(r_dilate)
    n_warmup = int(n_warmup)
    max_size = int(max_size)

    # load input frames
    vframes, fps, length, video_name = read_frame_from_videos(input_path)
    repeated_frames = vframes[0].unsqueeze(0).repeat(n_warmup, 1, 1, 1) # repeat the first frame for warmup
    vframes = torch.cat([repeated_frames, vframes], dim=0)
    length += n_warmup  # update length

    # resize if needed
    if max_size > 0:
        h, w = vframes.shape[-2:]
        min_side = min(h, w)
        if min_side > max_size:
            new_h = int(h / min_side * max_size)
            new_w = int(w / min_side * max_size)
            vframes = F.interpolate(vframes.float(), size=(new_h, new_w), mode="area")
            print(f'Resize to {new_h}x{new_w} for processing...')
        
    # set output paths
    os.makedirs(output_path, exist_ok=True)
    if suffix != "":
        video_name = f'{video_name}_{suffix}'
    if save_image:
        os.makedirs(f'{output_path}/{video_name}', exist_ok=True)
        os.makedirs(f'{output_path}/{video_name}/pha', exist_ok=True)
        os.makedirs(f'{output_path}/{video_name}/fgr', exist_ok=True)

    # load the first-frame mask
    mask = Image.open(mask_path).convert('L')
    mask = np.array(mask)

    bgr = (np.array([120, 255, 155], dtype=np.float32)/255).reshape((1, 1, 3)) # green screen to paste fgr
    bgr_t = torch.from_numpy(bgr).to(device) 
    objects = [1]

    # [optional] erode & dilate
    if r_dilate > 0:
        mask = gen_dilate(mask, r_dilate, r_dilate)
    if r_erode > 0:
        mask = gen_erosion(mask, r_erode, r_erode)

    mask = torch.from_numpy(mask).float().to(device)

    if max_size > 0:  # resize needed
        mask = F.interpolate(mask.unsqueeze(0).unsqueeze(0), size=(new_h, new_w), mode="nearest")
        mask = mask[0,0]

    # inference start
    phas = []
    fgrs = []
    step_ms = []
    sync = torch.cuda.synchronize if device.type == 'cuda' else (lambda: None)
    c255 = torch.tensor(255., device=device)
    pool = ThreadPoolExecutor(8) 
    for ti in tqdm.tqdm(range(length)):
        # load the image as RGB; normalization is done within the model
        image = vframes[ti].to(device).float() / c255

        if ti == 0:
            output_prob = processor.step(image, mask, objects=objects)      # encode given mask
            output_prob = processor.step(image, first_frame_pred=True)      # first frame for prediction
        else:
            if ti <= n_warmup:
                output_prob = processor.step(image, first_frame_pred=True)  # reinit as the first frame for prediction
            else:
                if ti == n_warmup + 51 and device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats()  # GPU memory: peak over the frames of the speed median
                sync(); t0 = time.perf_counter()
                output_prob = processor.step(image)
                sync(); step_ms.append((time.perf_counter() - t0) * 1000)

        # convert output probabilities to alpha matte
        mask = processor.output_prob_to_mask(output_prob)

        # DONOT save the warmup frame
        if ti > (n_warmup-1):
            pha = mask.unsqueeze(2)
            com = image.permute(1, 2, 0) * pha + bgr_t * (1 - pha)
            com_np = torch.round(torch.clamp(com * 255.0, 0, 255)).to(torch.uint8).cpu().numpy()
            pha = torch.round(torch.clamp(pha * 255.0, 0, 255)).to(torch.uint8).cpu().numpy()
            fgrs.append(com_np)
            phas.append(pha)
            if save_image:
                pool.submit(cv2.imwrite, f'{output_path}/{video_name}/pha/{str(ti-n_warmup).zfill(4)}.png', pha) 
                pool.submit(cv2.imwrite, f'{output_path}/{video_name}/fgr/{str(ti-n_warmup).zfill(4)}.png', com_np[..., ::-1]) 
                
    pool.shutdown()
    phas = np.array(phas)
    fgrs = np.array(fgrs)

    imageio.mimwrite(f'{output_path}/{video_name}_fgr.mp4', fgrs, fps=fps, quality=7)
    imageio.mimwrite(f'{output_path}/{video_name}_pha.mp4', phas, fps=fps, quality=7)
  
    if len(step_ms) > 50:
        ms = float(np.median(step_ms[50:]))
        if device.type == 'cuda':
            print(f'GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB peak (same frames as the speed)')
        print(f'model: {ms:.1f} ms/frame = {1000 / ms:.1f} FPS (median of {len(step_ms) - 50} frames)')

        
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input_path', type=str, default="inputs/video/test-sample1", help='Path of the input video or frame folder.')
    parser.add_argument('-m', '--mask_path', type=str, default="inputs/mask/test-sample1.png", help='Path of the first-frame segmentation mask.')
    parser.add_argument('-o', '--output_path', type=str, default="results/", help='Output folder. Default: results')
    parser.add_argument('-c', '--ckpt_path', type=str, default="pretrained_models/matanyone_e.pth", help='Path of the MatAnyone-E model.')
    parser.add_argument('-w', '--warmup', type=str, default="10", help='Number of warmup iterations for the first frame alpha prediction.')
    parser.add_argument('-e', '--erode_kernel', type=str, default="10", help='Erosion kernel on the input mask.')
    parser.add_argument('-d', '--dilate_kernel', type=str, default="10", help='Dilation kernel on the input mask.')
    parser.add_argument('--suffix', type=str, default="", help='Suffix to specify different target when saving, e.g., target1.')
    parser.add_argument('--save_image', action='store_true', default=False, help='Save output frames. Default: False')
    parser.add_argument('--max_size', type=str, default="-1", help='When positive, the video will be downsampled if min(w, h) exceeds. Default: -1 (means no limit)')
    parser.add_argument('--no_compile', action='store_true', default=False, help='MatAnyone-E: run the eager model instead of the compiled (C.) one.')

    args = parser.parse_args()

    main(input_path=args.input_path, \
         mask_path=args.mask_path, \
         output_path=args.output_path, \
         ckpt_path=args.ckpt_path, \
         n_warmup=args.warmup, \
         r_erode=args.erode_kernel, \
         r_dilate=args.dilate_kernel, \
         suffix=args.suffix, \
         save_image=args.save_image, \
         max_size=args.max_size, \
         compile=not args.no_compile)
