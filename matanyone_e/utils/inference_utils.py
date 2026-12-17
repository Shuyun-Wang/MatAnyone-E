import os
import cv2
import random
import numpy as np

import torch
import torchvision
import av
from concurrent.futures import ThreadPoolExecutor


IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
VIDEO_EXTENSIONS = ('.mp4', '.mov', '.avi', '.MP4', '.MOV', '.AVI')

def read_frame_from_videos(frame_root):
    if frame_root.endswith(VIDEO_EXTENSIONS):  # Video file path
        video_name = os.path.basename(frame_root)[:-4]
        with av.open(frame_root) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate)
            frames = np.stack([f.to_ndarray(format='rgb24') for f in container.decode(stream)])
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()  # TCHW, RGB, uint8
    else:
        video_name = os.path.basename(frame_root)
        fr_lst = sorted(os.listdir(frame_root))
        with ThreadPoolExecutor(16) as ex:
            frames = list(ex.map(lambda fr: cv2.imread(os.path.join(frame_root, fr))[...,[2,1,0]], fr_lst)) # RGB, HWC

        fps = 24
        frames = torch.from_numpy(np.array(frames)).permute(0, 3, 1, 2).contiguous()

    length = frames.shape[0]

    return frames, fps, length, video_name

def get_video_paths(input_root):
    video_paths = []
    for root, _, files in os.walk(input_root):
        for file in files:
            if file.lower().endswith(VIDEO_EXTENSIONS):
                video_paths.append(os.path.join(root, file))
    return sorted(video_paths)

def str_to_list(value):
    return list(map(int, value.split(',')))

def gen_dilate(alpha, min_kernel_size, max_kernel_size): 
    kernel_size = random.randint(min_kernel_size, max_kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size,kernel_size))
    fg_and_unknown = np.array(np.not_equal(alpha, 0).astype(np.float32))
    dilate = cv2.dilate(fg_and_unknown, kernel, iterations=1)*255
    return dilate.astype(np.float32)

def gen_erosion(alpha, min_kernel_size, max_kernel_size): 
    kernel_size = random.randint(min_kernel_size, max_kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size,kernel_size))
    fg = np.array(np.equal(alpha, 255).astype(np.float32))
    erode = cv2.erode(fg, kernel, iterations=1)*255
    return erode.astype(np.float32)
