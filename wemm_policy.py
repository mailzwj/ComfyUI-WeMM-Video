import math

import comfy.text_encoders.qwen_vl

DEFAULT_FPS = 2.0
DEFAULT_MIN_FRAMES = 4
DEFAULT_MAX_FRAMES = 128
DEFAULT_TOTAL_PIXELS = 100663296
DEFAULT_MIN_PIXELS = 4096


def frame_count(total_frames, original_fps, fps, num_frames, min_frames, max_frames):
    if total_frames < 2:
        raise ValueError("Video needs at least two frames")
    lower = math.ceil(min_frames / 2) * 2
    upper = min(max_frames, total_frames) // 2 * 2
    desired = num_frames if num_frames else total_frames / original_fps * fps
    return int(min(max(desired, lower), upper, total_frames)) // 2 * 2


def resize_size(num_frames, height, width, total_pixels, min_pixels):
    # Per-frame cap from the reference recipe, then the Qwen video budget over all frames.
    maximum = int(max(min(768 * 32**2, total_pixels / num_frames * 2), int(min_pixels * 1.05)))
    return comfy.text_encoders.qwen_vl.qwen2vl_video_smart_resize(
        num_frames, height, width, factor=32, min_pixels=num_frames * min_pixels, max_pixels=num_frames * maximum)
