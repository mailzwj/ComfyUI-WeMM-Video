import math

import numpy as np
import torch
from scipy.signal import resample_poly

AUDIO_RATE = 16000
CHUNK_SAMPLES = 480000
MEL_STEP = 300


def frame_indices(total_frames, count):
    return np.linspace(0, total_frames - 1, count, dtype=int).tolist()


def audio_samples(audio, pcm16):
    waveform = audio["waveform"]
    rate = int(audio["sample_rate"])
    if waveform.ndim == 2:
        waveform = waveform[None]
    samples = waveform.to(torch.float32).mean(dim=1)[0].numpy()
    if rate <= 0:
        raise ValueError("Audio sampling rate must be positive")
    if rate != AUDIO_RATE:
        divisor = math.gcd(rate, AUDIO_RATE)
        samples = resample_poly(samples, AUDIO_RATE // divisor, rate // divisor)
    samples = np.asarray(samples, dtype=np.float32)
    if pcm16:
        # Standalone audio goes through a PCM16 WAV in the reference stack.
        samples = np.clip(np.rint(samples * 32768.0), -32768, 32767) / 32768.0
    if samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Audio must contain finite, nonempty samples")
    return samples


def mel_features(samples, extractor):
    if len(samples) < AUDIO_RATE:
        samples = np.pad(samples, (0, AUDIO_RATE - len(samples)))
    chunks = []
    for start in range(0, len(samples), CHUNK_SAMPLES):
        chunk = torch.from_numpy(np.ascontiguousarray(samples[start:start + CHUNK_SAMPLES])).view(1, 1, -1)
        chunks.append(extractor(chunk))
    return torch.cat(chunks, 0)


def timestamp_groups(count, window, duration, interval):
    # Balanced timestamp blocks over the real audio duration, padded tail on the last one.
    padded_duration = count * window
    duration = min(float(duration), padded_duration)
    effective = max(1, min(count, math.ceil(duration / window - 1e-9)))
    sample_fps = 1 / interval
    groups = max(1, math.ceil(duration * sample_fps - 1e-9))
    base, remainder = divmod(effective, groups)
    sizes = [base] * groups
    step = groups / remainder if remainder else 0
    for i in range(1, remainder + 1):
        sizes[min(groups - 1, math.floor(i * step) - 1)] += 1
    sizes[-1] += count - effective
    return sizes, [index / sample_fps for index in range(groups)]


def video_audio_groups(pair_count, sampled_fps, audio_count, window):
    # float32 boundaries, clamped to the sampled audio; matches the reference padded tail.
    boundary = torch.floor(torch.arange(1, pair_count, dtype=torch.float32) * (2 / sampled_fps / window)).long()
    bounds = [0, *boundary.clamp(0, audio_count).tolist(), audio_count]
    return [b - a for a, b in zip(bounds, bounds[1:])]
