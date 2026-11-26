import os

import torch
from tokenizers import Tokenizer

from comfy.audio_encoders.whisper import WhisperFeatureExtractor

from . import wemm_media, wemm_policy
from .wemm_audio import WemmAudioClip

AUDIO_WINDOW = 0.1

SPECIAL_TOKENS = (
    "vision_start", "vision_end", "image_pad", "video_pad",
    "audio_start", "audio_end", "audio_pad",
)


class WemmTokenizer:
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        tokenizer_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "tokenizer", "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.extractor = WhisperFeatureExtractor(n_mels=128)
        self.vocab_size = self.tokenizer.get_vocab_size()
        self.special = {name: self.tokenizer.token_to_id("<|{}|>".format(name)) for name in SPECIAL_TOKENS}
        for name, token_id in self.special.items():
            if token_id is None:
                raise ValueError("WeMM tokenizer is missing <|{}|>".format(name))

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, token_ids, skip_special_tokens=True):
        return self.tokenizer.decode([int(t) for t in token_ids], skip_special_tokens=skip_special_tokens)

    def state_dict(self):
        return {}

    def _image_block(self, image):
        return [self.special["vision_start"], {"type": "image", "data": image}, self.special["vision_end"]]

    def _video_block(self, video, fps, num_frames, min_frames, max_frames, total_pixels, min_pixels,
                     timestamp_interval, use_video_audio):
        components = video.get_components()
        frames = components.images
        if frames.dtype != torch.float32:
            frames = frames.float()
        total = int(frames.shape[0])
        origin_fps = float(components.frame_rate)
        count = wemm_policy.frame_count(total, origin_fps, fps, num_frames, min_frames, max_frames)
        indices = wemm_media.frame_indices(total, count)
        pairs = count // 2
        height, width = wemm_policy.resize_size(count, int(frames.shape[1]), int(frames.shape[2]),
                                                total_pixels, min_pixels)

        clip = None
        groups = [0] * pairs
        if use_video_audio and components.audio is not None:
            samples = wemm_media.audio_samples(components.audio, pcm16=False)
            mel = wemm_media.mel_features(samples, self.extractor)
            audio_count = mel.shape[0] * wemm_media.MEL_STEP
            duration = len(samples) / wemm_media.AUDIO_RATE
            groups = wemm_media.video_audio_groups(pairs, count / duration, audio_count, AUDIO_WINDOW)
            clip = WemmAudioClip(mel, groups)

        block = []
        for pair in range(pairs):
            left, right = indices[2 * pair], indices[2 * pair + 1]
            # Bundled audio uses the pair midpoint on the mean index, plain video averages per-frame times.
            seconds = (left + right) / (2 * origin_fps) if clip is not None else (left / origin_fps + right / origin_fps) / 2
            block.extend(self.encode("<{:.1f} seconds>".format(seconds)))
            block.append(self.special["vision_start"])
            block.append({"type": "video", "data": frames[indices[2 * pair:2 * pair + 2]], "size": (height, width)})
            if clip is not None and groups[pair] > 0:
                block.append({"type": "audio", "data": clip, "group": pair})
            block.append(self.special["vision_end"])
        return block

    def _audio_block(self, audio, timestamp_interval):
        samples = wemm_media.audio_samples(audio, pcm16=True)
        mel = wemm_media.mel_features(samples, self.extractor)
        count = mel.shape[0] * wemm_media.MEL_STEP
        duration = len(samples) / wemm_media.AUDIO_RATE
        sizes, times = wemm_media.timestamp_groups(count, AUDIO_WINDOW, duration, timestamp_interval)
        clip = WemmAudioClip(mel, sizes)
        block = [self.special["audio_start"]]
        for group, (seconds, size) in enumerate(zip(times, sizes)):
            block.extend(self.encode("<{:.1f} seconds>".format(seconds)))
            if size > 0:
                block.append({"type": "audio", "data": clip, "group": group})
        block.append(self.special["audio_end"])
        return block

    def tokenize_with_weights(self, text, return_word_ids=False, images=None, videos=None, audios=None,
                              thinking=False, system_prompt="", fps=wemm_policy.DEFAULT_FPS,
                              num_frames=0, min_frames=wemm_policy.DEFAULT_MIN_FRAMES,
                              max_frames=wemm_policy.DEFAULT_MAX_FRAMES,
                              total_pixels=wemm_policy.DEFAULT_TOTAL_PIXELS,
                              min_pixels=wemm_policy.DEFAULT_MIN_PIXELS,
                              timestamp_interval=1.0, use_video_audio=True, **kwargs):
        sequence = self.encode("<|im_start|>system\n" + system_prompt + "<|im_end|>\n<|im_start|>user\n")
        blocks = [self._image_block(image) for image in images or []]
        blocks += [
            self._video_block(video, fps, num_frames, min_frames, max_frames, total_pixels, min_pixels,
                              timestamp_interval, use_video_audio)
            for video in videos or []
        ]
        blocks += [self._audio_block(audio, timestamp_interval) for audio in audios or []]
        for block in blocks:
            sequence += block
            sequence += self.encode("\n")
        sequence += self.encode(text)
        sequence += self.encode("<|im_end|>\n<|im_start|>assistant\n")
        sequence += self.encode("<think>\n" if thinking else "<think>\n\n</think>\n\n")

        if return_word_ids:
            batch = [(token, 1.0, index + 1) for index, token in enumerate(sequence)]
        else:
            batch = [(token, 1.0) for token in sequence]
        return {"wemm": [batch]}
