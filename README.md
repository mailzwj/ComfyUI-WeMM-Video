# ComfyUI-WeMM-Video

将 [WeMM-Video-9B](https://modelscope.cn/models/WeChat-Vision/WeMM-Video-9B)（Qwen3.5 9B 混合架构 + 视觉编码器 + Whisper 音频塔 + Q-Former）封装为 ComfyUI 节点，统一支持文本、图像、视频（含内嵌音轨）与独立音频的多模态理解与文本生成。

- 节点品牌：`L7 · `，分类 `L7/WeMM`
- 输出：生成文本 + （可选）thinking 推理过程
- 分词器、音频特征提取所需配置已内置本仓库，安装后无需额外下载依赖文件

已在 ComfyUI 0.48.0 + RTX 5090 上验证 bf16 / int8 / nvfp4 三种权重（纯文本、图像、无声视频路径）；nvfp4 权重的音频分支存在已知限制，见下文。

兼容 ComfyUI 0.48.0 及更早版本：0.48.0 起 ComfyUI 把解码 KV cache 交给 `ModelState` 管理，生成入口必须把 state 透传给底层 `generate`；旧版没有这套 API，节点会自动走原来的调用方式。

## Checkpoints 下载

| 来源 | 链接 |
| --- | --- |
| 魔搭 ModelScope | https://modelscope.cn/models/mailzwj/wemm-video-comfyui |
| 夸克网盘 | https://pan.quark.cn/s/76848ce4a31c |

| 文件 | 大小 | 说明 |
| --- | --- | --- |
| `WeMM-Video-9B-bf16.safetensors` | 约 19.5 GB | 官方精度，画质/数值基准 |
| `WeMM-Video-9B-int8_convrot.safetensors` | 约 11.7 GB | int8 旋转量化，显存占用更低 |
| `WeMM-Video-9B-nvfp4.safetensors` | 约 8.2 GB | NVFP4 量化，需 Blackwell 架构（RTX 50 系） |
| `WeMM-Video-9B-nvfp4-audio-bf16.safetensors` | 约 8.8 GB | 同上，但音频 Q-Former 保持 bf16（推荐，见“已知限制”） |

三个文件均为单文件 safetensors，量化版由 ComfyUI 原生 MixedPrecisionOps 加载，无需转换。4B 版本同理提供 `WeMM-Video-4B-nvfp4-audio-bf16.safetensors`。

## 安装

1. 将本仓库放入 `ComfyUI/custom_nodes/ComfyUI-WeMM-Video`。
2. 将下载的权重放到 `ComfyUI/models/LLM/WeMM-Video/`（`models/LLM` 下任意子目录均可被识别）。
3. 重启 ComfyUI。

依赖与 ComfyUI 本体一致（torch / tokenizers 等），无需额外 pip 安装。

## 节点

### L7 · WeMM Video Model Loader

下拉框列出 `models/LLM` 下的全部 `.safetensors`，文件名含 `wemm` 的排在最前。选中非 WeMM 权重会明确报错。

输出 `clip`（CLIP），供生成节点使用。

### L7 · WeMM Video Generate

| 输入 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `clip` | CLIP | — | 来自 Loader 节点 |
| `prompt` | 文本 | 空 | 用户问题/指令 |
| `images` | Autogrow IMAGE | 可选 | 最多 10 路，每张图独立送入 |
| `videos` | Autogrow VIDEO | 可选 | 最多 4 路，自动抽取帧并携带音轨 |
| `audios` | Autogrow AUDIO | 可选 | 最多 4 路，自动重采样为 16 kHz 单声道 |
| `max_length` | INT | 2048 | 最大生成 token 数 |
| `sampling_mode` | 动态组合 | `on` | `on`：温度 1.0 / top_k 20 / top_p 0.95 / min_p 0 / 重复 1.0 / presence 1.5 / seed 可调；`off`：贪婪解码 |
| `thinking` | BOOL | false | 开启后模型先输出推理过程，再给出答案 |
| `system_prompt` | 文本（高级） | `You are a helpful assistant.` | 系统提示词 |
| `use_video_audio` | BOOL（高级） | true | 是否使用视频内嵌音轨 |
| `fps` | FLOAT（高级） | 2.0 | 视频抽帧率 |
| `num_frames` | INT（高级） | 0 | 抽帧总数；0 表示按 fps 与时长自动计算 |
| `min_frames` / `max_frames` | INT（高级） | 4 / 128 | 抽帧数下限/上限（偶数对齐） |
| `total_pixels` / `min_pixels` | INT（高级） | 100663296 / 4096 | 单帧像素预算（按总像素均摊到各帧） |
| `timestamp_interval` | FLOAT（高级） | 1.0 | 音频时间戳标记的间隔（秒） |

输出：

- `text`：生成的文本（已剥离推理过程）
- `reasoning`：thinking 模式下 `</think>` 之前的内容；关闭 thinking 时为空

## 使用示例

- **文本问答**：只连 `clip` + `prompt`。
- **图像理解**：`LoadImage` → `images.image1`。
- **视频理解**：`LoadVideo` → `videos.video1`；视频自带音轨时默认同时输入音频，模型可同时描述画面与转写对白。
- **音频转写**：`LoadAudio` → `audios.audio1`，prompt 例如"这段音频说了什么？"。
- **深度思考**：打开 `thinking`，`reasoning` 输出推理链，`text` 输出最终答案；`max_length` 建议同步放大，避免答案被截断。

多路媒体可同时连接，按 `images` → `videos` → `audios` 的顺序送入模型。

## 说明

- 视频按 2 fps 均匀抽帧，两帧一组作为时间 patch，并在每组前插入 `<x.x seconds>` 时间戳；视频音轨按 0.1 s 窗口对齐到抽帧组，组间每 `timestamp_interval` 秒插入一次时间戳。
- 视频尺寸自适应缩放到 32 的倍数，单帧像素预算自动在总预算与最小值之间平衡。
- 独立音频按 30 s 分块提取 mel，单块 300 token；更长的音频会自动扩展。
- 生成文本中的 `<think>` 标签为普通词元，会保留在输出中，节点按 `</think>` 自动切分 `reasoning` 与 `text`。

## 已知限制：NVFP4 权重的音频分支

NVFP4 权重在导出时把音频 Q-Former 一起量化了。Q-Former 的 hidden 是上游原生的 **4104**（4096 + 8），不是 16 的倍数：ComfyUI 的 NVFP4 布局会把 weight / block scale 补齐到 4112，但 bias 仍保留 4104，NVFP4 GEMM 的 bias/shape 校验失败。表现：

- ComfyUI 0.46：`ValueError: Bias must be size 4112 but got 4104`，整个 prompt 中断；
- ComfyUI 0.48：带 bias 的 Linear 退化为 `aten.addmm` 反量化路径，不再报错，但 Q-Former 每次前向都要从 4 bit 反量化（更慢，且损失 bf16 原始精度）。

修复方向都是把音频分支还原为 bf16（语言塔、视觉塔、Whisper 编码器仍保持 NVFP4，尺寸 +0.6 GiB）。节点在加载旧 NVFP4 权重时会自动做一次降级并打印 warning（因此旧文件也不会再崩），推荐直接使用已修复的 `*-nvfp4-audio-bf16.safetensors`：

```
# 方案 A：修补现有 NVFP4 权重（不改动其它层，字节级保留原文件）
python tools/graft_nvfp4_audio_bf16.py \
    --nvfp4 models/LLM/WeMM-Video/WeMM-Video-9B-nvfp4.safetensors \
    --bf16  models/LLM/WeMM-Video/WeMM-Video-9B-bf16.safetensors \
    --out   models/LLM/WeMM-Video/WeMM-Video-9B-nvfp4-audio-bf16.safetensors

# 方案 B：用修复后的导出脚本从 bf16 单文件重导（不需要原始 HF 分片，
#         会自动跳过所有 16 未对齐的 Linear，并用带 bias 的自检复用真实 kernel）
python tools/pack_wemm_for_comfy.py quantize --src models/LLM/WeMM-Video/WeMM-Video-9B-bf16.safetensors --out-dir out --precision nvfp4
python tools/pack_wemm_for_comfy.py verify   --src models/LLM/WeMM-Video/WeMM-Video-9B-bf16.safetensors --out-dir out --precision nvfp4
```

`tools/audit_wemm_quant_alignment.py` 可列出某个 bf16 权重里所有必须保留 bf16 的 Linear（9B / 4B 均为 21 个）。

## 致谢

- 模型与推理逻辑：[WeChat-Vision/WeMM-Video-9B](https://modelscope.cn/models/WeChat-Vision/WeMM-Video-9B)
- 推理框架：[ComfyUI](https://github.com/comfyanonymous/ComfyUI)
