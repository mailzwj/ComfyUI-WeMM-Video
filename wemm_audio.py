import torch
import torch.nn.functional as F

import comfy.ldm.modules.attention
import comfy.ops

AUDIO_DIM = 1280
AUDIO_HEADS = 20
AUDIO_LAYERS = 32
AUDIO_FF = 5120
AUDIO_POSITIONS = 1500
AUDIO_WINDOW = 0.1

QFORMER_DIM = 4104
QFORMER_HEADS = 12
QFORMER_ENCODER = 1280
QFORMER_INTERMEDIATE = 12288
QFORMER_OUT = 4096
QFORMER_EPS = 1e-12

MEL_CHUNK_BATCH = 16


def _attention(q, k, v, heads):
    return comfy.ldm.modules.attention.optimized_attention(q, k, v, heads)


class WemmLayerNorm(torch.nn.Module):
    def __init__(self, dim, eps, device=None, dtype=None):
        super().__init__()
        self.gamma = torch.nn.Parameter(torch.empty(dim, device=device, dtype=dtype))
        self.beta = torch.nn.Parameter(torch.empty(dim, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, (x.shape[-1],), self.gamma, self.beta, self.eps)


class WemmAudioAttention(torch.nn.Module):
    def __init__(self, dim, heads, dtype, device, operations):
        super().__init__()
        self.q_proj = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.k_proj = operations.Linear(dim, dim, bias=False, dtype=dtype, device=device)
        self.v_proj = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.out_proj = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.heads = heads

    def forward(self, x):
        return self.out_proj(_attention(self.q_proj(x), self.k_proj(x), self.v_proj(x), self.heads))


class WemmAudioLayer(torch.nn.Module):
    def __init__(self, dim, heads, ff, dtype, device, operations):
        super().__init__()
        self.self_attn = WemmAudioAttention(dim, heads, dtype, device, operations)
        self.self_attn_layer_norm = operations.LayerNorm(dim, dtype=dtype, device=device)
        self.fc1 = operations.Linear(dim, ff, dtype=dtype, device=device)
        self.fc2 = operations.Linear(ff, dim, dtype=dtype, device=device)
        self.final_layer_norm = operations.LayerNorm(dim, dtype=dtype, device=device)

    def forward(self, x):
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class _WemmBertSelfAttention(torch.nn.Module):
    def __init__(self, query_dim, key_dim, heads, dtype, device, operations):
        super().__init__()
        self.query = operations.Linear(query_dim, query_dim, dtype=dtype, device=device)
        self.key = operations.Linear(key_dim, query_dim, dtype=dtype, device=device)
        self.value = operations.Linear(key_dim, query_dim, dtype=dtype, device=device)
        self.heads = heads

    def forward(self, x, encoder=None):
        src = x if encoder is None else encoder
        return _attention(self.query(x), self.key(src), self.value(src), self.heads)


class _WemmBertOutput(torch.nn.Module):
    def __init__(self, dim, dtype, device, operations):
        super().__init__()
        self.dense = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.LayerNorm = WemmLayerNorm(dim, QFORMER_EPS, device=device, dtype=dtype)

    def forward(self, x, residual):
        return self.LayerNorm(residual + self.dense(x))


class WemmBertAttention(torch.nn.Module):
    def __init__(self, query_dim, key_dim, heads, dtype, device, operations):
        super().__init__()
        self.self = _WemmBertSelfAttention(query_dim, key_dim, heads, dtype, device, operations)
        self.output = _WemmBertOutput(query_dim, dtype, device, operations)

    def forward(self, x, encoder=None):
        return self.output(self.self(x, encoder), x)


class _WemmBertIntermediate(torch.nn.Module):
    def __init__(self, dim, intermediate, dtype, device, operations):
        super().__init__()
        self.dense = operations.Linear(dim, intermediate, dtype=dtype, device=device)

    def forward(self, x):
        return F.gelu(self.dense(x))


class _WemmOutputQuery(torch.nn.Module):
    def __init__(self, dim, intermediate, dtype, device, operations):
        super().__init__()
        self.dense = operations.Linear(intermediate, dim, dtype=dtype, device=device)
        self.LayerNorm = WemmLayerNorm(dim, QFORMER_EPS, device=device, dtype=dtype)

    def forward(self, x, residual):
        return self.LayerNorm(residual + self.dense(x))


class WemmBertLayer(torch.nn.Module):
    def __init__(self, dtype, device, operations):
        super().__init__()
        self.attention = WemmBertAttention(QFORMER_DIM, QFORMER_DIM, QFORMER_HEADS, dtype, device, operations)
        self.crossattention = WemmBertAttention(QFORMER_DIM, QFORMER_ENCODER, QFORMER_HEADS, dtype, device, operations)
        self.intermediate_query = _WemmBertIntermediate(QFORMER_DIM, QFORMER_INTERMEDIATE, dtype, device, operations)
        self.output_query = _WemmOutputQuery(QFORMER_DIM, QFORMER_INTERMEDIATE, dtype, device, operations)

    def forward(self, x, encoder):
        x = self.crossattention(self.attention(x), encoder)
        return self.output_query(self.intermediate_query(x), x)


class WemmBertEmbeddings(torch.nn.Module):
    def __init__(self, dtype, device):
        super().__init__()
        self.LayerNorm = WemmLayerNorm(QFORMER_DIM, QFORMER_EPS, device=device, dtype=dtype)
        self.register_buffer("position_ids", torch.empty(1, 512, dtype=torch.long), persistent=True)

    def forward(self, query_embeds):
        return self.LayerNorm(query_embeds)


class WemmBertEncoder(torch.nn.Module):
    def __init__(self, dtype, device, operations):
        super().__init__()
        self.layer = torch.nn.ModuleList([WemmBertLayer(dtype, device, operations) for _ in range(2)])

    def forward(self, x, encoder):
        for layer in self.layer:
            x = layer(x, encoder)
        return x


class WemmBert(torch.nn.Module):
    def __init__(self, dtype, device, operations):
        super().__init__()
        self.embeddings = WemmBertEmbeddings(dtype, device)
        self.encoder = WemmBertEncoder(dtype, device, operations)

    def forward(self, query_embeds, encoder_hidden_states):
        return self.encoder(self.embeddings(query_embeds), encoder_hidden_states)


class WemmQFormer(torch.nn.Module):
    def __init__(self, dtype, device, operations):
        super().__init__()
        self.bert = WemmBert(dtype, device, operations)

    def forward(self, query_embeds, encoder_hidden_states):
        return self.bert(query_embeds, encoder_hidden_states)


class WemmAudioClip:
    __slots__ = ("mel", "groups", "tokens")

    def __init__(self, mel, groups):
        self.mel = mel
        self.groups = list(groups)
        self.tokens = None


class WemmAudioTower(torch.nn.Module):
    def __init__(self, dtype, device, operations, output_dim=QFORMER_OUT):
        super().__init__()
        self.output_dim = output_dim
        self.conv1 = operations.Conv1d(128, AUDIO_DIM, 3, padding=1, dtype=dtype, device=device)
        self.conv2 = operations.Conv1d(AUDIO_DIM, AUDIO_DIM, 3, stride=2, padding=1, dtype=dtype, device=device)
        self.embed_positions = operations.Embedding(AUDIO_POSITIONS, AUDIO_DIM, dtype=dtype, device=device)
        self.layers = torch.nn.ModuleList([
            WemmAudioLayer(AUDIO_DIM, AUDIO_HEADS, AUDIO_FF, dtype, device, operations) for _ in range(AUDIO_LAYERS)
        ])
        self.layer_norm = operations.LayerNorm(AUDIO_DIM, dtype=dtype, device=device)
        self.qformer = WemmQFormer(dtype, device, operations)
        self.q_tokens = torch.nn.Parameter(torch.empty(1, 1, QFORMER_DIM, device=device, dtype=dtype))
        self.audio_proj = operations.Linear(QFORMER_DIM, output_dim, dtype=dtype, device=device)

    def forward(self, mel):
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        x = x + comfy.ops.cast_to_input(self.embed_positions.weight[:x.shape[1]], x)
        for layer in self.layers:
            x = layer(x)
        x = self.layer_norm(x)

        # Q-Former reads 0.1s windows of encoder frames, one query token per window.
        b = x.shape[0]
        kernel = round(AUDIO_POSITIONS * AUDIO_WINDOW / 30)
        windows = F.unfold(x.transpose(1, 2).unsqueeze(2), kernel_size=(1, kernel), stride=(1, kernel))
        windows = windows.view(b, AUDIO_DIM, kernel, -1).permute(0, 3, 2, 1).reshape(-1, kernel, AUDIO_DIM)
        query = self.q_tokens.expand(windows.shape[0], -1, -1)
        out = self.audio_proj(self.qformer(query, windows))
        return out.reshape(b, -1, self.output_dim)

    def encode(self, clip, device, dtype):
        if clip.tokens is None:
            mel = clip.mel.to(device=device, dtype=dtype)
            chunks = [self(mel[start:start + MEL_CHUNK_BATCH]) for start in range(0, mel.shape[0], MEL_CHUNK_BATCH)]
            clip.tokens = torch.cat(chunks, 0).reshape(-1, self.output_dim)
        return clip.tokens
