"""Use the pinned Transformers Llama primitives for a contiguous CPU partition."""

import hashlib
import os
import platform
import socket
from time import perf_counter

from .checkpoint import MODEL, REVISION, offline, verify_checkpoint

offline()

import numpy as np
import psutil
import torch
from safetensors import safe_open
from torch import nn
from transformers import LlamaConfig
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)

LAYERS = 30
CUT = 15
WIDTH = 576
VOCABULARY = 49152
MAX_PROMPT_TOKENS = 256
MAX_NEW_TOKENS = 128
EOS = 2
PROCESS = psutil.Process()
PROCESS.cpu_percent()


def identity(role):
    return {
        "role": role, "host": socket.gethostname(), "pid": os.getpid(),
        "platform": platform.system(), "revision": REVISION, "cpu_threads": torch.get_num_threads(),
    }


def resources():
    return {
        "cpu_pct": PROCESS.cpu_percent() / (psutil.cpu_count() or 1),
        "rss_bytes": PROCESS.memory_info().rss,
    }


def to_wire(tensor):
    return tensor.detach().contiguous().numpy().astype("<f4", copy=False).tobytes()


def from_wire(payload, shape):
    if len(payload) != 4 * int(np.prod(shape)):
        raise ValueError(f"Tamaño de tensor inesperado para shape={shape}.")
    values = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("El tensor contiene valores no finitos.")
    return torch.from_numpy(values.reshape(shape))


def cache_state(cache, *, digest=False):
    tensors = [(layer.keys, layer.values) for layer in cache.layers if layer.keys is not None]
    state = {
        "tokens": int(cache.get_seq_length()),
        "bytes": sum(t.numel() * t.element_size() for pair in tensors for t in pair),
        "shape": list(tensors[0][0].shape) if tensors else [],
        "layers": len(tensors),
    }
    if digest:
        state["sha256"] = [hashlib.sha256(to_wire(k) + to_wire(v)).hexdigest() for k, v in tensors]
    return state


def choose(logits):
    selected = int(logits.argmax(dim=-1).item())
    values, indices = logits.topk(5)
    probs = (values - logits.logsumexp(dim=-1)).exp()
    return selected, [
        {"id": i, "logit": v, "probability": p}
        for i, v, p in zip(indices[0].tolist(), values[0].tolist(), probs[0].tolist())
    ]


class Shard(nn.Module):
    def __init__(self, start, end):
        super().__init__()
        verify_checkpoint()
        self.start, self.end = start, end
        self.config = config = LlamaConfig.from_json_file(MODEL / "config.json")
        config._attn_implementation = "eager"
        if (config.num_hidden_layers, config.hidden_size, config.vocab_size,
                config.tie_word_embeddings) != (LAYERS, WIDTH, VOCABULARY, True):
            raise RuntimeError("La arquitectura del checkpoint no coincide con SmolLM2.")
        if (start, end) not in ((0, CUT), (CUT, LAYERS), (0, LAYERS)):
            raise ValueError("Partición de capas no válida.")
        with torch.device("meta"):
            self.layers = nn.ModuleList(LlamaDecoderLayer(config, i) for i in range(end - start))
            self.embedding = nn.Embedding(config.vocab_size, WIDTH, config.pad_token_id) if start == 0 else None
            self.norm = LlamaRMSNorm(WIDTH, eps=config.rms_norm_eps) if end == LAYERS else None
        self.rope = LlamaRotaryEmbedding(config)
        with safe_open(MODEL / "model.safetensors", framework="pt", device="cpu") as weights:
            for idx, layer in enumerate(self.layers, start=start):
                self._load(layer, weights, f"model.layers.{idx}.")
            if self.embedding is not None:
                self._load(self.embedding, weights, "model.embed_tokens.")
            if self.norm is not None:
                self._load(self.norm, weights, "model.norm.")
                if self.embedding is None:
                    self.register_buffer("output_weight", weights.get_tensor("model.embed_tokens.weight").float())
        self.eval()
        self.requires_grad_(False)

    @staticmethod
    def _load(module, weights, prefix):
        module.load_state_dict(
            {name: weights.get_tensor(prefix + name).float() for name in module.state_dict()},
            strict=True, assign=True,
        )

    @torch.inference_mode()
    def forward(self, data, cache, position, emit=None, inspect=None):
        if cache.get_seq_length() != position:
            raise ValueError("Posición absoluta incompatible con el estado de la KV cache.")
        if self.embedding is not None:
            hidden = self.embedding(data)
            if emit:
                emit("embedding", shape=list(hidden.shape), dtype="float32",
                     sample=hidden[0, -1, :16].tolist())
        else:
            hidden = data
        cache_position = torch.arange(position, position + hidden.shape[1], device=hidden.device)
        position_ids = cache_position.unsqueeze(0)
        mask = create_causal_mask(
            config=self.config, input_embeds=hidden, attention_mask=None,
            cache_position=cache_position, past_key_values=cache, position_ids=position_ids,
        )
        rope = self.rope(hidden, position_ids)
        for index, layer in enumerate(self.layers, start=self.start):
            start = perf_counter()
            captured = []
            hook = None
            if emit and index == inspect:
                hook = layer.self_attn.register_forward_hook(lambda _module, _args, output: captured.append(output[1]))
            try:
                hidden = layer(
                    hidden, attention_mask=mask, position_ids=position_ids,
                    past_key_value=cache, cache_position=cache_position,
                    position_embeddings=rope, use_cache=True,
                )
            finally:
                if hook is not None:
                    hook.remove()
            if emit:
                emit("layer", layer=index, duration_ms=(perf_counter() - start) * 1000,
                     shape=list(hidden.shape), rms=float(hidden.square().mean().sqrt()))
                if captured:
                    weights = captured[0]
                    q, k = weights.shape[-2:]
                    rows, cols = min(q, 24), min(k, 48)
                    emit("attention", layer=index, head=0, shape=list(weights.shape),
                         query_offset=position + q - rows, key_offset=k - cols,
                         values=weights[0, 0, -rows:, -cols:].tolist())
        if self.norm is None:
            return hidden
        tied_weight = self.embedding.weight if self.embedding is not None else self.output_weight
        return nn.functional.linear(self.norm(hidden)[:, -1, :], tied_weight)
