"""Fast single-token decode for the Qwen3(-VL) text decoder.

Profiling the stock transformers decode loop on an RTX 3050 laptop GPU under
Windows showed ~93 ms per token, from two causes:

* ~2,100 CUDA kernel launches per token at ~29 us each (WDDM driver), i.e.
  ~60 ms of pure CPU launch overhead, and
* bf16 weight streaming: ~24 ms of matmul per token at ~140 GB/s.

This module fixes both, in the style of gpt-fast:

* **int4 weight-only quantization** (asymmetric, group size 32, round-to-
  nearest) of the MLP projections and the LM head, about 80% of the weight
  bytes, using PyTorch's tinygemm kernel (``_weight_int4pack_mm``). Attention
  projections stay bf16 to protect quality.
* **One CUDA graph per token.** The decode step (embedding, 28 layers, final
  norm, LM head, greedy argmax) runs on static input/output tensors and a
  static KV cache, so a token costs a single ``graph.replay()``. One graph is
  captured per context bucket (512/1024/2048), so attention only scans the
  active part of the cache.
* **Grouped-query attention without K/V expansion.** ``scaled_dot_product_
  attention`` with an explicit mask and ``enable_gqa`` falls back to its math
  kernel, which repeats K/V per query head and upcasts them to fp32 over the
  whole cache in every layer (~25 ms/token here). Instead the query heads are
  grouped per KV head and attend with two small bf16 batched matmuls.

For text tokens all three M-RoPE axes carry the same position, so Qwen3-VL's
interleaved M-RoPE reduces exactly to standard RoPE here. Prefill (images,
DeepStack injection) stays on the transformers code path, which reads the
cached prefix from and writes the new suffix back into the same static KV
buffers, so the two paths share one cache.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from torch import nn

log = logging.getLogger("rtma.llm.fast")


class Int4Linear(nn.Module):
    """Weight-only int4 linear layer (tinygemm layout)."""

    def __init__(self, weight: torch.Tensor, group_size: int = 32, inner_k_tiles: int = 8, rows_per_chunk: int = 8192):
        super().__init__()
        n, k = weight.shape
        self.in_features, self.out_features, self.group_size = k, n, group_size
        # Quantize in row chunks: float32 temporaries for the 151k-row LM head
        # would otherwise need ~4 GB, and on Windows an allocation peak above
        # physical VRAM silently spills into (slow) shared system memory.
        q_u8, scales, zeros = [], [], []
        for r in range(0, n, rows_per_chunk):
            w = weight[r : r + rows_per_chunk].detach().float().reshape(-1, k // group_size, group_size)
            mx, mn = w.amax(-1, keepdim=True), w.amin(-1, keepdim=True)
            scale = (mx - mn).clamp(min=1e-6) / 15.0
            q = ((w - mn) / scale).round().clamp(0, 15).to(torch.uint8).reshape(-1, k)
            q_u8.append(q[:, ::2] << 4 | q[:, 1::2])
            scales.append(scale.reshape(-1, k // group_size, 1).to(torch.bfloat16))
            zeros.append((mn + scale * 8.0).reshape(-1, k // group_size, 1).to(torch.bfloat16))
            del w, mx, mn, scale, q
        packed = torch.ops.aten._convert_weight_to_int4pack(torch.cat(q_u8), inner_k_tiles)
        sz = torch.cat([torch.cat(scales), torch.cat(zeros)], 2).transpose(0, 1).contiguous()
        self.register_buffer("packed", packed, persistent=False)
        self.register_buffer("scales_and_zeros", sz, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        y = torch.ops.aten._weight_int4pack_mm(x.reshape(-1, shape[-1]).to(torch.bfloat16).contiguous(), self.packed, self.group_size, self.scales_and_zeros)
        return y.reshape(*shape[:-1], self.out_features)


def quantize_text_mlp_and_head(model, group_size: int = 32) -> int:
    """Replace the text decoder's MLP projections and the LM head with int4
    layers, in place (the transformers prefill path uses them too). Returns
    the number of bytes freed."""
    before = torch.cuda.memory_allocated()
    lm = model.model.language_model
    for layer in lm.layers:
        mlp = layer.mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(mlp, name)
            setattr(mlp, name, Int4Linear(lin.weight, group_size))
            del lin
    model.lm_head = Int4Linear(model.lm_head.weight, group_size)  # tied embeddings stay bf16 for lookup
    torch.cuda.empty_cache()
    return before - torch.cuda.memory_allocated()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class FastDecoder:
    def __init__(self, model, max_len: int = 2048):
        lm = model.model.language_model
        cfg = lm.config
        self.model = model
        self.layers = lm.layers
        self.norm_w = lm.norm.weight
        self.embed = lm.embed_tokens
        self.lm_head = model.lm_head
        self.nl = cfg.num_hidden_layers
        self.nh, self.nkv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.eps = cfg.rms_norm_eps
        self.max_len = max_len
        dev, dt = self.embed.weight.device, self.embed.weight.dtype
        self.dev, self.dt = dev, dt
        theta = (cfg.rope_parameters or {}).get("rope_theta") if getattr(cfg, "rope_parameters", None) else getattr(cfg, "rope_theta", 1e6)
        self.inv_freq = 1.0 / (float(theta) ** (torch.arange(0, self.hd, 2, dtype=torch.float, device=dev) / self.hd))
        self.k = torch.zeros(self.nl, 1, self.nkv, max_len, self.hd, device=dev, dtype=dt)
        self.v = torch.zeros_like(self.k)
        self.arange = torch.arange(max_len, device=dev)
        self.s_tok = torch.zeros((1, 1), dtype=torch.long, device=dev)
        self.s_pos = torch.zeros((1,), dtype=torch.long, device=dev)
        self.s_seq = torch.zeros((1,), dtype=torch.long, device=dev)
        self.s_logits = torch.zeros((cfg.vocab_size,), dtype=torch.float32, device=dev)
        self.s_next = torch.zeros((1,), dtype=torch.long, device=dev)
        self.scale = self.hd**-0.5
        self.buckets = [b for b in (512, 1024, 2048, 4096) if b < max_len] + [max_len]
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        # Chunked text prefill (the transcript suffix after a warm-up hit).
        self.chunk = 32
        self.c_tok = torch.zeros((1, self.chunk), dtype=torch.long, device=dev)
        self.c_pos = torch.zeros((self.chunk,), dtype=torch.long, device=dev)
        self.c_seq0 = torch.zeros((1,), dtype=torch.long, device=dev)
        self.c_last = torch.zeros((1,), dtype=torch.long, device=dev)
        self.c_ar = torch.arange(self.chunk, device=dev)
        self.chunk_graphs: dict[int, torch.cuda.CUDAGraph] = {}

    # -------------------------------------------------------------- math
    def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return w * xf.to(x.dtype)

    def _step(self, bucket: int | None = None) -> None:
        nh, nkv, hd = self.nh, self.nkv, self.hd
        bucket = bucket or self.max_len
        g = nh // nkv
        x = self.embed(self.s_tok)  # (1, 1, H)
        freqs = self.s_pos.float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)[None, None]  # (1, 1, 1, hd)
        cos, sin = emb.cos().to(self.dt), emb.sin().to(self.dt)
        mask = torch.where(self.arange[:bucket] <= self.s_seq, 0.0, float("-inf"))[None, None, None, :]
        for i, layer in enumerate(self.layers):
            at = layer.self_attn
            h = self._rms(x, layer.input_layernorm.weight)
            q = self._rms(F.linear(h, at.q_proj.weight).view(1, 1, nh, hd), at.q_norm.weight).transpose(1, 2)
            k = self._rms(F.linear(h, at.k_proj.weight).view(1, 1, nkv, hd), at.k_norm.weight).transpose(1, 2)
            v = F.linear(h, at.v_proj.weight).view(1, 1, nkv, hd).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            self.k[i].index_copy_(2, self.s_seq, k)
            self.v[i].index_copy_(2, self.s_seq, v)
            kc, vc = self.k[i][:, :, :bucket], self.v[i][:, :, :bucket]
            # query heads [j*g, (j+1)*g) share KV head j (same layout as repeat_kv)
            qg = q.reshape(1, nkv, g, hd)
            att = torch.matmul(qg, kc.transpose(-1, -2)).float() * self.scale + mask
            o = torch.matmul(torch.softmax(att, dim=-1).to(self.dt), vc)  # (1, nkv, g, hd)
            x = x + F.linear(o.reshape(1, 1, nh * hd), at.o_proj.weight)
            h = self._rms(x, layer.post_attention_layernorm.weight)
            m = layer.mlp
            x = x + m.down_proj(F.silu(m.gate_proj(h)) * m.up_proj(h))
        x = self._rms(x, self.norm_w)
        logits = self.lm_head(x)[0, 0].float()
        self.s_logits.copy_(logits)
        self.s_next.copy_(torch.argmax(logits).view(1))

    def _chunk_step(self, bucket: int) -> None:
        """Prefill ``chunk`` text tokens at cache indices seq0.. in one pass.
        Unused tail slots are padding: their K/V land after the real tokens,
        are never visible to real queries (causal mask) and are overwritten
        by the following decode steps."""
        nh, nkv, hd, n = self.nh, self.nkv, self.hd, self.chunk
        g = nh // nkv
        x = self.embed(self.c_tok)  # (1, n, H)
        freqs = self.c_pos.float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)[None, None]  # (1, 1, n, hd)
        cos, sin = emb.cos().to(self.dt), emb.sin().to(self.dt)
        idx = self.c_seq0 + self.c_ar  # (n,) cache indices
        mask = torch.where(self.arange[:bucket][None, :] <= idx[:, None], 0.0, float("-inf"))  # (n, bucket)
        mask = mask.repeat(g, 1)[None, None]  # rows ordered (group, token) to match qg below
        for i, layer in enumerate(self.layers):
            at = layer.self_attn
            h = self._rms(x, layer.input_layernorm.weight)
            q = self._rms(F.linear(h, at.q_proj.weight).view(1, n, nh, hd), at.q_norm.weight).transpose(1, 2)
            k = self._rms(F.linear(h, at.k_proj.weight).view(1, n, nkv, hd), at.k_norm.weight).transpose(1, 2)
            v = F.linear(h, at.v_proj.weight).view(1, n, nkv, hd).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            self.k[i].index_copy_(2, idx, k)
            self.v[i].index_copy_(2, idx, v)
            kc, vc = self.k[i][:, :, :bucket], self.v[i][:, :, :bucket]
            qg = q.reshape(1, nkv, g * n, hd)
            att = torch.matmul(qg, kc.transpose(-1, -2)).float() * self.scale + mask[0]
            o = torch.matmul(torch.softmax(att, dim=-1).to(self.dt), vc)  # (1, nkv, g*n, hd)
            o = o.reshape(1, nh, n, hd).transpose(1, 2).reshape(1, n, nh * hd)
            x = x + F.linear(o, at.o_proj.weight)
            h = self._rms(x, layer.post_attention_layernorm.weight)
            m = layer.mlp
            x = x + m.down_proj(F.silu(m.gate_proj(h)) * m.up_proj(h))
        x = self._rms(x.index_select(1, self.c_last), self.norm_w)
        logits = self.lm_head(x)[0, 0].float()
        self.s_logits.copy_(logits)
        self.s_next.copy_(torch.argmax(logits).view(1))

    def capture(self) -> bool:
        if self.dev.type != "cuda":
            return False
        try:
            with torch.inference_mode():
                pool = None
                for b in self.buckets:
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            self._step(b)
                    torch.cuda.current_stream().wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        self._step(b)
                    pool = g.pool()  # graphs share one memory pool
                    self.graphs[b] = g
                for b in self.buckets:
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(2):
                            self._chunk_step(b)
                    torch.cuda.current_stream().wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        self._chunk_step(b)
                    self.chunk_graphs[b] = g
            return True
        except Exception as e:  # pragma: no cover - depends on driver/runtime
            log.warning("CUDA graph capture failed (%s); using eager decode", e)
            self.graphs = {}
            return False

    # --------------------------------------------------------------- API
    def step(self, token: int, pos: int, seq: int) -> None:
        """Feed ``token`` at cache index ``seq`` with RoPE position ``pos``.
        Results land in ``s_logits`` / ``s_next``."""
        if seq >= self.max_len:
            raise RuntimeError("KV cache full")
        self.s_tok.fill_(token)
        self.s_pos.fill_(pos)
        self.s_seq.fill_(seq)
        bucket = next(b for b in self.buckets if seq < b)
        g = self.graphs.get(bucket)
        if g is not None:
            g.replay()
        else:
            self._step(bucket)

    def can_prefill(self, n_tokens: int, seq0: int) -> bool:
        return bool(self.chunk_graphs) and 0 < n_tokens <= self.chunk and seq0 + self.chunk <= self.max_len

    def prefill_text(self, tokens: list[int], positions: list[int], seq0: int) -> None:
        """Prefill up to ``chunk`` text tokens with one graph replay."""
        n = len(tokens)
        pad_pos = positions[-1]
        self.c_tok.copy_(torch.tensor([tokens + [0] * (self.chunk - n)], device=self.dev))
        self.c_pos.copy_(torch.tensor(positions + [pad_pos + 1 + j for j in range(self.chunk - n)], device=self.dev))
        self.c_seq0.fill_(seq0)
        self.c_last.fill_(n - 1)
        bucket = next(b for b in self.buckets if seq0 + n - 1 < b)
        self.chunk_graphs[bucket].replay()

    def to_dynamic_cache(self, length: int, cache_cls, config):
        """A transformers cache pre-filled with the first ``length`` positions
        (views into the static buffers; transformers concatenates new tokens
        into fresh tensors, so the static buffers are never mutated here)."""
        c = cache_cls(config=config)
        if length > 0:
            for i in range(self.nl):
                c.update(self.k[i][:, :, :length], self.v[i][:, :, :length], i)
        return c

    def absorb(self, cache, start: int, end: int) -> None:
        """Copy positions [start, end) from a transformers cache into the static buffers."""
        if end > self.max_len:
            raise RuntimeError("KV cache full")
        for i in range(self.nl):
            layer = cache.layers[i]
            self.k[i][:, :, start:end].copy_(layer.keys[:, :, start:end])
            self.v[i][:, :, start:end].copy_(layer.values[:, :, start:end])
