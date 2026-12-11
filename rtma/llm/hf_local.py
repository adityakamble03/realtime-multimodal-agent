"""In-process VLM backend (Hugging Face transformers) with an explicit prefix KV cache.

Why a hand-written decode loop instead of ``model.generate``: low TTFAB needs
three things that ``generate`` does not expose cleanly.

1. **Prefix reuse keyed on image content.** The backend keeps one persistent
   KV cache plus a parallel list of *token keys*. Text tokens are keyed by id;
   image placeholder tokens by ``(image digest, index)``, because every image
   uses the same placeholder id and an id-only match would silently reuse the
   wrong picture. A request computes the longest common prefix (LCP) with the
   cache, crops the cache to it (never inside an image) and prefills only the
   suffix, passing pixel values only for images in the suffix.
2. **Warm-up.** ``warm(prefix)`` runs that same prefill while the user is still
   speaking (system + history + current image(s), no transcript), so at
   end-of-turn only the ~10-30 transcript tokens are left to prefill.
3. **Fast cancellation.** The decode loop checks a flag between tokens, so a
   barge-in stops the GPU within one decode step.

All GPU work runs on one dedicated thread, in submission order: a generation
requested while a warm-up is running waits for it and then reuses its cache.
Qwen3-VL specifics: M-RoPE positions come from ``get_rope_index`` over the
whole prompt and are passed explicitly (4 rows: sequence index + t/h/w) for
the suffix; DeepStack visual features are injected only when the image itself
is in the suffix, which is exactly when its tokens are computed.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from pathlib import Path
from typing import AsyncIterator

from ..config import LlmCfg
from ..util import SerialExecutor, now_ms
from .base import GenStats, PromptSpec, WarmStats

log = logging.getLogger("rtma.llm.hf")


class HFVisionLLM:
    def __init__(self, model_dir: str | Path, cfg: LlmCfg):
        # transformers>=5 can fetch and run "hub kernels" at load time; keep
        # the runtime hermetic (and Windows-friendly: they need Triton).
        os.environ.setdefault("USE_HUB_KERNELS", "0")
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, DynamicCache

        self.torch = torch
        self.cfg = cfg
        self.name = f"hf:{Path(model_dir).name}"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = getattr(torch, cfg.hf_dtype) if self.device == "cuda" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(
            str(model_dir), dtype=dtype, device_map=self.device, attn_implementation="sdpa", use_kernels=False
        ).eval()
        self.proc = AutoProcessor.from_pretrained(str(model_dir))
        # Images arrive pre-sized to the token budget (multiples of 32 px): do
        # not let the processor upscale them to its default 256x256 minimum.
        self.proc.image_processor.size = {"shortest_edge": 32 * 32 * 4, "longest_edge": 32 * 32 * 4096}
        self.tok = self.proc.tokenizer
        self.image_token_id = self.model.config.image_token_id
        self.merge = self.model.config.vision_config.spatial_merge_size
        self.eos_ids = {i for i in (self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id) if i is not None}
        self._DynamicCache = DynamicCache
        self.text_cfg = self.model.config.get_text_config()
        self.cache = DynamicCache(config=self.text_cfg)
        self.fd = None
        if self.device == "cuda" and cfg.hf_quant == "int4":
            from .fast_decode import quantize_text_mlp_and_head

            freed = quantize_text_mlp_and_head(self.model)
            log.info("int4 MLP + LM head: freed %.2f GB of VRAM", freed / 1e9)
        if self.device == "cuda" and cfg.hf_fast_decode:
            from .fast_decode import FastDecoder

            self.fd = FastDecoder(self.model, cfg.hf_max_ctx)
        self.keys: list = []  # mirrors the cache content token by token
        self.next_pos = 0  # next M-RoPE position (text tokens: all axes equal)
        self.gpu = SerialExecutor("vlm")
        self._warm_spec: PromptSpec | None = None
        self._warm_queued = False

    # ------------------------------------------------------------ encoding
    def _encode(self, spec: PromptSpec):
        msgs = [{"role": "system", "content": [{"type": "text", "text": spec.system}]}]
        msgs += [{"role": r, "content": [{"type": "text", "text": t}]} for r, t in spec.history]
        content = [{"type": "image", "image": im.image} for im in spec.images]
        if spec.user_text is not None:
            content.append({"type": "text", "text": spec.user_text})
        msgs.append({"role": "user", "content": content})
        return self.proc.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=not spec.is_prefix, return_dict=True, return_tensors="pt"
        )

    def _keys_and_spans(self, ids: list[int], grid, spec: PromptSpec):
        keys: list = []
        spans: list[tuple[int, int]] = []  # [start, end) of each image's tokens
        img = -1
        run = 0
        for i, t in enumerate(ids):
            if t == self.image_token_id:
                if run == 0:
                    img += 1
                    n = int(grid[img].prod()) // (self.merge**2)
                    spans.append((i, i + n))
                keys.append(("img", spec.images[img].key, run))
                run += 1
            else:
                run = 0
                keys.append(t)
        return keys, spans

    # ------------------------------------------------------------- prefill
    def _prefill(self, spec: PromptSpec, for_generation: bool):
        torch = self.torch
        t0 = now_ms()
        enc = self._encode(spec)
        ids = enc["input_ids"]
        T = ids.shape[1]
        grid = enc.get("image_grid_thw")
        keys, spans = self._keys_and_spans(ids[0].tolist(), grid, spec)
        L = 0
        for a, b in zip(self.keys, keys):
            if a != b:
                break
            L += 1
        if not for_generation and L == T:
            return None, T, L, 0.0  # this exact prefix is already cached
        L = min(L, T - 1)
        for s, e in spans:  # never split an image between cache and suffix
            if s < L < e:
                L = s
        if self.fd is not None:
            if T + self.cfg.max_tokens + 1 > self.fd.max_len:
                raise RuntimeError(f"prompt of {T} tokens exceeds hf_max_ctx={self.fd.max_len}")
            if for_generation and L > 0 and not any(s >= L for s, _ in spans) and self.fd.can_prefill(T - L, L):
                # Text-only suffix (the usual case after a warm-up hit): one
                # CUDA-graph replay instead of an eager transformers forward.
                t1 = now_ms()
                if grid is not None:
                    pos3, _ = self.model.model.get_rope_index(ids, enc["mm_token_type_ids"], image_grid_thw=grid)
                    pos = pos3[0, 0, L:].tolist()
                else:
                    pos = list(range(L, T))
                self.fd.prefill_text(ids[0, L:].tolist(), pos, L)
                self.keys = keys
                self.next_pos = pos[-1] + 1
                logits = self.fd.s_logits
                torch.cuda.synchronize()
                return logits, T, L, now_ms() - t1
            cache = self.fd.to_dynamic_cache(L, self._DynamicCache, self.text_cfg)
        else:
            cache = self.cache
            cur = cache.get_seq_length()
            if cur > L:
                cache.crop(-(cur - L))
        if grid is not None:
            pos3, _ = self.model.model.get_rope_index(ids, enc["mm_token_type_ids"], image_grid_thw=grid)
        else:
            pos3 = torch.arange(T).view(1, 1, T).expand(3, 1, T)
        pos4 = torch.cat([torch.arange(T).view(1, 1, T), pos3], dim=0)[:, :, L:]
        kwargs = {}
        sfx = [i for i, (s, _) in enumerate(spans) if s >= L]
        if sfx:
            sizes = [int(g.prod()) for g in grid]
            offs = [sum(sizes[:i]) for i in range(len(sizes))]
            pv = enc["pixel_values"]
            kwargs["pixel_values"] = torch.cat([pv[offs[i] : offs[i] + sizes[i]] for i in sfx]).to(self.device)
            kwargs["image_grid_thw"] = grid[sfx].to(self.device)
        t1 = now_ms()
        out = self.model(
            input_ids=ids[:, L:].to(self.device),
            position_ids=pos4.to(self.device),
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
            **kwargs,
        )
        if self.fd is not None:
            self.fd.absorb(cache, L, T)
        self.keys = keys
        self.next_pos = int(pos3[:, 0, -1].max()) + 1
        logits = out.logits[0, -1]
        if self.device == "cuda":
            torch.cuda.synchronize()
        return logits, T, L, now_ms() - t1  # prefill compute (excl. tokenization)

    # --------------------------------------------------------------- warm
    async def warm(self, spec: PromptSpec) -> WarmStats:
        st = WarmStats(t_start=now_ms())
        self._warm_spec = spec
        if self._warm_queued:  # latest-wins: the queued job will pick this spec up
            st.skipped = True
            st.t_done = now_ms()
            return st
        self._warm_queued = True

        def job():
            self._warm_queued = False
            s, self._warm_spec = self._warm_spec, None
            if s is None:
                return 0, 0
            with self.torch.inference_mode():
                _, T, L, _ = self._prefill(s, for_generation=False)
            return T, L

        st.tokens, st.reused = await self.gpu.run(job)
        st.t_done = now_ms()
        return st

    # ------------------------------------------------------------- stream
    async def stream(self, spec: PromptSpec, stats: GenStats) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        cancel = threading.Event()
        stats.t_request = now_ms()
        stats.image_tokens = sum(i.tokens for i in spec.images)
        fut = self.gpu.submit(self._generate, spec, stats, cancel, loop, q)
        fut.add_done_callback(lambda f: loop.call_soon_threadsafe(q.put_nowait, None) if f.exception() else None)
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                yield item
            if fut.done() and fut.exception():
                raise fut.exception()
        finally:
            if not fut.done():
                cancel.set()
                stats.cancelled = True

    def _generate(self, spec, stats: GenStats, cancel: threading.Event, loop, q) -> None:
        torch = self.torch
        stats.waited_for_warm_ms = now_ms() - stats.t_request
        put = lambda x: loop.call_soon_threadsafe(q.put_nowait, x)  # noqa: E731
        with torch.inference_mode():
            if cancel.is_set():
                stats.t_halted = now_ms()
                put(None)
                return
            logits, T, L, prefill_ms = self._prefill(spec, for_generation=True)
            stats.prompt_tokens, stats.cached_tokens, stats.prefill_ms = T, L, round(prefill_ms, 1)
            gen: list[int] = []
            text = ""
            seq = T
            temp = self.cfg.temperature
            for _ in range(self.cfg.max_tokens):
                if temp <= 0.05:
                    nxt = int(torch.argmax(logits))
                else:
                    probs = torch.softmax(logits.float() / temp, dim=-1)
                    top = torch.topk(probs, 20)
                    nxt = int(top.indices[torch.multinomial(top.values / top.values.sum(), 1)])
                if nxt in self.eos_ids:
                    break
                gen.append(nxt)
                new = self.tok.decode(gen, skip_special_tokens=True)
                if not new.endswith("�") and len(new) > len(text):
                    if stats.t_first_token is None:
                        stats.t_first_token = now_ms()
                    put(new[len(text) :])
                    text = new
                stats.completion_tokens += 1
                if cancel.is_set():
                    stats.t_halted = now_ms()
                    break
                p = self.next_pos
                if self.fd is not None:
                    self.fd.step(nxt, p, seq)  # one CUDA-graph replay
                    logits = self.fd.s_logits
                else:
                    pos = torch.tensor([[[seq]], [[p]], [[p]], [[p]]], device=self.device)
                    out = self.model(
                        input_ids=torch.tensor([[nxt]], device=self.device),
                        position_ids=pos,
                        cache=self.cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    logits = out.logits[0, -1]
                self.keys.append(nxt)
                self.next_pos += 1
                seq += 1
            stats.t_done = now_ms()
        put(None)

    # ------------------------------------------------------------ startup
    async def startup(self) -> None:
        """Capture the decode CUDA graph and run a few dummy turns so the
        first user turn does not pay for kernel selection / allocation."""
        from PIL import Image

        from .base import PromptImage

        if self.fd is not None:
            ok = await self.gpu.run(self.fd.capture)
            log.info("decode CUDA graph captured: %s", ok)

        img = PromptImage("warmup", Image.new("RGB", (320, 224), (120, 130, 140)), 70)
        for text in ("Describe this.", "What color is it?"):
            spec = PromptSpec("You are a helpful assistant.", [], [img], text)
            st = GenStats()
            async for _ in self.stream(spec, st):
                pass
            log.info("VLM warm-up: prompt=%d cached=%d prefill=%.0fms ttft=%.0fms", st.prompt_tokens, st.cached_tokens, st.prefill_ms, st.ttft_ms or -1)
        self.reset_cache()

    def reset_cache(self) -> None:
        self.keys = []
        if self.cache.get_seq_length():
            self.cache.crop(-self.cache.get_seq_length())

    async def close(self) -> None:
        self.gpu.shutdown()
