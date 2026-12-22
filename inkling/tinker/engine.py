"""Tinker as the live server's engine: live/session.py unchanged (its prompt, its Mac protocol), only the model call goes to Thinking Machines' own
serving of Inkling 2 Small. Session._request is replaced: the prompt's tokens as they are, the screenshot as a lossless PNG where our engine puts its patches."""
import asyncio
import dataclasses
import io
import os
import types

import numpy as np
import torch
from PIL import Image

MODEL = "thinkingmachines/Inkling-2-Small"
MARK = PAD = END = None              # <|content_image|>, then one <|unused_200054|> per 40-px patch (vLLM's Inkling 2 processor); <|content_model_end_sampling|>


@dataclasses.dataclass
class Field:
    data: object


class Renderer:
    def __init__(self, tok): self.tok = tok
    def get_tokenizer(self): return self.tok

    def _process_multimodal(self, ids, mm, uuids, _, skip_mm_cache=True):
        """What vLLM's Inkling 2 processor gives for one image: the marker, then one pad per 40-px cell."""
        img = mm["image"][0]; w, h = img.size if hasattr(img, "size") else (img.width, img.height); n = -(-h // 40) * -(-w // 40)
        return {"mm_kwargs": {"image": [{"vision_pixels": Field(None)}]}, "prompt_token_ids": [MARK] + [PAD] * n,
                "mm_placeholders": {"image": [types.SimpleNamespace(offset=0, length=n + 1)]}}


class Engine:
    def __init__(self, model_dir):
        import tinker
        from transformers import AutoTokenizer
        global MARK, PAD, END
        self.tinker = tinker; self.renderer = Renderer(t := AutoTokenizer.from_pretrained(model_dir))
        MARK, PAD, END = (t.convert_tokens_to_ids(x) for x in ("<|content_image|>", "<|unused_200054|>", "<|content_model_end_sampling|>"))
        self.sc = tinker.ServiceClient().create_sampling_client(base_model=MODEL); self.pngs = {}


def png(item, w, h):
    """The frame back from its 40x40 patches (session.Frames.patches): exactly the pixels our engine got."""
    rows, cols = -(-h // 40), -(-w // 40); p = item["vision_pixels"].data
    a = p.view(rows, cols, 40, 40, 3).permute(0, 2, 1, 3, 4).reshape(rows * 40, cols * 40, 3)[:h, :w].clamp(0, 255).to(torch.uint8).numpy()
    b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(a)).save(b, "PNG", compress_level=1); return b.getvalue()


def install(session, engine):
    """Session._request through Tinker. Requests for one token only (reading ahead into our engine's cache) are skipped: Tinker keeps no cache of ours."""
    tk = engine.tinker

    async def nothing():
        return
        yield

    def _request(self, ids, at, max_tokens):
        for _, f in at:
            if f.ident not in engine.pngs and f.item is not None: engine.pngs[f.ident] = png(f.item, f.w, f.h)
            f.sent = True
        if max_tokens <= 1: return nothing()
        self.nreq += 1; chunks, k = [], 0
        for o, f in sorted(at, key=lambda x: x[0]):
            n = -(-f.h // 40) * -(-f.w // 40); assert ids[o] == MARK and ids[o + 1:o + 1 + n] == [PAD] * n, "image tokens not where expected"
            chunks += [tk.types.EncodedTextChunk(tokens=list(ids[k:o + 1])), tk.types.ImageChunk(data=engine.pngs[f.ident], format="png", expected_tokens=n)]; k = o + 1 + n
        chunks.append(tk.types.EncodedTextChunk(tokens=list(ids[k:])))
        sp = tk.types.SamplingParams(max_tokens=max_tokens, temperature=self.sample.get("temperature", 0.6), top_p=self.sample.get("top_p", 0.95), stop=[END])
        tok = self.frames.engine.renderer.tok

        async def gen():
            r = await asyncio.get_running_loop().run_in_executor(None, lambda: engine.sc.sample(tk.ModelInput(chunks=chunks), 1, sp).result())
            t = list(r.sequences[0].tokens)
            yield types.SimpleNamespace(outputs=[types.SimpleNamespace(text=tok.decode(t, skip_special_tokens=False), token_ids=t)], finished=True, num_cached_tokens=None)
        return gen()

    session.Session._request = _request
