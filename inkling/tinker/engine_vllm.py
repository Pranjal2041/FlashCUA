"""Stock vLLM (the release wheel, none of our patches) as the live server's engine: live/session.py unchanged, as with Tinker (engine.py).
The prompt's tokens as they are, each screenshot as a picture for vLLM's own Inkling 2 processor (one <|content_image|> marker; the processor adds the pads)."""
import struct
import types
import uuid
import zlib

import numpy as np
from PIL import Image

import engine as E          # the tokenizer-side stand-ins (Renderer, the frame's pixels back from its patches)


class MI:
    """What session.py takes from our patched vllm.multimodal.media.image: frame buffers and the store of received frames."""
    frames = {}

    @staticmethod
    def _frame_buffer(n): return bytearray(n)

    class _RawRGBImage:
        @staticmethod
        def lazy(w, h, raw): return Image.new("RGB", (w, h))

    @classmethod
    def _store_raw_frame(cls, key, w, h, raw):
        cls.frames[key] = (w, h, raw)
        while len(cls.frames) > 64: cls.frames.pop(next(iter(cls.frames)))

    @classmethod
    def _apply_frame_delta(cls, base_key, w, h, payload):
        base = cls.frames[base_key]; tile, flags, n = struct.unpack_from("<HHI", payload, 4); th, tw = h // tile, w // tile; nmap = (th * tw + 7) // 8
        mask = np.unpackbits(np.frombuffer(payload, np.uint8, nmap, 12), bitorder="little")[: th * tw].astype(bool); data = memoryview(payload)[12 + nmap:]
        if flags & 1: data = zlib.decompressobj().decompress(data, n * tile * tile * 3 + 1)
        out = bytearray(base[2]); frame = np.frombuffer(out, np.uint8)
        if n: frame.reshape(th, tile, tw, tile, 3).swapaxes(1, 2)[mask.reshape(th, tw)] = np.frombuffer(data, np.uint8).reshape(n, tile, tile, 3)
        return out


class Engine:
    def __init__(self, model_dir, llm):
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(model_dir); self.renderer = E.Renderer(t); self.llm = llm
        E.MARK, E.PAD, E.END = (t.convert_tokens_to_ids(x) for x in ("<|content_image|>", "<|unused_200054|>", "<|content_model_end_sampling|>"))


def picture(item, w, h):
    import io
    return Image.open(io.BytesIO(E.png(item, w, h))).convert("RGB")


def install(session, engine):
    pics = {}

    def _request(self, ids, at, max_tokens):
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        for _, f in at:
            if f.ident not in pics and f.item is not None: pics[f.ident] = picture(f.item, f.w, f.h)
            f.sent = True
        self.nreq += 1; out, images, k = [], [], 0
        for o, f in sorted(at, key=lambda x: x[0]):
            n = -(-f.h // 40) * -(-f.w // 40); assert ids[o] == E.MARK and ids[o + 1:o + 1 + n] == [E.PAD] * n, "image tokens not where expected"
            out += list(ids[k:o + 1]); images.append(pics[f.ident]); k = o + 1 + n
        out += list(ids[k:])
        sp = SamplingParams(**self.sample, max_tokens=max_tokens, output_kind=RequestOutputKind.DELTA, skip_special_tokens=False)
        p = {"prompt_token_ids": out, **({"multi_modal_data": {"image": images}} if images else {})}
        return engine.llm.generate(p, sp, f"{self.name}-{self.nreq}-{uuid.uuid4().hex[:6]}")

    session.Session._request = _request
