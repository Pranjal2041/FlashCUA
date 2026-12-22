"""One live session: frames, sentences and actions between the app and the engine.

V runs on every frame the moment it arrives. P starts when there is a new frame and the previous action is written; A is sent as it is written.
A sentence goes in whole: with the next frame after an action, or, if it comes while P runs, right after that frame (P's answer is dropped).
"""
import asyncio
import dataclasses
import re
import threading
import time
import zlib
from pathlib import Path

import torch

import wire

now = lambda: time.perf_counter() * 1e3
TIME = "Each screenshot says how long after your last action it was taken. The screen often takes a second or more to show the effect of an action: menus and windows open, apps start, pages load, typed text appears, animations run. A screenshot taken less than 1 s after your action proves nothing: if it does not show the effect yet, answer «noop!» to get the next screenshot, and do not repeat the action. Keep answering «noop!» until a screenshot taken at least 1 s after your action (about 10 screenshots); only if that one still shows no effect, try again or try something else."
UNTIMED = "Act at once on what is visible now. When the next step needs the screen to change first, use «noop!»; the next screenshot follows immediately."
GRID = "Coordinates must be in 0..999, mapped to pixels by x*width/999 and y*height/999, with 999 selecting the last physical pixel."
PIXELS = "Coordinates are the pixels of the screenshot, X in 0..{W} from the left and Y in 0..{H} from the top."
POINTS = ("Write every point X,Y in your point format, <｜point｜>[[X,Y]]<｜/point｜>, with X and Y relative to the screenshot from 0 to 999: X from 0 (left edge) to 999 (right edge), "
          "Y from 0 (top edge) to 999 (bottom edge). For example click!<｜point｜>[[500,500]]<｜/point｜> clicks the middle of the screen.")      # (DeepSeek V4.1: precise only in its own grounding format, 2026-12-21)
PLAIN = "After each screenshot answer with exactly one RIL program between « and » and nothing else. Think in a few words about what to do, not about where: positions are written directly into the program, never worked out or mentioned in your thoughts."
WORDS = "After each screenshot first write one short sentence, at most twelve words: whether the newest screenshot shows the effect of your last action, and what comes next. Then exactly one RIL program between « and ». No Markdown."


FULL = 115000           # tokens of context at which it is shortened (the engine takes 131,072)
DUMP_TOK = globals().get("DUMP_TOK", {})       # (kept across the server's importlib.reload of this file: the copy takes 9 s, and every session would wait for it)
KEEP = (120, 240)       # screenshots in the context: at 240 all but 120 are collapsed (before FULL: that cut is prepared ahead, FULL's is not). Only the newest is full size; the ones before it are small (options "small", 220 tokens at 640x352)


NOTHING = " Your last answer had no program in « », so nothing was carried out. If you have finished: «done!\"what you did or found\"»."
OPEN, CLOSE = "「『《〈", "」』》〉"
EVENTS = ("click", "right", "middle", "double", "triple", "move", "drag", "scroll", "key", "keydown", "keyup", "mousedown", "mouseup", "type", "answer", "pause", "noop", "done", "fail", "point", "note", "mark", "arrow", "clear")
DRAW = ("point", "note", "mark", "arrow", "clear")             # on top of the screen, for the user (the Mac's overlay); not in the screenshots


LOOK = ("noop", "pause", "wait")


def closing(answer):
    """An answer in which no program was found: "done", if it says so at its end; "sentence", if it only speaks; "" if there is something like a command in it, or nothing at all."""
    if "«" in answer or not answer.strip(): return ""
    if re.search(r"\bdone!\W*$", answer): return "done"
    return "" if re.search(r"[A-Za-z_]{2,}![\w\"'(+-]|\b(" + "|".join(EVENTS + LOOK) + r")!", answer) else "sentence"


DS_EXAMPLES = ("\n\nThe first two exchanges below are examples of the answer form from another session; the session itself begins after them."
               "<｜User｜>Click the Downloads folder in the sidebar.<｜Assistant｜></think>«click!<｜point｜>[[92,341]]<｜/point｜>»<｜end▁of▁sentence｜>"
               "<｜User｜>Open the second file.<｜Assistant｜></think>«double!<｜point｜>[[455,268]]<｜/point｜>»<｜end▁of▁sentence｜>")    # (without them its first point is written as plain [[X,Y]]: 59% of clicks hit, 80% with)


def ds_points(text):
    """DeepSeek's points, [[X,Y]] (its point tokens are not in the text), as RIL's X,Y; an unfinished one is held back until it is whole"""
    text = re.sub(r"(?:<｜point｜>)?\[\[\s*(\d+)\s*,\s*(\d+)\s*\]\](?:<｜/point｜>)?", r"\1,\2", text); m = re.search(r"<｜point｜>$|(?:<｜point｜>)?\[\[?[\d\s,]*\]?$", text)
    return text[:m.start()] if m else text


def program(answer, over, one=False):
    """-> the answer with its programs in « », and whether it ends here. The same program in other brackets is still one, and so is a line that begins with an event; what is inside
    strings stays as it is. One answer, one program: what follows the first is for the next screenshot. A program ends where it wants to wait or look, and after something that is no event: what follows was meant for a later screen, or builds on what was not done.
    Called again and again while the answer grows: what it has returned once never changes, so what cannot be judged yet is held back."""
    def event(rest):                                                                    # does an event begin here? None: cannot be told yet
        m = re.match(r"[ \t]*([a-z]*)(!?)", rest); name = m[1]
        if m[2]: return name in EVENTS
        return None if not over and m.end() == len(rest) and any(e.startswith(name) for e in EVENTS) else False
    out, inside, quoted, line, k, forgot, slashed, marks = [], "", False, True, 0, False, False, 0                               # inside: "" no, "«" in brackets, "-" a line without any
    begins = first = last = False                                                       # an event begins here; it is the program's first; it is the last one that counts
    while k < len(answer):
        ch = answer[k]
        if inside and not quoted and begins:
            m = re.match(r"\s*([A-Za-z_]*)(!?)", answer[k:]); whole = m[2] or k + m.end() < len(answer)
            if not whole and not over: break
            begins = False
            if inside == "<" and not first and not (m[2] and m[1] in EVENTS + LOOK): out.append("»"); return "".join(out), True      # (the > was its end)
            if m[1] in LOOK and whole: out.append("noop!»" if first else "»"); return "".join(out), True
            if not first: out.append(">")
            first, last = False, bool(m[1]) and whole and not (m[2] and m[1] in EVENTS)
            out.append(answer[k:k + m.end()]); k += m.end(); continue
        if not inside:
            if ch == "«": inside = "«"; begins = first = True
            elif ch in OPEN or (line and not ch.isspace()):
                mark = re.match(r"(?:[^\w\s\"«]{1,3}[ \t]*)?", answer[k:])[0] if line else ch; e = event(answer[k + len(mark):])      # any other mark in front of an event, at the beginning of a line, stands for «
                if e is None: break
                if e: inside = "«" if ch in OPEN else "<" if mark else "-"; begins = first = True; out.append("«"); k += len(mark); continue
            line = ch == "\n" or (line and ch.isspace())
        elif quoted:
            if ch == "\\":
                if k + 1 == len(answer) and not over: break
                if slashed and answer[k + 1:k + 2] == '"': out.append('"'); quoted = slashed = False; k += 2; continue
                out.append(answer[k:k + 2]); k += 2; continue
            if ch == "«": marks += 1; out.append("\\u00ab"); k += 1; continue               # quotation marks of the text itself, « so » or »so«: passed on in RIL's own way of writing them
            if ch == "»":
                if not marks and k + 1 == len(answer) and not over: break
                if marks or answer[k + 1:k + 2] not in ("", ">", "\n", "«", "<"): marks = max(0, marks - 1); out.append("\\u00bb"); k += 1; continue
                out.append('"»'); return "".join(out), True                               # else the closing quote was forgotten (one typed text in ten, once)
            if ch == ">":                                                               # the same before the next event: type!"text>key!return
                e = event(answer[k + 1:])
                if e is None: break
                if e: out.append('"'); quoted, forgot = False, True; continue
            quoted = ch != '"'
        elif ch == "\\" and (k + 1 == len(answer) or answer[k + 1] == '"'):                # type!\"text\" - quotes all the same
            if k + 1 == len(answer):
                if not over: break
                k += 1; continue
            out.append('"'); quoted = slashed = True; marks = 0; k += 2; continue
        elif ch == '"':
            if forgot and answer[k - 1] not in "!,": k += 1; continue                     # (there it is, too late)
            quoted = True; marks = 0
        elif ch == "!" and (answer[k - 1].isdigit() or answer[k - 1] in '")'): k += 1; continue        # click!10,20! - a stray one after the values; it never means anything there
        elif ch == ">":
            if last or one: out.append("»"); return "".join(out), True                  # one: only one event at a time (the user's rule, 2026-12-17)
            begins = True; k += 1; continue                                             # (the > is written once it is known that the next event counts)
        elif ch == "»" or ch in CLOSE:
            out.append("»"); return "".join(out), True
        elif inside in ("-", "<") and ch == "\n" or inside == "<" and ch in "<]}`›": out.append("»"); return "".join(out), True
        out.append(ch); k += 1
    return "".join(out) + (('"' if quoted else "") + "»" if over and inside and not first else ""), False      # (never left open: the app would wait for the rest and say nothing)


class Frames:
    """Received frames as the engine's image items, without the image processor: every frame is the first one's item with other pixels."""

    def __init__(self, engine):
        from vllm.multimodal.media import image as mi
        vocab = engine.renderer.get_tokenizer().get_vocab(); self.engine, self.mi, self.items = engine, mi, {}; self.glimmer = "<|patch|>" in vocab     # Muse Glimmer 1.5: its own format and defaults
        self.inkling = "<|content_image|>" in vocab and "<|content_model_end_sampling|>" in vocab                                                 # Inkling 2: 40-pixel patches, one token each
        self.deepseek = "<｜deepseek_image｜>" in vocab                                                                                         # DeepSeek V4.1: 14-pixel ViT patches, 3x3 of them one token
        self.raw = self.inkling or self.deepseek; self.geom = {}                                                                               # (frames whose pixels are converted here: kept as they came)
        if self.raw and torch.get_num_threads() > 4: torch.set_num_threads(4)                                                                 # (this process converts every frame; see patches())

    def template(self, w, h):
        """The processed form of a w x h screenshot: its item, and its tokens between <|vision_start|> and <|vision_end|>."""
        if (w, h) not in self.items:
            raw = self.mi._frame_buffer(w * h * 3); r = self.engine.renderer; t = r.get_tokenizer(); img = self.mi._RawRGBImage.lazy(w, h, raw)
            ids = [t.convert_tokens_to_ids("<|content_image|>" if self.inkling else "<｜deepseek_image｜>")] if self.raw else t.encode("<|patch|>" if self.glimmer else "<|vision_start|><|image_pad|><|vision_end|>", add_special_tokens=False)     # (Muse Glimmer's own brackets the image; Inkling's marker is followed by its patches)
            out = r._process_multimodal(ids, {"image": [img]}, {"image": [f"template-{w}x{h}"]}, None, skip_mm_cache=True)
            p = out["mm_placeholders"]["image"][0]; self.items[w, h] = (out["mm_kwargs"]["image"][0], list(out["prompt_token_ids"][p.offset:p.offset + p.length]), p)
            if self.deepseek: self.geom[w, h] = ds_geometry(w, h, *self.items[w, h][0]["vit_grid"].data.tolist(), self.items[w, h][0]["patches"].data.dtype)
        return self.items[w, h]

    def item(self, w, h, raw):
        item, _, _ = self.template(w, h)
        if self.inkling: return type(item)({k: dataclasses.replace(e, data=self.patches(w, h, raw)) if k == "vision_pixels" else e for k, e in item.items()})
        if self.deepseek: return type(item)({k: dataclasses.replace(e, data=ds_patches(raw, w, h, *self.geom[w, h])) if k == "patches" else e for k, e in item.items()})
        px = torch.frombuffer(raw, dtype=torch.uint8).view(item["pixel_values"].data.shape)
        return type(item)({k: dataclasses.replace(e, data=px) if k == "pixel_values" else e for k, e in item.items()})

    def patches(self, w, h, raw):
        """Inkling 2's vision_pixels: the picture padded to 40-pixel cells (padding at -1, as its processor does), one 40x40x3 patch per cell, bf16.
        Rearranged as bytes, converted once: 0.5 ms for 1280x736 (with a few threads; hundreds of them cost 40 ms)."""
        rows, cols = -(-h // 40), -(-w // 40); px = torch.frombuffer(raw, dtype=torch.uint8).view(h, w, 3)
        if rows * 40 != h or cols * 40 != w: u = torch.zeros((rows * 40, cols * 40, 3), dtype=torch.uint8); u[:h, :w] = px; px = u
        out = px.view(rows, 40, cols, 40, 3).permute(0, 2, 1, 3, 4).to(torch.bfloat16, memory_format=torch.contiguous_format)
        if h % 40: out[rows - 1, :, h % 40:] = -1
        if w % 40: out[:, cols - 1, :, w % 40:] = -1
        return out.view(rows * cols, 40, 40, 3)


def ds_geometry(w, h, n_h, n_w, dtype):
    """Where DeepSeek V4.1's processor puts a w x h picture in its n_h x n_w patch grid: ImageOps.pad (scaled to fit, centered, gray 127 around)."""
    from PIL import Image, ImageOps
    gw, gh = n_w * 14, n_h * 14; rw, rh = ImageOps.contain(Image.new("RGB", (w, h)), (gw, gh)).size
    return gh, gw, rh, rw, (round((gh - rh) * 0.5) if rw == gw else 0), (round((gw - rw) * 0.5) if rw != gw else 0), dtype


def ds_patches(raw, w, h, gh, gw, rh, rw, oy, ox, dtype):
    """DeepSeek V4.1's ViT patches of a frame, [n, 3, 14, 14], as its processor makes them, in 2-3 ms: bilinear in torch for Pillow's bicubic (the same geometry; pixels
    differ by 0.9 of 255 on average), uint8 when the engine normalizes them itself (mm_device_do_normalize, the default), else normalized bf16."""
    px = torch.frombuffer(raw, dtype=torch.uint8).view(1, h, w, 3).permute(0, 3, 1, 2)
    r = px if (rh, rw) == (h, w) else torch.nn.functional.interpolate(px, size=(rh, rw), mode="bilinear", align_corners=False, antialias=False)
    out = torch.full((gh, gw, 3), 127, dtype=torch.uint8); out[oy:oy + rh, ox:ox + rw] = r[0].permute(1, 2, 0)
    out = out.view(gh // 14, 14, gw // 14, 14, 3).permute(0, 2, 4, 1, 3).reshape(-1, 3, 14, 14)
    return out if dtype == torch.uint8 else ((out.float() / 255 - 0.5) / 0.5).to(dtype)


@dataclasses.dataclass
class Frame:
    n: int; t: float; w: int; h: int; acted: int; ident: str; item: object; at: float; view: int = 0; pointer: tuple = None; sent: bool = False; raw: object = None


@dataclasses.dataclass
class Turn:
    frame: Frame | None; say: str; reply: list; stamp: str = ""; small: Frame | None = None


class Context:
    """The conversation as tokens, in the model's own format. `cut`: turns before it show their screenshot as collapsed."""

    def __init__(self, frames):
        self.fr = frames; t = self.tok = frames.engine.renderer.get_tokenizer(); self.enc = lambda s: t.encode(s, add_special_tokens=False); self.turns, self.cut = [], 0

    def start(self, system, words=False, format="qwen4", role="tool", effort="off"):
        e = self.enc; self.format = format; self.lead = "" if words or effort != "off" else "«"; self.effort = effort; self.nl = e("\n"); first = "<|im_start|>user\n"; GONE = "This screenshot has been collapsed."
        self.end, self.eom, self.user, self.mark, self.pad, vs, ve = e("<|im_end|>")[0], "<|im_end|>\n", "<|im_start|>user", "</think>", e("<|image_pad|>")[0], "<|vision_start|>", "<|vision_end|>"
        if format == "inkling":                                                              # Inkling 2's chat_template.jinja: messages of typed parts; it opens its own reply
            msg = lambda role, kind, text: f"<|message_{role}|><|content_{kind}|>{text}<|end_message|>"
            level = {"none": 0, "off": 0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9}.get(effort, effort); self.effort = "off" if not float(level) else effort
            self.head = e(msg("system", "text", system) + msg("system", "text", f"Thinking effort level: {level}"))
            first = then = "<|message_user|>"; self.user = "<|message_user|><|content_text|>"; self.sep = False; self.after = vs = ""; ve = "<|end_message|>"
            self.end, self.eom, self.mark, self.pad, self.nl = e("<|content_model_end_sampling|>")[0], "<|end_message|>", "<|content_text|>", self.tok.convert_tokens_to_ids("<|unused_200054|>"), []
            self.lead = "" if words or self.effort != "off" else "«"; GONE = "<|content_text|>" + GONE + "<|end_message|>"; vs, ve = "", ""
            self.tail = e("<|message_model|>" + ("<|content_text|>" + self.lead if self.effort == "off" else "<|content_thinking|>"))
            self.full_from = 0; self.words_cache = {}; self.open = {True: e(first), False: e(then)}; self.gone = {True: e(first + GONE), False: e(then + GONE)}; self.close = e("<|end_message|>")
            return
        if format == "deepseek":                                                             # DeepSeek V4.1's encoding/encoding.py: chat mode answers right after </think>
            budget = {"low": 50, "medium": 75, "high": 75, "max": 100}.get(effort, effort); effort_text = "" if effort == "off" else f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            self.head = e("<｜begin▁of▁sentence｜><｜System｜>" + effort_text + system + (DS_EXAMPLES if effort == "off" else "")); then = first = self.user = "<｜User｜>"; self.sep = False; self.after = vs = ve = ""
            self.end, self.eom, self.mark, self.pad, self.nl = e("<｜end▁of▁sentence｜>")[0], "", "</think>", self.tok.convert_tokens_to_ids("<｜deepseek_image｜>"), []
            self.tail = e("<｜Assistant｜>" + ("</think>" + self.lead if effort == "off" else "<think>"))
        elif format == "glimmer":                                                            # Muse Glimmer 1.5's chat_template.jinja: it thinks in a message to "self" and answers in one to "user"
            then = first = self.user = "<|start|>user<|message|>"; self.sep = False; self.after = vs = ve = ""; self.end, self.eom, self.mark, self.pad, self.nl = e("<|eot|>")[0], "<|eot|>", "to=user", e("<|patch|>")[0], []
            self.head = e(self.tok.apply_chat_template([{"role": "system", "content": system}], tokenize=False, reasoning_effort=effort)); self.tail = e("<|start|>assistant")
        elif format == "qwen4":                                                                # tokenizer-compat/chat_template.jinja of Qwen4, reasoning_effort="off"
            then = f"<|im_start|>{role}\n"; self.sep = role == "tool"; self.head = e(f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>system\n{system}<|im_end|>\n"); self.after = ""
            self.tail = e("<|im_start|>assistant\n<think>" + ("</think>" if effort == "off" else "") + self.lead)
        else:                                                                                # the RIL-trained Qwen3.8-27B
            then = first = "<|im_start|>user\n<tool_response>\n"; self.sep = False; self.head = e(f"<|im_start|>system\n{system}<|im_end|>\n"); self.after = "\n</tool_response>"
            self.tail = e("<|im_start|>assistant\n<think>\n\n</think>\n\n" + self.lead)
        self.full_from = 0; self.words_cache = {}; self.open = {True: e(first + vs), False: e(then + vs)}; self.gone = {True: e(first + GONE + self.after), False: e(then + GONE + self.after)}; self.close = e(ve + self.after)

    def shown(self, cut): return sum(x.frame is not None for x in self.turns[cut:])

    def length(self): return len(self.head) + sum(len(x.reply) + 60 + (self.fr.template(p.w, p.h)[2].length if (p := self.pic(i)) is not None and i >= self.cut else 0) for i, x in enumerate(self.turns))

    def words_of(self, first, frame, say, stamp):
        """what follows the screenshot in its message, up to the end of what the model is given"""
        if self.format == "deepseek":                                                        # (a user message: the screenshot, then its words after a blank line)
            text = "\n".join(x for x in (stamp, say) if x); return text if frame is None else ("\n\n" + text if text else "")
        if self.format == "inkling":                                                         # (a screenshot is a message of its own; the words, if any, the next one)
            text = "\n".join(x for x in (stamp, say) if x)
            return f"{text}<|end_message|>" if frame is None else (f"<|message_user|><|content_text|>{text}<|end_message|>" if text else "")
        a = (f"\n{say}" if self.format in ("qwen4", "glimmer") else f"\nUser: {say}") if say else ""; b = f"\n{stamp}" if stamp else ""
        if self.sep and not first and frame is not None: return f"{b}\n<|im_end|>\n" + (f"<|im_start|>user\n{say}<|im_end|>\n" if say else "")      # a tool's message, then the user's own
        return f"{b}{a}{self.eom}"

    def pic(self, i, small_all=False):
        """the screenshot of turn i as the history shows it: small before `full_from` (they are made small 8 at a time), full after"""
        x = self.turns[i]; return x.small if x.small is not None and (small_all or i < self.full_from) else x.frame

    def prompt(self, upto, cut, frame=None, say="", stamp="", tail=True, small_all=False):
        """-> tokens, [(offset, frame)], where the last screenshot ends: the first `upto` turns and, if `tail`, the turn that is to be answered"""
        ids, at, seen = list(self.head), [], 0
        def turn(i, f, say, stamp, shown):
            nonlocal seen
            if f is None: ids.extend(self.enc(self.user))
            elif shown: ids.extend(self.open[i == 0]); at.append((len(ids), f)); ids.extend(self.fr.template(f.w, f.h)[1]); ids.extend(self.close); seen = len(ids)
            else: ids.extend(self.gone[i == 0])
            k = (i == 0, f is None, say, stamp); w = self.words_cache.get(k)
            if w is None: w = self.words_cache[k] = self.enc(self.words_of(i == 0, f, say, stamp))       # (a history of hundreds of turns: each tokenized once)
            ids.extend(w); ids.extend(self.tail)
        for i, x in enumerate(self.turns[:upto]): turn(i, self.pic(i, small_all), x.say, x.stamp, i >= cut); ids.extend(x.reply); ids.extend(self.nl)
        if tail: turn(upto, frame, say, stamp, True)
        return ids, at, seen


class Session:
    def __init__(self, engine, link, frames, o):
        self.engine, self.link, self.frames, self.o, self.loop = engine, link, frames, o, asyncio.get_running_loop()
        self.ctx = Context(frames)
        self.latest = None; self.used = -1; self.said = []; self.wake = asyncio.Event(); self.closed = False; self.resting = True; self.prose = 0; self.hold = 0.0
        self.acts = []; self.n = 0; self.name = f"live{time.time_ns():x}"; self.pix = None; self.log = []; self.nreq = 0; self.next = None; self.settle = float(o.get("settle_ms", 0))
        self.base = (0, 0.0); self.errors = {}; self.dumping = []; self.ahead_done = None; self.shrunk = None; self.gaps = []; self.prime_ms = 60.0; self.last_end = 0.0
        if id(self.ctx.tok) not in DUMP_TOK: import copy; DUMP_TOK[id(self.ctx.tok)] = copy.deepcopy(self.ctx.tok)     # (the dump decodes in a thread: a tokenizer of its own)
        self.pressed = []                                                                  # what keydown! and mousedown! hold down now, for the screenshots to say
        self.done_at = {}                                                                    # act -> when the Mac had carried out its last step (the Mac's clock, as a frame's capture time)
        self.need, self.need_at, self.after = 0, 0.0, bool(o.get("after_action", True))   # after_action: P waits for a frame taken after the last action was carried out
        self._settings(); self.film, self.lost, self.have, self.resyncs = None, False, wire.NONE, 0; self.primed = -1; self.early = []; self.busy, self.held = False, None; self.view = 0
        self.sentences = []; threading.Thread(target=self._receive, daemon=True).start()

    def _settings(self):
        o, G, I, D = self.o, self.frames.glimmer, self.frames.inkling, self.frames.deepseek; self.keep = tuple(o.get("keep", KEEP)); self.full = int(o.get("full", FULL)); self.shots = int(o.get("shots", 1 if D else 0)); self.full_keep = int(o.get("full_keep", 16)); self.one = bool(o.get("one", True)); self.keep_waits = bool(o.get("keep_waits", True)); self.small = tuple(o.get("small", [448, 308] if G else [480, 280] if I else [714, 420] if D else [448, 256])) or None
        if self.small: self.frames.template(*self.small)                                     # (made here, so that the thread that shrinks only reads it)
        self.words = bool(o.get("words", False)); self.settle = float(o.get("settle_ms", 0))          # settle_ms: for diagnosis only; the user does not want any waiting for the screen
        s = o.get("system") or (Path(__file__).parent / "prompt.txt").read_text().strip(); self.timing = bool(o.get("timing", True)); self.sample = {**({"temperature": 0.6, "top_p": 0.95} if I else {"temperature": 1.0, "top_p": 1.0} if D else {"temperature": 1.0, "top_p": 0.95, "top_k": 64 if G else 20}), **o.get("sampling", {})}     # (the model card's, for thinking; Inkling's card gives none)
        t = self.ctx.enc("<tool_call>"); self.never = {t[0]: -100.0} if len(t) == 1 and o.get("ban", True) else None      # the other way of acting that Qwen4 was trained on; nobody reads it here, the action would be lost
        s = s.replace("{FORM}", WORDS if self.words else PLAIN).replace("{TIME}", TIME if self.timing else UNTIMED).replace("{MACHINE}", o.get("machine", "a Mac"))
        # Qwen4 reads a screen in 1280x720 pixels, whatever it is told: told 1920x1080 it is off by 2/3 on both axes, told 1000x1000 it converts and guesses. It counts in
        # blocks of 32, so its 720 are really 736 (measured: 1.022). It is told the size it knows; the app converts with the real one.
        W, H = o.get("units", [1000, 1000] if G or D else list(o["sizes"][0]) if I and o.get("sizes") else [1280, 736] if I else [1280, 720]); self.units = (W - 1, (735 if H == 720 and not (I or D) else H - 1)); self.link.send(wire.LOG, wire.ctrl(units=self.units))     # (Inkling, DeepSeek: pixels of the frames it gets)
        if D: s = s.replace("* The screen's resolution is {SIZE}.\n", "").replace("* Earlier screenshots in the conversation are kept smaller, to save space; the newest one is always full size, and coordinates always refer to it.",
                                "* Only the newest screenshot is shown; the earlier ones are collapsed. Coordinates always refer to the newest one.").replace("{COORDINATES}", POINTS)
        s = s.replace("{SIZE}", f"{W}x{H}").replace("{COORDINATES}", GRID if W == 1000 else PIXELS.replace("{W}", str(W - 1)).replace("{H}", str(H - 1))); f = o.get("format", "glimmer" if G else "inkling" if I else "deepseek" if D else "qwen4"); self.ctx.start(s, self.words, f, o.get("role", "tool"), o.get("effort", "low" if f in ("qwen4", "glimmer") else "off"))     # (Inkling: its answer straight away; "low" thinks 15-160 tokens first)

    # ---- what arrives (its own thread; everything that touches the engine is handed to the loop)
    def _receive(self):
        try:
            while not self.closed:
                m = self.link.recv(200)
                if m is None: continue
                t = now(); kind, b = m
                if kind == wire.FRAME: self._pixels(t, b)
                elif kind == wire.SAY: self.loop.call_soon_threadsafe(self._say, t, *wire.parse_say(b))
                elif kind == wire.CTRL: self.loop.call_soon_threadsafe(self._ctrl, t, b)
                elif kind == wire.AUDIO:
                    self.early.append((t, b)); h = self.o.get("audio")               # (kept until the speech process is attached)
                    if h:
                        for x in self.early: h(*x)
                        self.early.clear()
                    elif len(self.early) > 1000: self.early.pop(0)
        except ConnectionError: pass
        except Exception as e:
            import traceback; traceback.print_exc()
        self.closed = True
        try: self.loop.call_soon_threadsafe(self.wake.set)
        except RuntimeError: pass

    def _pixels(self, t, b):
        n, t_cap, base, w, h, acted, px, py, body = wire.parse_frame(b); mi = self.frames.mi; key = f"{self.name}-{n}"
        whole = bytes(body[:4]) == b"KEY1" or bytes(body[:4]) == b"H265" and body[4] and base == wire.NONE
        if self.lost and not whole: return                                          # a fresh picture is on its way; nothing is done on a doubtful one
        try:
            if bytes(body[:4]) == b"H265":                                          # a large change
                if self.film is None or body[4]: self.film = wire.Film()
                raw = mi._frame_buffer(w * h * 3); self.film.apply(body, self.pix if not whole and self.pix is not None and len(self.pix) == w * h * 3 else None, w, h, raw)
            elif whole: raw = mi._frame_buffer(w * h * 3); raw[:] = zlib.decompress(body[4:]).ljust(w * h * 3, b"\0")     # (a short one: server.py's warm-up screens were whole 32-px blocks, 1056 of 1080 rows)
            elif len(body) == 0: raw = self.pix                                     # nothing changed
            else: raw = mi._apply_frame_delta(f"{self.name}-{base}", w, h, bytes(body))
            if base not in (wire.NONE, self.have): raise wire.OutOfStep(f"frame {n} builds on {base}, here is {self.have}")
        except (wire.OutOfStep, ValueError, zlib.error) as e:
            print(f"picture {n}: {e}; asking for a fresh one", flush=True); self.lost = True; self.film = None; self.resyncs += 1; self.link.send(wire.LOG, wire.ctrl(resync=n, why=str(e))); return
        self.lost, self.have = False, n
        mi._store_raw_frame(key, w, h, raw); self.pix = raw
        self.view += len(body) > 0
        if len(body) > 20000: self.link.send(wire.LOG, wire.ctrl(seen=[n, t, now()]))
        f = Frame(n, t_cap, w, h, acted, key, self.frames.item(w, h, raw), t, self.view, None if px == wire.OFF else (px, py), raw=raw if self.frames.raw else None); self.loop.call_soon_threadsafe(self._frame, f, raw)

    def _frame(self, f, raw):
        # V on every frame. One GPU queue still: while P or A runs it waits for their end, where it costs the action nothing and the next P starts at the same moment.
        self.latest = f; self.held = (f, raw)
        if f.acted >= self.need and self.base[0] != self.need: self.base = (self.need, f.t)
        if not self.busy or self.o.get("v_along"): self.loop.call_soon(self._see)                               # (after everything that has arrived: of several frames only the newest counts)
        self.wake.set()

    def _see(self):
        if self.held is None: return
        from vllm import rt_frame_hints as hints
        f, raw = self.held; self.held = None
        if "image_grid_thw" not in f.item: return                                         # (pre-encoding is Qwen's: its vision tower in the engine's own process)
        grid = f.item["image_grid_thw"].data.view(-1).tolist(); f.v = now(); hints.preencode_sender(raw, (f.w, f.h), (grid[1], grid[2]), f.ident)

    def _say(self, t, t_mac, text): self.said.append(text.strip()); self.sentences.append((t, t_mac)); self.resting = False; self.hold = 0; self.wake.set()

    def heard(self, m):
        """a sentence from ears.py"""
        self.link.send(wire.LOG, wire.ctrl(heard=m["sentence"], last=m["last"], end=m["end"])); self.log.append(dict(m, got=now())); self._say(now(), m["end"], m["sentence"])

    def _ctrl(self, t, b):
        import json
        m = json.loads(b)
        if "ping" in m: self.link.send(wire.LOG, wire.ctrl(pong=m["ping"], at=now()))
        if "stop" in m: self.resting = True; self.said.clear(); self.stopped = True; self.pressed = []     # (the Mac lets go of everything held and takes the drawings away)
        if "after_action" in m: self.after = bool(m["after_action"])
        if "error" in m: self.errors.setdefault(m["act"], []).append(m["error"])
        if "clock" in m or "did" in m: self.log.append(dict(m, at=now()))             # the Mac's clocks, and when it carried out each step (viewer.py)
        if "did" in m and "done" in m: self.done_at[int(m["did"])] = max(float(m["done"]), self.done_at.get(int(m["did"]), 0.0)); [self.done_at.pop(k) for k in [k for k in self.done_at if k < int(m["did"]) - 8]]
        if "options" in m: self.o.update(m["options"]); self._settings()
        if "settle_ms" in m: self.settle = float(m["settle_ms"])
        self.wake.set()

    # ---- the loop
    def fresh(self, f):
        """Is there a frame to act on: one not used yet, and taken after the last action was carried out?"""
        return f is not None and f.n > self.used and (not self.after or f.acted >= self.need or now() - self.need_at > 1500)

    async def run(self):
        while not self.closed:
            f, t = self.latest, now(); fresh = self.fresh(f)
            if self.o.get("prime", True) and self.resting and not self.said and f is not None and f.n > self.primed and not self.held: await self.prime(f); continue
            if f is None or (self.resting and not self.said) or (not fresh and not self.said) or (t < self.hold and not self.said):
                self.wake.clear()
                try: await asyncio.wait_for(self.wake.wait(), max(.001, (self.hold - t) / 1e3) if t < self.hold and fresh and not self.resting else .5)
                except asyncio.TimeoutError: pass
                continue
            self.busy = True
            if fresh and self.last_end: self.gaps = (self.gaps + [f.at - self.last_end])[-8:]      # (how long the GPU sits idle between turns)
            try: await self.turn(f if fresh else None)
            finally: self.busy = False; self._see(); self.last_end = now()
            await self.shrink_ahead()
            await self.prepare()

    def stamp(self, f):
        """When the screenshot was taken, counted from the moment the last action had been carried out on the Mac."""
        if f is None: return ""
        at = f"The pointer is at {f.pointer[0] * self.units[0] // 999},{f.pointer[1] * self.units[1] // 999}." if f.pointer else ""
        if not self.timing or not self.need: return at
        if f.acted < self.need: return f"Taken before your last action was carried out. {at}".strip()
        if self.base[0] != self.need: self.base = (self.need, f.t)
        e = self.errors.get(self.need)
        held = f" Held down: {', '.join(self.pressed)}." if self.pressed else ""
        d = self.done_at.get(self.need); age = max(0.0, (f.t - d) / 1e3) if d is not None and f.t >= d - 50 else (f.t - self.base[1]) / 1e3 + .05     # (the Mac's capture time minus when it finished the action; it said 0.05 s for frames 0-99 ms old)
        return f"Taken {age:.2f} s after your last action.{held}" + (NOTHING if e == [NOTHING] else f" Error in it: {'; '.join(e)}. It and what came after it was not carried out." if e else "") + (f" {at}" if at else "")

    async def prime(self, f):
        """Nothing to do: P runs on every frame all the same, so that a sentence finds the newest screen already read and only has to be added to it."""
        self.primed = f.n; c = self.ctx; self.busy = True
        try:
            ids, at, seen = c.prompt(len(c.turns), c.cut, f)
            async for _ in self._request(ids[:seen], at, 1): pass
        finally: self.busy = False; self._see()

    def _request(self, ids, at, max_tokens):
        from vllm.inputs.engine import mm_input
        from vllm.multimodal.inputs import MultiModalKwargsItems
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        self.nreq += 1; sp = SamplingParams(**self.sample, logit_bias=self.never, max_tokens=max_tokens, output_kind=RequestOutputKind.DELTA, skip_special_tokens=not self.frames.inkling)      # (Inkling: its reply's parts are told apart by special tokens)
        if at:
            items = [None if f.sent else f.item for _, f in at]; pl = [dataclasses.replace(self.frames.template(f.w, f.h)[2], offset=o) for o, f in at]
            p = mm_input(ids, MultiModalKwargsItems({"image": items}), {"image": [f.ident for _, f in at]}, {"image": pl})
        else:
            from vllm.inputs.engine import tokens_input
            p = tokens_input(ids)
        for _, f in at:
            if f.sent and not self.o.get("dump", True): f.item = None                             # (the engine has it: the pixels need not be kept for as long as the conversation)
            f.sent = True
        return self.engine.generate(p, sp, f"{self.name}-{self.nreq}")

    def _send(self):
        self.link.send(wire.TOKENS, wire.tokens([(n, f, fin, t.encode()) for n, f, fin, t in self.acts[-3:]]))

    async def turn(self, f):
        c = self.ctx; say = " ".join(self.said); heard = list(self.sentences); self.said.clear(); self.sentences.clear(); self.stopped = False; redo = 0
        if f is not None: self.used = f.n
        small = self.loop.run_in_executor(None, self._shrink, f, None if f.raw is not None else f.item["pixel_values"].data) if f is not None and self.small and f.item is not None else None     # (made while the turn runs)
        n_img = c.shown(c.cut); full = sum(c.turns[i].small is not None for i in range(c.full_from, len(c.turns)))
        if full >= self.full_keep:                                                      # the full screenshots in the history become small, all at once
            c.full_from = len(c.turns)
            if n_img >= self.keep[1]: c.cut = self._cut(); self.next = None                  # (prepared in the gaps, so the prefix is already in the cache)
        if c.length() > self.full:                                                           # many small turns: the oldest go, except what the user said
            c.cut = self._cut(); self.next = None
            for floor in (self.keep[0], 1):                                                  # (long turns, too few to go by the floor: it gives way, or the engine's limit is reached)
                k = 0
                while c.length() > self.full // 2 and k < len(c.turns) - floor:
                    if c.turns[k].say: k += 1
                    else: del c.turns[k]; c.cut = max(0, c.cut - (k < c.cut)); c.full_from = max(0, c.full_from - (k < c.full_from))
                if c.length() <= self.full: break
        if self.shots:                                                                       # only the newest screenshots in the prompt, the ones before collapsed (Inkling: with
            k, cut = 0, len(c.turns)                                                         # every earlier screenshot full size it clicked a 40-px row off on 26% of aim-game
            while cut > c.cut and k < self.shots - 1: cut -= 1; k += c.turns[cut].frame is not None      # clicks, with none 1%: 2026-12-21, inkling/out/replay_1221_222735_aim_hist)
            c.cut = cut
        t_turn = now()
        if self.o.get("ahead", True) and c.full_from == len(c.turns) and not self.shots: await self.ahead()
        while True:
            t_p = now(); stamp = self.stamp(f); ids, at, _ = c.prompt(len(c.turns), c.cut, f, say, stamp); gen = self._request(ids, at, int(self.o.get("max_tokens", 1500))); text, toks, t_first, again = "", [], 0, False
            async for out in gen:
                if not t_first:
                    if self.said: say = " ".join([say, *self.said]).strip(); heard += self.sentences; self.said.clear(); self.sentences.clear(); again = True; break
                    t_first = now(); cached = getattr(out, "num_cached_tokens", None); self.n += 1; self.acts.append([self.n, f.n if f else self.used, False, c.lead]); act = self.acts[-1]; del self.acts[:-4]
                o = out.outputs[0]; text += o.text; toks.extend(o.token_ids); act[3], ends = program((lambda t: ds_points(t) if c.format == "deepseek" else t)(c.lead + text if c.effort == "off" else text.partition(c.mark)[2]), out.finished, self.one)
                act[2] = out.finished; self._send()
                if self.stopped or ends: break
            await gen.aclose()
            if not again: break
            redo += 1
        # Only a sentence, no program: it speaks to the user. Once it may have forgotten the program, and is told so; twice in a row it means that it has finished.
        # An answer with anything like a command in it is never that: it wants to go on, and only its form was wrong.
        kind = "" if self.stopped else closing(act[3]); self.prose = self.prose + 1 if kind == "sentence" else 0
        if kind == "done" or self.prose == 2: act[3] = act[3].rstrip() + "\n«done!»"; self.prose = 0
        act[2] = True; self._send(); t_end = now(); body = act[3].partition("«")[2].strip(); thought = text.partition(c.mark)[0] if c.effort != "off" else ""
        if c.format == "inkling": thought = thought.partition("<|end_message|>")[0]
        if not toks or toks[-1] != c.end: toks.append(c.end)
        made = len(toks)                                                                     # (what it wrote; the history may keep less)
        answer = text.partition(c.mark)[2] if c.effort != "off" else c.lead + text
        if c.format == "glimmer": toks = c.enc(" to=user<|message|>" + act[3]) + [c.end]       # (its template keeps only the answer of an earlier turn)
        elif c.format == "inkling":                                                          # (as it was understood, in the template's own form; what follows the tail)
            a = act[3][len(c.lead):] if c.lead and act[3].startswith(c.lead) else act[3]
            toks = c.enc((thought + "<|end_message|><|message_model|><|content_text|>" if c.effort != "off" else "") + a + "<|end_message|>") + [c.end]
        elif act[3] != (ds_points(answer) if c.format == "deepseek" else answer) and "«" in act[3]: toks = c.enc((thought + "</think>" if c.effort != "off" else "") + act[3]) + [c.end]        # (in the history as it was understood)
        if "«" not in act[3]: self.errors.setdefault(self.n, []).append(NOTHING)
        idle = body == "noop!»"; evs = re.findall(r'(?:^|>)\s*([a-z]+)!((?:"[^"]*"|[^>»"])*)', body)
        draw = bool(evs) and all(n in DRAW for n, _ in evs)                                 # (drawings change nothing in the screenshots: no waiting for them)
        for m in re.finditer(r"(?:^|[>«])\s*(keydown|keyup|mousedown|mouseup|done|fail)!([^>»]*)", "«" + body):    # what is held down from now on
            keys = [k.strip().strip('"').lower() for k in m[2].split(",") if k.strip()]
            if m[1] == "keydown": self.pressed += [k for k in keys if k not in self.pressed]
            elif m[1] == "keyup": self.pressed = [k for k in self.pressed if k == "the mouse button" or (keys and k not in keys)]
            elif m[1] == "mousedown": self.pressed = [k for k in self.pressed if k != "the mouse button"] + ["the mouse button"]
            elif m[1] == "mouseup": self.pressed = [k for k in self.pressed if k != "the mouse button"]
            else: self.pressed = []
        if not idle and not draw: self.need, self.need_at = self.n, t_end
        if not idle or say or self.keep_waits: c.turns.append(Turn(f, say, toks, stamp, await small if small else None))   # a wait stays too (what it saw while waiting is remembered); the screenshot in it from now on small
        if re.search(r"(^|[>«])(done|fail|answer)!", "«" + body): self.resting = True
        self.hold = t_end + (0 if idle else self.settle)                               # (a pause!, should one come, holds nothing up: the next picture is there in a moment anyway)
        rec = dict(start=t_turn, cached=cached, cut=c.cut, est=c.length(), n=self.n, frame=f.n if f else None, t_cap=f.t if f else None, got=f.at if f else None, v=getattr(f, "v", None), p=t_p, first=t_first, end=t_end, text=act[3], thought=thought, tokens=made, prompt=len(ids), say=say, stamp=stamp, heard=heard, redo=redo, rtt=self.link.rtt())
        if self.o.get("dump", True): self.dumping.append(self.loop.run_in_executor(None, lambda r=rec, ids=ids, f=f: r.update(self._dump(ids, f))))     # (beside the loop; the session waits for it at its end)
        self.log.append(rec); self.link.send(wire.LOG, wire.ctrl(turn={k: v for k, v in rec.items() if k not in ("jpg", "asked")}))

    def _shrink(self, f, px):
        """The screenshot as it stays in the history: small. (a thread of its own, while the turn runs)"""
        from PIL import Image
        W, H = self.small; im = Image.frombytes("RGB", (f.w, f.h), bytes(f.raw) if f.raw is not None else px.cpu().numpy().tobytes()).resize((W, H), Image.BILINEAR, reducing_gap=2.0)
        b = bytearray(im.tobytes()); return dataclasses.replace(f, w=W, h=H, ident=f.ident + "-s", item=self.frames.item(W, H, b), sent=False, raw=b if f.raw is not None else None)

    def _dump(self, ids, f):
        """For looking into it: the prompt as text and the newest screenshot as the model gets them."""
        import base64, io
        from PIL import Image
        import numpy as np
        pad = self.ctx.pad; a = np.asarray(ids); keep = np.ones(len(a), bool); keep[1:] = ~((a[1:] == pad) & (a[:-1] == pad))
        d = dict(asked=DUMP_TOK[id(self.ctx.tok)].decode(a[keep].tolist()))
        if f is not None: b = io.BytesIO(); px = bytes(f.raw) if f.raw is not None else f.item["pixel_values"].data.cpu().numpy().tobytes(); Image.frombytes("RGB", (f.w, f.h), px).save(b, "JPEG", quality=80); d["jpg"] = base64.b64encode(b.getvalue()).decode()
        return d

    # ---- the context after the next collapse, built ahead in the idle part of a tick, one screenshot at a time
    def _cut(self):
        """where the next collapse puts the cut: self.keep[1] - self.keep[0] screenshots on from the present one (the same as prepare() builds ahead)"""
        c, k, cut = self.ctx, 0, self.ctx.cut
        while cut < len(c.turns) and k < self.keep[1] - self.keep[0]: k += c.turns[cut].frame is not None; cut += 1
        return cut

    async def ahead(self):
        """The history up to where the newest screenshot goes, read as a request of its own: the linear-attention layers keep their state only where a
        prefill ends, and the next turn changes the context right there (its screenshot before is made small). So the next turn reads only what is new."""
        c = self.ctx
        if not c.turns or self.ahead_done == (len(c.turns), c.cut): return
        ids, at, _ = c.prompt(len(c.turns), c.cut, tail=False); self.ahead_done = (len(c.turns), c.cut)
        async for _ in self._request(ids, at, 1): pass

    async def shrink_ahead(self):
        """The history as it reads once its full screenshots are made small (every full_keep turns), read in the gaps between turns, 4 turns at a time:
        the turn that makes them small then reads only what is new (it read all of them again first: 95-630 ms for Qwen4, 150-300 ms for Inkling).
        Only while the gaps are longer than a reading takes (waiting for pages, scrolling): when the next frame is there at once (typing, clicking), a reading
        in between delays that turn by more than it saves (on 2026-12-21, Inkling: 17 of 18 readings delayed a turn, 531 ms in all)."""
        c = self.ctx; n = len(c.turns); full = sum(c.turns[i].small is not None for i in range(c.full_from, n))
        if not self.o.get("shrink_ahead", True) or self.shots or not full or self.said or self.fresh(self.latest): return     # (a frame is waiting: later; shots: the history's screenshots are collapsed anyway)
        if len(self.gaps) < 3 or sorted(self.gaps)[len(self.gaps) // 2] < self.prime_ms: return                 # only where the GPU would sit idle: else the next turn waits for it
        key = (c.full_from, c.cut)
        if self.shrunk is None or self.shrunk[0] != key: self.shrunk = (key, c.full_from)
        if n - self.shrunk[1] < 4 and not (full >= self.full_keep and n > self.shrunk[1]): return               # (and what is left, just before they are made small)
        ids, at, _ = c.prompt(n, c.cut, tail=False, small_all=True); t = now()
        async for _ in self._request(ids, at, 1): pass
        self.shrunk = (key, n); self.log.append(dict(shrunk=n, at=t, ms=now() - t)); self.prime_ms = .7 * self.prime_ms + .3 * (now() - t)
        if full >= self.full_keep: self.ahead_done = (n, c.cut)                       # (the next turn makes them small: what ahead() would read is read)

    async def prepare(self):
        c = self.ctx; shown = c.shown(c.cut); left = self.keep[1] - shown                     # (turns until the collapse)
        if shown <= self.keep[1] - self.keep[0] or self.said: return
        if self.fresh(self.latest): return                              # a frame is waiting: later (what is not ready at the cut, the turn reads itself)
        # where the cut will be then
        k, cut = 0, c.cut
        while cut < len(c.turns) and k < self.keep[1] - self.keep[0]: k += c.turns[cut].frame is not None; cut += 1
        if self.next is None or self.next[0] != cut: self.next = (cut, cut)
        done = self.next[1]
        if done >= len(c.turns): return
        upto = min(len(c.turns), done + 4); ids, at, _ = c.prompt(upto, cut, tail=False, small_all=True); t = now()       # (4 turns at a time, in the gaps: about as quick as one)
        async for _ in self._request(ids, at, 1): pass
        self.next = (cut, upto); self.log.append(dict(prepared=upto, cut=cut, at=t, ms=now() - t))
