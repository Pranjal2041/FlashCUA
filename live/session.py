"""One live session: frames, sentences and actions between the app and the engine.

Frames can arrive during generation. The newest pending frame goes to the
vision encoder when the engine is free. The action stream carries cumulative
commands, so a later packet can cover an earlier one still in flight.
"""
import asyncio
import dataclasses
import json
import re
import threading
import time
import zlib
import uuid
from pathlib import Path

import torch

import wire

now = lambda: time.perf_counter() * 1e3
TIME = "Each screenshot says how long after your last action it was taken. Things on a computer take time to show: menus and windows open, apps start, pages load, typed text appears, animations run, and how long that takes varies. If a screenshot does not show the effect of your last action yet, it most likely came too soon, not that the action failed: wait with «noop!», which brings the next screenshot, and do not repeat the action. Only when the screen has had time to change and still shows no effect, try again or try something else."
TIME_PATIENT = "Each screenshot says how long after your last action it was taken. The screen often takes a second or more to show the effect of an action: menus and windows open, apps start, pages load, typed text appears, animations run. A screenshot taken less than 1 s after your action proves nothing: if it does not show the effect yet, answer «noop!» to get the next screenshot, and do not repeat the action. Keep answering «noop!» until a screenshot taken at least 1 s after your action (about 10 screenshots); only if that one still shows no effect, try again or try something else."
UNTIMED = "Act at once on what is visible now. When the next step needs the screen to change first, use «noop!»; the next screenshot follows immediately."
GRID = "Coordinates must be in 0..999, mapped to pixels by x*width/999 and y*height/999, with 999 selecting the last physical pixel."
PIXELS = "Coordinates are the pixels of the screenshot, X in 0..{W} from the left and Y in 0..{H} from the top."
POINTS = ("Write every point X,Y in your point format, <｜point｜>[[X,Y]]<｜/point｜>, with X and Y relative to the screenshot from 0 to 999: X from 0 (left edge) to 999 (right edge), "
          "Y from 0 (top edge) to 999 (bottom edge). For example click!<｜point｜>[[500,500]]<｜/point｜> clicks the middle of the screen.")
PLAIN = "After each screenshot answer with exactly one RIL program between « and » and nothing else. Think in a few words about what to do, not about where: positions are written directly into the program, never worked out or mentioned in your thoughts."
WORDS = "After each screenshot first write one short sentence, at most twelve words: whether the newest screenshot shows the effect of your last action, and what comes next. Then exactly one RIL program between « and ». No Markdown."


FULL = 115000           # tokens of context at which it is shortened (the engine takes 131,072)
# Preserve tokenizer copies across reloads between sessions.
DUMP_TOK = globals().get("DUMP_TOK", {})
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
               "<｜User｜>Open the second file.<｜Assistant｜></think>«double!<｜point｜>[[455,268]]<｜/point｜>»<｜end▁of▁sentence｜>")


# RIL strings are JSON-quoted. The closing quote and even the second byte
# of a backslash escape may be missing while the answer is streaming.
_RIL_QUOTED = re.compile(r'("(?:[^"\\]|\\.)*(?:"|\\?\Z))', re.S)
_DS_POINT = re.compile(r"(?:<｜point｜>)?\[\[\s*(\d+)\s*,\s*(\d+)\s*\]\](?:<｜/point｜>)?")
_DS_PARTIAL = re.compile(r"<｜point｜>$|(?:<｜point｜>)?\[\[?[\d\s,]*\]?$")


def ds_points(text):
    """Convert points to RIL coordinates without changing typed text."""
    chunks = _RIL_QUOTED.split(text)
    for i in range(0, len(chunks), 2):
        chunks[i] = _DS_POINT.sub(r"\1,\2", chunks[i])
    # A marker can span several stream updates. Do not expose its partial
    # spelling to the client, which has already consumed the previous prefix.
    tail = chunks[-1]
    start = tail.rfind("<")
    if start >= 0 and any(tag.startswith(tail[start:]) for tag in ("<｜point｜>", "<｜/point｜>")):
        tail = tail[:start]
    chunks[-1] = _DS_PARTIAL.sub("", tail)
    return "".join(chunks)


def ds_history(act):
    """Write point arguments in the format expected in DeepSeek history."""
    pairs = {"drag": (2, 0), "mark": (2, 0), "arrow": (2, 0), "scroll": (1,)}

    def one(m):
        a = m[2].split(",")
        for i in pairs.get(m[1], (0,)):
            if i + 1 < len(a) and all(re.fullmatch(r"\s*-?\d+\s*", x) for x in a[i:i + 2]): a[i:i + 2] = [f"<｜point｜>[[{a[i].strip()},{a[i + 1].strip()}]]<｜/point｜>"]
        return f"{m[1]}!{','.join(a)}"
    return "".join(x if x.startswith('"') else re.sub(r"\b(click|right|middle|double|triple|move|mousedown|mouseup|point|note|drag|mark|arrow|scroll)!([^>»\"]*)", one, x)
                   for x in _RIL_QUOTED.split(act))                                        # (what is typed stays as it is)

# DeepSeek's own way of acting (option "calls"): the tools in its system prompt as its encoding/encoding.py renders them (TOOLS_TEMPLATE), its calls in DSML,
# what a call did as a <tool_result>, and in thinking mode the earlier turns without their thinking (drop_thinking). Its calls are carried out as RIL.
_DSP = {"type": "string", "description": "the place, in your point format: <｜point｜>[[X,Y]]<｜/point｜>, X and Y from 0 to 999"}
DS_TOOLS = [
    {"name": "click", "description": "Left click at a point.", "parameters": {"type": "object", "properties": {"point": _DSP, "keys": {"type": "string", "description": "keys held down during the click, e.g. cmd or shift+cmd (optional)"}}, "required": ["point"]}},
    {"name": "double_click", "description": "Double click at a point.", "parameters": {"type": "object", "properties": {"point": _DSP}, "required": ["point"]}},
    {"name": "right_click", "description": "Right click at a point.", "parameters": {"type": "object", "properties": {"point": _DSP}, "required": ["point"]}},
    {"name": "move", "description": "Move the pointer to a point.", "parameters": {"type": "object", "properties": {"point": _DSP}, "required": ["point"]}},
    {"name": "drag", "description": "Drag from one point to another.", "parameters": {"type": "object", "properties": {"start": _DSP, "end": _DSP}, "required": ["start", "end"]}},
    {"name": "scroll", "description": "Turn the mouse wheel.", "parameters": {"type": "object", "properties": {"amount": {"type": "integer", "description": "wheel steps from -10 to 10: negative scrolls down, positive up"},
                                                                                                    "point": {**_DSP, "description": "where to scroll (optional): " + _DSP["description"]}}, "required": ["amount"]}},
    {"name": "type", "description": "Type text.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "key", "description": "Press a key or a combination of keys, e.g. return, cmd+t or shift+cmd+4.", "parameters": {"type": "object", "properties": {"keys": {"type": "string"}}, "required": ["keys"]}},
    {"name": "wait", "description": "Leave the screen as it is and look at the next screenshot.", "parameters": {"type": "object", "properties": {}}},
    {"name": "done", "description": "Finish, when everything the user asked for is done.", "parameters": {"type": "object", "properties": {"message": {"type": "string", "description": "one short sentence for the user: what you did, or what you found when they asked for something"}}, "required": ["message"]}},
    {"name": "fail", "description": "Give up.", "parameters": {"type": "object", "properties": {"reason": {"type": "string", "description": "why, in a few words"}}, "required": ["reason"]}},
]
DS_TOOLS_TEXT = ("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
                 "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n"
                 "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n"
                 "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
                 "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
                 "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n" + "\n".join(json.dumps(t, ensure_ascii=False) for t in DS_TOOLS)
                 + "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n")
DS_CALLS_INTRO = ("Act on the desktop with the tools below: one tool call after each screenshot. Give every point in your point format, <｜point｜>[[X,Y]]<｜/point｜>, with X and Y relative "
                  "to the screenshot from 0 to 999: X from 0 (left edge) to 999 (right edge), Y from 0 (top edge) to 999 (bottom edge). To wait for the screen to change, call wait: new screenshots "
                  "keep coming by themselves. When everything the user asked for is done, call done. After a call, each screenshot comes with its result: how long after the call was carried out it was "
                  "taken, and where the pointer is.\nCollapsed screenshots appear as: This screenshot has been collapsed.")
DS_CALLS_NOTHING = "Your last answer had no tool call, so nothing was carried out."


def _ds_call(name, point):
    return (f"<｜DSML｜ invoke name=\"{name}\">\n<｜DSML｜ parameter name=\"point\" string=\"true\"><｜point｜>[[{point[0]},{point[1]}]]<｜/point｜></｜DSML｜ parameter>\n</｜DSML｜ invoke>")


DS_CALL_EXAMPLES = ("\n\nThe first two exchanges below are examples of the answer form from another session; the session itself begins after them."
                    "<｜User｜>Click the Downloads folder in the sidebar.<｜Assistant｜></think>\n\n<｜DSML｜ calls>\n" + _ds_call("click", (92, 341)) + "\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
                    "<｜User｜>Open the second file.<｜Assistant｜></think>\n\n<｜DSML｜ calls>\n" + _ds_call("double_click", (455, 268)) + "\n</｜DSML｜ calls><｜end▁of▁sentence｜>")


def ds_calls_prompt(s):
    """The system prompt with tools in place of RIL"""
    s = re.sub(r"Use RIL to invoke the desktop endpoints below\..*?Collapsed screenshots appear as: This screenshot has been collapsed\.", lambda m: DS_CALLS_INTRO, s, flags=re.S)
    s = s.replace(PLAIN, "After each screenshot answer with exactly one tool call. Think in a few words about what to do, not about where: positions are written directly into the call, never worked out or mentioned in your thoughts.")
    return s.replace("answer «noop!»", "call wait").replace("with «noop!»", "with wait").replace("«noop!»", "wait")


_DS_INVOKE = re.compile(r"<(?:｜DSML｜)?\s?invoke name=\"([^\"]*)\">(.*?)</(?:｜DSML｜)?\s?invoke>", re.S)
_DS_PARAM = re.compile(r"<(?:｜DSML｜)?\s?parameter name=\"([^\"]*)\"(?: string=\"(true|false)\")?>(.*?)</(?:｜DSML｜)?\s?parameter>", re.S)
_DS_CALLS = re.compile(r"<(?:｜DSML｜)?\s?calls>"); _DS_CALLS_END = re.compile(r"</(?:｜DSML｜)?\s?calls>")


def ds_invokes(text):
    """the complete calls in a DSML block: [(name, [(parameter, string, value)])]"""
    m = _DS_CALLS.search(text)
    return [] if not m else [(n, [(k, s or "true", v) for k, s, v in _DS_PARAM.findall(body)]) for n, body in _DS_INVOKE.findall(text[m.end():])]


def _ds_xy(v):
    n = re.findall(r"-?\d+(?:\.\d+)?", v or ""); return f"{round(float(n[0]))},{round(float(n[1]))}" if len(n) >= 2 else None


def _ril_str(s): return json.dumps(s, ensure_ascii=False).replace("«", "\\u00ab").replace("»", "\\u00bb")


def _ril_keys(keys): return ",".join(k.lower() if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) and k not in ("on", "off", "nil") else _ril_str(k) for k in re.split(r"\s*\+\s*|\s*,\s*|\s+", keys.strip()) if k)


def ds_event(name, a):
    """one call as one RIL event (an unknown one stays unknown: the screenshot after it says so)"""
    p = _ds_xy(a.get("point"))
    if name in ("click", "double_click", "right_click", "middle_click", "triple_click", "move"):
        ev = {"click": "click", "double_click": "double", "right_click": "right", "middle_click": "middle", "triple_click": "triple", "move": "move"}[name]
        return f"{ev}!{p}" + (f",({_ril_keys(a['keys'])},)" if p and a.get("keys") else "") if p else f"{ev}!"
    if name == "drag": x, y = _ds_xy(a.get("start")), _ds_xy(a.get("end")); return f"drag!{x},{y}" if x and y else "drag!"
    if name == "scroll":
        try: n = round(float(a.get("amount", "0")))
        except ValueError: n = 0
        return f"scroll!{n}" + (f",{p}" if p else "")
    if name == "type": return "type!" + _ril_str(a.get("text", ""))
    if name == "key": return "key!" + _ril_keys(a.get("keys", ""))
    if name == "wait": return "noop!"
    if name == "done": return "done!" + _ril_str(a.get("message", ""))
    if name == "fail": return "fail!" + _ril_str(a.get("reason", ""))
    return re.sub(r"[^a-z_]", "", name.lower()) + "!"


def ds_calls(text, over=False):
    """DeepSeek's calls as one RIL program, as far as they are complete; an answer without calls is its last word to the user: done!"..." (in the end only)"""
    m = _DS_CALLS.search(text)
    if not m: return f"«done!{_ril_str(text.strip())}»" if over and text.strip() else ""
    evs = [ds_event(n, {k: v for k, _, v in ps}) for n, ps in ds_invokes(text)]; closed = over or _DS_CALLS_END.search(text, m.end())
    return ("«" + ">".join(evs) + ("»" if closed else "")) if evs else ("«noop!»" if closed else "")


def ds_dsml(text):
    """an answer as the history keeps it: its complete calls rewritten in DSML as its encoding writes them, every point in its point format; without calls, its words"""
    calls = ds_invokes(text)
    if not calls: return text.strip()
    def val(k, v): return f"<｜point｜>[[{_ds_xy(v)}]]<｜/point｜>" if k in ("point", "start", "end") and _ds_xy(v) else v
    inv = [f"<｜DSML｜ invoke name=\"{n}\">\n" + "\n".join(f"<｜DSML｜ parameter name=\"{k}\" string=\"{s}\">{val(k, v)}</｜DSML｜ parameter>" for k, s, v in ps) + "\n</｜DSML｜ invoke>" for n, ps in calls]
    return "\n\n<｜DSML｜ calls>\n" + "\n".join(inv) + "\n</｜DSML｜ calls>"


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
        """Return row-major 40×40 RGB patches in BF16, padded with -1 at the bottom and right."""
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
    """Match DeepSeek's ImageOps.pad and row-major RGB patch order exactly."""
    from PIL import Image
    import numpy as np
    image = Image.frombytes("RGB", (w, h), raw)
    if (rw, rh) != (w, h):
        image = image.resize((rw, rh), Image.Resampling.BICUBIC)
    if (rw, rh) != (gw, gh):
        padded = Image.new("RGB", (gw, gh), (127, 127, 127))
        padded.paste(image, (ox, oy))
        image = padded
    rgb = np.asarray(image, dtype=np.uint8)
    patches = rgb.reshape(gh // 14, 14, gw // 14, 14, 3).transpose(0, 2, 4, 1, 3)
    out = torch.from_numpy(np.ascontiguousarray(patches.reshape(-1, 3, 14, 14)))
    return out if dtype == torch.uint8 else ((out.float() / 255 - 0.5) / 0.5).to(dtype)



@dataclasses.dataclass
class Frame:
    n: int; t: float; w: int; h: int; acted: int; ident: str; item: object; at: float; view: int = 0; pointer: tuple = None; sent: bool = False; raw: object = None
    masked: bool = False


@dataclasses.dataclass
class Turn:
    frame: Frame | None; say: str; reply: list; stamp: str = ""; small: Frame | None = None


class Context:
    """The conversation as tokens, in the model's own format. `cut`: turns before it show their screenshot as collapsed."""

    def __init__(self, frames):
        self.fr = frames; t = self.tok = frames.engine.renderer.get_tokenizer(); self.enc = lambda s: t.encode(s, add_special_tokens=False); self.turns, self.cut, self.full_from = [], 0, 0
        self.native = None

    def start(self, system, words=False, format="qwen4", role="tool", effort="off"):
        e = self.enc; self.format = format; self.lead = "" if words or effort != "off" else "«"; self.effort = effort; self.htail = None; calls = getattr(self, "calls", False); self.nl = e("\n"); first = "<|im_start|>user\n"; GONE = "This screenshot has been collapsed."
        self.end, self.eom, self.user, self.mark, self.pad, vs, ve = e("<|im_end|>")[0], "<|im_end|>\n", "<|im_start|>user", "</think>", e("<|image_pad|>")[0], "<|vision_start|>", "<|vision_end|>"
        if format == "inkling":                                                              # Inkling 2's chat_template.jinja: messages of typed parts; it opens its own reply
            msg = lambda role, kind, text: f"<|message_{role}|><|content_{kind}|>{text}<|end_message|>"
            level = {"none": 0, "off": 0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9}.get(effort, effort); self.effort = "off" if not float(level) else effort
            self.head = e(msg("system", "text", system) + msg("system", "text", f"Thinking effort level: {level}"))
            first = then = "<|message_user|>"; self.user = "<|message_user|><|content_text|>"; self.sep = False; self.after = vs = ""; ve = "<|end_message|>"
            self.end, self.eom, self.mark, self.pad, self.nl = e("<|content_model_end_sampling|>")[0], "<|end_message|>", "<|content_text|>", self.tok.convert_tokens_to_ids("<|unused_200054|>"), []
            self.lead = "" if words or self.effort != "off" else "«"; GONE = "<|content_text|>" + GONE + "<|end_message|>"; vs, ve = "", ""
            self.tail = e("<|message_model|>" + ("<|content_text|>" + self.lead if self.effort == "off" else "<|content_thinking|>"))
            self.words_cache = {}; self.open = {True: e(first), False: e(then)}; self.gone = {True: e(first + GONE), False: e(then + GONE)}; self.close = e("<|end_message|>")
            return
        if format == "deepseek":                                                             # DeepSeek V4.1's encoding/encoding.py: chat mode answers right after </think>
            budget = {"low": 50, "medium": 75, "high": 75, "max": 100}.get(effort, effort); effort_text = "" if effort == "off" else f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            self.lead = "" if calls else self.lead; self.head = e("<｜begin▁of▁sentence｜><｜System｜>" + effort_text + system + ("\n\n" + DS_TOOLS_TEXT + DS_CALL_EXAMPLES if calls else DS_EXAMPLES if effort == "off" else "")); then = first = self.user = "<｜User｜>"; self.sep = False; self.after = vs = ve = ""
            self.end, self.eom, self.mark, self.pad, self.nl = e("<｜end▁of▁sentence｜>")[0], "", "</think>", self.tok.convert_tokens_to_ids("<｜deepseek_image｜>"), []
            self.tail = e("<｜Assistant｜>" + ("</think>" + self.lead if effort == "off" else "<think>"))
            if calls and effort != "off": self.htail = e("<｜Assistant｜></think>")            # (calls: as its encoding drops the thinking of the earlier turns)
        elif format == "glimmer":                                                            # Muse Glimmer 1.5's chat_template.jinja: it thinks in a message to "self" and answers in one to "user"
            then = first = self.user = "<|start|>user<|message|>"; self.sep = False; self.after = vs = ve = ""; self.end, self.eom, self.mark, self.pad, self.nl = e("<|eot|>")[0], "<|eot|>", "to=user", e("<|patch|>")[0], []
            self.head = e(self.tok.apply_chat_template([{"role": "system", "content": system}], tokenize=False, reasoning_effort=effort)); self.tail = e("<|start|>assistant")
        elif format == "qwen4":                                                                # tokenizer-compat/chat_template.jinja of Qwen4, reasoning_effort="off"
            then = f"<|im_start|>{role}\n"; self.sep = role == "tool"; self.head = e(f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>system\n{system}<|im_end|>\n"); self.after = ""
            self.tail = e("<|im_start|>assistant\n<think>" + ("</think>" if effort == "off" else "") + self.lead)
        else:                                                                                # the RIL-trained Qwen3.8-27B
            then = first = "<|im_start|>user\n<tool_response>\n"; self.sep = False; self.head = e(f"<|im_start|>system\n{system}<|im_end|>\n"); self.after = "\n</tool_response>"
            self.tail = e("<|im_start|>assistant\n<think>\n\n</think>\n\n" + self.lead)
        self.words_cache = {}; self.open = {True: e(first + vs), False: e(then + vs)}; self.gone = {True: e(first + GONE + self.after), False: e(then + GONE + self.after)}; self.close = e(ve + self.after)

    def shown(self, cut): return sum(x.frame is not None for x in self.turns[cut:])

    def length(self):
        if self.native: return self.native.length()
        return len(self.head) + sum(len(x.reply) + 60 + (self.fr.template(p.w, p.h)[2].length if (p := self.pic(i)) is not None and i >= self.cut else 0) for i, x in enumerate(self.turns))

    def words_of(self, first, frame, say, stamp):
        """what follows the screenshot in its message, up to the end of what the model is given"""
        if self.format == "deepseek":                                                        # (a user message: the screenshot, then its words after a blank line)
            if getattr(self, "calls", False):                                               # (what the last call did, as its result)
                stamp = stamp.replace(NOTHING, DS_CALLS_NOTHING); stamp = f"<tool_result>{stamp}</tool_result>" if stamp and not first else stamp
            text = ("\n\n" if getattr(self, "calls", False) else "\n").join(x for x in (stamp, say) if x); return text if frame is None else ("\n\n" + text if text else "")
        if self.format == "inkling":                                                         # (a screenshot is a message of its own; the words, if any, the next one)
            text = "\n".join(x for x in (stamp, say) if x)
            return f"{text}<|end_message|>" if frame is None else (f"<|message_user|><|content_text|>{text}<|end_message|>" if text else "")
        a = (f"\n{say}" if self.format in ("qwen4", "glimmer") else f"\nUser: {say}") if say else ""; b = f"\n{stamp}" if stamp else ""
        if self.sep and not first and frame is not None: return f"{b}\n<|im_end|>\n" + (f"<|im_start|>user\n{say}<|im_end|>\n" if say else "")      # a tool's message, then the user's own
        return f"{b}{a}{self.eom}"

    def pic(self, i, small_all=False):
        """the screenshot of turn i as the history shows it: small before `full_from` (the batch size is full_keep), full after"""
        x = self.turns[i]; return x.small if x.small is not None and (small_all or i < self.full_from) else x.frame

    def prompt(self, upto, cut, frame=None, say="", stamp="", tail=True, small_all=False):
        """-> tokens, [(offset, frame)], where the last screenshot ends: the first `upto` turns and, if `tail`, the turn that is to be answered"""
        if self.native: return self.native.prompt(upto, cut, frame, say, stamp, tail, small_all)
        ids, at, seen = list(self.head), [], 0
        def turn(i, f, say, stamp, shown, last=False):
            nonlocal seen
            if f is None: ids.extend(self.enc(self.user))
            elif shown: ids.extend(self.open[i == 0]); at.append((len(ids), f)); ids.extend(self.fr.template(f.w, f.h)[1]); ids.extend(self.close); seen = len(ids)
            else: ids.extend(self.gone[i == 0])
            k = (i == 0, f is None, say, stamp); w = self.words_cache.get(k)
            if w is None: w = self.words_cache[k] = self.enc(self.words_of(i == 0, f, say, stamp))       # (a history of hundreds of turns: each tokenized once)
            ids.extend(w); ids.extend(self.tail if last or self.htail is None else self.htail)
        for i, x in enumerate(self.turns[:upto]): turn(i, self.pic(i, small_all), x.say, x.stamp, i >= cut); ids.extend(x.reply); ids.extend(self.nl)
        if tail: turn(upto, frame, say, stamp, True, True)
        return ids, at, seen


class Session:
    def __init__(self, engine, link, frames, o):
        self.engine, self.link, self.frames, self.o, self.loop = engine, link, frames, o, asyncio.get_running_loop()
        self.ctx = Context(frames)
        self.compact = None
        if frames.deepseek and o.get("compact", False):
            import compact
            self.compact = compact
        self.start_task = self.stopped = False
        self.capture_after = self.awaiting_since = 0.0
        self.idle_prefix = None
        self.previous_pixels = None
        self.correction = ""
        self.last_video = None
        self.last_video_at = None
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
        # Options can change within a session. Preserve the history and its
        # resolution boundary, but recompute prefixes for the new prompt.
        self.next = self.shrunk = self.ahead_done = None
        o, G, I, D = self.o, self.frames.glimmer, self.frames.inkling, self.frames.deepseek; self.keep = tuple(o.get("keep", KEEP)); self.full = int(o.get("full", FULL)); self.shots = int(o.get("shots", 1 if D and not self.compact else 0)); self.full_keep = int(o.get("full_keep", 16)); self.one = bool(o.get("one", True)); self.keep_waits = bool(o.get("keep_waits", True)); self.small = tuple(o.get("small", [448, 308] if G else [480, 280] if I else [714, 420] if D else [448, 256])) or None
        if self.small: self.frames.template(*self.small)                                     # (made here, so that the thread that shrinks only reads it)
        if self.compact:
            self.settle = float(o.get("settle_ms", 100))
            model = getattr(getattr(self.engine, "model_config", None), "model", "")
            self.model_name = Path(model).name.split("__", 1)[-1] if model else "DeepSeek"
            self.size = tuple(o.get("sizes", [[1600, 896]])[0])
            self.units = tuple(x - 1 for x in self.size)
            self.link.send(wire.LOG, wire.ctrl(units=self.units, after_input_ms=self.settle, stop_ack=True))
            self.sample = {"temperature": 1.0, **o.get("sampling", {})}
            self.never = None
            self.idle_prefix = None
            self.ctx.native = self.compact.Template(
                self.ctx, o.get("system") or self.compact.policy.SYSTEM, o.get("effort", "low"))
            return
        self.words = bool(o.get("words", False)); self.settle = float(o.get("settle_ms", 0))          # settle_ms: for diagnosis only; the user does not want any waiting for the screen
        s = o.get("system") or (Path(__file__).parent / "prompt.txt").read_text().strip(); self.timing = bool(o.get("timing", True)); self.sample = {**({"temperature": 0.6, "top_p": 0.95} if I else {"temperature": 1.0, "top_p": 1.0} if D else {"temperature": 1.0, "top_p": 0.95, "top_k": 64 if G else 20}), **o.get("sampling", {})}     # (the model card's, for thinking; Inkling's card gives none)
        t = self.ctx.enc("<tool_call>"); self.never = {t[0]: -100.0} if len(t) == 1 and o.get("ban", True) else None      # the other way of acting that Qwen4 was trained on; nobody reads it here, the action would be lost
        # Keep the timer instruction of the original Qwen/Glimmer sessions.
        timing_hint = TIME_PATIENT if I or D else TIME
        s = s.replace("{FORM}", WORDS if self.words else PLAIN).replace("{TIME}", timing_hint if self.timing else UNTIMED).replace("{MACHINE}", o.get("machine", "a Mac"))
        # Qwen's default prompt names a 1280x720 screen. Its existing Mac mapping
        # uses the 1280x736 frame. Inkling uses frame pixels and DeepSeek uses 0..999.
        W, H = o.get("units", [1000, 1000] if G or D else list(o["sizes"][0]) if I and o.get("sizes") else [1280, 736] if I else [1280, 720]); self.units = (W - 1, (735 if H == 720 and not (I or D) else H - 1)); self.link.send(wire.LOG, wire.ctrl(units=self.units))
        if D: s = s.replace("* The screen's resolution is {SIZE}.\n", "").replace("* Earlier screenshots in the conversation are kept smaller, to save space; the newest one is always full size, and coordinates always refer to it.",
                                "* Only the newest screenshot is shown; the earlier ones are collapsed. Coordinates always refer to the newest one.").replace("{COORDINATES}", POINTS)
        self.ctx.calls = bool(D and o.get("calls"))
        if self.ctx.calls:
            s = ds_calls_prompt(s)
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
        if self.compact:
            if (w, h) != self.size:
                self.link.send(wire.LOG, wire.ctrl(error=f"Live requires a {self.size[0]}x{self.size[1]} capture"))
                raise ConnectionError("wrong capture dimensions")
            if self.have != wire.NONE and n <= self.have: return
        header = bytes(body[:4])
        whole = header == b"KEY1" or (header == b"H265" and len(body) > 4 and body[4] and base == wire.NONE)
        if self.lost and not whole: return                                          # a fresh picture is on its way; nothing is done on a doubtful one
        try:
            if header == b"H265":
                if len(body) < 5:
                    raise wire.OutOfStep(f"frame {n}: incomplete video header")
                if self.film is None or body[4]: self.film = wire.Film()
                raw = mi._frame_buffer(w * h * 3); self.film.apply(body, self.pix if not whole and self.pix is not None and len(self.pix) == w * h * 3 else None, w, h, raw)
            elif whole:
                pixels = zlib.decompress(body[4:])
                if len(pixels) != w * h * 3:
                    raise wire.OutOfStep(f"frame {n}: wrong size for {w}x{h} RGB")
                raw = mi._frame_buffer(len(pixels))
                raw[:] = pixels
            elif not body:
                if self.pix is None or len(self.pix) != w * h * 3:
                    raise wire.OutOfStep(f"frame {n}: no matching base")
                raw = self.pix
            else: raw = mi._apply_frame_delta(f"{self.name}-{base}", w, h, bytes(body))
            if base not in (wire.NONE, self.have): raise wire.OutOfStep(f"frame {n} builds on {base}, here is {self.have}")
        except (wire.OutOfStep, ValueError, zlib.error) as e:
            print(f"picture {n}: {e}; asking for a fresh one", flush=True); self.lost = True; self.film = None; self.resyncs += 1; self.link.send(wire.LOG, wire.ctrl(resync=n, why=str(e))); return
        self.lost, self.have = False, n
        mi._store_raw_frame(key, w, h, raw); self.pix = raw
        self.view += len(body) > 0
        if len(body) > 20000: self.link.send(wire.LOG, wire.ctrl(seen=[n, t, now()]))
        pointer = None if px == wire.OFF else (px, py)
        if self.compact and not body and self.previous_pixels is not None:
            # An unchanged observation still advances the client's clock. Reuse
            # the visual identity and its exact pixels, never its timestamp.
            f = dataclasses.replace(self.previous_pixels, n=n, t=t_cap, acted=acted, at=t, pointer=pointer)
        else:
            pixels, masked = self.compact.model_pixels(raw, w, h) if self.compact else (raw, False)
            f = Frame(n, t_cap, w, h, acted, key, self.frames.item(w, h, pixels), t, self.view,
                      pointer, raw=pixels if self.frames.raw else None, masked=masked)
            if self.compact: self.previous_pixels = f
        self.loop.call_soon_threadsafe(self._frame, f, raw)

    def _frame(self, f, raw):
        # Coalesce pending frames while the main engine is busy.
        if self.compact and f.ident == self.last_video:
            f.v = self.last_video_at
        self.latest = f; self.held = (f, raw)
        if f.acted >= self.need and self.base[0] != self.need: self.base = (self.need, f.t)
        if not self.busy or self.o.get("v_along"): self.loop.call_soon(self._see)                               # (after everything that has arrived: of several frames only the newest counts)
        self.wake.set()

    def _see(self):
        if self.held is None: return
        f, raw = self.held; self.held = None
        if self.compact:
            if self.last_video == f.ident or "patches" not in f.item: return
            # The existing engine codec operates on rows of bytes. Repack
            # neither coordinates nor colors on the way to the TP workers.
            patches = f.item["patches"].data
            grid = tuple(f.item["vit_grid"].data.tolist())
            raw = memoryview(patches.view(torch.uint8).numpy()).cast("B")
        elif "image_grid_thw" in f.item:
            grid = tuple(f.item["image_grid_thw"].data.view(-1).tolist()[1:])
        else: return
        from vllm import rt_frame_hints as hints
        if hints.preencode_sender is None: return
        f.v = now()
        hints.preencode_sender(raw, (f.w, f.h), grid, f.ident)
        self.last_video, self.last_video_at = f.ident, f.v

    def _say(self, t, t_mac, text):
        if self.compact:
            self.capture_after = max(self.capture_after, t_mac)
        if self.compact and self.resting:
            self.start_task = True
            self.correction = ""
        self.said.append(text.strip()); self.sentences.append((t, t_mac)); self.resting = False; self.hold = 0; self.wake.set()

    def heard(self, m):
        """a sentence from ears.py"""
        self.link.send(wire.LOG, wire.ctrl(heard=m["sentence"], last=m["last"], end=m["end"])); self.log.append(dict(m, got=now())); self._say(now(), m["end"], m["sentence"])

    def _ctrl(self, t, b):
        import json
        m = json.loads(b)
        if "ping" in m: self.link.send(wire.LOG, wire.ctrl(pong=m["ping"], at=now()))
        if "stop" in m: self.resting = True; self.said.clear(); self.stopped = True; self.pressed = []     # (the Mac lets go of everything held and takes the drawings away)
        if "stop" in m and self.compact:
            self.sentences.clear()
            self.need = 0
            self.awaiting_since = self.capture_after = 0
            self.start_task = False
            for a in self.acts:
                a[2:] = [True, "«noop!»"]
            self.log.append(dict(stopped=t))
            self.link.send(wire.LOG, wire.ctrl(stopped_at=self.n))
        if "after_action" in m: self.after = bool(m["after_action"])
        if "error" in m:
            self.errors.setdefault(m["act"], []).append(m["error"])
            if self.compact:
                self.correction = "Live could not carry out that action. Check the current screen."
                self.log.append(dict(m, at=t))
        if "clock" in m or "did" in m: self.log.append(dict(m, at=now()))             # the Mac's clocks, and when it carried out each step (viewer.py)
        if "did" in m and "done" in m:
            n = int(m["did"])
            self.done_at[n] = max(float(m["done"]), self.done_at.get(n, 0.0))
            # A long run of waits still measures time from the real input.
            for k in list(self.done_at):
                if k < n - 8 and k != self.need: del self.done_at[k]
        if "options" in m: self.o.update(m["options"]); self._settings()
        if "settle_ms" in m:
            self.settle = float(m["settle_ms"])
            if self.compact:
                self.link.send(wire.LOG, wire.ctrl(units=self.units, after_input_ms=self.settle, stop_ack=True))
        self.wake.set()

    # ---- the loop
    def fresh(self, f):
        """Is there a frame to act on: one not used yet, and taken after the last action was carried out?"""
        if self.compact:
            if f is None or f.n <= self.used or f.t < self.capture_after: return False
            if not self.need: return True
            done = self.done_at.get(self.need)
            return done is not None and f.acted >= self.need and f.t >= done + self.settle
        return f is not None and f.n > self.used and (not self.after or f.acted >= self.need or now() - self.need_at > 1500)

    async def run(self):
        while not self.closed:
            f, t = self.latest, now(); fresh = self.fresh(f)
            if self.o.get("prime", True) and self.resting and not self.said and f is not None and f.n > self.primed and not self.held: await self.prime(f); continue
            # Native DeepSeek requests its first observation with a tool call.
            # A steering message never bypasses an outstanding Mac input.
            text_only = self.compact and self.start_task and (self.said or self.correction)
            if self.compact and self.awaiting_since and not self.resting and not fresh and t - self.awaiting_since > 8000:
                self._fail("No fresh screen or action confirmation from Live.")
                continue
            if not text_only and (f is None or (self.resting and not self.said) or
                                  (not fresh and (self.compact or not self.said)) or
                                  (t < self.hold and not self.said)):
                self.wake.clear()
                try: await asyncio.wait_for(self.wake.wait(), max(.001, (self.hold - t) / 1e3) if t < self.hold and fresh and not self.resting else .5)
                except asyncio.TimeoutError: pass
                continue
            self.busy = True
            if fresh and self.last_end: self.gaps = (self.gaps + [f.at - self.last_end])[-8:]      # (how long the GPU sits idle between turns)
            try: await self.turn(f if fresh and not text_only else None)
            finally: self.busy = False; self._see(); self.last_end = now()
            if self.compact and (self.stopped or self.closed or self.ctx.length() > self.full):
                continue
            await self.shrink_ahead()
            await self.prepare()

    def stamp(self, f):
        """When the screenshot was taken, counted from the moment the last action had been carried out on the Mac."""
        if f is None: return ""
        x, y = (f.pointer[0] * self.units[0] // 999, f.pointer[1] * self.units[1] // 999) if f.pointer else (0, 0)
        at = (f"The pointer is at <｜point｜>[[{x},{y}]]<｜/point｜>." if self.ctx.format == "deepseek" else f"The pointer is at {x},{y}.") if f.pointer else ""
        if not self.timing or not self.need: return at
        if f.acted < self.need: return f"Taken before your last action was carried out. {at}".strip()
        if self.base[0] != self.need: self.base = (self.need, f.t)
        e = self.errors.get(self.need)
        held = f" Held down: {', '.join(self.pressed)}." if self.pressed else ""
        # Use the client clock for both events. Without a matching completion
        # time, estimate from the first post-action capture plus 50 ms.
        d = self.done_at.get(self.need); age = max(0.0, (f.t - d) / 1e3) if d is not None and f.t >= d - 50 else (f.t - self.base[1]) / 1e3 + .05
        return f"Taken {age:.2f} s after your last action.{held}" + (NOTHING if e == [NOTHING] else f" Error in it: {'; '.join(e)}. It and what came after it was not carried out." if e else "") + (f" {at}" if at else "")

    async def prime(self, f):
        """Prefill the known part of the next prompt during an idle period."""
        self.primed = f.n; c = self.ctx
        if self.compact:
            # The very first model turn must request its screenshot. Before
            # that call only completed history and the system prefix are known.
            # The image itself is encoded independently by _see().
            key = (len(c.turns), c.cut, c.full_from)
            if self.idle_prefix == key: return
            self.idle_prefix = key
            ids, at, _ = c.prompt(len(c.turns), c.cut, tail=False)
            if len(ids) < self.full:
                t = now()
                async for _ in self._request(ids, at, 1): pass
                self.log.append(dict(primed=len(ids), at=t, ms=now() - t))
            return
        self.busy = True
        try:
            ids, at, seen = c.prompt(len(c.turns), c.cut, f)
            async for _ in self._request(ids[:seen], at, 1): pass
        finally: self.busy = False; self._see()

    def _request(self, ids, at, max_tokens):
        from vllm.inputs.engine import mm_input
        from vllm.multimodal.inputs import MultiModalKwargsItems
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        self.nreq += 1; sp = SamplingParams(**self.sample, logit_bias=self.never, max_tokens=max_tokens, output_kind=RequestOutputKind.DELTA, skip_special_tokens=not (self.frames.inkling or self.compact))      # (Inkling: its reply's parts are told apart by special tokens)
        if at:
            items = [None if f.sent else f.item for _, f in at]; pl = [dataclasses.replace(self.frames.template(f.w, f.h)[2], offset=o) for o, f in at]
            p = mm_input(ids, MultiModalKwargsItems({"image": items}), {"image": [f.ident for _, f in at]}, {"image": pl})
        else:
            from vllm.inputs.engine import tokens_input
            p = tokens_input(ids)
        for _, f in at:
            if f.sent and not self.o.get("dump", True) and not self.compact: f.item = None                             # (the engine has it: the pixels need not be kept for as long as the conversation)
            f.sent = True
        return self.engine.generate(p, sp, f"{self.name}-{self.nreq}")

    def _send(self):
        self.link.send(wire.TOKENS, wire.tokens([(n, f, fin, t.encode()) for n, f, fin, t in self.acts[-3:]]))

    def _track_held(self, command):
        for m in re.finditer(r"(?:^|[>«])\s*(keydown|keyup|mousedown|mouseup|done|fail)!([^>»]*)", command):    # what is held down from now on
            keys = [k.strip().strip('"').lower() for k in m[2].split(",") if k.strip()]
            if m[1] == "keydown": self.pressed += [k for k in keys if k not in self.pressed]
            elif m[1] == "keyup": self.pressed = [k for k in self.pressed if k == "the mouse button" or (keys and k not in keys)]
            elif m[1] == "mousedown": self.pressed = [k for k in self.pressed if k != "the mouse button"] + ["the mouse button"]
            elif m[1] == "mouseup": self.pressed = [k for k in self.pressed if k != "the mouse button"]
            else: self.pressed = []

    def _fail(self, message):
        self.pressed.clear()
        self.n += 1
        text = self.compact.policy.quoted("fail", message)
        self.acts.append([self.n, max(0, self.used), True, text])
        self._send()
        self.log.append(dict(n=self.n, failure=message, text=text, at=now()))
        self.resting, self.need, self.awaiting_since = True, 0, 0

    async def _compact_turn(self, f, say, heard, small, start):
        """One native model answer, inside the same frame and history loop."""
        c, ds = self.ctx, self.compact
        elapsed = None
        stamp = self.correction
        frame_id = None
        if f:
            frame_id = str(uuid.uuid4())
            if self.need:
                elapsed = f.t - self.done_at[self.need]
            held = f" Held down: {', '.join(self.pressed)}." if self.pressed else ""
            stamp = "\n".join(x for x in (
                stamp, ds.policy.stamp(elapsed) + held,
                f"screenshot {f.w}x{f.h} (screen 0, frameId {frame_id})") if x)
        self.correction = ""
        redo = 0
        while True:
            if self.stopped or self.closed: return
            ids, at, _ = c.prompt(len(c.turns), c.cut, f, say, stamp)
            budget = min(int(self.o.get("max_tokens", 16384)), int(self.o.get("max_model_len", 131072)) - len(ids))
            if budget < 1:
                self._fail("The instruction is too long for the model context.")
                return
            output = ds.Output((f.w, f.h) if f else None)
            tokens, text, first, cached = [], "", None, None
            act, again, sends, first_send = None, False, 0, None
            p = now()
            gen = self._request(ids, at, budget)
            try:
                async for out in gen:
                    if self.stopped or self.closed: return
                    # The user's correction supersedes a prediction that has
                    # sent no input. Already streamed text must not be replayed.
                    if self.said and act is None:
                        say = " ".join([say, *self.said]).strip()
                        heard.extend(self.sentences)
                        self.said.clear()
                        self.sentences.clear()
                        again = True
                        break
                    if first is None:
                        first = now()
                        cached = getattr(out, "num_cached_tokens", None)
                    delta = out.outputs[0]
                    tokens.extend(delta.token_ids)
                    text += delta.text
                    _, boundary, answer = text.partition(c.mark)
                    if not boundary and not out.finished: continue
                    emitted = answer
                    if getattr(delta, "finish_reason", None) == "length" and ds.INVOKE_END not in answer:
                        answer = ""
                    command = output.feed(answer, out.finished)
                    if not command or (act and command == act[3] and not output.closed): continue
                    if act is None:
                        self.n += 1
                        act = [self.n, f.n if f else max(self.used, 0), False, ""]
                        self.acts.append(act)
                        del self.acts[:-3]
                        first_send = now()
                    act[2:] = [output.closed, command]
                    self._send()
                    sends += 1
                    if output.closed:
                        end = now()
                        break
            finally:
                await gen.aclose()
            if self.stopped or self.closed: return
            if not again: break
            redo += 1
        if not output.closed:
            self._fail("DeepSeek ended before completing the action.")
            return
        if output.name in ("key_down", "key_up"):
            self._track_held(act[3])
        if output.name not in ds.NO_INPUT:
            self.need, self.need_at = self.n, end
        self.awaiting_since = end
        self.start_task = f is None and output.name == "invalid"
        if output.name in ("done", "infeasible"):
            self.pressed.clear()
            self.resting = not self.said
            self.need = self.awaiting_since = 0
        self.correction = output.error
        # Keep the actual generated prefix in GPU-cache order. If we stopped
        # decoding early, close the DSML wrapper in the model history only.
        final = text.partition(c.mark)
        if final[1]:
            reply = c.enc(final[0] + c.mark + output.raw) + [c.end]
        else:
            reply = [c.native.mark_id, c.end]
        c.turns.append(Turn(f, say, reply, stamp, await small if small else None))
        rec = dict(start=start, cached=cached, cut=c.cut, full_from=c.full_from, est=c.length(),
                   n=self.n, frame=f.n if f else None, t_cap=f.t if f else None,
                   got=f.at if f else None, v=getattr(f, "v", None), p=p, first=first,
                   first_send=first_send, sends=sends, end=end, text=act[3], thought="",
                   model=self.model_name, format="compact", reasoning=c.effort,
                   tool=output.name, raw=emitted, error=output.error, frame_id=frame_id,
                   vision_id=f.ident if f else None,
                   images=len(at), full_images=sum((x.w, x.h) == self.size for _, x in at),
                   corner_dot_masked=bool(f and f.masked), settle_ms=self.settle,
                   since_input_ms=elapsed, tokens=len(tokens), prompt=len(ids),
                   say=say, stamp=stamp, heard=heard, redo=redo, rtt=self.link.rtt(),
                   effort=c.effort, system_sha256=c.native.system_hash)
        self._record(rec, ids, f, dump_thought=final[0] if final[1] else "")

    def _record(self, rec, ids, f, *, dump_thought=""):
        self.log.append(rec)
        self.link.send(wire.LOG, wire.ctrl(turn=rec))
        if self.o.get("dump", True):
            # Keep compact DeepSeek reasoning in the saved session, off the Mac link.
            if dump_thought:
                rec["thought"] = dump_thought
            self.dumping.append(self.loop.run_in_executor(None, lambda: rec.update(self._dump(ids, f))))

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
        if self.compact:
            # Evict the pixels replaced by a thumbnail or a collapsed marker.
            # Preserve the frame metadata and the user's words at each turn.
            for i in range(max(c.cut, c.full_from)):
                old = c.turns[i]
                if old.frame and (i < c.cut or old.small) and old.frame.raw is not None:
                    old.frame = dataclasses.replace(old.frame, raw=None, item=None)
                if i < c.cut: old.small = None
        if self.shots:
            # A text-only follow-up still needs the newest screenshot.
            k, cut = int(f is not None), len(c.turns)
            while cut > c.cut and k < self.shots:
                cut -= 1
                k += c.turns[cut].frame is not None
            c.cut = cut
        t_turn = now()
        if self.o.get("ahead", True) and c.full_from == len(c.turns) and not self.shots: await self.ahead()
        if self.compact: return await self._compact_turn(f, say, heard, small, t_turn)
        while True:
            t_p = now(); stamp = self.stamp(f); ids, at, _ = c.prompt(len(c.turns), c.cut, f, say, stamp); gen = self._request(ids, at, int(self.o.get("max_tokens", 1500))); text, toks, t_first, again = "", [], 0, False
            async for out in gen:
                if not t_first:
                    if self.said: say = " ".join([say, *self.said]).strip(); heard += self.sentences; self.said.clear(); self.sentences.clear(); again = True; break
                    t_first = now(); cached = getattr(out, "num_cached_tokens", None); self.n += 1; self.acts.append([self.n, f.n if f else self.used, False, c.lead]); act = self.acts[-1]; del self.acts[:-4]
                o = out.outputs[0]; text += o.text; toks.extend(o.token_ids); act[3], ends = program((lambda t: ds_calls(t, out.finished) if getattr(c, "calls", False) else ds_points(re.sub(r"^«+", "«", t)) if c.format == "deepseek" else t)(c.lead + text if c.effort == "off" else text.partition(c.mark)[2]), out.finished, self.one)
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
        elif getattr(c, "calls", False): toks = c.enc(ds_dsml(answer)) + [c.end]             # (its calls as its encoding writes them; its thinking dropped)
        elif c.format == "deepseek":
            # The prompt may already contain the opening «. Store it only once.
            a = act[3][len(c.lead):] if c.lead and act[3].startswith(c.lead) else act[3]
            toks = c.enc((thought + "</think>" if c.effort != "off" else "") + ds_history(a)) + [c.end]
        elif act[3] != answer and "«" in act[3]: toks = c.enc((thought + "</think>" if c.effort != "off" else "") + act[3]) + [c.end]        # (in the history as it was understood)
        if "«" not in act[3]: self.errors.setdefault(self.n, []).append(NOTHING)
        idle = body == "noop!»"; evs = re.findall(r'(?:^|>)\s*([a-z]+)!((?:"[^"]*"|[^>»"])*)', body)
        draw = bool(evs) and all(n in DRAW for n, _ in evs)                                 # (drawings change nothing in the screenshots: no waiting for them)
        self._track_held("«" + body)
        if not idle and not draw: self.need, self.need_at = self.n, t_end
        if not idle or say or self.keep_waits: c.turns.append(Turn(f, say, toks, stamp, await small if small else None))   # a wait stays too (what it saw while waiting is remembered); the screenshot in it from now on small
        if re.search(r"(^|[>«])(done|fail|answer)!", "«" + body): self.resting = True
        self.hold = t_end + (0 if idle else self.settle)                               # (a pause!, should one come, holds nothing up: the next picture is there in a moment anyway)
        rec = dict(start=t_turn, cached=cached, cut=c.cut, est=c.length(), n=self.n, frame=f.n if f else None, t_cap=f.t if f else None, got=f.at if f else None, v=getattr(f, "v", None), p=t_p, first=t_first, end=t_end, text=act[3], thought=thought, tokens=made, prompt=len(ids), say=say, stamp=stamp, heard=heard, redo=redo, rtt=self.link.rtt())
        self._record(rec, ids, f)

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
        if self.ctx.native: ids = self.ctx.native.public_ids(ids)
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
        """Prepare the next small-image prefix in groups of four turns.

        Use the trailing median gap and the measured prefill time to decide
        whether to start another group. The foreground turn commits the cut.
        """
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
