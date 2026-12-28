"""A guarded, native Click Grid test. Visual reference: the frame in the FlashCUA blog.

Measure receipt of WM_LBUTTONDOWN in a real window against capture of the
specific frame the model acted on. Only the scripted check sees the positions.
"""
import json
import math
import random
from statistics import median
import threading
import time

from demo import GuardedHands, H, W, test_canvas

SIDE = 16
BLUE = "#409eff"
DARK = "#182331"
TASK = ("Click the blue square once. Each time it moves, click it again. "
        "Keep going until you see 'Grid complete', then finish.")


class GridHands(GuardedHands):
    def allowed(self, step):
        return step[:2] == ("event", "click") and len(step[2]) == 2 and not step[3]


class Grid:
    def __init__(self, root, count, seed, fullscreen):
        self.seed = seed
        self.targets = random.Random(seed).sample(range(SIDE * SIDE), count)
        self.passed = threading.Event()
        self.active = False
        self.clicks = []
        self.index = 0
        self.c, self.w, self.h = test_canvas(root, fullscreen)
        root.title("FlashCUA click grid")
        self.c.configure(bg="#080d15")
        self.p = round(.94 * min(self.w, self.h) / SIDE)
        self.left, self.top = (self.w - SIDE * self.p) // 2, (self.h - SIDE * self.p) // 2
        self.cells = []
        for cell in range(SIDE * SIDE):
            x, y = self.corner(cell)
            self.cells.append(self.c.create_rectangle(x, y, x + self.p, y + self.p,
                              fill=DARK, outline="#677a91", width=max(1, self.p // 52)))
        self.c.itemconfigure(self.cells[self.targets[0]], fill=BLUE)
        self.c.bind("<ButtonPress-1>", self.down)
        root.update()
        root.focus_force()
        root.update_idletasks()

    def corner(self, cell):
        return self.left + self.p * (cell % SIDE), self.top + self.p * (cell // SIDE)

    def down(self, event):
        t = time.perf_counter()
        if not self.active:
            return
        target = None if self.passed.is_set() else self.targets[self.index]
        col, row = (event.x - self.left) // self.p, (event.y - self.top) // self.p
        hit = 0 <= col < SIDE and 0 <= row < SIDE and row * SIDE + col == target
        self.clicks.append(dict(pressed=t, target=target, x=event.x, y=event.y, hit=hit))
        if not hit:
            return
        self.c.itemconfigure(self.cells[target], fill=DARK)
        self.index += 1
        if self.index == len(self.targets):
            self.passed.set()
            self.c.delete("all")
            self.c.create_text(self.w // 2, self.h // 2, text="Grid complete", fill="white",
                               font=("Segoe UI Semibold", -self.p))
        else:
            self.c.itemconfigure(self.cells[self.targets[self.index]], fill=BLUE)

    def script(self, n, frame):
        """The CPU test verifies each new target in the pixels received through Live."""
        if n == len(self.targets):
            return 'done!"Grid complete"'
        left, top = self.corner(self.targets[n])
        x = round((left + self.p / 2) * (W - 1) / (self.w - 1))
        y = round((top + self.p / 2) * (H - 1) / (self.h - 1))
        offset = (y * W + x) * 3
        rgb = frame.raw[offset:offset + 3]
        assert max(abs(a - b) for a, b in zip(rgb, bytes.fromhex(BLUE[1:]))) <= 3, (n, x, y, rgb)
        return f"click!{x},{y}"

    def report(self, out, events, start):
        taken = {e["n"]: e["taken"] for e in events if e["kind"] == "frame"}
        frames = {e["act"]: e["frame"] for e in events if e["kind"] == "act"}
        clicks = [e for e in events if e["kind"] == "step" and e["step"][:2] == ["event", "click"]]
        assert len(clicks) == len(self.clicks), "unexpected number of Win32 button presses"
        for step, click in zip(clicks, self.clicks):
            frame = frames[step["act"]]
            elapsed = (click.pop("pressed") - start) * 1000
            click.update(act=step["act"], frame=frame, at_ms=round(elapsed, 2),
                         latency_ms=round(elapsed - taken[frame], 2))
        data = dict(seed=self.seed, targets=self.targets, screen=[self.w, self.h],
                    left=self.left, top=self.top, cell_pixels=self.p, hits=self.index, clicks=self.clicks)
        (out / "grid.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        if self.clicks:
            ms = sorted(c["latency_ms"] for c in self.clicks)
            assert ms[0] > 0, ms
            print(f"Grid: {self.index} hits in {len(ms)} clicks. Capture to button down, "
                  f"median {median(ms):.1f} ms, p90 {ms[math.ceil(len(ms) * .9) - 1]:.1f} ms.")
