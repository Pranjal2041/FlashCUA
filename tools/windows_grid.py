"""A guarded, native Click Grid test. Visual reference: the frame in the FlashCUA blog.

Measure native pointer and mouse delivery against capture of the specific
frame the model acted on. Only the scripted check sees the positions.
"""
import ctypes as C
from ctypes import wintypes as W32
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
import threading
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live"))

from demo import GuardedHands, H, W, test_canvas

SIDE = 16
BLUE = "#409eff"
DARK = "#182331"
TASK = ("Click the blue square once. Each time it moves, click it again. "
        "Keep going until you see 'Grid complete', then finish.")


class GridHands(GuardedHands):
    def allowed(self, step):
        return step[:2] == ("event", "click") and len(step[2]) == 2 and not step[3]


def observe_input(canvas, pressed):
    """Timestamp messages in our own Tk window. Let Windows and Tk handle every event."""
    api = C.WinDLL("comctl32", use_last_error=True)
    args = W32.HWND, W32.UINT, W32.WPARAM, W32.LPARAM
    proc = C.WINFUNCTYPE(C.c_ssize_t, *args, C.c_size_t, C.c_size_t)
    forward = api.DefSubclassProc
    forward.argtypes, forward.restype = args, C.c_ssize_t
    attach = api.SetWindowSubclass
    attach.argtypes, attach.restype = (W32.HWND, proc, C.c_size_t, C.c_size_t), W32.BOOL

    @proc
    def receive(hwnd, msg, w, l, subclass, ref):
        if msg == 0x0246:  # WM_POINTERDOWN, screen coordinates
            pressed["pointer"] = time.perf_counter(), C.c_short(l).value, C.c_short(l >> 16).value
        elif msg == 0x0201:  # WM_LBUTTONDOWN, client coordinates
            pressed["mouse"] = time.perf_counter(), C.c_short(l).value, C.c_short(l >> 16).value
        return forward(hwnd, msg, w, l)

    if not attach(canvas.winfo_id(), receive, 1, 0):
        raise RuntimeError("Cannot time pointer events on the grid")
    # The callback must live through WM_NCDESTROY, including a cancelled run.
    canvas.input_observer = receive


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
        self.presses = {}
        observe_input(self.c, self.presses)

    def corner(self, cell):
        return self.left + self.p * (cell % SIDE), self.top + self.p * (cell // SIDE)

    def animate(self):
        """Change a margin even when the next target hasn't been drawn yet."""
        side = min(self.p, self.left - 4)
        marker = self.c.create_rectangle(2, 2, side, side)

        def paint(i):
            self.c.itemconfigure(marker, fill=f"#{i % 256:02x}7042")
            self.c.after(8, paint, i + 1)

        paint(0)

    def down(self, event):
        t = time.perf_counter()
        pointer, mouse = self.presses.pop("pointer", None), self.presses.pop("mouse", None)
        if not self.active:
            return
        target = None if self.passed.is_set() else self.targets[self.index]
        col, row = (event.x - self.left) // self.p, (event.y - self.top) // self.p
        hit = 0 <= col < SIDE and 0 <= row < SIDE and row * SIDE + col == target
        click = dict(pressed=t, target=target, x=event.x, y=event.y, hit=hit)
        # Mouse and pointer delivery can be milliseconds apart. Match the
        # native coordinates before attributing an event to this button.
        if mouse and mouse[1:] == (event.x, event.y):
            click["mouse"] = mouse[0]
            if pointer and pointer[1:] == (event.x_root, event.y_root) and 0 <= mouse[0] - pointer[0] < .25:
                click["pointer"] = pointer[0]
        self.clicks.append(click)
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
            for kind in ("pointer", "mouse"):
                if kind in click:
                    click[kind + "_ms"] = round((click.pop(kind) - start) * 1000, 2)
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


def receiver():
    """Exercise the packaged bar separately. This process only receives input."""
    import argparse
    import tkinter as tk
    import win32desk as win

    parser = argparse.ArgumentParser(description=receiver.__doc__)
    parser.add_argument("output", type=Path, help="new JSON file for the receiver's timestamps")
    parser.add_argument("--seed", type=int, default=4032)
    parser.add_argument("--grid", type=int, default=60)
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.grid <= SIDE * SIDE:
        parser.error("select a new output file and 1 to 256 targets")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    win.physical_pixels()
    root = tk.Tk()
    grid = Grid(root, args.grid, args.seed, True)
    # The guarded harness pins its window above all other apps. In this
    # mode the real bar needs to be visible and able to take focus.
    root.withdraw()
    root.overrideredirect(False)
    root.attributes("-topmost", False)
    root.attributes("-fullscreen", True)
    root.title("FlashCUA receipt test")
    root.deiconify()
    root.bind("<Escape>", lambda _: root.destroy())
    print(TASK, "Stay in this grid.", flush=True)
    grid.active = True

    def save():
        if not grid.passed.is_set():
            root.after(200, save)
            return
        with args.output.open("x", encoding="utf8") as stream:
            json.dump(dict(seed=grid.seed, hits=grid.index, clicks=grid.clicks), stream)
        print(f"{grid.index} hits in {len(grid.clicks)} clicks. Pause Live, then press Esc.", flush=True)

    root.after(200, save)
    root.mainloop()
    if not args.output.exists():
        sys.exit("Receiver closed before it logged all targets")


if __name__ == "__main__":
    receiver()
