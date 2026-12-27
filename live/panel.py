"""Small Windows control panel for Live. Tk stays on the main thread."""
import argparse
import ctypes as C
import os
from pathlib import Path
import queue
import textwrap
import threading
import time
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk

import cli
import win32desk as win

BG, INK, SUBTLE = "#f5f7fa", "#14273b", "#4d6074"
TEAL, RED, LINE = "#00695f", "#ad3237", "#c0ccd7"
TRANSPARENT = "#010203"
FONT = "Segoe UI"
BOLD = "Segoe UI Semibold"
NOTICE = "Live can see and control this screen while a task runs."
EMPTY = "Type a task first."


def logo_image(size):
    # Render once at high resolution so the icon is smooth at any DPI.
    shape = Image.new("RGBA", (240, 240))
    pen = ImageDraw.Draw(shape)
    pen.ellipse((0, 0, 239, 239), fill=TEAL)
    pen.polygon([(x * 8, y * 8) for x, y in ((17, 3), (7, 17), (14, 17),
                                           (12, 27), (23, 12), (16, 12))], fill="white")
    return shape.resize((size, size), Image.Resampling.LANCZOS)


class Overlay:
    """Click-through display of status and RIL drawings, excluded from captures."""

    def __init__(self, root, desk, px):
        import win32con as con
        import win32gui as gui

        self.px, self.w, self.h = px, desk.W, desk.H
        self.window = top = tk.Toplevel(root)
        top.withdraw()
        top.overrideredirect(True)
        top.attributes("-transparentcolor", TRANSPARENT)
        self.c = tk.Canvas(top, bg=TRANSPARENT, highlightthickness=0)
        self.c.pack(fill="both", expand=True)
        top.geometry(f"{self.w}x{self.h}+0+0")
        top.update_idletasks()
        self.hwnd = hwnd = win.ancestor(top.winfo_id(), 2)
        style = gui.GetWindowLong(hwnd, con.GWL_EXSTYLE)
        gui.SetWindowLong(hwnd, con.GWL_EXSTYLE, style | con.WS_EX_TRANSPARENT |
                          con.WS_EX_NOACTIVATE | con.WS_EX_TOOLWINDOW | con.WS_EX_LAYERED)
        exclude = win.api("SetWindowDisplayAffinity", win.W.BOOL, win.W.HWND, win.W.DWORD)
        if not exclude(hwnd, 0x11):  # WDA_EXCLUDEFROMCAPTURE
            top.destroy()
            raise C.WinError(C.get_last_error())
        top.deiconify()
        gui.SetWindowPos(hwnd, con.HWND_TOPMOST, desk.left, desk.top, self.w, self.h,
                         con.SWP_NOACTIVATE | con.SWP_SHOWWINDOW)

    def status(self, text):
        self.c.delete("status")
        if text:
            p = self.px
            x, y = self.w // 2, p(33)
            self.c.create_rectangle(x - p(174), y - p(18), x + p(174), y + p(18),
                                    outline="", fill=INK, tags="status")
            self.c.create_oval(x - p(159), y - p(4), x - p(151), y + p(4),
                               outline="", fill="#6de9be", tags="status")
            self.c.create_text(x - p(142), y, text=text, fill="white", anchor="w",
                               font=(BOLD, 10), tags="status")
            self.c.create_text(x + p(158), y, text=f"{win.STOP_KEY} to stop", fill="#d6e3ef",
                               anchor="e", font=(FONT, 10), tags="status")

    def draw(self, step, units):
        _, name, a, _ = step
        if name == "clear":
            self.c.delete("drawing")
            return
        p = self.px
        coords = [round(min(max(float(v), 0), units[i % 2]) / units[i % 2] *
                        ((self.w if i % 2 == 0 else self.h) - 1))
                  for i, v in enumerate(a[:2 if name in ("note", "point") else 4])]
        x, y = coords[:2]
        tag = f"d{time.monotonic_ns()}"
        tags = ("drawing", tag)
        if name == "note":
            msg = self.c.create_text(x, y, text=a[2], font=(BOLD, 12), width=p(320), fill="white",
                                     anchor="nw", tags=tags)
            x1, y1, x2, y2 = self.c.bbox(msg)
            box = self.c.create_rectangle(x1 - p(9), y1 - p(7), x2 + p(9), y2 + p(7),
                                          outline="", fill=INK, tags=tags)
            self.c.tag_lower(box, msg)
            self.c.move(tag, max(p(10)-x1, min(0, self.w-x2-p(10))),
                        max(p(8)-y1, min(0, self.h-y2-p(8))))
            return
        if name == "point":
            coords = [x - p(14), y - p(14), x + p(14), y + p(14)]
        for color, width in (("#ffffff", p(7)), ("#de3c26", p(4))):
            if name == "arrow":
                self.c.create_line(*coords, arrow="last", arrowshape=(p(14), p(16), p(6)),
                                   fill=color, width=width, tags=tags)
            else:
                self.c.create_oval(*coords, outline=color, width=width, tags=tags)
        self.window.after(5000, self.c.delete, tag)

    def close(self):
        self.window.destroy()


class Panel:
    def __init__(self, root, args, loading=False):
        self.root, self.args = root, args
        self.run = self.overlay = self.report = self.form = None
        self.failure = None
        self.closing = False
        self.pending = queue.SimpleQueue()
        root.title("FlashCUA Live")
        root.resizable(False, False)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        root.bind("<Escape>", lambda _: self.stop())
        scale = root.winfo_fpixels("1i") / 96
        self.px = p = lambda n: round(n * scale)
        outer = tk.Frame(root, bg=BG, padx=p(22), pady=p(19))
        outer.pack(fill="both")
        header = tk.Frame(outer, bg=BG)
        header.pack(fill="x")
        self.icon = ImageTk.PhotoImage(logo_image(p(30)))
        root.iconphoto(True, self.icon)
        tk.Label(header, image=self.icon, bg=BG, bd=0).pack(side="left", padx=(0, p(9)))
        self.label(header, "FlashCUA", 15, INK, bold=True).pack(side="left")
        self.host = self.label(header, "", 10, SUBTLE)
        self.host.pack(side="right")
        if loading:
            self.host.configure(text="Local · Qwen4")
        else:
            self.server_label()
        self.task = tk.Text(outer, height=3, width=48, wrap="word", font=(FONT, 12), undo=True,
                            relief="flat", bg="white", fg=INK, padx=p(12), pady=p(11),
                            highlightthickness=p(1), highlightbackground=LINE, highlightcolor=TEAL,
                            insertbackground=INK)
        self.task.pack(fill="x", pady=(p(18), p(13)))
        self.placeholder = tk.Label(self.task, text="What should I do on this screen?", bg="white",
                                    fg="#657588", font=(FONT, 12), cursor="xterm", bd=0, padx=0, pady=0)
        self.placeholder.bind("<Button-1>", lambda _: self.task.focus_set())
        self.task.bind("<<Modified>>", self.hint)
        self.task.bind("<Return>", self.enter)
        self.hint()
        controls = tk.Frame(outer, bg=BG)
        controls.pack(fill="x")
        screens = win.monitors()
        choices = [f"Screen {i}  ·  {m['width']} × {m['height']}" for i, m in enumerate(screens, 1)]
        self.screen = ttk.Combobox(controls, state="readonly", values=choices, width=23, font=(FONT, 10))
        primary = next((i for i, m in enumerate(screens) if m.get("is_primary")), 0)
        self.screen.current(primary if not args.display else int(args.display) - 1)
        self.screen.pack(side="left")
        self.save = tk.BooleanVar()
        self.save_box = tk.Checkbutton(controls, text="Save screenshots", variable=self.save, font=(FONT, 10),
                                       fg=SUBTLE, bg=BG, activebackground=BG, anchor="w", bd=0)
        self.save_box.pack(side="right")
        self.info = self.label(outer, NOTICE, 10, SUBTLE)
        self.info.configure(wraplength=p(444), justify="left", anchor="w")
        self.info.pack(fill="x", pady=(p(14), p(12)))
        footer = tk.Frame(outer, bg=BG)
        footer.pack(fill="x")
        self.action = tk.Button(footer, text="Run task", command=self.toggle, relief="flat", bd=0,
                                bg=TEAL, activebackground="#004f48", fg="white", activeforeground="white",
                                cursor="hand2", font=(BOLD, 11), width=11, pady=p(6))
        self.action.pack(side="right")
        if loading:
            self.action.configure(state="disabled", text="Loading…", disabledforeground="#c2ebe3")
            self.info.configure(text="Starting NInfer and loading Qwen4 on the GPU…", fg=TEAL)
        self.label(footer, f"{win.STOP_KEY} to stop", 10, INK, bold=True).pack(side="left")
        self.demo = tk.Button(footer, text="Try demo", command=lambda: self.toggle(practice=True),
                              font=(FONT, 10), bg=BG, fg=TEAL, activebackground=BG,
                              relief="flat", cursor="hand2")
        self.demo.pack(side="left", padx=(p(4), 0))
        if loading:
            self.demo.configure(state="disabled")
        self.open_report = tk.Button(footer, text="View report", command=self.view, cursor="hand2",
                                     font=(FONT, 10), bg=BG, fg=TEAL, activebackground=BG, relief="flat")
        self.clear = tk.Button(footer, text="Clear marks", command=self.clear_overlay, cursor="hand2",
                               font=(FONT, 10), bg=BG, fg=TEAL, activebackground=BG, relief="flat")
        self.task.focus_set()
        root.update_idletasks()
        x = (root.winfo_screenwidth() - root.winfo_reqwidth()) // 2
        y = (root.winfo_screenheight() - root.winfo_reqheight()) // 2
        root.geometry(f"+{max(0,x)}+{max(0,y)}")
        root.after(40, self.tick)

    @staticmethod
    def label(parent, text, size, color, bold=False):
        return tk.Label(parent, text=text, bg=BG, fg=color, font=(BOLD if bold else FONT, size),
                        padx=0, pady=0)

    def hint(self, _=None):
        self.task.edit_modified(False)
        if self.task.get("1.0", "end-1c"):
            self.placeholder.place_forget()
            if self.info.cget("text") == EMPTY:
                self.info.configure(text=NOTICE, fg=SUBTLE)
        else:
            self.placeholder.place(x=self.px(2), y=0)

    def server_label(self):
        try:
            relay = cli.endpoint(self.args)
        except SystemExit:
            self.host.configure(text="No server configured", fg=RED)
            return None
        self.host.configure(text=relay, fg=SUBTLE)
        return relay

    def enter(self, event):
        if event.state & 1:  # Shift+Enter adds a line
            return
        if self.run is None:
            self.toggle()
        return "break"

    def open_form(self):
        import demo

        cli.load_key()
        if any(win.user.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 4, 16, 17, 18, 91, 92)):
            raise RuntimeError("Release the mouse and modifier keys before trying the demo.")
        self.cursor = win.W.POINT()
        win.cursor_pos(C.byref(self.cursor))
        self.form = tk.Toplevel(self.root)
        self.form.protocol("WM_DELETE_WINDOW", self.stop)
        self.passed = demo.target(self.form, "Flash3090")
        self.handle = win.ancestor(self.form.winfo_id(), 2)
        desk = win.Desk(window=self.handle)
        if (desk.W, desk.H) != (demo.W, demo.H):
            raise RuntimeError("The demo needs a 1280 × 736 window.")
        options = {"dump": False, "machine": "a Windows computer", "sizes": [[demo.W, demo.H]]}
        return options, desk, demo.FormHands(desk)

    def close_form(self):
        if self.form:
            if win.foreground() == win.ancestor(self.form.winfo_id(), 2):
                win.user.SetCursorPos(self.cursor.x, self.cursor.y)
            self.form.destroy()
            self.form = None

    def toggle(self, practice=False):
        if self.action.cget("state") == "disabled":
            return
        if self.run:
            self.stop()
            return
        if practice:
            import demo
            task = demo.instruction("Flash3090")
        else:
            task = self.task.get("1.0", "end-1c").strip()
        relay = self.server_label()
        if not task or not relay:
            self.info.configure(text=EMPTY if not task else "Start Live or specify --relay host:port.", fg=RED)
            self.task.focus_set()
            return
        self.clear_overlay()
        args = self.args
        args.frames = "changed" if self.save.get() else "none"
        args.display = str(self.screen.current() + 1)
        out = Path(os.getenv("LIVE_RUN", cli.HERE / ".run")) / f"client-{time.time_ns()}"
        try:
            options, desk, hands = self.open_form() if practice else cli.setup_env(args)
            options.setdefault("dump", False)
            self.overlay = Overlay(self.root, desk, self.px)
            hands.draw = lambda step, units: self.pending.put(("draw", (step, units)))
            self.run = cli.Run(args, task, out, desk, hands)
        except Exception as error:
            if "hands" in locals():
                hands.close()
                desk.close()
            self.clear_overlay()
            self.close_form()
            self.info.configure(text=str(error), fg=RED)
            return
        self.action.configure(text="Stop", bg=RED, activebackground="#862328")
        self.task.configure(state="disabled")
        self.screen.configure(state="disabled")
        self.save_box.configure(state="disabled")
        self.open_report.pack_forget()
        self.demo.pack_forget()
        self.info.configure(text="Running. Restore this window to stop, or press " + win.STOP_KEY + ".", fg=TEAL)
        self.overlay.status("Connecting")
        self.root.iconify()
        if self.form:
            self.form.lift()
            self.form.focus_force()

        def work():
            try:
                result = self.run.go(relay, options, min(args.timeout, 45) if practice else args.timeout)
            except Exception as error:
                result = {"status": "error", "text": str(error)}
            finally:
                hands.close()
                desk.close()
            self.pending.put(("end", result))

        threading.Thread(target=work, name="live-client", daemon=True).start()

    def stop(self):
        if self.run:
            self.run.finish("interrupted")
            self.info.configure(text="Stopping…", fg=SUBTLE)
        else:
            self.clear_overlay()

    def finish(self, result):
        self.overlay.status("")
        if self.form:
            if result["status"] in ("done", "answer"):
                if self.passed.is_set():
                    result = {"status": "done", "text": "Demo passed. The form accepted Flash3090."}
                else:
                    result = {"status": "error", "text": "The form did not receive the correct code."}
            self.close_form()
        if self.overlay.c.find_withtag("drawing"):
            self.clear.pack(side="left", padx=(self.px(4), 0))
        else:
            self.clear_overlay()
            self.demo.pack(side="left", padx=(self.px(4), 0))
        self.report = self.run.out / "index.html"
        if self.report.exists():
            self.open_report.pack(side="left", padx=(self.px(4), 0))
        self.run = None
        if self.closing:
            self.quit()
            return
        status = result["status"]
        ok = status in ("done", "answer", "interrupted")
        label = {"done": "Done", "answer": "Answer", "interrupted": "Stopped"}.get(status, status.capitalize())
        text = result.get("text") or ""
        if self.report.exists() and (len(text) > 180 or text.count("\n") > 2):
            text = textwrap.shorten(text, width=180, placeholder="…  See View report.")
        self.info.configure(text=label + (f"  ·  {text}" if text else ""), fg=TEAL if ok else RED)
        self.action.configure(text="Run task", bg=TEAL, activebackground="#004f48")
        self.screen.configure(state="readonly")
        self.save_box.configure(state="normal")
        self.task.configure(state="normal")
        self.task.tag_add("sel", "1.0", "end-1c")
        if self.failure:
            self.unavailable(self.failure)
        self.root.deiconify()
        self.root.lift()
        self.task.focus_set()

    def unavailable(self, reason):
        self.failure = reason
        self.info.configure(text=reason, fg=RED)
        self.action.configure(state="disabled", text="Unavailable", bg=RED, disabledforeground="white")
        self.demo.configure(state="disabled")

    def tick(self):
        while not self.pending.empty():
            kind, value = self.pending.get()
            if kind == "loading":
                self.info.configure(text=value, fg=TEAL)
            if kind == "ready":
                self.server_label()
                self.info.configure(text=NOTICE, fg=SUBTLE)
                self.action.configure(state="normal", text="Run task")
                self.demo.configure(state="normal")
            if kind == "failure":
                if self.run:
                    self.run.finish("server error", value)
                self.unavailable(value)
            if kind == "draw":
                self.overlay.draw(*value)
            if kind == "end":
                self.finish(value)
                if self.closing:
                    return
        if self.run:
            status = "Stopping" if self.run.over.is_set() else "Working" if self.run.units else "Connecting"
            self.overlay.status(f"{status}  ·  {int(self.run.ms()/1000)} s")
        self.root.after(80, self.tick)

    def view(self):
        os.startfile(self.report)

    def clear_overlay(self):
        if self.overlay:
            self.overlay.close()
            self.overlay = None
        self.clear.pack_forget()
        if not self.run and not self.closing and not self.demo.winfo_manager():
            self.demo.pack(side="left", padx=(self.px(4), 0), before=self.open_report if self.open_report.winfo_manager() else None)

    def quit(self):
        self.closing = True
        if self.run:
            self.stop()
        else:
            self.clear_overlay()
            self.root.destroy()


def main(argv, launch=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relay", help="Live server host:port")
    parser.add_argument("--display", type=int, help="monitor number, starting at 1")
    parser.add_argument("--timeout", type=float, default=300)
    parser.set_defaults(cmd="ctrl", typing_ms=1.0, options=None, size="1280x736",
                        machine="a Windows computer (use ctrl for shortcuts and win for the Windows key)")
    args = parser.parse_args(argv)
    win.physical_pixels()
    root = tk.Tk()
    panel = Panel(root, args, loading=launch is not None)
    closing = threading.Event()
    if launch:
        servers = threading.Thread(target=launch, args=(panel.pending, closing), name="local-services")
        servers.start()
    try:
        root.mainloop()
    finally:
        closing.set()
        if panel.run:
            panel.run.finish("interrupted")
            panel.run.hands.drop().wait()
        if launch:
            servers.join()
