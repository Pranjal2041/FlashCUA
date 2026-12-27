"""The guarded practice form shared by the Windows app and the end-to-end test."""
import threading

import win32desk as win

W, H = 1280, 736
BLUE = "#147450"
ENTRY = (370, 307, 910, 381)
SUBMIT = (370, 418, 910, 496)


def test_canvas(root, fullscreen):
    import tkinter as tk
    root.title("FlashCUA input test")
    root.attributes("-topmost", True)
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    w, h = (sw, sh) if fullscreen else (W, H)
    if fullscreen:
        root.overrideredirect(True)
    root.geometry(f"{w}x{h}+{max(0, (sw-w)//2)}+{max(0, (sh-h)//2)}")
    root.resizable(False, False)
    canvas = tk.Canvas(root, highlightthickness=0, bg="#eff3f8")
    canvas.pack(fill="both", expand=True)
    return canvas, w, h


def target(root, value, fullscreen=False):
    import tkinter as tk
    canvas, w, h = test_canvas(root, fullscreen)
    sx, sy = w / W, h / H
    px = lambda n: round(n * sy)
    canvas.create_rectangle(296, 113, 984, 623, fill="#ffffff", outline="#d2dae4")
    canvas.create_text(370, 174, text="Desktop input test", anchor="w",
                       fill="#14233a", font=("Segoe UI Semibold", px(-36)))
    canvas.create_text(370, 271, text="Verification code", anchor="w", fill="#34445e",
                       font=("Segoe UI", px(-25)))
    canvas.create_rectangle(*ENTRY, outline="#77879d", width=px(2))
    entry = tk.Entry(root, relief="flat", font=("Consolas", px(-28)), fg="#14233a", bg="#ffffff")
    entry.place(x=round(384*sx), y=px(315), width=round(512*sx), height=px(58))
    passed = threading.Event()

    def submit(_=None):
        if entry.get() == value:
            passed.set()
            entry.destroy()
            canvas.delete("all")
            canvas.create_text(w // 2, h // 2, text="Success! Code submitted.", fill=BLUE,
                               font=("Segoe UI Semibold", px(-44)))
        else:
            canvas.delete("retry")
            canvas.create_text(w // 2, px(550), text="Incorrect code. Please try again.", tags="retry",
                               fill="#ae3131", font=("Segoe UI", px(-21)))

    canvas.create_rectangle(*SUBMIT, fill=BLUE, outline="", tags="submit")
    canvas.create_text(640, 457, text="Submit", tags="submit", fill="white",
                       font=("Segoe UI Semibold", px(-28)))
    canvas.scale("all", 0, 0, sx, sy)
    canvas.tag_bind("submit", "<ButtonRelease-1>", submit)
    entry.bind("<Return>", submit)
    root.update()
    root.focus_force()
    root.update_idletasks()
    return passed


def instruction(value):
    return f'Enter exactly "{value}" in the Verification code field and click Submit. When Success appears, finish.'


class GuardedHands(win.Hands):
    def perform(self, step):
        # Never give the model unrestricted access to the user's desktop.
        win.physical_pixels()
        if not self.desk.window:
            raise RuntimeError("the demo requires its own window")
        self.desk.check()
        if step[0] == "event" and step[1] in ("noop", "done", "answer", "fail") and not step[3]:
            return super().perform(step)
        if self.allowed(step):
            return super().perform(step)
        raise ValueError(f"outside test window: {step!r}")

    def allowed(self, step):
        return False


class FormHands(GuardedHands):
    def allowed(self, step):
        if step[0] == "text" and step[1].isprintable() and len(step[1]) <= 64:
            return True
        if step[0] == "event":
            _, name, a, held = step
            if name == "click" and not held and len(a) == 2:
                x, y = self.point(a, 0)
                x, y = x * W / self.desk.W, y * H / self.desk.H
                return any(l < x < r and t < y < b for l, t, r, b in (ENTRY, SUBMIT))
            if name == "key" and not held and [k.lower() for k in a] in (
                    ["ctrl", "a"], ["return"], ["enter"], ["backspace"], ["tab"]):
                return True
        return False
