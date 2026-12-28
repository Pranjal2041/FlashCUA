"""Windows Live. The WPF bar and the client exchange JSON on two private pipes."""
import argparse
import contextlib
import ctypes as C
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from PIL import Image, ImageDraw

import cli
import win32desk as win


def logo_image(size):
    shape = Image.new("RGBA", (240, 240))
    pen = ImageDraw.Draw(shape)
    pen.ellipse((0, 0, 239, 239), fill="#00695f")
    pen.polygon([(x * 8, y * 8) for x, y in ((17, 3), (7, 17), (14, 17),
                                           (12, 27), (23, 12), (16, 12))], fill="white")
    return shape.resize((size, size), Image.Resampling.LANCZOS)


class DesktopHands(win.Hands):
    """Never type into our own prompt or let an agent click enable the mic."""
    panel = None
    panel_pid = None
    pass_click = False
    user_at = give_back = None

    def owns(self, hwnd):
        pid = win.W.DWORD()
        win.window_thread(hwnd, C.byref(pid))
        return pid.value == self.panel_pid

    def _guard(self):
        super()._guard()
        while self.owns(win.foreground()):
            if self.down:
                raise RuntimeError("Live regained focus during input. Released the held keys and buttons.")
            self._gap(20)
            super()._guard()

    def _tap_target(self, x, y):
        target = super()._tap_target(x, y)
        if target and target == self.panel:
            # Windows routes a pen press asynchronously. Let the bar stay
            # transparent to hit testing through delivery, then restore it
            # on the UI thread. Always check the actual foreground target.
            import win32gui
            win32gui.SendMessageTimeout(self.panel, 0x8002, 2, 0, 2, 200)
            target = super()._tap_target(x, y)
            if not target or self.owns(target):
                raise RuntimeError("Live could not reach the app under the bar.")
        return target

    def _button(self, button, down):
        import win32gui
        keep = False
        try:
            if down:
                p = win.W.POINT()
                if not win.cursor_pos(C.byref(p)):
                    raise C.WinError(C.get_last_error())
                if self.owns(win.window_at(p)):
                    # Only the bar changes hit testing, only for this click.
                    win32gui.SendMessageTimeout(self.panel, 0x8002, 1, 0, 2, 200)
                    self.pass_click = True
                    if self.owns(win.window_at(p)):
                        raise RuntimeError("Live could not reach the app under the bar.")
            super()._button(button, down)
            keep = down and button not in (4, 5)
        finally:
            if self.pass_click and not keep:
                self.pass_click = False
                win32gui.SendMessageTimeout(self.panel, 0x8002, 0, 0, 2, 200)

    def _at_target(self, point):
        x, y = self.at
        return (point.x - self.desk.left - x) ** 2 + (point.y - self.desk.top - y) ** 2 <= 4

    def _next_job(self):
        # A pen tap moves the Windows pointer asynchronously. Like the Mac
        # client, let the app receive it, then restore on the input thread
        # only if the user hasn't moved and no further action has arrived.
        if self.give_back is not None:
            deadline, self.give_back = self.give_back, None
            try:
                job = self.q.get(timeout=max(0, deadline - time.perf_counter()))
                # The queue barrier that acknowledges an action isn't input.
                if job and job[1] and job[1][:2] == ("event", "noop"):
                    self.give_back = deadline
                return job
            except queue.Empty:
                p = win.W.POINT()
                if (not self.active.is_set() and not self.mouse_held
                        and not any(win.key_state(b) & 0x8000 for b in (1, 2, 4))
                        and win.cursor_pos(C.byref(p)) and self._at_target(p) and self.q.empty()):
                    win.user.SetCursorPos(*self.user_at)
        return super()._next_job()

    def perform(self, step):
        if step[0] == "event" and step[1] in ("click", "double", "triple", "right", "middle", "scroll", "drag"):
            win.physical_pixels()
            old = win.W.POINT()
            restore = not self.mouse_held and win.cursor_pos(C.byref(old))
            if restore and (self.user_at is None or not self._at_target(old)):
                self.user_at = old.x, old.y
            if step[1] != "scroll" and self.point(step[2], 0):
                self.draw(("event", "click", step[2][:2], []), self.units)
            super().perform(step)
            if restore and not self.mouse_held and not self.active.is_set():
                self.give_back = time.perf_counter() + .060
        else:
            super().perform(step)


class Conversation(cli.Run):
    """Keep history and the Live session across requests, with no idle capture."""
    save_final = False  # closing the app can be much later than the last task

    def __init__(self, args, task, out, desk, hands, events):
        super().__init__(args, task, out, desk, hands)
        self.events = events
        self.active = threading.Event()
        self.words = []
        self.serial = 0
        self.overlap = False
        self.request_frame = 0
        self.request_time = None
        self.request_turn = None
        self.pending_end = None
        self.last = None
        self.working_ms = 0.
        self.active_from = None

    def say(self, text, serial):
        with self.state:
            if self.over.is_set():
                return False
            self.serial, self.task = serial, text
            self.overlap = self.active.is_set()
            self.pending_end = None
            self.deadline = time.perf_counter() + self.a.timeout
            self.words.append(text)
            if self.active_from is None:
                self.active_from = self.ms()
            self.active.set()
            self.kick.set()
            return True

    def stop_scope(self):
        # Client.arm covers cold starts as well as active work. On completion
        # it releases Esc even though this session remains open.
        return contextlib.nullcontext()

    def requests(self, frame):
        with self.state:
            words, self.words = self.words, []
            if self.over.is_set() or not words:
                return ()
            requests = tuple((self.ms(), word) for word in words)
            self.request_frame = frame
            self.request_time = requests[-1][0]
            self.request_turn = None
            return requests

    def on_turn(self, turn):
        super().on_turn(turn)
        # A retry can reuse an older screenshot, and a text-only turn has no
        # new frame. The server echoes the client time of each SAY it used.
        with self.state:
            if (self.request_time is None or self.words or not self.capturing()
                    or not any(sent == self.request_time for _, sent in turn.get("heard", ()))):
                return
            self.request_turn = turn["n"]
            self.request_time = None
            pending, self.pending_end = self.pending_end, None
            if pending and pending[0] >= self.request_turn:
                self._complete(*pending[1:])

    def next_tick(self, nxt):
        if not self.active.is_set():
            if hasattr(self.desk, "pause"):
                self.desk.pause()
            while not self.over.is_set() and not self.active.wait(.1):
                pass
            self.kick.clear()
            return time.perf_counter() + .1
        return super().next_tick(max(nxt, time.perf_counter()))

    def capturing(self):
        return self.active.is_set() and not self.over.is_set()

    def schedule(self, step, done):
        with self.state:
            if self.capturing():
                self.hands.run(step, done)

    def completed(self, status, text, *, frame=None):
        with self.state:
            if self.over.is_set() or self.active_from is None or self.words:
                return
            if self.request_turn is not None:
                if self.acted < self.request_turn:
                    return
            elif self.overlap or (frame is not None and frame < self.request_frame):
                # The input worker can finish before the turn log arrives.
                self.pending_end = self.acted, status, text
                return
            self._complete(status, text)

    def _complete(self, status, text):
        # Called under self.state by either the input or the receive thread.
        self.active.clear()
        self.pending_end = None
        self.hands.drop()
        self.last = status, text
        elapsed = self.ms() - self.active_from
        self.working_ms += elapsed
        self.active_from = None
        self.log("completed", task=self.task, status=status, text=text, elapsed_ms=round(elapsed, 2))
        with self.evl:
            self.ev.flush()
        self.events.put(("result", (self, self.serial, status, text)))

    def duration(self, outcome):
        # A conversation can sit open for hours between requests.
        end = outcome.get("at", self.ms())
        active = self.working_ms + (end - self.active_from if self.active_from is not None else 0)
        return dict(seconds=round(active / 1e3, 2), session_seconds=round(end / 1e3, 2))

    def draw(self, step, units):
        _, name, args, _ = step
        points = [max(0, min(1, float(n) / units[i % 2]))
                  for i, n in enumerate(args[:2 if name in ("note", "point") else 4])]
        event = dict(name=name, points=points, box=self.desk.box,
                     text=args[2] if name == "note" else "", serial=self.serial)
        self.events.put(("draw", (self, event)))


class Client:
    def __init__(self, args, emit, events, loading):
        self.args, self.emit, self.events = args, emit, events
        self.loading = loading
        self.local = None
        self.queued = []
        self.run = self.worker = self.report = None
        self.scope = self.hwnd = self.pid = None
        self.serial = 0
        self.cancelled = None
        self.failure = None

    def screens(self):
        screens = win.monitors()
        selected = self.args.display or next((i for i, m in enumerate(screens, 1) if m.get("is_primary")), 1)
        if not 1 <= selected <= len(screens):
            selected = 1
        self.emit("screens", screens=[f"Screen {i}  ·  {m['width']} × {m['height']}"
                                      for i, m in enumerate(screens, 1)], selected=selected)

    def arm(self):
        if self.scope:
            return
        cancelled = self.cancelled = threading.Event()

        def stop():
            cancelled.set()
            run = self.run
            if run and cancelled is self.cancelled:
                run.finish("interrupted")
            self.events.put(("escape", cancelled))
        scope = win.stop_key(stop)
        scope.__enter__()
        self.scope = scope

    def disarm(self):
        if self.scope:
            self.scope.__exit__(None, None, None)
            self.scope = self.cancelled = None

    def finish(self, interrupted=True):
        self.queued.clear()
        run, self.run = self.run, None
        if run:
            if not interrupted and run.last and not run.active.is_set():
                run.finish(*run.last)
            else:
                run.finish("interrupted")
        self.disarm()

    def say(self, data):
        self.serial = data["serial"]
        if self.failure:
            self.emit("error", text=self.failure)
            return
        self.arm()
        self.queued.append(data)
        if not self.loading:
            self.submit()

    def submit(self):
        if not self.queued or self.cancelled.is_set():
            return
        data = self.queued[-1]
        text = " ".join(item["text"] for item in self.queued)
        args = self.args
        recording = "changed" if data["save"] else "none"
        display = str(data["screen"])
        if self.run and (args.frames != recording or args.display != display or self.run.over.is_set()):
            self.run.finish("interrupted")
            self.run = None
        if self.run:
            if self.run.say(text, self.serial):
                self.queued.clear()
                self.emit("working", text=text, serial=self.serial)
            return
        # An interrupted session may still be closing its link. Never overlap
        # its input worker with a new one, or replay the cancelled instruction.
        if self.worker:
            return
        relay = self.local or cli.endpoint(args)
        if not self.local:
            cli.load_key()
        args.frames, args.display = recording, display
        options = {"dump": False, "machine": args.machine}
        desk = cli.capture(args)
        desk.panel = self.hwnd
        hands = DesktopHands(desk, cmd=args.cmd, typing_ms=args.typing_ms)
        hands.panel, hands.panel_pid = self.hwnd, self.pid
        out = Path(os.getenv("LIVE_RUN", cli.HERE / ".run")) / f"client-{time.time_ns()}"
        try:
            run = self.run = Conversation(args, text, out, desk, hands, self.events)
        except BaseException:
            hands.close()
            desk.close()
            raise
        hands.draw = run.draw
        run.say(text, self.serial)
        if self.cancelled.is_set():
            run.finish("interrupted")
        self.queued.clear()
        self.emit("working", text=text, serial=self.serial)

        def work():
            try:
                result = run.go(relay, options, args.timeout)
            except Exception as e:
                result = dict(status="error", text=str(e))
            finally:
                hands.close()
            self.events.put(("closed", (run, result)))
        self.worker = threading.Thread(target=work, name="Live session")
        self.worker.start()

    def event(self, kind, data):
        if kind == "loading":
            self.emit("loading", text=data)
        elif kind == "ready":
            self.loading = False
            self.local = data
            if not self.local:
                cli.endpoint(self.args)
            self.emit("ready")
            self.submit()
        elif kind == "failure":
            self.failure = data
            self.finish()
            self.emit("failure", text=data)
        elif kind == "draw":
            run, marked = data
            if run is self.run:
                self.emit("draw", **marked)
        elif kind == "result":
            run, serial, status, text = data
            if run is not self.run or serial != self.serial or self.cancelled.is_set():
                return
            self.disarm()
            failed = status == "fail"
            message = text or ("Could not do it" if failed else "Done")
            self.emit("error" if failed else "result", text=cli.display_result(message), serial=serial)
            self.emit("report")
        elif kind == "closed":
            run, result = data
            self.worker = None
            if (run.out / "index.html").is_file():
                self.report = run.out / "index.html"
            if run is self.run:
                self.run = None
                if not self.queued:
                    self.disarm()
                    if result["status"] == "interrupted":
                        self.emit("stopped", serial=self.serial)
                    else:
                        self.emit("error", text=result.get("text") or result["status"], serial=self.serial)
            self.submit()
        elif kind == "escape" and data is self.cancelled:
            self.finish()
            self.emit("stopped", serial=self.serial)
        elif kind == "say":
            self.say(data)
        elif kind in ("stop", "pause"):
            self.serial = data["serial"]
            self.finish(interrupted=kind == "stop")
            self.emit("stopped", serial=self.serial)
        elif kind == "screens":
            self.screens()
        elif kind == "report":
            if self.run and self.run.last and not self.run.active.is_set() and not self.run.over.is_set():
                # Snapshot a completed request without ending the conversation.
                run = self.run
                with run.evl:
                    run.ev.flush()
                    run.write_report(dict(status=run.last[0], text=run.last[1]))
                self.report = run.out / "index.html"
            if self.report:
                os.startfile(self.report)


def main(argv, launch=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relay", help="Live server host:port")
    parser.add_argument("--display", type=int, help="monitor number, starting at 1")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--size", default="1280x736")
    parser.set_defaults(cmd="ctrl", typing_ms=1.0, machine=cli.WINDOWS_MACHINE)
    args = parser.parse_args(argv)
    win.physical_pixels()
    bar = Path(cli.library()).resolve().with_name("LivePanel.exe")
    if not bar.is_file():
        raise RuntimeError("Missing LivePanel.exe. Run python live/windows.py setup.")
    events, closing = queue.SimpleQueue(), threading.Event()
    servers = None
    directory = Path(os.getenv("LIVE_RUN", cli.HERE / ".run"))
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "panel.log").open("ab") as log, subprocess.Popen(
            [bar], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
            text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW) as ui:
        def emit(kind, **data):
            ui.stdin.write(json.dumps(dict(kind=kind, **data)) + "\n")
            ui.stdin.flush()

        def listen():
            try:
                for line in ui.stdout:
                    data = json.loads(line)
                    events.put((data["kind"], data))
            finally:
                events.put(("quit", None))

        client = Client(args, emit, events, launch is not None)
        threading.Thread(target=listen, name="Live panel", daemon=True).start()
        try:
            while True:
                kind, data = events.get()
                if kind == "quit":
                    break
                try:
                    if kind == "open":
                        client.hwnd, client.pid = data["hwnd"], ui.pid
                        client.screens()
                        if launch:
                            emit("loading", text="Loading Qwen4…")
                            servers = threading.Thread(target=launch, args=(events, closing, client.hwnd), name="local services")
                            servers.start()
                        else:
                            events.put(("ready", None))
                    else:
                        client.event(kind, data)
                except (OSError, RuntimeError, ValueError, SystemExit) as error:
                    client.finish()
                    emit("error", text=str(error))
        except BrokenPipeError:
            pass
        finally:
            client.finish(interrupted=False)
            closing.set()
            if client.worker:
                client.worker.join()
            if servers:
                servers.join()
        return ui.wait()
