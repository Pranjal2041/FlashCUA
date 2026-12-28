"""Exercise Live against a disposable, guarded Win32 target on the interactive desktop.

Without --relay only inference is scripted. With --relay a running Live server has
to read the screen, focus the field, type the requested value and submit it,
or click a sequence of blue squares with --grid N. Press Esc to stop.
"""
import argparse
import asyncio
import contextlib
import ctypes as C
import json
from pathlib import Path
from statistics import median
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live"))
import cli
import wire
from backends import Delta, ninfer
from check_desktop import pair

MACHINE = "a Windows computer"

if sys.platform == "win32":
    from demo import BLUE, H, W, FormHands, instruction, target


def test_stop(desk, received, model_escape):
    """Drag, wheel, then stop a real held button on the form's blank margin."""
    import win32desk as win

    hands = win.Hands(desk)
    hands.units = (W - 1, H - 1)
    stopped, ready = threading.Event(), threading.Event()
    errors = []
    hands.on_error = errors.append
    def stop():
        hands.drop()
        stopped.set()

    def press_escape():
        desk.check()
        win.send(*(win.Input(kind=1, key=win.Keyboard(27, 0, flags)) for flags in (0, 2)))

    try:
        with win.stop_key(stop):
            hands.run(("event", "key", ["escape"], []), lambda _: None)
            assert model_escape.wait(2) and not stopped.is_set(), "the app did not receive Live's own Escape"
            model_escape.clear()
            for name, args in [("drag", ["100", "140", "140", "180"]),
                               ("scroll", ["-1", "140", "180"]), ("mousedown", ["100", "140"])]:
                hands.run(("event", name, args, []), lambda _: None)
            hands.run(("event", "noop", [], []), lambda _: ready.set())
            assert ready.wait(2) and not errors, errors
            desk.check()
            desk.check_pointer()
            assert win.user.GetAsyncKeyState(1) & 0x8000
            # Send an untagged Escape independently of the worker being stopped.
            press_escape()
            assert stopped.wait(2), "Esc did not stop Live"
            assert hands.drop().wait(2) and not hands.down and not errors, errors
            assert not any(win.user.GetAsyncKeyState(k) & 0x8000 for k in (27, 1))
            assert "drag" in received and "wheel" in received, received
            assert not model_escape.wait(.05), "the stop key also reached the app"
        press_escape()
        assert model_escape.wait(2), "Escape did not return to normal after the task"
        print(f"Verified drag, scroll, {win.STOP_KEY} releasing a held mouse button and normal app Escape.")
    finally:
        hands.close()


async def scripted(run, options, grid=None, local=False):
    """Exercise the local or QUIC path with native capture and actual input."""
    if local:
        from windows_local import Link, LocalSession
        client, server = Link.pair()
        session_type = LocalSession
        options = dict(options, settle_ms=0)
    else:
        client, server = pair(cli.library())
        session_type = ninfer.Session
    frames = ninfer.Frames(ninfer.Engine("", ""))
    # The scripted responder only emits actions. There is no inference
    # engine to prefill a history-only request on long animation tests.
    s = session_type(frames.engine, server, frames,
                     {**options, "prime": False, "small": [], "shrink_ahead": False})
    steps = iter(["click!649,343", 'type!"old"', "key!ctrl,a",
                  'type!"Flash 3090 + café Ω 漢字"', "click!610,459", 'done!"Submitted"'])
    received = []

    async def request(ids, images, budget):
        assert budget > 1
        f = images[-1][1]
        assert (f.w, f.h) == (W, H)
        if not grid and not received:
            pixel = (440 * W + 400) * 3
            assert f.raw[pixel:pixel + 3] == bytes.fromhex(BLUE[1:]), "unexpected target pixels"
        action = grid.script(len(received), f) if grid else next(steps)
        received.append((f.n, f.acted))
        reply = "ok</think>«" + action + "»"
        for i in range(0, len(reply), 3):
            fragment = reply[i:i + 3]
            yield Delta(fragment, s.ctx.enc(fragment), i + 3 >= len(reply), num_cached_tokens=0)
            await asyncio.sleep(0 if local else .005)

    s._request = request
    service = asyncio.create_task(s.run())
    def on_exit(task):
        if not task.cancelled() and task.exception():
            run.finish("server error", str(task.exception()))
    service.add_done_callback(on_exit)
    try:
        relay = SimpleNamespace(connect=lambda: client) if local else "loopback"
        with patch.object(wire.Net, "connect", return_value=client):
            result = await asyncio.to_thread(run.go, relay, {}, 15 + (len(grid.targets) if grid else 0))
        await asyncio.wait_for(service, 5)
        assert [a for _, a in received] == list(range(len(grid.targets) + 1 if grid else 6)), received
        return result
    finally:
        client.close()
        server.close()


def check(root, args):
    import win32desk as win

    grid = None
    if args.grid:
        from windows_grid import Grid, GridHands, TASK
        grid = Grid(root, args.grid, args.seed, args.fullscreen)
        if args.animate:
            grid.animate()
        task, passed = TASK, grid.passed
    else:
        value = "Flash3090" if args.relay else "Flash 3090 + café Ω 漢字"
        task = instruction(value)
        passed = target(root, value, fullscreen=args.fullscreen)
    received = set()
    model_escape = threading.Event()
    root.bind("<Escape>", lambda _: model_escape.set())
    root.bind("<B1-Motion>", lambda _: received.add("drag"))
    root.bind("<MouseWheel>", lambda _: received.add("wheel"))
    hwnd = win.ancestor(root.winfo_id(), 2)
    old = win.W.POINT()
    win.cursor_pos(C.byref(old))
    result, failures = [], []
    finished = threading.Event()

    def exercise():
        try:
            win.physical_pixels()
            if any(win.user.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 4, 16, 17, 18, 91, 92)):
                raise RuntimeError("mouse or modifier key already held")
            # Windows may deny a background process SetForegroundWindow. Activate
            # only our own visible form, at an inert spot in its blank margin.
            if win.foreground() != hwnd:
                x, y, _, _ = win.window_box(hwnd)
                p = win.W.POINT(x + 70, y + 70)
                if win.ancestor(win.window_at(p), 2) != hwnd:
                    raise RuntimeError("test form is covered")
                win.user.SetCursorPos(p.x, p.y)
                current = win.W.POINT()
                if not win.cursor_pos(C.byref(current)) or win.ancestor(win.window_at(current), 2) != hwnd:
                    raise RuntimeError("test form lost the pointer")
                win.send(win.Input(mouse=win.Mouse(flags=2)), win.Input(mouse=win.Mouse(flags=4)))
                time.sleep(.1)
            desk = win.Desk(window=hwnd)
            if args.fullscreen:
                assert desk.box == (0, 0, win.metrics(0), win.metrics(1)), desk.box
            else:
                assert (desk.W, desk.H) == (W, H), desk.box
            print(f"Capturing {desk.W} × {desk.H} as {W} × {H} in the guarded test window.")
            if grid:
                grid.active = True
            elif not args.relay:
                test_stop(desk, received, model_escape)
            hands = GridHands(desk) if grid else FormHands(desk)
            options = {"dump": False, "machine": MACHINE, "sizes": [[W, H]]}
            try:
                run = cli.Run(SimpleNamespace(frames="changed"), task, args.out, desk, hands)
                if args.relay:
                    if not args.local:
                        cli.load_key()
                    outcome = run.go(args.relay, options, max(45, 2 * args.grid))
                else:
                    outcome = asyncio.run(scripted(run, options, grid, local=args.animate))
                if grid:
                    grid.active = False
                    events = [json.loads(line) for line in (args.out / "events.jsonl").read_text().splitlines()]
                    grid.report(args.out, events, run.t0)
                assert outcome["status"] == "done" and outcome["errors"] == 0, outcome
                assert passed.is_set(), "the model said done without completing the task"
                result.append(outcome)
            finally:
                hands.close()
                desk.close()
        except BaseException as error:
            failures.append(error)
        finally:
            finished.set()

    def poll():
        if finished.is_set():
            if win.foreground() == hwnd:
                win.user.SetCursorPos(old.x, old.y)
            root.quit()
        else:
            root.after(30, poll)

    worker = threading.Thread(target=exercise, daemon=True)
    root.after(400, worker.start)
    root.after(450, poll)
    root.protocol("WM_DELETE_WINDOW", root.withdraw)
    root.mainloop()
    worker.join()
    if failures:
        raise failures[0]
    events = [json.loads(line) for line in (args.out / "events.jsonl").read_text(encoding="utf8").splitlines()]
    print(" ".join(e["text"] for e in events if e["kind"] == "act"))
    changed = [e for e in events if e["kind"] == "frame" and e["changed"]]
    delays = [e["t"] - e["taken"] for e in changed]
    waits = [e["present_wait"] for e in changed]
    active = [d - w for d, w in zip(delays, waits)]
    print(f"{result[0]['capture']} capture to queue, medians over {len(changed)} changed frames: "
          f"{median(delays):.2f} ms wall, {median(active):.2f} ms active, "
          f"{median(waits):.2f} ms waiting for the desktop.")
    if args.local and args.grid and (args.local / "timings.jsonl").exists():
        import windows_latency
        windows_latency.report(args.out, args.local / "timings.jsonl")
    if result[0]["capture_fallback"]:
        print("Capture fallback:", result[0]["capture_fallback"])
    print(f"Verified task completion in {result[0]['seconds']:.2f}s, {result[0]['frames']} frames. "
          f"Report at {args.out / 'index.html'}")


def main():
    if not __debug__:
        sys.exit("Enable Python assertions for these checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relay", help="run a real model through a Live host:port instead of scripted output")
    parser.add_argument("--local", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--fullscreen", action="store_true", help="scale the test to the primary screen")
    parser.add_argument("--grid", type=int, default=0, help="click this many blue squares instead of using the form")
    parser.add_argument("--animate", action="store_true",
                        help="test local capture against unrelated screen changes on the grid")
    parser.add_argument("--seed", type=int, default=3090, help="seed for the sequence of grid positions")
    parser.add_argument("--out", type=Path, default=ROOT / "live/.run" / f"windows-test-{time.time_ns()}")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("requires an interactive Windows desktop")
    if not 0 <= args.grid <= 256:
        parser.error("use 1 to 256 targets, or 0 for the form")
    if args.animate and (not args.grid or args.relay):
        parser.error("--animate needs a local --grid test")
    import win32desk
    win32desk.physical_pixels()
    import tkinter as tk
    with contextlib.ExitStack() as stack:
        if args.local:
            import windows_local
            options = json.loads((args.local / "options.json").read_text(encoding="utf-8"))
            args.relay = stack.enter_context(windows_local.start(args.local, options, MACHINE))
        root = tk.Tk()
        try:
            check(root, args)
        finally:
            root.destroy()


if __name__ == "__main__":
    main()
