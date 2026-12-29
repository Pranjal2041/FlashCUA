"""The desktop benchmark's client (live/real/desk.py) against the server's session.

Both ends are real. The desktop, the connection and the model are CPU stand-ins.
"""
import asyncio
import importlib.util
import json
import queue
import re
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from test_live import ROOT, Delta, Frames, wire
from test_live import session as live
from test_live_compact import CLICK, SHOT
from test_shared_deepseek import DSFrames
from test_shared_deepseek import session as compact

X11 = {name: MagicMock() for name in ("Xlib", "Xlib.ext", "mss")}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, X11), patch.object(sys, "path", [str(ROOT / "ril"), *sys.path]):
        spec.loader.exec_module(module)
    return module


desk, hands = load("real_desk", "live/real/desk.py"), load("hands", "live/real/hands.py")


class End:
    """One end of a connection in memory."""
    def __init__(self, peer=None):
        self.inbox, self.sent, self.busy = queue.Queue(), [], 0
        self.closed = threading.Event()
        self.peer = peer or End(self)

    def send(self, kind, data):
        if self.closed.is_set():
            raise ConnectionError("closed")
        message = kind, bytes(data)
        self.sent.append((time.perf_counter(), *message))
        if kind == wire.CTRL and b'"error"' in data:
            time.sleep(.08)                                         # reporting an error must not make the action look later
        self.peer.inbox.put(message)

    def recv(self, ms):
        try:
            message = self.inbox.get(timeout=ms / 1e3)
        except queue.Empty:
            return None
        if message is None:
            raise ConnectionError("closed")
        return message

    def waiting(self):
        """After the click three pictures are skipped. The next one leaves late, as if its thread had been held up."""
        if not self.busy:
            return False
        self.busy -= 1
        if self.busy:
            return True
        time.sleep(.08)
        return False

    def rtt(self):
        return 1.0

    def close(self):
        self.closed.set()
        self.inbox.put(None)
        self.peer.inbox.put(None)


async def drive(module, frames, options, replies, broken=False, late=None):
    """Run one task with one click. -> the session, what the client sent, when the click began and ended, [(prompt, frame)] of every turn

    All times are on the client's clock, in ms. With a list as `late`, the click ends after the client has closed
    the connection, and the thread that carried it out is added to the list.
    """
    up = End()
    s = module.Session(frames.engine, up.peer, frames, dict(
        dump=False, sizes=[[64, 32]], prime=False, ahead=False, shrink_ahead=False, small=[], **options))
    replies, asked, clock, click = iter(replies), [], [], []

    async def model(ids, at, max_tokens):
        if max_tokens == 1:                                         # only prepares the cache
            return
        asked.append((bytes(i for i in ids if i < 256).decode(errors="replace"), at[-1][1] if at else None))
        text = "ok</think>" + next(replies)
        yield Delta(text, s.ctx.enc(text), True, num_cached_tokens=0)

    def perf_counter():
        clock.append(time.perf_counter())
        return clock[-1]

    class Hands(hands.Hands):
        def __init__(self, w, h):
            self.units = (999, 999)

        def run(self, event):
            if event[0] != "click":
                return
            click.append(time.perf_counter())
            time.sleep(.02)
            if late is not None:
                late.append(threading.current_thread())
                up.closed.wait(5)
            up.busy = 4
            click.append(time.perf_counter())
            if broken:
                raise RuntimeError("no display")

    s._request = model
    screen = SimpleNamespace(grab=lambda _: SimpleNamespace(raw=bytes(64 * 32 * 4)))
    modules = {"mss": SimpleNamespace(mss=lambda: screen), "hands": SimpleNamespace(Hands=Hands, Reader=hands.Reader)}
    clocks = SimpleNamespace(perf_counter=perf_counter, sleep=lambda t: time.sleep(min(t, .1)))
    service = asyncio.create_task(s.run())
    with patch.dict(sys.modules, modules), patch.multiple(
            desk, W=64, H=32, time=clocks, sh=lambda *_, **__: "", tabs=list, windows=str), patch.object(
            wire, "Net", lambda _: SimpleNamespace(connect=lambda _: up)):
        await asyncio.to_thread(desk.session, "test", "", {}, 10, ["Click it"], lambda: True)
    await asyncio.wait_for(service, 5)
    ms = lambda t: (t - clock[0]) * 1e3
    return s, [(ms(t), kind, data) for t, kind, data in up.sent], [ms(t) for t in click], asked


class RealDeskTest(unittest.IsolatedAsyncioTestCase):
    def check_times(self, n, sent, click, asked):
        """The receipt of action `n` has the end of the click, and the prompts count from it.

        The times are compared with each other, so a thread that is held up does not fail the test.
        """
        controls = [(t, json.loads(data)) for t, kind, data in sent if kind == wire.CTRL]
        receipts = [m for _, m in controls if m.get("did") == n]
        self.assertEqual(len(receipts), 1, "one receipt for the click")
        receipt = receipts[0]
        reported = next(t for t, m in controls if n in (m.get("did"), m.get("act")))
        begun, ended = click
        rounding = .01
        self.assertLessEqual(receipt["got"], begun + rounding)
        self.assertGreaterEqual(receipt["done"], ended - rounding)
        self.assertLessEqual(receipt["done"], reported + rounding)      # read before anything about the click was sent
        for prompt, frame in asked:
            shown = float(re.findall(r"([\d.]+) s after your last", prompt)[-1])
            self.assertAlmostEqual(shown, (frame.t - receipt["done"]) / 1e3, delta=.0101)
        # The receipt leaves before the first frame that counts the click as done.
        order = ["receipt" if kind == wire.CTRL and json.loads(data).get("did") == n else
                 "frame" if kind == wire.FRAME and wire.parse_frame(data)[5] >= n else "" for _, kind, data in sent]
        self.assertLess(order.index("receipt"), order.index("frame"))

    async def test_prompt_has_the_time_since_the_action_was_done(self):
        for broken in (False, True):
            with self.subTest(broken=broken):
                _, sent, click, asked = await drive(
                    live, Frames("qwen4"), {}, ["«click!500,500»", "«noop!»", "«noop!»", '«done!"ok"»'], broken)
                self.assertEqual(len(asked), 4)
                self.assertEqual("Error in it: RuntimeError" in asked[1][0], broken)
                self.check_times(1, sent, click, asked[1:])

    async def test_compact_session_continues_after_an_action(self):
        s, sent, click, asked = await drive(
            compact, DSFrames(), {"compact": True}, [SHOT, CLICK, "Finished"])
        self.assertEqual([e["tool"] for e in s.log if "tool" in e], ["screenshot", "left_click", "done"])
        self.check_times(2, sent, click, asked[2:])      # (the first action is the screenshot)

    async def test_action_that_ends_after_the_session_closed(self):
        for broken in (False, True):
            with self.subTest(broken=broken):
                late, errors = [], []
                with patch.object(threading, "excepthook", errors.append):
                    _, sent, _, _ = await drive(live, Frames("qwen4"), {}, ["«click!500,500»", '«done!"ok"»'], broken, late)
                    late[0].join(5)
                self.assertFalse(late[0].is_alive())
                self.assertEqual(errors, [])
                self.assertFalse([data for _, kind, data in sent if kind == wire.CTRL and b'"did"' in data])


if __name__ == "__main__":
    unittest.main()
