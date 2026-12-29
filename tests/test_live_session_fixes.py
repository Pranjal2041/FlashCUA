"""Unit tests for live/session.py compaction/end-token fixes and LIVE_TCP=1 loopback."""
import asyncio
import os
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

LIVE_DIR = Path(__file__).resolve().parents[1] / "live"
if str(LIVE_DIR) not in sys.path:
    sys.path.insert(0, str(LIVE_DIR))

import session  # noqa: E402
import wire  # noqa: E402


class FakeTok:
    all_special_tokens = ("<|im_end|>", "</think>", "<tool_call>")

    def __init__(self):
        self._ids = {
            "<|im_end|>": 248046,
            "<|image_pad|>": 248055,
            "<tool_call>": 248058,
            "</think>": 248069,
        }
        self._rev = {v: k for k, v in self._ids.items()}

    def encode(self, s, add_special_tokens=False):
        if s in self._ids:
            return [self._ids[s]]
        return [100 + (ord(c) % 50) for c in s[:8]] if s else []

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            tok = self._rev.get(i, "")
            if skip_special_tokens and tok.startswith("<"):
                continue
            out.append(tok)
        return "".join(out)


class FakeFrames:
    model = "qwen4"

    def __init__(self, tok):
        self.tokenizer = tok
        self.engine = SimpleNamespace(
            renderer=SimpleNamespace(get_tokenizer=lambda: tok)
        )

    def tokens(self, w, h):
        return [248055] * (920 if w >= 1000 else 128)


class FakeLink:
    def __init__(self):
        self.sent = []

    def send(self, kind, data):
        self.sent.append((kind, data))

    def rtt(self):
        return 1.0


class FakeEngine:
    def __init__(self, max_model_len=36864):
        self.model_config = SimpleNamespace(max_model_len=max_model_len)


def make_session(opts, max_model_len=36864):
    tok = FakeTok()
    frames = FakeFrames(tok)
    engine = FakeEngine(max_model_len=max_model_len)
    link = FakeLink()
    s = object.__new__(session.Session)
    s.engine, s.link, s.frames, s.o = engine, link, frames, dict(opts)
    s.ctx = session.Context(frames)
    s.ctx.start("sys", False, opts.get("format", "qwen4"), "tool", opts.get("effort", "low"))
    s.errors = {}
    s.done_at = {}
    s.pressed = []
    s.acts = []
    s.n = 0
    s.name = "test"
    s.used = -1
    s.said = []
    s.sentences = []
    s.stopped = False
    s.prose = 0
    s.hold = 0.0
    s.resting = False
    s.need = 0
    s.need_at = 0.0
    s.since = None
    s.base = (0, 0.0)
    s.utc_base_ms = None
    s.gaps = [200.0, 200.0, 200.0]
    s.prime_ms = 50.0
    s.latest = None
    s.log = []
    s.dumping = []
    s.nreq = 0
    s.settle = 0.0
    s.min_after_ms = float(opts.get("min_after_ms", 0))
    s.after = True
    s._history_settings(0)
    s.timing = True
    s.words = False
    s.sample = {}
    s.never = None
    s.units = (1279, 735)
    return s


def make_frame(n, w=1280, h=736, acted=0, t=None):
    tv = float(n * 100) if t is None else float(t)
    return session.Frame(n=n, t=tv, w=w, h=h, acted=acted, ident=f"f{n}", item=None, at=tv)


class LiveSessionFixesTest(unittest.TestCase):
    def test_full_tail_sliding_window(self):
        s = make_session({"full_keep": 10, "full_tail": 6, "full": 30000})
        for i in range(10):
            s.ctx.turns.append(session.Turn(make_frame(i), "", [1, 2], "", make_frame(i, 448, 256)))
        self.assertTrue(s._compact_history())
        self.assertEqual(s.ctx.full_from, 4)
        self.assertEqual(s._compact_history(), False)
        for i in range(10, 14):
            s.ctx.turns.append(session.Turn(make_frame(i), "", [1, 2], "", make_frame(i, 448, 256)))
        self.assertTrue(s._compact_history())
        self.assertEqual(s.ctx.full_from, 8)

    def test_shrink_ahead_respects_full_tail(self):
        async def _run():
            s = make_session({"full_keep": 10, "full_tail": 6, "full": 30000, "shrink_ahead": True})
            for i in range(10):
                s.ctx.turns.append(session.Turn(make_frame(i), "", [1, 2], "", make_frame(i, 448, 256)))
            seen = []

            def fake_req(ids, at, max_tokens):
                seen.append(len(at))

                async def _gen():
                    yield SimpleNamespace(text="", token_ids=[], finished=True, num_cached_tokens=0)

                return _gen()

            s._request = fake_req
            s.ahead_done = None
            await s.shrink_ahead()
            self.assertEqual(seen, [4])
            self.assertEqual(s.shrunk, ((0, 0), 4))
            self.assertIsNone(s.ahead_done)

        asyncio.run(_run())

    def test_max_model_len_auto_clamp_and_shrink_first(self):
        s = make_session({"full_keep": 40, "full_tail": 8, "full": 115000, "max_tokens": 1500}, max_model_len=36864)
        self.assertEqual(s.full, 36864 - 1500 - 2048)
        for i in range(36):
            s.ctx.turns.append(session.Turn(make_frame(i), "", [1, 2, 3], "", make_frame(i, 448, 256)))
        n_before = len(s.ctx.turns)
        self.assertTrue(s._compact_history())
        self.assertEqual(s.ctx.full_from, n_before)
        self.assertEqual(len(s.ctx.turns), n_before)
        self.assertLess(s.ctx.length(), s.full)

    def test_end_str_strip_and_min_after_ms(self):
        async def _run():
            s = make_session({"effort": "low", "format": "qwen4", "keep_waits": True, "dump": False, "min_after_ms": 45})
            self.assertEqual(s.ctx.end_str, "<|im_end|>")

            def fake_req(ids, at, max_tokens):
                async def _gen():
                    chunks = ["Think first.</think>", "«click!500,400»<|im_end|>"]
                    for idx, ch in enumerate(chunks):
                        yield SimpleNamespace(
                            finished=(idx == len(chunks) - 1),
                            num_cached_tokens=0,
                            prompt_tokens=None,
                            answer_tokens=None,
                            text=ch,
                            token_ids=[10 + idx],
                        )

                return _gen()

            s._request = fake_req
            s._send = lambda: None
            await s._generate_turn(make_frame(1), "click it", [], None, 100.0)
            rec = s.log[-1]
            self.assertEqual(rec["thought"], "Think first.")
            self.assertEqual(rec["text"], "«click!500,400»")

            s.need = 1
            s.need_at = session.now()
            s.done_at[1] = 1000.0
            self.assertFalse(s.fresh(make_frame(2, acted=1, t=1020.0)))
            self.assertTrue(s.fresh(make_frame(2, acted=1, t=1050.0)))

        asyncio.run(_run())

    def test_tcp_net_loopback(self):
        env = {"LIVE_TCP": "1", "LIVE_BIND": "127.0.0.1", "LIVE_KEY": "test-secret"}
        with mock.patch.dict(os.environ, env, clear=False):
            net = wire.Net("")
            self.assertIsInstance(net, wire.TcpNet)
            listener = net.listen(0)
            port = listener.getsockname()[1]
            addr = f"127.0.0.1:{port}"
            accepted = []

            def accept_one():
                accepted.append(net.accept(listener, 3000))

            t = threading.Thread(target=accept_one, daemon=True)
            t.start()
            client = net.connect(addr)
            t.join(timeout=3)
            server = accepted[0]
            self.assertIsNotNone(server)
            try:
                client.send(wire.SAY, b"hello")
                self.assertEqual(server.recv(2000), (wire.SAY, b"hello"))
                # STATE >= 192 latest-wins when queued before recv
                server.send(wire.TOKENS, b"old")
                server.send(wire.TOKENS, b"new")
                self.assertIn(client.recv(2000)[1], (b"old", b"new"))
            finally:
                client.close()
                server.close()
                listener.close()


if __name__ == "__main__":
    unittest.main()
