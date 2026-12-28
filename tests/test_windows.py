"""Windows desktop adapter tests. SendInput is replaced throughout this suite.
For the real UI, transport, stop key and input use python live/windows.py test.
"""
import asyncio
import copy
import ctypes
import contextlib
import json
import mmap
import os
import queue
import socket
import subprocess
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

if sys.platform == "win32":
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live"))
    import cli
    import demo
    import panel
    import session
    import win32desk as win
    import windows
    import windows_local
    import wire
    from backends import ninfer


class Monitor:
    left, top, W, H = -1920, -240, 1920, 1080
    virtual = -1920, -240, 5760, 2400

    def pointer(self):
        return None

    def check(self):
        pass

    def check_pointer(self):
        pass


@unittest.skipUnless(sys.platform == "win32", "Win32 API")
class InputTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.errors = []
        self.replace = patch.object(win, "send", side_effect=lambda *events: self.events.extend(events))
        self.sender = self.replace.start()
        self.addCleanup(self.replace.stop)
        self.hands = win.Hands(Monitor(), typing_ms=0)
        self.hands.units = (1279, 735)
        self.hands.on_error = self.errors.append
        self.addCleanup(self.hands.close)

    def execute(self, *steps):
        done = threading.Event()
        for s in steps:
            self.hands.run(s, lambda _: None)
        self.hands.run(("event", "noop", [], []), lambda _: done.set())
        self.assertTrue(done.wait(2), "stalled input worker")
        self.assertFalse(self.errors)

    def test_virtual_monitor(self):
        self.assertEqual(ctypes.sizeof(win.Input), 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)
        d = self.hands.desk
        for x, y in [(0, 0), (95, 83), (1279, 735), (-4, 1000)]:
            self.execute(("event", "move", [str(x), str(y)], []))
            m = self.events.pop().mouse
            self.assertEqual(m.flags, 0xc001)
            self.assertEqual(m.dx * d.virtual[2] // 65536, round(min(max(x, 0), 1279) * (d.W-1) / 1279))
            self.assertEqual(m.dy * d.virtual[3] // 65536, round(min(max(y, 0), 735) * (d.H-1) / 735))

    def test_surrogates_and_wheel(self):
        self.execute(("text", "Ω🍎"), ("event", "scroll", ["-2"], []))
        self.assertEqual([(e.key.scan, e.key.flags) for e in self.events if e.kind == 1],
                         [(unit, flags) for unit in (0x3a9, 0xd83c, 0xdf4e) for flags in (4, 6)])
        self.assertEqual([(e.mouse.flags, ctypes.c_int32(e.mouse.data).value)
                          for e in self.events if e.kind == 0], [(0x800, -120)] * 2)

    def prepare_tap(self, hr=0):
        hands = self.hands
        hands.pen, hands.tap_enabled = 1, True
        hands.close_pen, hands.tap = Mock(), Mock(return_value=hr)
        hands.desk.local = True
        hands.desk.target = Mock(return_value=17)
        self.enterContext(patch.object(win, "foreground", return_value=17))
        self.enterContext(patch.object(win, "key_state", return_value=0))
        return hands

    def test_single_tap_only_in_foreground_without_modifiers(self):
        hands = self.prepare_tap()
        hands._click((10, 20), 1, 1)
        hands.tap.assert_called_once_with(1, -1910, -220)
        self.assertEqual(hands.taps, 1)
        self.assertFalse(self.events)
        with patch.object(win, "key_state", return_value=-32768):
            hands._click((10, 20), 1, 1)
        hands.desk.target.return_value = 18
        hands._click((10, 20), 1, 1)
        hands.desk.target.return_value = 17
        hands.desk.local = False
        hands._click((10, 20), 1, 1)
        self.assertEqual(hands.tap.call_count, 1)
        self.assertEqual([e.mouse.flags for e in self.events], [0xc001, 2, 4] * 3)

    def test_unsupported_tap_falls_back_once(self):
        hands = self.prepare_tap(1)
        hands.desk.check_pointer = Mock(return_value=(10, 20))
        hands._click((10, 20), 1, 1)
        self.assertEqual([e.mouse.flags for e in self.events], [0xc001, 2, 4])
        self.assertEqual(hands.desk.contact[1:], (10, 20))
        self.assertFalse(hands.tap_enabled)
        hands.close_pen.assert_called_once_with(1)

    def test_failed_release_never_replays_click(self):
        hands = self.prepare_tap(-1)
        with self.assertRaisesRegex(OSError, "deliver the tap"):
            hands._click((10, 20), 1, 1)
        self.assertFalse(self.events)
        self.assertIsNone(hands.pen)
        hands.close_pen.assert_called_once_with(1)

    def test_split_click_releases_immediately_only_at_the_same_pixel(self):
        hands = self.hands
        hands.desk.local = True
        hands.desk.pointer = Mock(side_effect=lambda: hands.at)
        down = ("event", "mousedown", ["100", "130"], [])
        up = ("event", "mouseup", ["100", "130"], [])
        with patch.object(hands, "_gap") as gap:
            self.execute(down, up)
            self.assertEqual([e.mouse.flags for e in self.events], [0xc001, 2, 4])
            self.assertFalse(hands.mouse_held)
            self.assertFalse(hands.down)
            self.assertFalse(any(c.args == (4,) for c in gap.call_args_list))
            hands.desk.pointer = Mock(return_value=(0, 0))
            self.events.clear()
            self.execute(down, up)
            self.assertEqual([e.mouse.flags for e in self.events], [0xc001, 2] + [0xc001]*10 + [4])
            self.events.clear()
            self.execute(down, ("event", "mouseup", ["300", "130"], []))
            self.assertEqual([e.mouse.flags for e in self.events], [0xc001, 2] + [0xc001]*10 + [4])

    def test_modifiers_and_extended_keys(self):
        self.execute(("event", "key", ["cmd", "left"], []), ("event", "key", ["win", "home"], []))
        self.assertEqual([(e.key.vk, e.key.flags) for e in self.events],
                         [(17, 0), (37, 1), (37, 3), (17, 2), (91, 1), (36, 1), (36, 3), (91, 3)])

    def test_release_held_input(self):
        self.execute(("event", "keydown", ["ctrl", "f5"], []), ("event", "mousedown", [], []))
        self.assertEqual(len(self.hands.down), 3)
        self.assertTrue(self.hands.drop().wait(1))
        self.assertEqual(self.events[-3].mouse.flags, 4)
        self.assertEqual([(e.key.vk, e.key.flags) for e in self.events[-2:]], [(116, 2), (17, 2)])
        self.assertFalse(self.hands.down)

    def test_stop_mid_drag_drops_later_text_and_resets(self):
        pressed = threading.Event()
        def send(event):
            self.events.append(event)
            if event.kind == 0 and event.mouse.flags == 2:
                pressed.set()
                self.hands.active.wait(1)
        self.sender.side_effect = send
        done = []
        self.hands.run(("event", "drag", ["1", "1", "500", "500"], ["shift"]), done.append)
        self.hands.run(("text", "never"), done.append)
        self.assertTrue(pressed.wait(1))
        self.assertTrue(self.hands.drop().wait(1))
        self.assertFalse(self.errors)
        self.assertFalse(done)
        self.assertEqual([e.mouse.flags for e in self.events if e.kind == 0], [0xc001, 2, 4])
        self.assertEqual([(e.key.vk, e.key.flags) for e in self.events if e.kind == 1], [(16, 0), (16, 2)])
        self.assertFalse(self.hands.down)
        self.execute(("event", "key", ["tab"], []))
        self.assertEqual(self.events[-1].key.vk, 9)

    def test_failure_releases_key_even_after_focus_loss(self):
        self.execute(("event", "keydown", ["alt"], []))
        failed = threading.Event()
        self.hands.on_error = lambda error: (self.errors.append(error), failed.set())
        with patch.object(self.hands.desk, "check", side_effect=RuntimeError("lost focus")):
            self.hands.run(("text", "never"), self.fail)
            self.assertTrue(failed.wait(1))
            self.assertTrue(self.hands.drop().wait(1))
        self.assertEqual([str(e) for e in self.errors], ["lost focus"])
        self.assertEqual([(e.key.vk, e.key.flags) for e in self.events], [(18, 0), (18, 2)])

    def test_demo_restricts_input_to_the_form(self):
        desk = Monitor()
        desk.window = None
        hands = demo.FormHands(desk, typing_ms=0)
        self.addCleanup(hands.close)
        hands.units = 1279, 735
        with self.assertRaisesRegex(RuntimeError, "own window"):
            hands.perform(("text", "never"))
        desk.window = 1
        for step in [
                ("event", "click", ["10", "10"], []),
                ("event", "click", ["640", "350"], ["ctrl"]),
                ("event", "done", [], ["win"]),
                ("event", "key", ["alt", "f4"], []),
                ("event", "keydown", ["win"], []),
                ("text", "line\nbreak"), ("text", "a" * 65)]:
            with self.subTest(step=step), self.assertRaises(ValueError):
                hands.perform(step)
        self.assertFalse(self.events)
        hands.perform(("event", "click", ["640", "350"], []))
        self.assertEqual([e.mouse.flags for e in self.events], [0xc001, 2, 4])

    def test_stop_key_is_required(self):
        with patch.object(win, "native"), patch.object(win, "api") as api:
            api.return_value.return_value = -2147024891  # E_ACCESSDENIED
            with self.assertRaisesRegex(RuntimeError, "cannot reserve"):
                with win.stop_key(self.fail):
                    self.fail("cannot start a task without its emergency stop")

    def test_model_escape_is_distinct_from_user_stop(self):
        self.execute(("event", "key", ["esc"], []), ("event", "key", ["tab"], []))
        self.assertEqual(win.STOP_KEY, "Esc")
        self.assertNotEqual(win.MODEL_ESCAPE, 0)
        self.assertEqual([(e.key.vk, e.key.extra) for e in self.events],
                         [(27, win.MODEL_ESCAPE), (27, win.MODEL_ESCAPE), (9, 0), (9, 0)])

    def test_display_change_invalidates_capture(self):
        m = dict(left=0, top=0, width=1920, height=1080, is_primary=True)
        with patch.object(win, "monitors", return_value=[m]):
            with self.assertRaises(ValueError):
                win.Desk("2")
            desk = win.Desk()
        with patch.object(win, "virtual_screen", return_value=(0, 0, 800, 600)):
            with self.assertRaisesRegex(RuntimeError, "display configuration"):
                desk.look()

    def test_report_does_not_link_stale_screenshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            desk = Monitor()
            desk.size = 1280, 736
            run = cli.Run(SimpleNamespace(frames="none"), "test", out, desk, None)
            (out / "frames/000000.jpg").touch()
            (out / "final.png").touch()
            run.log("frame", n=0, taken=0)
            run.log("act", act=1, frame=0, text="«done!»", first=100, last=120)
            run.finish("done")
            self.assertEqual(run.close()["saved"], 0)
            page = (out / "index.html").read_text(encoding="utf-8")
            self.assertNotIn("final.png", page)
            self.assertNotIn("000000.jpg", page)

    def test_local_report_timestamps_start_at_capture_and_handle_partial_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            events = [
                dict(kind="open", monotonic_ms=5000),
                dict(kind="frame", n=0, requested=3, taken=5, captured=36, present_wait=30),
                dict(kind="say", t=37),
                dict(kind="act", act=1, frame=0, text="«done!»", first=100, last=120),
            ]
            (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            cli.report(out, dict(transport="local", capture="wgc", final_saved=False,
                                 text='Complete."**</think>**Complete."**'), [])
            page = (out / "index.html").read_text(encoding="utf-8")
            self.assertIn("</span> Complete.</p>", page)
            self.assertIn("local shared memory", page)
            self.assertNotIn("round trip", page)
            self.assertIn("<td>1</td><td>0.00</td>", page)
            self.assertIn("<td>97 / 117</td>", page)
            self.assertNotIn("<th>Screen</th>", page)
            self.assertNotIn("Median timings for", page)


@unittest.skipUnless(sys.platform == "win32", "Windows Live client")
class PanelTests(unittest.TestCase):
    def test_click_acknowledgment_keeps_pointer_return(self):
        desk = Monitor()
        desk.size = (1280, 736)
        hands = panel.DesktopHands(desk, draw=Mock())
        self.addCleanup(hands.close)
        restored = threading.Event()
        position = (30, 40)

        def cursor(ptr):
            ptr._obj.x, ptr._obj.y = position
            return True

        def click(point, button, count):
            nonlocal position
            hands.at = tuple(map(round, point))
            position = desk.left + hands.at[0], desk.top + hands.at[1]

        self.enterContext(patch.object(win, "cursor_pos", side_effect=cursor))
        self.enterContext(patch.object(win, "key_state", return_value=0))
        warp = self.enterContext(patch.object(win.user, "SetCursorPos", side_effect=lambda *_: restored.set()))
        self.enterContext(patch.object(hands, "_click", side_effect=click))
        with tempfile.TemporaryDirectory() as tmp:
            run = cli.Run(SimpleNamespace(frames="none"), "click", Path(tmp), desk, hands)
            run.link = Mock()
            try:
                run.on_act(1, 0, True, "«click!50,100»", run.ms())
                self.assertTrue(run.kick.wait(1))
                self.assertEqual(run.acted, 1)
                self.assertTrue(restored.wait(1))
                warp.assert_called_once_with(30, 40)
            finally:
                run.close()

    def test_delayed_pointer_return_is_cancelled_by_user_or_next_command(self):
        # No worker or real input. A fake queue lets the test expire the
        # timer or interrupt it and inspect the exact order of operations.
        hands = panel.DesktopHands.__new__(panel.DesktopHands)
        hands.desk = Monitor()
        hands.active = threading.Event()
        hands.mouse_held = False
        hands.at = (50, 100)
        hands.q = Mock()
        hands.q.empty.return_value = True
        hands.user_at = (30, 40)
        warp = self.enterContext(patch.object(win.user, "SetCursorPos"))
        held = self.enterContext(patch.object(win, "key_state", return_value=0))

        def position(ptr):
            ptr._obj.x, ptr._obj.y = current
            return True

        self.enterContext(patch.object(win, "cursor_pos", side_effect=position))

        def expire():
            hands.give_back = time.perf_counter() + .060
            hands.q.get.side_effect = [queue.Empty, "next"]
            self.assertEqual(hands._next_job(), "next")
            self.assertIsNone(hands.give_back)

        current = (-1870, -140)
        expire()
        warp.assert_called_once_with(30, 40)
        warp.reset_mock()
        current = (-1800, -140)   # The user moved.
        expire()
        current = (-1870, -140)
        held.return_value = 0x8000
        expire()
        held.return_value = 0
        hands.mouse_held = True
        expire()
        hands.mouse_held = False
        hands.give_back = time.perf_counter() + .060
        hands.q.get.side_effect = ["new step"]
        self.assertEqual(hands._next_job(), "new step")
        hands.active.set()
        expire()
        warp.assert_not_called()

    def test_only_exact_mirrored_completion_is_collapsed_for_display(self):
        message = 'Finished "target" — 0 misses.'
        raw = f'{message}"**</think>**{message}"**'
        self.assertEqual(cli.display_result(raw), message)
        for text in (message, 'Example </think> tag', 'A"**</think>**B"**', raw[:-1], ""):
            self.assertEqual(cli.display_result(text), text)

    def test_pen_looks_through_bar_only_to_foreground(self):
        hands = panel.DesktopHands(Monitor())
        self.addCleanup(hands.close)
        hands.panel, hands.pen = 123, 1
        hands.tap, hands.close_pen = Mock(return_value=0), Mock()
        hands.desk.target = Mock(side_effect=[123, 456, 123, 789, 123, 123, 456])
        self.enterContext(patch.object(win, "foreground", return_value=456))
        self.enterContext(patch.object(win, "key_state", return_value=0))
        self.enterContext(patch.object(hands, "owns", side_effect=lambda h: h == hands.panel))
        message = self.enterContext(patch("win32gui.SendMessageTimeout"))
        self.assertTrue(hands._tap_at((10, 20)))
        self.assertFalse(hands._tap_at((10, 20)))
        with self.assertRaisesRegex(RuntimeError, "under the bar"):
            hands._tap_at((10, 20))
        self.assertTrue(hands._tap_at((10, 20)))
        self.assertEqual(hands.tap.call_count, 2)
        self.assertEqual([c.args[:3] for c in message.call_args_list], [(123, 0x8002, 2)] * 3)

    def test_hit_testing_restored_on_mouse_up_wheel_and_error(self):
        hands = panel.DesktopHands(Monitor())
        self.addCleanup(hands.close)
        hands.panel = 123
        self.enterContext(patch.object(win, "foreground", return_value=456))
        self.enterContext(patch.object(win, "cursor_pos", return_value=True))
        self.enterContext(patch.object(hands, "owns", side_effect=lambda h: h == hands.panel))
        hit = self.enterContext(patch.object(win, "window_at"))
        message = self.enterContext(patch("win32gui.SendMessageTimeout"))
        send = self.enterContext(patch.object(win, "send"))
        hit.side_effect = [123, 456, 123, 456, 123, 123, 456]
        hands._button(1, True)
        self.assertTrue(hands.pass_click)
        hands._button(1, False)
        self.assertFalse(hands.pass_click)
        hands._button(4, True)
        self.assertFalse(hands.pass_click)
        with self.assertRaisesRegex(RuntimeError, "under the bar"):
            hands._button(1, True)
        self.assertFalse(hands.pass_click)
        self.assertEqual(send.call_count, 3)
        hands._button(1, True)  # an ordinary click never changes hit testing
        hands._button(1, False)
        self.assertEqual([call.args[:3] for call in message.call_args_list],
                         [(123, 0x8002, 1), (123, 0x8002, 0)] * 3)

    def test_idle_session_does_not_send_a_frame_after_the_answer(self):
        events, sent = queue.SimpleQueue(), []
        desk = Monitor()
        desk.name, desk.size = "test", (32, 32)
        image = np.zeros((32, 32, 3), dtype=np.uint8)

        def look():
            # The answer arrived during this capture. Discard these pixels.
            if sent:
                run.completed("answer", "ok", frame=0)
            return image, time.perf_counter()

        desk.look = look
        with tempfile.TemporaryDirectory() as tmp:
            hands = win.Hands(desk)
            run = panel.Conversation(SimpleNamespace(timeout=20, frames="none"),
                                     "test", Path(tmp), desk, hands, events)
            run.link = SimpleNamespace(waiting=lambda: False, close=lambda: None,
                                       send=lambda kind, _: sent.append(kind))
            run.say("test", 1)
            thread = threading.Thread(target=run.play, args=(20,))
            thread.start()
            try:
                self.assertEqual(events.get(timeout=2)[0], "result")
                self.assertTrue(thread.is_alive())
                self.assertFalse(run.capturing())
            finally:
                run.finish("interrupted")
                thread.join(2)
                hands.close()
            self.assertFalse(thread.is_alive())
            self.assertEqual(sent.count(wire.FRAME), 1)
            self.assertEqual(sent.count(wire.SAY), 1)

    def test_display_change_after_a_request(self):
        args = SimpleNamespace(relay="localhost:9000", display=None, cmd="ctrl",
                               machine=cli.WINDOWS_MACHINE, typing_ms=1, timeout=10)
        emit = Mock()
        client = panel.Client(args, emit, queue.SimpleQueue(), False)
        client.cancelled = threading.Event()
        client.queued.append(dict(text="check", screen=2, save=False))
        with patch.object(cli, "load_key"), patch.object(cli, "capture"), \
                patch.object(panel, "DesktopHands"), patch.object(panel, "Conversation"):
            client.submit()
            client.worker.join(1)
        monitor = dict(width=1920, height=1080)
        with patch.object(win, "monitors", side_effect=[[monitor, monitor], [monitor]]):
            client.event("screens", {})
            self.assertEqual(emit.call_args.kwargs["selected"], 2)
            client.event("screens", {})
            self.assertEqual(emit.call_args.kwargs["selected"], 1)

    def test_escape_during_startup_discards_queued_request(self):
        events = queue.SimpleQueue()
        notices = []
        client = panel.Client(SimpleNamespace(relay="localhost:9000"),
                              lambda kind, **data: notices.append(kind), events, True)
        with patch.object(win, "stop_key", return_value=contextlib.nullcontext()) as arm:
            client.say(dict(serial=1, text="cancel this", screen=1, save=False))
            arm.call_args.args[0]()
            client.event("ready", None)
            client.event(*events.get_nowait())
        self.assertIsNone(client.run)
        self.assertFalse(client.queued)
        self.assertEqual(notices, ["ready", "stopped"])

    def test_follow_up_during_generation(self):
        from backends import Delta

        async def exercise(streaming, intermediate):
            client, server = windows_local.Link.pair()
            frames = ninfer.Frames(ninfer.Engine("", ""))
            s = windows_local.LocalSession(frames.engine, server, frames, dict(
                dump=False, prime=False, small=[], shrink_ahead=False, settle_ms=0))
            replies = iter(['done!"old"', *intermediate, 'done!"latest"'])

            async def request(ids, images, budget):
                action = next(replies)
                prefix = "ok</think>"
                if action == 'done!"old"':
                    if streaming:
                        yield Delta("ok", s.ctx.enc("ok"), False, num_cached_tokens=0)
                        prefix = "</think>"
                    run.say("second", 2)
                    while not s.said and not s.closed:
                        await asyncio.sleep(.001)
                text = prefix + "«" + action + "»"
                yield Delta(text, s.ctx.enc(text), True, num_cached_tokens=0)

            s._request = request
            desk = Monitor()
            desk.name, desk.size = "test", (1280, 736)
            image = np.zeros((736, 1280, 3), dtype=np.uint8)
            desk.look = desk.look_after_action = lambda *_: (image, time.perf_counter())
            desk.prepare_next = Mock()
            hands = win.Hands(desk)
            hands.prepare_input = Mock()
            events = queue.SimpleQueue()
            with tempfile.TemporaryDirectory() as tmp:
                run = panel.Conversation(SimpleNamespace(timeout=20, frames="none"),
                                         "first", Path(tmp), desk, hands, events)
                run.say("first", 1)
                service = asyncio.create_task(s.run())
                relay = SimpleNamespace(connect=lambda: client)
                work = asyncio.create_task(asyncio.to_thread(run.go, relay, {}, 20))
                try:
                    result = await asyncio.to_thread(events.get, True, 2)
                    self.assertEqual(result, ("result", (run, 2, "done", "latest")))
                    self.assertFalse(run.capturing())
                finally:
                    run.finish("interrupted")
                    await work
                    await asyncio.wait_for(service, 2)
                    hands.close()

        # Before the first token the server retries with both instructions.
        # After a token it finishes the old answer, then takes a text-only turn.
        for streaming, intermediate in [(False, []), (True, []), (True, ["noop!"])]:
            with self.subTest(streaming=streaming, intermediate=intermediate):
                asyncio.run(exercise(streaming, intermediate))

    def test_follow_up_waits_for_its_own_turn_in_either_order(self):
        for log_first in (False, True):
            with self.subTest(log_first=log_first), tempfile.TemporaryDirectory() as tmp:
                desk = Monitor()
                desk.size = 1280, 736
                events = queue.SimpleQueue()
                run = panel.Conversation(SimpleNamespace(timeout=20, frames="none"),
                                         "first", Path(tmp), desk, Mock(), events)
                try:
                    run.say("first", 1)
                    (before, _), = run.requests(0)
                    run.say("second", 2)
                    run.say("third", 3)
                    (middle, _), (sent, _) = run.requests(1)
                    run.acted = 1
                    run.completed("done", "old", frame=1)
                    run.on_turn(dict(n=1, heard=[[0, before], [1, middle]]))
                    self.assertTrue(run.capturing())
                    turn = dict(n=2, heard=[[1, sent]])
                    if log_first:
                        run.on_turn(turn)
                        self.assertTrue(run.capturing())
                    run.acted = 2
                    run.completed("answer", "latest", frame=0)
                    if not log_first:
                        self.assertTrue(run.capturing())
                        run.on_turn(turn)
                    self.assertEqual(events.get_nowait(), ("result", (run, 3, "answer", "latest")))
                    self.assertTrue(events.empty())
                finally:
                    run.close()

    def test_follow_up_keeps_session_and_idle_ignores_input(self):
        events = queue.SimpleQueue()
        desk = Monitor()
        desk.size = 1280, 736
        with tempfile.TemporaryDirectory() as tmp, patch.object(win, "send") as send:
            hands = win.Hands(desk)
            run = panel.Conversation(SimpleNamespace(timeout=20, frames="none"),
                                     "first", Path(tmp), desk, hands, events)
            try:
                run.ms = Mock(return_value=0.)
                run.completed("answer", "never started")
                for i, word in enumerate(["first", "second"], 1):
                    run.ms.return_value = i * 60_000.
                    self.assertTrue(run.say(word, i))
                    self.assertEqual(run.requests(i), ((run.ms(), word),))
                    run.completed("answer", "stale", frame=i - 1)
                    self.assertTrue(run.capturing())
                    run.ms.return_value += 1250.
                    reply = f"reply to {word}"
                    run.completed("answer", reply)
                    run.completed("answer", "duplicate", frame=i)
                    self.assertFalse(run.active.is_set())
                    self.assertFalse(run.over.is_set())
                    self.assertEqual(events.get_nowait(), ("result", (run, i, "answer", reply)))
                    run.write_report(dict(status=run.last[0], text=run.last[1]))
                    report = json.loads((run.out / "run.json").read_text())
                    self.assertEqual((report["task"], report["text"]), (word, reply))
                    self.assertIn(f"<h1>{word}</h1>", (run.out / "index.html").read_text(encoding="utf-8"))
                    run.schedule(("text", "late"), lambda _: self.fail("late input"))
                    drain = threading.Event()
                    hands.run(("event", "noop", [], []), lambda _: drain.set())
                    self.assertTrue(drain.wait(2))
                self.assertTrue(events.empty())
                self.assertEqual(run.duration({"at": 125_000}), dict(seconds=2.5, session_seconds=125))
                send.assert_not_called()
                run.finish(*run.last)
                self.assertFalse(run.say("late", 3))
            finally:
                final = run.close()
                hands.close()
            self.assertEqual((final["task"], final["text"]), ("second", "reply to second"))
            log = [json.loads(line) for line in (run.out / "events.jsonl").read_text().splitlines()]
            self.assertEqual([(e["task"], e["text"]) for e in log if e["kind"] == "completed"],
                             [("first", "reply to first"), ("second", "reply to second")])


@unittest.skipUnless(sys.platform == "win32", "Windows in-process Live")
class LocalTests(unittest.TestCase):
    def setUp(self):
        up, down = queue.SimpleQueue(), queue.SimpleQueue()
        self.client, self.service = windows_local.Link(down, up), windows_local.Link(up, down)

    def test_fifo_no_compression_and_stop(self):
        rgb = win.ScreenMap.allocate(64, 32)
        rgb.fill(55)
        rgb.setflags(write=False)
        self.client.send(wire.CTRL, b"before")
        self.client.send_frame(1, 2.5, 0, rgb, True, wire.OFF, wire.OFF)
        self.client.send_frame(2, 3.5, 1, rgb, False, 123, 456)
        self.client.send(wire.SAY, b"after")
        self.assertEqual(self.service.recv(0), (wire.CTRL, b"before"))
        kind, first = self.service.recv(0)
        self.assertEqual(kind, wire.FRAME)
        self.assertIs(first.raw.obj, rgb)
        self.assertTrue(first.raw.readonly)
        self.assertIsNone(first.pointer)
        _, second = self.service.recv(0)
        self.assertEqual((first.view, second.view, second.pointer), (1, 1, (123, 456)))
        self.assertEqual(self.service.recv(0), (wire.SAY, b"after"))
        self.assertIsNone(self.service.recv(0))
        self.client.close()
        for link in (self.client, self.service):
            with self.assertRaises(ConnectionError):
                link.recv(0)

    def test_named_picture_lifetime_and_mixed_legacy_retry(self):
        rgb = win.ScreenMap.allocate(64, 32)
        rgb.fill(55)
        rgb.setflags(write=False)
        name = rgb.base.shared_name
        self.client.send_frame(3, 1.0, 0, rgb, True, 0, 0)
        del rgb
        _, frame = self.service.recv(0)
        frame.ident = "new"
        old = SimpleNamespace(ident="old", raw=b"abc" * 1024)
        with ninfer.shared_pixels([frame, old]) as places:
            self.assertEqual(places["new"], dict(shared_memory=name, offset=0, immutable=True))
            self.assertNotEqual(places["old"]["shared_memory"], name)
            for item in (frame, old):
                key = places[item.ident]["shared_memory"]
                with mmap.mmap(-1, len(item.raw), tagname="Local\\" + key, access=mmap.ACCESS_READ) as view:
                    self.assertEqual(view[:], bytes(item.raw))
                    if item is frame:
                        frame.raw = None
                        following = win.ScreenMap.allocate(64, 32)
                        following.fill(77)
                        self.assertNotEqual(name, following.base.shared_name)
                        self.assertEqual(view[0], 55)

    def test_history_thumbnail_matches_regular_session(self):
        rng = np.random.default_rng(3090)
        rgb = rng.integers(0, 256, size=(736, 1280, 3), dtype=np.uint8)
        rgb.setflags(write=False)
        self.client.send_frame(1, 0., 0, rgb, True, 33, 55)
        _, f = self.service.recv(0)
        owner = SimpleNamespace(small=(448, 256), frames=ninfer.Frames(None))
        reference = ninfer.Session._shrink(owner, f, ())
        result = windows_local.LocalSession._shrink(owner, f, ())
        self.assertEqual(bytes(result.raw), bytes(reference.raw))
        self.assertTrue(result.raw.readonly)
        self.assertEqual((result.w, result.h, result.ident), (448, 256, reference.ident))


@unittest.skipUnless(sys.platform == "win32", "Local Live")
class HistoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        engine = ninfer.Engine("", "")
        link, server = windows_local.Link.pair()
        self.addCleanup(link.close)
        self.live = s = windows_local.LocalSession(engine, server, ninfer.Frames(engine),
                                                    {"full_keep": 2, "keep": [1, 2], "sizes": [[1280, 736]]})
        s.stopped = False
        s.resting = False
        for i in range(2):
            frame = session.Frame(i, i, 1280, 736, i, f"f{i}", (), i)
            small = session.Frame(i, i, 448, 256, i, f"s{i}", (), i)
            s.ctx.turns.append(session.Turn(frame, "task" if not i else "", ["reply"], "stamp", small))
        self.requests = []

        async def prefill(ids, shown, budget):
            self.requests.append((ids, shown, budget))
            yield None
        s._request = prefill

    async def test_host_waits_for_running_and_queued_conversations_on_close(self):
        running, closed = asyncio.Event(), asyncio.Event()

        async def serve(session):
            running.set()
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                closed.set()

        with tempfile.TemporaryDirectory() as tmp, patch.object(windows_local.LocalSession, "run", serve):
            host = windows_local.Host(Path(tmp), self.live.engine, self.live.o)
            first = host.connect()
            await asyncio.wait_for(running.wait(), 2)
            # Drain the settings published when the session was created.
            while message := first.recv(0):
                self.assertEqual(message[0], wire.LOG)
            second = host.connect()
            await asyncio.sleep(0)
            self.assertEqual(len(host.sessions), 2)
            host.closing.set()
            await asyncio.wait_for(host.wait_closed(), 2)
            self.assertTrue(closed.is_set())
            self.assertFalse(host.sessions)
            for client in (first, second):
                with self.assertRaises(ConnectionError):
                    client.recv(0)

    async def test_prefix_matches_next_turn_without_mutating_live_history(self):
        s = self.live
        original = list(s.ctx.turns)
        await s._prefetch()
        self.assertEqual((s.ctx.cut, s.ctx.full_from, s.ctx.turns), (0, 0, original))
        s._compact_history()
        frame = session.Frame(2, 2, 1280, 736, 2, "f2", (), 2)
        ids, shown, _ = s.ctx.prompt(len(s.ctx.turns), s.ctx.cut, frame)
        self.assertEqual([f.ident for _, f in shown], ["s1", "f2"])
        at = shown[-1][0]
        self.assertIn(at, s.ctx.marks)
        self.assertEqual(self.requests, [(ids[:at], shown[:-1], 1)])
        await s._prefetch()
        self.assertEqual(len(self.requests), 1)

    async def test_trim_and_resize_share_one_rebuild_with_the_original_cut(self):
        s = self.live
        c = s.ctx
        s.full_keep, s.keep = 8, (8, 32)
        s.o["batch_trim"] = True
        for i in range(2, 32):
            frame = session.Frame(i, i, 1280, 736, i, f"f{i}", (), i)
            small = session.Frame(i, i, 448, 256, i, f"s{i}", (), i)
            c.turns.append(session.Turn(frame, "more" if i == 31 else "", ["reply"], "stamp", small))
        extra = c.turns.pop()
        c.full_from = 24
        s.full = c.length() - 1
        baseline = copy.copy(s)
        baseline.ctx = copy.copy(c)
        baseline.ctx.turns = list(c.turns)
        baseline.o = dict(s.o, batch_trim=False)
        baseline._compact_history()
        self.assertLess(len(baseline.ctx.turns), 31)
        await s._prefetch()
        self.assertIsNone(s.trim_at)  # Planning leaves the live prefix alone.
        self.assertEqual(self.requests, [])
        s._compact_history()
        self.assertEqual((len(c.turns), s.trim_at), (31, 31))
        for live in (s, baseline):
            live.ctx.turns.append(extra)
        baseline._compact_history()
        await s._prefetch()
        self.assertEqual((len(c.turns), s.trim_at), (32, 31))
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(all(f.w == 448 for _, f in self.requests[0][1]))
        s._compact_history()
        self.assertIsNone(s.trim_at)
        self.assertEqual((c.turns, c.cut, c.full_from),
                         (baseline.ctx.turns, baseline.ctx.cut, baseline.ctx.full_from))
        self.assertEqual([t.say for t in c.turns if t.say], ["task", "more"])

    async def test_batch_trim_never_borrows_reserved_context(self):
        s = self.live
        s.o["batch_trim"] = True
        s.full_keep = 8
        s.full = s.history_room = s.ctx.length() - 1
        s._compact_history()
        self.assertIsNone(s.trim_at)
        self.assertGreater(s.ctx.cut, 0)

    async def test_batch_trim_checks_actual_usage_and_session_overrides(self):
        s = self.live
        s.o["batch_trim"] = True
        s.full_keep = 8
        answer = ninfer.Answer(False)
        answer.prompt_tokens, answer.answer_tokens = 27900, 900
        s.ctx.turns[-1].reply = [answer]
        s.history_room = 28768
        s.full = s.ctx.length() - 1
        s._compact_history()
        self.assertIsNone(s.trim_at)
        self.assertGreater(s.ctx.cut, 0)
        s._control(0, {"options": {"full": 12000}})
        self.assertFalse(s.o["batch_trim"])
        self.assertEqual(s.full, 12000)

    async def test_prefetch_skips_an_interrupt_or_arrived_frame(self):
        s = self.live
        s.stopped = True
        await s._prefetch()
        s.stopped = False
        s.said.append("new instruction")
        await s._prefetch()
        s.said.clear()
        s.latest = s.ctx.turns[-1].frame
        await s._prefetch()
        self.assertEqual(self.requests, [])

    async def test_only_one_thumbnail_during_redraw(self):
        s = self.live
        s.ctx.turns.pop()
        small = s.ctx.turns[0].small
        s.engine.preencode = AsyncMock(return_value={"thumbnail": True})
        await s._prefetch()
        s.engine.preencode.assert_not_awaited()  # Older server, or streamed tower.
        s.engine.can_preencode = True
        await s._prefetch()
        s.engine.preencode.assert_awaited_once_with(small)
        small.sent = True
        await s._prefetch()
        small.sent = False
        s.resting = True
        await s._prefetch()
        self.assertEqual(s.engine.preencode.await_count, 1)
        self.assertEqual(self.requests, [])

    async def test_thumbnail_failure_disables_only_the_optimization(self):
        s = self.live
        s.ctx.turns.pop()
        s.engine.can_preencode = True
        s.engine.preencode = AsyncMock(side_effect=ninfer.NinferError("unavailable"))
        await s._prefetch()
        await s._prefetch()
        self.assertEqual(s.engine.preencode.await_count, 1)
        self.assertEqual(s.log[-1]["preencode_error"], "unavailable")
        self.assertFalse(s.closed)


@unittest.skipUnless(sys.platform == "win32", "Win32 capture")
class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LIVE_CAPTURE="auto"))
        self.enterContext(patch.object(win, "monitors", return_value=[
            dict(left=0, top=0, width=3840, height=2160, is_primary=True)]))
        self.gdi = self.enterContext(patch.object(win, "ScaledCapture"))
        self.dd_original = win.DirectCapture
        self.dd = self.enterContext(patch.object(win, "DirectCapture"))
        self.desk = win.Desk()
        self.addCleanup(self.desk.close)

    def test_startup_falls_back_to_scaled_gdi(self):
        self.dd.side_effect = OSError("display not supported")
        self.gdi.return_value.grab.return_value = np.zeros((736, 1280, 3), np.uint8)
        self.assertEqual(self.desk.look()[0].shape, (736, 1280, 3))
        self.assertEqual(self.desk.backend, "gdi")
        self.assertEqual(self.desk.fallback, "display not supported")
        self.desk.look()
        self.dd.assert_called_once()
        self.desk.close()
        self.gdi.return_value.close.assert_called_once()

    def test_local_capture_pauses_and_excludes_panel_on_resume(self):
        self.desk.local, self.desk.panel = True, 123
        with patch.object(win, "GraphicsCapture") as create:
            capture = create.return_value
            capture.waited = .017
            self.desk.look()
            self.desk.contact = (.505, 20, 30)
            self.desk.look_after_action(.5)
            capture.grab.assert_called_with(.5, (.505, 20, 30))
            self.desk.look_after_action(.6)
            capture.grab.assert_called_with(.6, None)
            self.assertEqual(self.desk.waited, .017)
            self.desk.pause()
            capture.close.assert_called_once()
            self.desk.look()
            self.assertEqual(create.call_count, 2)
            create.assert_called_with(self.desk.box, self.desk.size, 123, True, None)
            capture.grab.side_effect = OSError("lost access")
            with self.assertRaisesRegex(OSError, "lost access"):
                self.desk.look()
        self.dd.assert_not_called()

    def test_local_fallback_only_during_setup(self):
        self.desk.local = True
        with patch.object(win, "GraphicsCapture", side_effect=OSError("unsupported")):
            self.desk.look()
        self.assertEqual((self.desk.backend, self.desk.fallback), ("dxgi", "unsupported"))

    def test_graphics_capture_waits_for_changed_pixels(self):
        capture = object.__new__(win.GraphicsCapture)
        capture.handle, capture.size, capture.shared = 1, (32, 32), True
        capture.last = capture.pending = None
        updates = iter([None, 2, 2, 3, None])

        def read(handle, ptr, length, after, contact, x, y, timeout, waited):
            update = next(updates)
            if update is None:
                return 1
            ctypes.memset(ptr, update, length)
            return 0

        capture.read = read
        with self.assertRaisesRegex(OSError, "initial frame"):
            capture.grab()
        old = capture.grab()
        new = capture.grab(after=1)
        self.assertFalse(new.flags.writeable)
        self.assertTrue((new == 3).all())
        self.assertTrue((old == 2).all())
        self.assertIs(capture.grab(), new)

    def test_browser_paint_can_follow_an_unrelated_desktop_update(self):
        capture = object.__new__(win.GraphicsCapture)
        capture.handle, capture.size, capture.shared = 1, (32, 32), True
        capture.extent = (128, 96)
        capture.last = capture.pending = None
        # The physical tap at 96,48 maps to pixel 24,16. An unrelated
        # paint, a pressed-state tint and a small, high contrast software
        # cursor all precede the application's actual repaint.
        updates = iter([(0, 0), (1, 0), (1, 42), (1, 42, True), (2, 255), (3, 255), None, (4, 255)])

        def read(handle, ptr, length, after, contact, x, y, timeout, waited):
            update = next(updates)
            if update is None:
                return 1
            ctypes.memset(ptr, 0, length)
            ctypes.c_ubyte.from_address(ptr).value = update[0]
            frame = np.ctypeslib.as_array((ctypes.c_ubyte * length).from_address(ptr)).reshape(32, 32, 3)
            frame[12:21, 20:29, 0] = update[1]
            if len(update) == 3:
                frame[16:21, 24:29] = 255
            return 0

        capture.read = read
        original = capture.grab()
        moved = capture.grab(1, (1, 96, 48))
        self.assertEqual(moved[0, 0, 0], 2)
        self.assertEqual(moved[16, 24, 0], 255)
        self.assertEqual(original[16, 24, 0], 0)
        # A dialog may open elsewhere. Keep it when there is no later paint.
        dialog = capture.grab(2, (2, 96, 48))
        self.assertEqual(dialog[0, 0, 0], 3)
        self.assertFalse(dialog.flags.writeable)
        self.assertEqual(capture.grab(3)[0, 0, 0], 4)

    def test_client_filter_follows_capture_to_gdi_and_closes_once(self):
        self.desk.panel = 123
        self.dd.return_value.grab.side_effect = OSError("display not supported")
        self.gdi.return_value.grab.return_value = np.zeros((736, 1280, 3), np.uint8)
        with patch.object(win, "WindowFilter") as create:
            self.desk.look()
            self.desk.look()
            create.assert_called_once_with(123, self.desk.box)
            self.dd.assert_called_once_with(self.desk.box, self.desk.size, create.return_value)
            self.dd.return_value.close.assert_called_once()
            self.gdi.return_value.grab.assert_called_with(self.desk.box, create.return_value)
            self.desk.close()
            self.desk.close()
            create.return_value.close.assert_called_once()

    def test_client_never_sends_an_unfiltered_frame_when_filter_fails(self):
        self.desk.panel = 123
        with patch.object(win, "WindowFilter", side_effect=OSError("filter unavailable")):
            with self.assertRaisesRegex(OSError, "filter unavailable"):
                self.desk.look()
        self.dd.assert_not_called()
        self.gdi.assert_not_called()

    def test_permission_and_access_loss_abort_the_task(self):
        self.dd.side_effect = PermissionError("denied")
        with self.assertRaises(PermissionError):
            self.desk.look()
        self.dd.side_effect = None
        self.dd.return_value.grab.side_effect = [object(), OSError("lost access")]
        self.desk.look()
        with self.assertRaisesRegex(OSError, "lost access"):
            self.desk.look()
        self.gdi.assert_not_called()

    def test_unchanged_and_post_action_frames(self):
        capture = object.__new__(self.dd_original)
        capture.size = 32, 32
        capture.handle = 1
        capture.last = None
        updates = iter([2, None, None, 2, 3])
        def read(handle, ptr, size):
            value = next(updates)
            if value is None:
                return 1
            ctypes.memset(ptr, value, size)
            return 0
        capture.read = read
        first = capture.grab()
        self.assertIs(capture.grab(), first)
        self.assertFalse(first.flags.writeable)
        with patch.object(win.time, "sleep", return_value=None), patch.object(win.time, "perf_counter", return_value=1):
            self.assertTrue((capture.grab(after_action=True) == 3).all())
        self.assertTrue((first == 2).all())


@unittest.skipUnless(sys.platform == "win32" and os.getenv("LIVE_TEST_PANEL") == "1",
                     "requires the visible Live bar on an unlocked Windows desktop")
class VisiblePanelTests(unittest.TestCase):
    def test_only_model_capture_excludes_the_bar(self):
        import win32gui

        win.physical_pixels()
        panel = win32gui.FindWindow(None, "FlashCUA Live")
        self.assertTrue(panel and win32gui.IsWindowVisible(panel), "Open FlashCUA first")
        affinity = win.api("GetWindowDisplayAffinity", win.W.BOOL, win.W.HWND, ctypes.POINTER(win.W.DWORD))
        value = win.W.DWORD()
        self.assertTrue(affinity(panel, ctypes.byref(value)))
        self.assertEqual(value.value, 0, "the panel must remain visible to other captures")
        # Read just the bar's rectangle. No input, files, network, or server.
        box = win.window_box(panel)
        size = (256, 64)
        with contextlib.ExitStack() as cleanup:
            exclude = win.WindowFilter(panel, box)
            cleanup.callback(exclude.close)
            gdi = win.ScaledCapture(size)
            cleanup.callback(gdi.close)
            # Arm duplication before starting each WGC session. On a static
            # desktop DXGI may have no initial presentation until WGC starts.
            # Read both backends independently without moving the mouse.
            with contextlib.closing(win.DirectCapture(box, size)) as dxgi:
                with contextlib.closing(win.GraphicsCapture(box, size, None, True)) as wgc:
                    raw = {"wgc": wgc.grab(), "dxgi": dxgi.grab()}
            with contextlib.closing(win.CaptureDevice(box, size, panel)) as device:
                device.warm()
                spare = device.spare
                self.assertFalse(spare.any(), "warm-up should only read back black pixels")
                with contextlib.closing(win.DirectCapture(box, size, exclude)) as dxgi:
                    with contextlib.closing(win.GraphicsCapture(box, size, panel, True, device)) as wgc:
                        filtered = {"wgc": wgc.grab(), "dxgi": dxgi.grab()}
                        self.assertIs(filtered["wgc"], spare)
            raw["gdi"] = np.array(gdi.grab(box))
            filtered["gdi"] = np.array(gdi.grab(box, exclude))
            for backend, before in raw.items():
                with self.subTest(backend=backend):
                    after = filtered[backend]
                    self.assertGreater(np.mean(np.abs(before.astype(int) - after) > 10), .05)
                    self.assertEqual(win.window_box(panel), box)
                    self.assertTrue(win32gui.IsWindowVisible(panel))


@unittest.skipUnless(sys.platform == "win32" and os.getenv("LIVE_TEST_MARKS") == "1",
                     "requires an unlocked desktop with FlashCUA closed")
class VisibleMarkTests(unittest.TestCase):
    def test_first_and_later_marks_are_excluded_from_an_open_session(self):
        import win32gui

        win.physical_pixels()
        self.assertFalse(win32gui.FindWindow(None, "FlashCUA Live"), "Quit FlashCUA first")
        desk = win.Desk()
        self.addCleanup(desk.close)
        exe = Path(cli.library()).resolve().with_name("LivePanel.exe")
        with subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              encoding="utf8", creationflags=subprocess.CREATE_NO_WINDOW) as bar:
            def send(**data):
                print(json.dumps(data), file=bar.stdin, flush=True)

            panel = json.loads(bar.stdout.readline())["hwnd"]
            send(kind="ready")
            # A small, plain patch of desktop. Count orange pixels in memory
            # with and without exclusion. Never send actual pen or mouse input.
            x, y = .22, .42
            box = desk.left + round(x * desk.W) - 96, desk.top + round(y * desk.H) - 96, 192, 192

            def orange(capture):
                a = capture.grab()
                return np.count_nonzero((a[:, :, 0] >= 230) & (a[:, :, 1] < 105) & (a[:, :, 2] < 50))

            with contextlib.closing(win.GraphicsCapture(box, (192, 192), panel, True)) as filtered, \
                    contextlib.closing(win.GraphicsCapture(box, (192, 192), None, True)) as raw:
                self.assertLess(orange(raw), 50, "Use a plain background")
                self.assertLess(orange(filtered), 50)
                for kind in ("point", "clear", "click", "clear"):
                    send(kind="draw", name=kind, box=desk.box, points=[x, y], text="")
                    deadline = time.monotonic() + 1
                    expect = kind != "clear"
                    while (orange(raw) > 100) != expect:
                        self.assertLess(time.monotonic(), deadline, f"missing {kind} on desktop")
                        time.sleep(.01)
                    # Give both capture sessions time to receive the same paint.
                    time.sleep(.06)
                    self.assertLess(orange(filtered), 50, f"{kind} visible to the model")
            bar.stdin.close()
            self.assertEqual(bar.wait(5), 0)


@unittest.skipUnless(sys.platform == "win32", "Win32 job objects")
class LauncherTests(unittest.TestCase):
    def test_only_automatic_local_budget_defers_trimming(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, LIVE_OPTIONS="{}"):
            self.assertTrue(windows.settings(Path(tmp), local=True)["batch_trim"])
            self.assertNotIn("batch_trim", windows.settings(Path(tmp)))
            os.environ["LIVE_OPTIONS"] = '{"full":12000}'
            options = windows.settings(Path(tmp), local=True)
            self.assertFalse(options["batch_trim"])
            self.assertEqual(options["full"], 12000)

    def test_mtp_drafting_and_fixed_width_override(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, NINFER_VISION_RESIDENCY="resident"), \
                patch.object(windows, "service") as launch, patch.object(windows, "until_ready"), \
                patch.object(windows.compiler, "WORK", Path(tmp)), \
                patch.object(windows.compiler, "EXE", Path(tmp) / "server.exe"):
            for name in ("server.exe", windows.compiler.MODEL, windows.compiler.TABLE):
                (Path(tmp) / name).touch()
            os.environ.pop("NINFER_DRAFT_TOKENS", None)
            os.environ.pop("NINFER_DRAFT_MIN_P", None)
            for n, p in (("5", "0.75"), ("3", "0")):
                with windows.inference(Path(tmp)):
                    args = launch.call_args.args[1]
                    for flag, value in (("--spec", "mtp"), ("--draft-tokens", n), ("--draft-min-p", p)):
                        self.assertEqual(args[args.index(flag) + 1], value)
                    self.assertIn("--structured-output", args)
                    self.assertIn("--vision", args)
                os.environ.update(NINFER_DRAFT_TOKENS="3", NINFER_DRAFT_MIN_P="0")

    def test_vision_uses_available_vram_and_explicit_override(self):
        with patch.dict(os.environ, NINFER_VISION_RESIDENCY="", CUDA_VISIBLE_DEVICES="2,3",
                        NINFER_FLASHCUA_COMPACT="1"), \
                patch.object(windows.subprocess, "check_output") as query:
            query.return_value = b"22208\r\n"
            self.assertEqual(windows.vision_residency(), "resident")
            self.assertIn("--id=2", query.call_args.args[0])
            with patch.dict(os.environ, NINFER_FLASHCUA_COMPACT="0"):
                query.return_value = b"22271\r\n"
                self.assertEqual(windows.vision_residency(), "overlay")
                query.return_value = b"22272\r\n"
                self.assertEqual(windows.vision_residency(), "resident")
            query.return_value = b"22207\r\n"
            self.assertEqual(windows.vision_residency(), "overlay")
            query.side_effect = FileNotFoundError
            self.assertEqual(windows.vision_residency(), "overlay")
            os.environ["NINFER_VISION_RESIDENCY"] = "resident"
            self.assertEqual(windows.vision_residency(), "resident")
            os.environ["NINFER_VISION_RESIDENCY"] = "invalid"
            with self.assertRaises(ValueError):
                windows.vision_residency()

    def test_duplicate_start_does_not_try_to_load_another_model(self):
        with socket.socket() as existing:
            existing.bind(("127.0.0.1", 0))
            existing.listen()
            port = str(existing.getsockname()[1])
            with patch.dict(os.environ, NINFER_PORT=port):
                with self.assertRaisesRegex(RuntimeError, "change NINFER_PORT"):
                    windows.check_ports("app")
        with patch.dict(os.environ, NINFER_PORT=port, LIVE_PORT=port):
            with self.assertRaisesRegex(ValueError, "must be different"):
                windows.check_ports("local")
            windows.check_ports("serve")
            windows.check_ports("benchmark")

    def test_service_owns_descendants_and_reports_exit(self):
        import win32api
        import win32event
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "test.log"
            with windows.service("test", [sys.executable, "-c",
                    "import os,time; print(os.getpid(), flush=True); time.sleep(20)"], log) as check:
                windows.until_ready(check, lambda: log.stat().st_size > 0, "test", timeout=5)
                handle = win32api.OpenProcess(0x00100000, False, int(log.read_text().strip()))
                self.addCleanup(handle.Close)
            self.assertEqual(win32event.WaitForSingleObject(handle, 2000), win32event.WAIT_OBJECT_0)
            with windows.service("failure", [sys.executable, "-c", "raise SystemExit(7)"], log) as check:
                with self.assertRaisesRegex(RuntimeError, "exited with code 7"):
                    windows.until_ready(check, lambda: False, "test", timeout=5)
