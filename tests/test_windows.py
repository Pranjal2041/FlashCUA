"""Windows desktop adapter tests. SendInput is replaced throughout this suite.
For the real UI, transport, stop key and input use python live/windows.py test.
"""
import ctypes
import contextlib
import os
import queue
import socket
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if sys.platform == "win32":
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live"))
    import cli
    import demo
    import panel
    import win32desk as win
    import windows
    import wire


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


@unittest.skipUnless(sys.platform == "win32", "Windows Live client")
class PanelTests(unittest.TestCase):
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

    def test_follow_up_keeps_session_and_idle_ignores_input(self):
        events = queue.SimpleQueue()
        desk = Monitor()
        desk.size = 1280, 736
        with tempfile.TemporaryDirectory() as tmp, patch.object(win, "send") as send:
            hands = win.Hands(desk)
            run = panel.Conversation(SimpleNamespace(timeout=20, frames="none"),
                                     "first", Path(tmp), desk, hands, events)
            try:
                for i, word in enumerate(["first", "second"], 1):
                    self.assertTrue(run.say(word, i))
                    self.assertEqual(run.requests(i), [word])
                    run.completed("answer", "stale", frame=i - 1)
                    self.assertTrue(run.capturing())
                    run.completed("answer", word)
                    self.assertFalse(run.active.is_set())
                    self.assertFalse(run.over.is_set())
                    self.assertEqual(events.get_nowait(), ("result", (run, i, "answer", word)))
                    run.schedule(("text", "late"), lambda _: self.fail("late input"))
                    drain = threading.Event()
                    hands.run(("event", "noop", [], []), lambda _: drain.set())
                    self.assertTrue(drain.wait(2))
                send.assert_not_called()
                run.finish("interrupted")
                self.assertFalse(run.say("late", 3))
            finally:
                run.close()
                hands.close()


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
            for backend in ("dxgi", "gdi"):
                with self.subTest(backend=backend):
                    if backend == "dxgi":
                        with contextlib.closing(win.DirectCapture(box, size)) as raw:
                            before = raw.grab()
                        with contextlib.closing(win.DirectCapture(box, size, exclude)) as filtered:
                            after = filtered.grab()
                    else:
                        before = np.array(gdi.grab(box))
                        after = np.array(gdi.grab(box, exclude))
                    self.assertGreater(np.mean(np.abs(before.astype(int) - after) > 10), .05)
                    self.assertEqual(win.window_box(panel), box)
                    self.assertTrue(win32gui.IsWindowVisible(panel))


@unittest.skipUnless(sys.platform == "win32", "Win32 job objects")
class LauncherTests(unittest.TestCase):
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
