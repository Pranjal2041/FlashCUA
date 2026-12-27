"""Windows desktop adapter tests. SendInput is replaced throughout this suite.
For the real UI, transport, stop key and input use python live/windows.py test.
"""
import ctypes
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

if sys.platform == "win32":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live"))
    import win32desk as win
    import windows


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


@unittest.skipUnless(sys.platform == "win32", "Win32 job objects")
class LauncherTests(unittest.TestCase):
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
