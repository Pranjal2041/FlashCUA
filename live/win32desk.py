"""Windows 10/11 desktop for Live. All coordinates here are physical pixels."""
import contextlib
import ctypes as C
from ctypes import wintypes as W
import os
from pathlib import Path
import secrets
import struct
import threading
import time

import numpy as np
from PIL import Image

from desk import Actions, Cancelled, Screen
from ril import character

user = C.WinDLL("user32", use_last_error=True)
gdi = C.WinDLL("gdi32", use_last_error=True)


def api(name, result, *args, dll=user):
    f = getattr(dll, name)
    f.argtypes, f.restype = args, result
    return f


# Win32 INPUT contains a union. In particular the keyboard variant alone is too
# small on x64, and ULONG_PTR must never be truncated to a Windows long.
class Mouse(C.Structure):
    _fields_ = [("dx", W.LONG), ("dy", W.LONG), ("data", W.DWORD), ("flags", W.DWORD),
                ("time", W.DWORD), ("extra", C.c_size_t)]


class Keyboard(C.Structure):
    _fields_ = [("vk", W.WORD), ("scan", W.WORD), ("flags", W.DWORD),
                ("time", W.DWORD), ("extra", C.c_size_t)]


class Event(C.Union):
    _fields_ = [("mouse", Mouse), ("key", Keyboard)]


class Input(C.Structure):
    _anonymous_ = ("event",)
    _fields_ = [("kind", W.DWORD), ("event", Event)]


send_input = api("SendInput", W.UINT, W.UINT, C.POINTER(Input), C.c_int)
cursor_pos = api("GetCursorPos", W.BOOL, C.POINTER(W.POINT))
metrics = api("GetSystemMetrics", C.c_int, C.c_int)
foreground = api("GetForegroundWindow", W.HWND)
key_state = api("GetAsyncKeyState", C.c_short, C.c_int)
window_at = api("WindowFromPoint", W.HWND, W.POINT)
ancestor = api("GetAncestor", W.HWND, W.HWND, W.UINT)
client_rect = api("GetClientRect", W.BOOL, W.HWND, C.POINTER(W.RECT))
to_screen = api("ClientToScreen", W.BOOL, W.HWND, C.POINTER(W.POINT))
window_thread = api("GetWindowThreadProcessId", W.DWORD, W.HWND, C.POINTER(W.DWORD))
layout = api("GetKeyboardLayout", W.HANDLE, W.DWORD)
scan = api("VkKeyScanExW", C.c_short, W.WCHAR, W.HANDLE)
set_dpi = api("SetThreadDpiAwarenessContext", W.HANDLE, W.HANDLE)
STOP_KEY = "Esc"
MODEL_ESCAPE = secrets.randbits(32) or 1


def native():
    from cli import library
    return C.WinDLL(str(Path(library()).resolve().with_name("livecapture.dll")))


def physical_pixels():
    # A host process can already have a DPI mode. Set ours on each GUI/capture
    # and input thread, including ones created after Tk loaded.
    if not set_dpi(-4):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        raise C.WinError(C.get_last_error())


@contextlib.contextmanager
def stop_key(stop):
    """Consume the user's Escape during control, including while modifiers are held."""
    import win32event

    try:
        wait = api("wait_for_escape", C.c_long, W.HANDLE, W.HANDLE, C.c_size_t, dll=native())
    except (AttributeError, OSError) as error:
        raise RuntimeError("Missing Esc support. Run python live/windows.py setup again.") from error
    ready, closed = (win32event.CreateEvent(None, True, False, None) for _ in range(2))
    errors = []

    def listen():
        try:
            result = wait(int(ready), int(closed), MODEL_ESCAPE)
            if result < 0:
                raise C.WinError(result)
        except Exception as error:
            errors.append(error)
            if win32event.WaitForSingleObject(ready, 0) == win32event.WAIT_OBJECT_0:
                stop()  # do not continue a task if the stop control fails
        else:
            if result == 1:
                stop()
        finally:
            win32event.SetEvent(ready)

    thread = threading.Thread(target=listen, name="stop-key", daemon=True)
    thread.start()
    try:
        win32event.WaitForSingleObject(ready, win32event.INFINITE)
        if errors:
            raise RuntimeError(f"cannot reserve {STOP_KEY} to stop Live ({errors[0]})")
        yield
    finally:
        win32event.SetEvent(closed)
        thread.join()
        ready.Close()
        closed.Close()


def monitors():
    physical_pixels()
    import mss
    with mss.MSS() as capture:
        return capture.monitors[1:]


def window_box(hwnd):
    rect, origin = W.RECT(), W.POINT()
    if not client_rect(hwnd, C.byref(rect)) or not to_screen(hwnd, C.byref(origin)):
        raise C.WinError(C.get_last_error())
    return origin.x, origin.y, rect.right, rect.bottom


def virtual_screen():
    return tuple(metrics(i) for i in (76, 77, 78, 79))  # SM_X/Y/CX/CYVIRTUALSCREEN


class WindowFilter:
    """Exclude Live only from the frames sent to the model, on the capture thread."""

    def __init__(self, panel, box):
        dll = native()
        handle = C.c_void_p
        create = api("filter_open", C.c_long, W.HWND, *([C.c_int] * 4), C.POINTER(handle), dll=dll)
        self.gdi = api("filter_gdi", C.c_long, handle, W.HDC, C.c_int, C.c_int, dll=dll)
        self.free = api("filter_close", None, handle, dll=dll)
        self.handle = handle()
        self.check(create(panel, *box, C.byref(self.handle)))

    @staticmethod
    def check(hr):
        if hr < 0:
            raise OSError(f"Could not capture beneath Live (HRESULT 0x{hr & 0xffffffff:08x})")

    def close(self):
        if self.handle:
            self.free(self.handle)
            self.handle = None


class DirectCapture:
    """DXGI Desktop Duplication. The DLL returns packed, downsampled RGB."""

    def __init__(self, box, size, window_filter=None):
        dll = native()
        handle = C.c_void_p
        create = api("capture_open", C.c_long, C.c_int, C.c_int, *([W.UINT] * 4), C.POINTER(handle), dll=dll)
        if window_filter:
            read = api("capture_read_filtered", C.c_long, handle, C.c_void_p, C.c_size_t, handle, dll=dll)
            self.read = lambda *args: read(*args, window_filter.handle)
        else:
            self.read = api("capture_read", C.c_long, handle, C.c_void_p, C.c_size_t, dll=dll)
        self.free = api("capture_close", None, handle, dll=dll)
        self.size = size
        self.last = None
        self.handle = handle()
        self.check(create(*box, *size, C.byref(self.handle)))

    @staticmethod
    def check(hr):
        if hr < 0:
            if hr & 0xffffffff == 0x80070005:  # E_ACCESSDENIED
                raise PermissionError("Windows denied access to the desktop")
            raise OSError(f"DirectX display capture failed (HRESULT 0x{hr & 0xffffffff:08x})")

    def grab(self, after_action=False):
        # The compositor can still be presenting the result of a click when
        # the settle interval expires. Give it two more refreshes on a 60 Hz
        # screen. An action need not change the screen, so the wait is bounded.
        previous = self.last
        deadline = time.perf_counter() + .035
        while True:
            pixels = self._read()
            if not after_action or previous is None or time.perf_counter() >= deadline:
                return pixels
            if pixels is not previous and not np.array_equal(pixels, previous):
                return pixels
            time.sleep(.002)

    def _read(self):
        w, h = self.size
        pixels = np.empty((h, w, 3), dtype=np.uint8)
        hr = self.read(self.handle, pixels.ctypes.data, pixels.nbytes)
        self.check(hr)
        if hr == 1 and self.last is not None:  # S_FALSE, no desktop update
            return self.last
        if hr:
            raise OSError("DirectX did not supply an initial frame")
        # Frames can outlive the next capture (delta encoding and recording).
        pixels.setflags(write=False)
        self.last = pixels
        return pixels

    def close(self):
        if self.handle:
            self.free(self.handle)
            self.handle = None
            self.last = None


class ScaledCapture:
    """Scale on the way from the Windows desktop into a reusable top-down DIB.

    Only the 1280x736 BGRX buffer crosses into Python, even on a 4K monitor.
    Release every GDI object on its creating thread, in reverse selection order.
    """
    get_dc = api("GetDC", W.HDC, W.HWND)
    release = api("ReleaseDC", C.c_int, W.HWND, W.HDC)
    create_dc = api("CreateCompatibleDC", W.HDC, W.HDC, dll=gdi)
    delete_dc = api("DeleteDC", W.BOOL, W.HDC, dll=gdi)
    create_dib = api("CreateDIBSection", W.HANDLE, W.HDC, C.c_void_p, W.UINT,
                     C.POINTER(C.c_void_p), W.HANDLE, W.DWORD, dll=gdi)
    select = api("SelectObject", W.HANDLE, W.HDC, W.HANDLE, dll=gdi)
    delete_object = api("DeleteObject", W.BOOL, W.HANDLE, dll=gdi)
    mode = api("SetStretchBltMode", C.c_int, W.HDC, C.c_int, dll=gdi)
    origin = api("SetBrushOrgEx", W.BOOL, W.HDC, C.c_int, C.c_int, C.c_void_p, dll=gdi)
    stretch = api("StretchBlt", W.BOOL, W.HDC, *([C.c_int] * 4), W.HDC, *([C.c_int] * 4), W.DWORD, dll=gdi)
    flush = api("GdiFlush", W.BOOL, dll=gdi)

    @staticmethod
    def check(result):
        if not result:
            raise C.WinError(C.get_last_error())
        return result

    def __init__(self, size):
        w, h = self.size = size
        header = struct.pack("<IiiHHIIiiII", 40, w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        ptr = C.c_void_p()
        with contextlib.ExitStack() as cleanup:
            self.screen = self.check(self.get_dc(None))
            cleanup.callback(self.release, None, self.screen)
            self.dest = self.check(self.create_dc(self.screen))
            cleanup.callback(self.delete_dc, self.dest)
            bitmap = self.check(self.create_dib(self.screen, header, 0, C.byref(ptr), None, 0))
            cleanup.callback(self.delete_object, bitmap)
            previous = self.check(self.select(self.dest, bitmap))
            cleanup.callback(self.select, self.dest, previous)
            self.check(self.mode(self.dest, 4))  # HALFTONE
            self.check(self.origin(self.dest, 0, 0, None))
            self.pixels = (C.c_ubyte * (4 * w * h)).from_address(ptr.value)
            self.close = cleanup.pop_all().close

    def grab(self, box, window_filter=None):
        self.check(self.stretch(self.dest, 0, 0, *self.size, self.screen, *box, 0x40CC0020))  # SRCCOPY | CAPTUREBLT
        if window_filter:
            window_filter.check(window_filter.gdi(window_filter.handle, self.dest, *self.size))
        self.check(self.flush())
        return Image.frombuffer("RGB", self.size, self.pixels, "raw", "BGRX", 0, 1)


class Desk(Screen):
    """Capture one monitor, or a fixed foreground client area for desktop tests."""

    def __init__(self, display=None, size=(1280, 736), *, window=None):
        physical_pixels()
        self.size = tuple(size)
        if len(size) != 2 or any(n <= 0 or n % 32 for n in size):
            raise ValueError("the picture's sides must be positive multiples of 32")
        self.window = window
        self.panel = self.window_filter = None
        self.virtual = virtual_screen()
        self.capture = None
        self.scaled = None
        self.direct = None
        self.backend = os.getenv("LIVE_CAPTURE", "auto").lower()
        if self.backend not in ("auto", "dxgi", "gdi"):
            raise ValueError("LIVE_CAPTURE must be auto, dxgi or gdi")
        self.fallback = None
        if window:
            self.box = window_box(window)
            self.name = f"window {window}"
        else:
            screens = monitors()
            primary = next((i for i, m in enumerate(screens, 1) if m.get("is_primary")), 1)
            index = primary if display in (None, "primary") else int(display)
            if not 1 <= index <= len(screens):
                raise ValueError(f"choose a monitor from 1 to {len(screens)}")
            m = screens[index - 1]
            self.box = m["left"], m["top"], m["width"], m["height"]
            self.name = f"monitor {index}"
        self.left, self.top, self.W, self.H = self.box
        if min(self.W, self.H) <= 0:
            raise RuntimeError("no visible desktop")
        self.check()

    def check(self):
        physical_pixels()  # the panel's capture worker can differ from the constructor thread
        if self.virtual != virtual_screen():
            raise RuntimeError("display configuration changed")
        if self.window and (foreground() != self.window or window_box(self.window) != self.box):
            raise RuntimeError("test window moved or lost focus")

    def grab(self):
        self.check()
        if self.capture is None:
            import mss
            self.capture = mss.MSS()
        s = self.capture.grab(dict(left=self.left, top=self.top, width=self.W, height=self.H))
        self.check()
        return Image.frombuffer("RGB", s.size, s.raw, "raw", "BGRX", 0, 1)

    def look_after_action(self):
        return self.look(after_action=True)

    def look(self, after_action=False):
        self.check()
        if self.panel and self.window_filter is None:
            self.window_filter = WindowFilter(self.panel, self.box)
        if self.backend != "gdi":
            try:
                if self.direct is None:
                    self.direct = DirectCapture(self.box, self.size, self.window_filter)
                taken = time.perf_counter()
                pixels = self.direct.grab(after_action)
                self.backend = "dxgi"
                self.check()
                return pixels, taken
            except OSError as error:
                # Fall back during setup only. If we lose a live desktop or
                # permission, stop the run rather than using stale pixels.
                if self.backend == "dxgi" or isinstance(error, PermissionError):
                    raise
                if self.direct is not None:
                    self.direct.close()
                    self.direct = None
                self.fallback = str(error)
                self.backend = "gdi"
        if self.size == (self.W, self.H) and not self.panel:
            return super().look()
        if self.scaled is None:
            self.scaled = ScaledCapture(self.size)
        taken = time.perf_counter()
        pixels = np.asarray(self.scaled.grab(self.box, self.window_filter))
        self.check()
        return pixels, taken

    def pause(self):
        if self.direct is not None:
            self.direct.close()
            self.direct = None

    def close(self):
        self.pause()
        if self.scaled is not None:
            self.scaled.close()
            self.scaled = None
        if self.window_filter is not None:
            self.window_filter.close()
            self.window_filter = None
        if self.capture is not None:
            self.capture.close()
            self.capture = None

    def pointer(self):
        p = W.POINT()
        if not cursor_pos(C.byref(p)):
            raise C.WinError(C.get_last_error())
        x, y = p.x - self.left, p.y - self.top
        return (x, y) if 0 <= x < self.W and 0 <= y < self.H else None

    def check_pointer(self):
        p = self.pointer()
        if p is None:
            raise RuntimeError("pointer is outside the selected screen")
        if self.window:
            hit = window_at(W.POINT(self.left + p[0], self.top + p[1]))
            if ancestor(hit, 2) != self.window:  # GA_ROOT
                raise RuntimeError("another window covers the test target")


VK = {
    "backspace": 8, "tab": 9, "return": 13, "enter": 13, "kp_enter": 0x10D,
    "esc": 27, "escape": 27, "space": 32, "pageup": 33, "page_up": 33,
    "pagedown": 34, "page_down": 34, "end": 35, "home": 36, "left": 37,
    "up": 38, "right": 39, "down": 40, "insert": 45, "delete": 46, "forwarddelete": 46,
    **{f"f{i}": 111 + i for i in range(1, 20)},
}
MOD = {"shift": 16, "ctrl": 17, "alt": 18, "super": 91}
BUTTON = {1: (2, 4), 2: (32, 64), 3: (8, 16)}  # left, middle, right down/up flags


def send(*events):
    batch = (Input * len(events))(*events)
    C.set_last_error(0)
    if send_input(len(batch), batch, C.sizeof(Input)) != len(batch):
        raise RuntimeError(f"SendInput failed (Windows error {C.get_last_error()}). "
                           "Check the desktop is unlocked and the target app is not elevated.")


def absolute(pixel, origin, extent):
    # Aim at the center of the pixel, including on monitors left of the primary.
    return min(65535, max(0, ((pixel - origin) * 65536 + 32768) // extent))


class Hands(Actions):
    def __init__(self, desk, cmd="ctrl", typing_ms=1.0, *, draw=None):
        self.down = []  # actual presses, including transient chords and drag buttons
        self.draw = draw
        super().__init__(desk, cmd, typing_ms)

    def _guard(self):
        if self.active.is_set():
            raise Cancelled
        self.desk.check()

    def _gap(self, ms):
        # Event.wait rounds a 1 ms keystroke interval to a Windows clock tick
        # (~16 ms). Python 3.11+ sleep uses a high-resolution waitable timer.
        if 0 < ms <= 10:
            if not self.active.is_set():
                time.sleep(ms / 1000)
            if self.active.is_set():
                raise Cancelled
        else:
            super()._gap(ms)

    def _modifier(self, key):
        if key.lower() in ("win", "super", "super_l", "meta"):
            return "super"
        m = super()._modifier(key)
        return self.cmd if m == "cmd" else m

    def _mod_code(self, m):
        if m not in MOD:
            raise ValueError(f"unsupported modifier {m}")
        return MOD[m]

    def _key_sym(self, name):
        return name

    def _code(self, name):
        if name.lower() in VK:
            return VK[name.lower()], False
        ch = character(name)
        if ch and ord(ch) < 65536:
            value = scan(ch, layout(window_thread(foreground(), None)))
            if value != -1 and value >> 8 in (0, 1):
                return value & 255, bool(value & 256)
        raise ValueError(f"cannot press {name!r} in the active keyboard layout. Use type! for text")

    def _press_input(self, identity, event, down):
        if down:
            self._guard()
        send(event)
        if down and identity not in self.down:
            self.down.append(identity)
        elif not down and identity in self.down:
            self.down.remove(identity)

    def _key(self, code, down):
        # Dedicated navigation keys, Win and keypad Enter are extended keys.
        extended = 33 <= code <= 40 or code in (45, 46, 91, 0x10D)
        flags = int(extended) | (0 if down else 2)
        tag = MODEL_ESCAPE if code == 27 else 0
        self._press_input(("key", code), Input(kind=1, key=Keyboard(code & 255, 0, flags, 0, tag)), down)

    def _move(self, p):
        self._guard()
        self.at = round(p[0]), round(p[1])
        x, y, w, h = self.desk.virtual
        dx = absolute(self.desk.left + self.at[0], x, w)
        dy = absolute(self.desk.top + self.at[1], y, h)
        send(Input(mouse=Mouse(dx, dy, 0, 0xC001)))  # ABSOLUTE | VIRTUALDESK | MOVE

    def _button(self, button, down):
        if down:
            self._guard()
            self.desk.check_pointer()
        if button in (4, 5):
            if down:
                send(Input(mouse=Mouse(0, 0, 120 if button == 4 else -120, 0x0800)))
            return
        flag = BUTTON[button][0 if down else 1]
        self._press_input(("button", button), Input(mouse=Mouse(0, 0, 0, flag)), down)

    def type(self, text):
        for ch in text:
            self._guard()
            if ch in "\r\n\t":
                self._tap("tab" if ch == "\t" else "enter")
            else:
                # VK_PACKET sends UTF-16 independently of the keyboard layout
                # without touching the clipboard. Send surrogate pairs together.
                events = [Input(kind=1, key=Keyboard(0, unit, flags))
                          for unit in memoryview(ch.encode("utf-16-le")).cast("H")
                          for flags in (4, 6)]  # UNICODE, UNICODE | KEYUP
                send(*events)
            if self.typing:
                self._gap(self.typing * 1e3)

    def _let_go(self):
        failure = None
        for kind, value in reversed(self.down.copy()):
            try:
                (self._key if kind == "key" else self._button)(value, False)
            except RuntimeError as error:
                failure = error
        self.held_keys.clear()
        self.held_mods.clear()
        self.mouse_held = False
        if failure:
            raise failure

    def perform(self, step):
        physical_pixels()  # in the worker, with error reporting and cleanup
        if self.draw and step[0] == "event" and step[1] in ("point", "mark", "arrow", "note", "clear"):
            self.draw(step, self.units)
        else:
            super().perform(step)
