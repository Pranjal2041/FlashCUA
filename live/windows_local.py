"""Run Live alongside the Windows client. Only NInfer needs a separate process."""

import asyncio
import concurrent.futures
import contextlib
import copy
import dataclasses
import json
import queue
import threading
import time

import aiohttp

import server
import session
import wire
from backends import ninfer


class Link:
    """Two ordered queues. Images never pass through a network decoder."""
    def __init__(self, incoming, outgoing):
        self.incoming, self.outgoing = incoming, outgoing
        self.view = 0

    @classmethod
    def pair(cls):
        up, down = queue.SimpleQueue(), queue.SimpleQueue()
        return cls(down, up), cls(up, down)

    def send(self, kind, data):
        self.outgoing.put((kind, data))

    def send_frame(self, n, taken, acted, pixels, changed, x, y):
        h, w, channels = pixels.shape
        if channels != 3 or pixels.itemsize != 1 or not pixels.flags.c_contiguous:
            raise ValueError("Live requires contiguous RGB pixels")
        self.view += int(changed)
        pointer = None if x == wire.OFF else (x, y)
        raw = memoryview(pixels).cast("B").toreadonly()
        self.send(wire.FRAME, session.Frame(n, taken, w, h, acted, "", (), 0, self.view, pointer, raw=raw))

    def recv(self, ms):
        try:
            message = self.incoming.get(timeout=ms / 1000)
        except queue.Empty:
            return None
        if message is None:
            raise ConnectionError("Local Live session closed")
        return message

    def close(self):
        self.outgoing.put(None)
        self.incoming.put(None)

    def waiting(self):
        return 0

    def rtt(self):
        return 0


class LocalSession(ninfer.Session):
    def _control(self, t, m):
        options = m.get("options", {})
        if "full" in options and "batch_trim" not in options:
            self.o["batch_trim"] = False
        super()._control(t, m)

    def _settings(self):
        super()._settings()
        self.trim_at = None

    def _compact_history(self):
        c = self.ctx
        # Trimming just before a resize would replay up to seven full images,
        # then immediately replace them with thumbnails. Keep the old prefix
        # live until the batch fills, within the engine's reserved headroom.
        if (self.o.get("batch_trim") and not self.shots and 0 < len(c.turns) - c.full_from < self.full_keep
                and c.turns[-1].small is not None):
            # The length estimate can miss a long instruction. Check the
            # server's actual count as well before deferring a trim.
            used = max((a.prompt_tokens + a.answer_tokens for a in c.turns[-1].reply
                        if isinstance(a, ninfer.Answer)), default=0)
            if used <= self.history_room and self.full < c.length() <= self.history_room:
                if self.trim_at is None:
                    self.trim_at = len(c.turns)
                return
        if self.trim_at is not None:
            # Apply the original trim to exactly the turns that triggered it.
            # New instructions and turns join the scheduled resize below.
            extra = c.turns[self.trim_at:]
            del c.turns[self.trim_at:]
            self.trim_at = None
            try:
                super()._compact_history()
            finally:
                c.turns.extend(extra)
        super()._compact_history()

    def _pixels(self, t, frame):
        frame.at = t
        frame.ident = f"{self.name}-{frame.n}"
        self.loop.call_soon_threadsafe(self._frame, frame, frame.raw)

    def _shrink(self, f, item):
        # Materialize the exact same history thumbnail in its final section
        # while the current action runs, instead of copying a batch on demand.
        from PIL import Image
        from win32desk import ScreenMap
        w, h = self.small
        image = Image.frombytes("RGB", (f.w, f.h), f.raw)
        thumb = image.resize((w, h), Image.Resampling.BILINEAR, reducing_gap=2.0)
        pixels = ScreenMap.allocate(w, h)
        memoryview(pixels).cast("B")[:] = thumb.tobytes()
        pixels.setflags(write=False)
        raw = memoryview(pixels).cast("B")
        return dataclasses.replace(f, w=w, h=h, ident=f.ident + "-s", sent=False,
                                   raw=raw, item=self.frames.item(w, h, raw))

    async def turn(self, f):
        await super().turn(f)
        if trace := getattr(self.engine, "last_request", None):
            self.link.send(wire.LOG, wire.ctrl(ninfer=dict(trace, turn=self.n)))

    async def _prefetch(self):
        # Start the next required rebuild while the app draws the result.
        # Nothing is captured in the background between user requests.
        if (self.closed or self.stopped or self.resting or self.said or self.shots or self.fresh(self.latest)
                or not self.o.get("shrink_ahead", True)):
            return
        # Compaction can also remove entire turns. Plan on a private list so
        # an interrupt, option change or error cannot advance the live cut.
        plan = copy.copy(self)
        plan.ctx = c = copy.copy(self.ctx)
        c.turns = list(c.turns)
        plan._compact_history()
        if (len(c.turns), c.cut, c.full_from) == (len(self.ctx.turns), self.ctx.cut, self.ctx.full_from):
            # One resident-tower thumbnail normally fits in the time the
            # target app takes to paint. Leave the current KV sequence live.
            small = c.turns[-1].small if c.turns else None
            if (small and not small.sent and self.engine.can_preencode
                    and self.o.get("vision_ahead", True)):
                try:
                    trace = await self.engine.preencode(small)
                except (ninfer.NinferError, aiohttp.ClientError, ValueError, TimeoutError) as error:
                    self.log.append(dict(preencode_error=str(error), at=session.now()))
                    self.o["vision_ahead"] = False
                else:
                    self.link.send(wire.LOG, wire.ctrl(prefix=dict(trace, turn=self.n + 1)))
            return
        start = session.now()
        ids, shown, _ = c.prompt(len(c.turns), c.cut, tail=False)
        # Include the next screenshot's opening tokens. The full request
        # marks this exact boundary, so it can prefill the image and text
        # in a single pass without a separate four-token prompt step.
        ids.extend(c.open[not c.turns])
        try:
            async for _ in plan._request(ids, shown, 1):
                pass
        except (ninfer.NinferError, aiohttp.ClientError, TimeoutError) as error:
            # A failed optimization must never prevent the normal request.
            self.log.append(dict(prefetch_error=str(error), at=start))
            return
        self.log.append(dict(prepared=len(c.turns), cut=c.cut, at=start, ms=session.now() - start))
        if trace := getattr(self.engine, "last_request", None):
            self.link.send(wire.LOG, wire.ctrl(prefix=dict(trace, turn=self.n + 1)))


class Host:
    """Keep a single engine and serialize conversations, including cancellation."""
    def __init__(self, run, engine, options):
        self.loop = asyncio.get_running_loop()
        self.run, self.engine, self.options = run, engine, options
        self.lock = asyncio.Lock()
        self.closing = asyncio.Event()
        self.sessions = set()

    def __str__(self):
        return "local"

    def connect(self):
        client, service = Link.pair()
        self.loop.call_soon_threadsafe(self._start, service)
        return client

    def _start(self, service):
        if self.closing.is_set():
            service.close()
            return
        def finished(task):
            self.sessions.discard(task)
            service.close()  # also when cancelled before the coroutine starts

        task = self.loop.create_task(self._serve(service))
        self.sessions.add(task)
        task.add_done_callback(finished)

    async def wait_closed(self):
        await self.closing.wait()
        # Close streams before the HTTP client and the capture device.
        for task in self.sessions:
            task.cancel()
        await asyncio.gather(*self.sessions, return_exceptions=True)

    async def _serve(self, service):
        try:
            async with self.lock:
                live = LocalSession(self.engine, service, ninfer.Frames(self.engine), self.options)
                try:
                    await live.run()
                finally:
                    live.closed = True
                    if live.dumping:
                        await asyncio.gather(*live.dumping, return_exceptions=True)
                    path = self.run / f"session{time.time_ns()}.json"
                    path.write_text(json.dumps(live.log), encoding="utf-8")
        except Exception as error:
            service.send(wire.LOG, wire.ctrl(error=str(error)))


@contextlib.contextmanager
def start(run, options, machine, panel=None):
    """Warm the same session implementation used by the standalone server."""
    ready = concurrent.futures.Future()

    async def serve():
        from win32desk import CaptureDevice, Desk
        async with ninfer.client() as engine, contextlib.AsyncExitStack() as cleanup:
            sizes = [tuple(s) for s in options["sizes"]]
            host = Host(run, engine, options)
            primary = Desk(size=sizes[0])
            if primary.backend in ("auto", "wgc"):
                # Warm the display driver before Enter. StartCapture is only
                # called by the capture worker during an active request.
                try:
                    host.device = CaptureDevice(primary.box, primary.size, panel)
                    cleanup.callback(host.device.close)
                    host.device.warm()
                except OSError:
                    pass  # Desk will retry on the selected display and handle fallback.
            await ninfer.Session.warm(engine, ninfer.Frames(engine), sizes,
                                      dict(options, machine=machine, dump=False), server.Quiet(),
                                      match_options=True)
            ready.set_result(host)
            await host.wait_closed()

    def worker():
        try:
            asyncio.run(serve())
        except BaseException as error:
            if not ready.done():
                ready.set_exception(error)
            else:
                raise

    thread = threading.Thread(target=worker, name="Local Live")
    thread.start()
    host = ready.result()
    try:
        yield host
    finally:
        host.loop.call_soon_threadsafe(host.closing.set)
        thread.join()
