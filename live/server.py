"""The live server: our vLLM and the session loop in one process.   python server.py <run dir> <vllm serve arguments...>
It answers distance probes from the first second; the model is loaded once <run dir>/go exists; <run dir>/ready appears when sessions are taken."""
import asyncio
import ctypes  # noqa: F401
import importlib
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import wire

sys.dont_write_bytecode = True


def options(run):  # settings can change between sessions without a restart
    p = run / "options.json"
    return json.loads(p.read_text()) if p.exists() else {}


async def warm(engine, frames, session, sizes, opts=None):
    """A few turns on synthetic screens: compiles what is compiled on first use."""
    class Quiet:
        def send(self, *a): return 0
        def recv(self, ms): time.sleep(ms / 1e3)
        def rtt(self): return 0
        def waiting(self): return 0
    import numpy as np
    for w, h in sizes:
        if opts and opts.get("compact"):
            # Exercise the full image and thumbnail paths with real tool
            # tokens. There is no physical Mac to acknowledge warm-up actions.
            s = session.Session(engine, Quiet(), frames, {**opts, "sizes": [[w, h]], "dump": False})
            try:
                frames.template(w, h)
                times = []
                for i, (width, height) in enumerate([(w, h), s.small or (w, h), (w, h), (w, h)]):
                    raw = bytearray([32 * i]) * (width * height * 3)
                    f = session.Frame(i, 0, width, height, 0, f"{s.name}-{i}",
                                      frames.item(width, height, raw), session.now(), raw=raw)
                    if (width, height) == (w, h):
                        s.held = f, raw
                        s._see()
                    ids, at, _ = s.ctx.prompt(0, 0, f, stamp="No mouse or keyboard action yet.")
                    t = session.now()
                    async for _ in s._request(ids, at, 8): pass
                    times.append(round(session.now() - t, 1))
                print(f"warm-up {w}x{h}, 8-token requests (ms): {times}", flush=True)
            finally:
                s.closed = True
            continue
        frames.template(w, h); s = session.Session(engine, Quiet(), frames, {"max_tokens": 24, "sizes": [[w, h]]}); r = np.random.default_rng(0); s._say(0, 0, "Click the middle of the screen, then type a long greeting.")
        s.resting = False; base = np.ascontiguousarray(r.integers(0, 255, (-(-h // 32), -(-w // 32), 3), np.uint8).repeat(32, 0).repeat(32, 1)[:h, :w]); t = asyncio.create_task(s.run())
        for n in range(12):
            base[: 32 * (n + 1)] = n * 20; raw = bytearray(base.tobytes()); s._pixels(session.now(), wire.frame(n, 0, wire.NONE, w, h, 0, wire.whole(raw))); await asyncio.sleep(.25); s.resting = False
        s.closed = True; s.wake.set(); await t
        L = [x for x in s.log if "first" in x]
        print(f"warm-up {w}x{h}: {len(L)} turns, first token after the frame: " + ", ".join(f"{x['first'] - (x['got'] or x['p']):.0f}" for x in L) + " ms", flush=True)


async def touch(p):
    """Shows that somebody is connected; without that the server stops by itself after a while."""
    while True: p.touch(); await asyncio.sleep(5)


async def hear(run, s):
    """Connects a session's sound to ears.py and its sentences to the session."""
    if not (run / "ears.sock").exists(): return None
    r, w = await asyncio.open_unix_connection(str(run / "ears.sock")); w.write(b"\0\0\0\0"); loop = asyncio.get_running_loop()
    s.o["audio"] = lambda t, b: loop.call_soon_threadsafe(w.write, len(b[4:]).to_bytes(4, "little") + b[4:])      # (number, time, samples) -> (time, samples)
    async def back():
        try:
            while line := await r.readline():
                m = json.loads(line)
                if "sentence" in m: s.heard(m)
                else: s.link.send(wire.LOG, wire.ctrl(words=m["words"]))
        finally: w.close()
    return asyncio.create_task(back())


async def main(run, argv):
    net = wire.Net(os.environ["LIVENET"]); listener = net.listen(int(os.environ.get("LIVE_PORT", "9000"))); links = queue.Queue(); serving = False
    def accept():
        while True:
            l = net.accept(listener, 1000)
            if l is None: continue
            if serving: links.put(l)
            else: l.send(wire.LOG, wire.ctrl(error="the model is still loading")); time.sleep(.3); l.close()
    threading.Thread(target=accept, daemon=True).start()
    while not (run / "go").exists(): await asyncio.sleep(.1)
    t0 = time.time()
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.launchers.api_server.entry import build_async_engine_client_from_engine_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    args = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser()).parse_args(argv)
    async with build_async_engine_client_from_engine_args(AsyncEngineArgs.from_cli_args(args)) as engine:
        import session
        frames = session.Frames(engine); sizes = [tuple(x) for x in options(run).get("sizes", [[1920, 1088]])]
        while True:                                                                    # an error here must not cost the loaded model: wait for new code
            try: await warm(engine, frames, session, sizes, options(run)); break
            except Exception:
                import traceback; traceback.print_exc(); print("warm-up failed; waiting for new code", flush=True); m = Path(session.__file__).stat().st_mtime
                while Path(session.__file__).stat().st_mtime == m: await asyncio.sleep(.3)
                await asyncio.sleep(.3); importlib.reload(wire); importlib.reload(session); frames = session.Frames(engine)
        ears_p = None
        async def ears_up():                                                           # speech to text, its own process on the same GPU; only now, so that the engine measured an empty GPU
            nonlocal ears_p
            import subprocess
            me, sock = Path(__file__).parent / "ears.py", run / "ears.sock"
            if not os.environ.get("ASR_DIR") or (ears_p and ears_p.poll() is None and ears_p.m == me.stat().st_mtime): return
            if ears_p: ears_p.kill(); ears_p.wait()
            sock.unlink(missing_ok=True); ears_p = subprocess.Popen([sys.executable, str(me), str(sock)]); ears_p.m = me.stat().st_mtime; t = time.time()
            while not sock.exists() and ears_p.poll() is None and time.time() - t < 240: await asyncio.sleep(.2)
        await ears_up()
        serving = True; (run / "ready").write_text(f"{time.time() - t0:.0f}"); print(f"ready after {time.time() - t0:.0f} s", flush=True); k = 0
        while True:
            try: link = links.get_nowait()
            except queue.Empty: await ears_up(); await asyncio.sleep(.02); continue
            k += 1; importlib.reload(wire); importlib.reload(session); o = options(run); print(f"session {k}: round trip {link.rtt():.1f} ms, options {o}", flush=True); frames.__class__ = session.Frames
            if o.get("compact"):
                import compact
                importlib.reload(compact.policy)
                importlib.reload(compact)
            s = session.Session(engine, link, frames, o)
            try: ears = await hear(run, s)
            except OSError:
                print("Speech recognition unavailable", flush=True)
                ears = None
            beat = asyncio.create_task(touch(run / "active"))
            async def newest():                                                        # a new connection (it knows the key) takes over: the old one may be dead without having said so
                while links.empty() and not s.closed: await asyncio.sleep(.02)
                s.closed = True; s.wake.set()
            over = asyncio.create_task(newest())
            try: await s.run()
            except Exception:
                import traceback; traceback.print_exc(); s.closed = True
            beat.cancel(); over.cancel()
            if ears: ears.cancel()
            if s.dumping: await asyncio.gather(*s.dumping, return_exceptions=True)
            # Only complete logs may be picked up by the launcher.
            log = run / (f"session{time.time_ns()}.json" if o.get("timestamp_logs") else f"session{k:05d}.json")
            tmp = log.with_suffix(".tmp")
            tmp.write_text(json.dumps(s.log))
            tmp.replace(log)
            print(f"session {k} over: {len(s.log)} entries", flush=True)
            await asyncio.sleep(.5)
            link.close()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2:]))
