"""live/server.py's session loop with Tinker as the engine (engine.py), in the container.   python serve_tinker.py <run dir> <model dir>"""
import asyncio
import importlib
import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path[:0] = ["/tmp/live", str(Path(__file__).parent)]
import engine as E
import server
import session
import wire


async def main(run, model_dir):
    net = wire.Net(os.environ["LIVENET"]); listener = net.listen(9000); links = queue.Queue(); t0 = time.time()
    eng = E.Engine(model_dir); E.install(session, eng); frames = session.Frames(eng)
    for w, h in [tuple(x) for x in server.options(run).get("sizes", [[1920, 1088]])]: frames.template(w, h)
    def accept():
        while True:
            l = net.accept(listener, 1000)
            if l is not None: links.put(l)
    threading.Thread(target=accept, daemon=True).start()
    (run / "ready").write_text(f"{time.time() - t0:.0f}"); print(f"ready after {time.time() - t0:.0f} s", flush=True); k = 0
    while True:
        try: link = links.get_nowait()
        except queue.Empty: await asyncio.sleep(.02); continue
        k += 1; importlib.reload(wire); importlib.reload(session); E.install(session, eng); frames.__class__ = session.Frames; o = server.options(run)
        print(f"session {k}: round trip {link.rtt():.1f} ms, options {o}", flush=True)
        s = session.Session(eng, link, frames, o); beat = asyncio.create_task(server.touch(run / "active"))
        async def newest():
            while links.empty() and not s.closed: await asyncio.sleep(.02)
            s.closed = True; s.wake.set()
        over = asyncio.create_task(newest())
        try: await s.run()
        except Exception: traceback.print_exc(); s.closed = True
        beat.cancel(); over.cancel()
        if s.dumping: await asyncio.gather(*s.dumping, return_exceptions=True)
        path = run / f"session{k:05d}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(s.log))
        tmp.replace(path)
        print(f"session {k} over: {len(s.log)} entries", flush=True); await asyncio.sleep(.5); link.close()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2]))
