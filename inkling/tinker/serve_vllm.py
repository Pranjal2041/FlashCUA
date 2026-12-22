"""live/server.py's session loop with stock vLLM as the engine (engine_vllm.py), in the container.   python serve_vllm.py <run dir> <model dir> <vllm arguments...>"""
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
import engine_vllm as EV
import server
import session
import wire


async def main(run, model_dir, argv):
    net = wire.Net(os.environ["LIVENET"]); listener = net.listen(9000); links = queue.Queue(); t0 = time.time()
    def refuse():                                                                      # (the app is told, as by live/server.py, while the model loads)
        while not state["ready"]:
            l = net.accept(listener, 1000)
            if l is not None: l.send(wire.LOG, wire.ctrl(error="the model is still loading")); time.sleep(.3); l.close()
    state = {"ready": False}; th = threading.Thread(target=refuse, daemon=True); th.start()
    import types
    import vllm
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    print("vLLM", vllm.__version__, vllm.__file__, flush=True)
    try: from vllm.multimodal.media import image as _                                  # (session.py imports it; its frame store is engine_vllm.MI here)
    except Exception: m = types.ModuleType("vllm.multimodal.media"); m.image = EV.MI; sys.modules["vllm.multimodal.media"] = m; sys.modules["vllm.multimodal.media.image"] = EV.MI
    try: import vllm.rt_frame_hints                                                    # (ours, for Qwen's pre-encoding; nothing for Inkling)
    except Exception: h = types.ModuleType("vllm.rt_frame_hints"); h.preencode_sender = lambda *a, **k: None; sys.modules["vllm.rt_frame_hints"] = h; vllm.rt_frame_hints = h
    kw = json.loads(argv[0]); print("engine arguments", kw, flush=True)
    llm = AsyncLLM.from_engine_args(AsyncEngineArgs(model=model_dir, **kw))
    try: await serve(run, model_dir, llm, net, listener, links, t0, state)
    finally: llm.shutdown()


async def serve(run, model_dir, llm, net, listener, links, t0, state):
    eng = EV.Engine(model_dir, llm); EV.install(session, eng); frames = session.Frames(eng); frames.mi = EV.MI
    for w, h in [tuple(x) for x in server.options(run).get("sizes", [[1920, 1088]])]: frames.template(w, h)
    state["ready"] = True; time.sleep(1.2)                                             # (the refusing thread's last wait ends first)
    def accept():
        while True:
            l = net.accept(listener, 1000)
            if l is not None: links.put(l)
    threading.Thread(target=accept, daemon=True).start()
    (run / "ready").write_text(f"{time.time() - t0:.0f}"); print(f"ready after {time.time() - t0:.0f} s", flush=True); k = 0
    while True:
        try: link = links.get_nowait()
        except queue.Empty: await asyncio.sleep(.02); continue
        k += 1; importlib.reload(wire); importlib.reload(session); EV.install(session, eng); frames.__class__ = session.Frames; o = server.options(run)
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
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:]))
