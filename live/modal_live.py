"""The live server on a Modal B300 (started by live/serve.sh). Several hosts are started, the one closest to the app is kept, the model is loaded only there."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
if modal.is_local():
    ROOT = HERE.parent
    os.environ["V1_SRC"], os.environ["V1_ROOT"] = str(ROOT / "live/.build/src"), str(ROOT)
GLIMMER = os.environ.get("LIVE_MODEL") == "glimmer" if modal.is_local() else Path("/glive/live_g.py").exists()     # LIVE_MODEL=glimmer: Muse Glimmer 1.5
INKLING = os.environ.get("LIVE_MODEL") == "inkling" if modal.is_local() else Path("/ilive/live_i.py").exists()     # LIVE_MODEL=inkling: Inkling 2 Small on two B300s
DEEPSEEK = os.environ.get("LIVE_MODEL") == "deepseek" if modal.is_local() else Path("/dlive/live_d.py").exists()     # LIVE_MODEL=deepseek: DeepSeek-V4.1-Flash-1214 on two B300s
if DEEPSEEK:
    sys.path[:0] = [str(HERE / "../deepseek"), str(HERE / "../v1")] if modal.is_local() else ["/dlive", "/v1"]
    import live_d as v1                                           # v1's image; DeepSeek-V4.1-Flash-1214, tensor parallel over two B300s, its engram tables in host memory
elif INKLING:
    sys.path[:0] = [str(HERE / "../inkling"), str(HERE / "../v1")] if modal.is_local() else ["/ilive", "/v1"]
    import live_i as v1                                           # v1's image; Inkling 2 Small, tensor parallel over two B300s
elif GLIMMER:
    sys.path.insert(0, str(HERE / "../glimmer") if modal.is_local() else "/glive")
    import live_g as v1                                           # modal_g.py's image (wt-glimmer, our kernels) and its fastest settings
else:
    sys.path.insert(0, str(HERE / "../v1") if modal.is_local() else "/v1")
    import modal_v1 as v1                                         # the same image, checkpoint and settings; vLLM with the changes of branch `live`

image = v1.image
if modal.is_local() and GLIMMER:
    image = image.add_local_file(str(HERE / "../glimmer/modal_g.py"), "/glive/modal_g.py").add_local_file(str(HERE / "../glimmer/live_g.py"), "/glive/live_g.py")
if modal.is_local() and INKLING:
    image = image.add_local_file(str(HERE / "../inkling/live_i.py"), "/ilive/live_i.py")
if modal.is_local() and DEEPSEEK:
    image = image.add_local_file(str(HERE / "../deepseek/live_d.py"), "/dlive/live_d.py")
if modal.is_local():
    image = image.add_local_dir(str(HERE), "/live", ignore=["net/**", ".build/**", "mac/**", "out/**", "__pycache__/**", ".run/**"]).add_local_file(str(ROOT / ".target/release/liblivenet.so"), "/livenet.so").add_local_dir(str(ROOT / "asr/x2"), "/asr/x2", ignore=["repo/**", "ref/**", "__pycache__/**"])
app = modal.App("rt-live", image=image)
box = modal.Dict.from_name("rt-live-box", create_if_missing=True)  # between the script here and the container: verdicts, settings, new code for the next session


@app.function(**{**v1.B300, "max_containers": None, "volumes": {**v1.B300["volumes"], "/v": modal.Volume.from_name("rt-asr").read_only()}}, region=os.environ.get("WHICH", "us-east").split(","), timeout=4 * 3600, single_use_containers=True, secrets=[modal.Secret.from_dict({"LIVE_KEY": os.environ.get("LIVE_KEY", "")})])
def server(run_id: str, k: int, hours: float, idle: float = 20):
    run = Path("/tmp/liverun"); run.mkdir(parents=True); e = {**os.environ, **v1.RUN, **v1.ENV, "CUDA_HOME": v1.CUDA, "LIBRARY_PATH": f"{v1.CUDA}/lib", "PATH": f"{v1.V}/bin:{v1.CUDA}/bin:" + os.environ["PATH"], "LIVENET": "/livenet.so", "PYTHONUNBUFFERED": "1", "ASR_DIR": "/asr/x2"}
    opts = box.get(f"{run_id}/options", {}); e.update(opts.pop("env", {})); Path(e.get("VLLM_RT_PROFILE_DIR", "/tmp/none")).mkdir(parents=True, exist_ok=True); (run / "options.json").write_text(json.dumps(opts))
    if v1.CACHE.exists(): subprocess.run(f"mkdir -p /root/.cache && tar -xzf {v1.CACHE} -C /root/.cache", shell=True)
    if hasattr(v1, "setup"): v1.setup()
    subprocess.run("cp -r /live /tmp/live", shell=True, check=True)
    a = list(v1.ARGS)
    for flag, v in (("--max-model-len", os.environ.get("MAXLEN", a[a.index("--max-model-len") + 1] if INKLING or DEEPSEEK else "131072")), ("--limit-mm-per-prompt", '{"image":1024}')): a[a.index(flag) + 1] = v     # every turn stays, its screenshot small
    for flag in ("--chat-template", "--chat-template-content-format"):                                       # (no HTTP, no templates)
        if flag in a: i = a.index(flag); del a[i:i + 2]
    log = open(run / "server.log", "w"); p = subprocess.Popen([v1.PY, "/tmp/live/server.py", str(run), "--model", v1.serving_dir(), *a], env=e, stdout=log, stderr=subprocess.STDOUT); tail = lambda n: "\n".join(x[:300] for x in (run / "server.log").read_text(errors="replace").splitlines()[-n:])
    with modal.forward(9000, unencrypted=True) as t:
        yield dict(relay="%s:%d" % t.tcp_socket, gpu=v1.GPU); t0 = time.time(); verdict = None
        while verdict is None and time.time() - t0 < 120: verdict = box.get(f"{run_id}/{k}"); time.sleep(.1)
        if not verdict: p.kill(); return
        (run / "go").touch(); subprocess.run(f"uv pip install -q --python {v1.PY} av==19.1.0", shell=True); seen, sent, ver = False, 0, None
        while time.time() - t0 < hours * 3600:
            time.sleep(.5)
            if p.poll() is not None: yield dict(error="the server died:\n" + tail(60)); return
            if not seen and (run / "ready").exists(): seen = True; yield dict(ready=float((run / "ready").read_text()), log=tail(12))
            for f in sorted(run.glob("session*.json"))[sent:]: sent += 1; time.sleep(.6); yield dict(session=json.loads(f.read_text()), log=tail(8), events=events(e.get("VLLM_RT_PROFILE_DIR")))
            c = box.get(f"{run_id}/ctl") or {}
            if c.get("stop"): break
            used = run / "active"
            if seen and idle and time.time() - max(x.stat().st_mtime for x in (used, run / "ready") if x.exists()) > idle * 60: yield dict(log=f"nobody connected for {idle:g} minutes"); break
            if c.get("version") != ver:                            # new code or settings for the next session
                ver = c["version"]; (run / "options.json").write_text(json.dumps(c.get("options", {})))
                for name, text in c.get("files", {}).items():
                    x = Path("/tmp/live", name)
                    if x.read_text() != text: x.write_text(text)
            if c.get("log") and c["log"] != getattr(server, "_l", None): server._l = c["log"]; yield dict(log=tail(60))
        p.terminate(); yield dict(stopped=True)


def events(d):
    """The GPU events recorded since the last call (time.monotonic, as the session's own times)."""
    out = []
    for p in Path(d).glob("events*.jsonl") if d else []:
        at = events.at.get(p, 0); b = p.read_bytes()[at:]; b = b[: b.rfind(b"\n") + 1]; events.at[p] = at + len(b); out += [l for l in b.decode().splitlines() if '"gpu' in l]
    return out


events.at = {}


def tell_mac(relay):
    """The app reads where the server is from ~/live/endpoint.json."""
    if mac := os.environ.get("MAC"):
        f = Path(os.environ.get("LIVE_RUN", HERE / ".run")) / "endpoint.json"; f.touch(mode=0o600); f.write_text(json.dumps(dict(relay=relay, key=os.environ["LIVE_KEY"]))); home = subprocess.run(["ut", "exec", f"@{mac}", "echo $HOME"], capture_output=True, text=True).stdout.strip()
        subprocess.run(["ut", "cp", str(f), f"{mac}:{home}/live/endpoint.json"], capture_output=True)


@app.local_entrypoint()
def serve(n: int = 4, hours: float = 1.0, idle: float = 20.0):
    run_id = os.environ["RUN_ID"]; d = Path(os.environ.get("LIVE_RUN", HERE / ".run")); d.mkdir(exist_ok=True); P = os.environ.get("PROBE", f"{ROOT}/.target/release/livenet").split(); t0 = time.time(); at, q, gpu = {}, {}, {}
    say = lambda s: print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)
    box[f"{run_id}/options"] = {"sizes": json.loads(os.environ.get("SIZES", "[[1344, 896]]" if GLIMMER else "[[1600, 896]]" if DEEPSEEK else "[[1280, 736]]" if INKLING else "[[1280, 736], [1920, 1088]]")), "env": {"VLLM_RT_V_STREAM": os.environ.get("V_STREAM", "0"), "VLLM_RT_TENSOR_DELTA_CHECK": os.environ.get("CHECK", "0"), **({"VLLM_RT_PROFILE_DIR": "/tmp/prof"} if os.environ.get("PROFILE") else {})}}
    def one(k):
        for m in server.remote_gen(run_id, k, hours, idle): q.setdefault(k, []).append(m); at.setdefault(k, m.get("relay")); m.get("gpu") and gpu.setdefault(k, m["gpu"])
        q[k].append(dict(over=True))
    ts = [threading.Thread(target=one, args=(k,), daemon=True) for k in range(n)]; [t.start() for t in ts]
    while (len(at) < n and time.time() - t0 < 90) or (not at and time.time() - t0 < 900): time.sleep(.1)     # when GPUs are scarce: up to 15 minutes for the first
    say(f"{len(at)} of {n} up: " + ", ".join(sorted(gpu.values()))); o = subprocess.run([*P, "probe", *at.values()], capture_output=True, text=True, timeout=60); ms = {}
    for l in o.stdout.splitlines():
        h, _, v = l.partition(" ")
        try: ms[next(k for k, a in at.items() if a == h)] = float(v)
        except (ValueError, StopIteration): say(l)
    if not ms:
        for k in range(n): box[f"{run_id}/{k}"] = False
        raise SystemExit("no direct path to any of them\n" + o.stderr[-1000:])
    best = min(ms, key=ms.get); say("round trips " + ", ".join(f"{v:.1f}" for v in sorted(ms.values())) + f" ms; keeping {ms[best]:.1f} ms ({gpu.get(best, '?')}), loading the model there")
    for k in range(n): box[f"{run_id}/{k}"] = k == best
    i = 0
    while True:
        time.sleep(.2); m = q.get(best, [])[i:]
        for x in m:
            i += 1
            if "ready" in x: (d / "endpoint").write_text(at[best]); tell_mac(at[best]); say(f"ready (loaded in {x['ready']:.0f} s)\n{x['log']}\n  endpoint {at[best]}")
            elif "session" in x: f = d / f"session_{time.strftime('%H%M%S')}.json"; f.write_text(json.dumps(x["session"])); e = d / f.stem; x.get("events") and (e.mkdir(), (e / "events.gpu.jsonl").write_text("\n".join(x["events"]) + "\n")); say(f"session saved: {f}\n{x['log']}")
            elif "error" in x: (d / "endpoint").unlink(missing_ok=True); raise SystemExit(x["error"])
            elif "over" in x or "stopped" in x: (d / "endpoint").unlink(missing_ok=True); say("stopped"); return
            elif "log" in x: say("log\n" + x["log"])
