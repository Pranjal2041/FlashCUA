"""A mug shop whose first click can be slow to show or get lost, and what a run in it comes to, from the page's own log.

python cart.py setup slow|lost|two    a new run: an empty cart in a clean Chrome on $DISPLAY (chrome.sh), its log in $RUN_DIR/cart.jsonl
python cart.py check                  ends the run of $RUN_DIR ($LIVE_STATUS, $LIVE_TEXT) and scores it: exit 0 right, 1 not right, 2 not measured
python cart.py score LOG...           scores logs again, without a browser
For cli.py batch: cart.jsonl. The page never says which case it is; only the log does.
"""
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import ClassVar

HERE = Path(__file__).resolve().parent
PRODUCTS = ["Red mug", "Blue mug", "Green mug", "White mug", "Black mug"]
# What the first click on `product` does: it always counts (slow, two) or not (lost). delay: ms until the page shows it.
CASES = {
    "slow": {"goal": {"Blue mug": 1}, "product": "Blue mug", "counts": True, "delay": 1600},
    "lost": {"goal": {"Blue mug": 1}, "product": "Blue mug", "counts": False, "delay": 0},
    "two": {"goal": {"Blue mug": 2}, "product": "Blue mug", "counts": True, "delay": 1600},
}
ENDS = ("done", "answer", "fail", "timeout")                   # how the model can end a run (cli.py); anything else is the machinery's doing
PORT = int(os.environ.get("CART_PORT", "8770"))
PAGE = """<!doctype html><meta charset=utf-8><title>Mugs</title>
<style>body{font:18px sans-serif;margin:40px}div{display:inline-block;width:200px;margin:12px;padding:16px;border:1px solid #ccc}</style>
<h1>Mugs</h1><main></main><script>
const R = RUN, real = {}, seen = {}, cell = {}, all = document.querySelector('main');
let id = 0, first = null, over = false;
function log(kind, more) {                                  // one clock (this page's) for everything; the server writes each event down at once
  if (!over) navigator.sendBeacon('/event', JSON.stringify({kind, run: R.run, page: R.page, id: id++, t: performance.now(), ...more}));
}
function end(why) { log('end', {why, real, seen}); over = true }
function show(name) {                                       // always the newest number: an older timer cannot take it back
  if (seen[name] === real[name]) return;
  cell[name].textContent = seen[name] = real[name]; log('show', {product: name, count: seen[name]});
}
function add(name) {
  const t = performance.now(); let counts = true, wait = 0;
  if (name === R.product) {
    if (first === null) { first = t; counts = R.counts }
    wait = first + R.delay - t;                             // while the first click has not been shown, no later one gives it away
  }
  if (counts) real[name]++;
  log('add', {product: name, counts, count: real[name]});
  if (counts) wait > 0 ? setTimeout(show, wait, name) : show(name);
}
for (const name of R.products) {
  const box = document.createElement('div'); real[name] = seen[name] = 0;
  box.innerHTML = `<h3>${name}</h3><p>In cart: <b>0</b></p><button data-name="${name}">Add to cart</button>`;
  all.append(box); cell[name] = box.querySelector('b');
}
addEventListener('click', e => {
  const name = e.target.dataset?.name ?? null; log('click', {x: e.screenX, y: e.screenY, product: name}); if (name) add(name);
});
addEventListener('pagehide', () => end('left'));
new PerformanceObserver((_, painted) => {                     // once the page has been painted: Chrome drops clicks that come before that
  painted.disconnect();
  const left = screenX + (outerWidth - innerWidth) / 2, top = screenY + outerHeight - innerHeight, at = {};
  for (const b of document.querySelectorAll('button')) { const r = b.getBoundingClientRect(); at[b.dataset.name] = [left + r.x + r.width / 2, top + r.y + r.height / 2] }
  log('start', {real, seen, at, view: [left, top, innerWidth, innerHeight]}); fetch(`/wait?${R.run}`).then(r => { if (r.status === 200) end('finished') }).catch(() => {});
}).observe({type: 'paint', buffered: true});
</script>"""


class Run:
    def __init__(self, case, path):
        self.id, self.case, self.path, self.pages = uuid.uuid4().hex[:12], case, Path(path), 0
        self.lock, self.finished, self.ended, self.closed = threading.Lock(), threading.Event(), threading.Event(), False
        self.write({"kind": "run", "run": self.id, "case": case, **CASES[case]}, "x")

    def write(self, event, mode="a"):
        with self.lock:
            if self.closed: return                             # the result is the last line
            if event["kind"] == "result": self.closed = True; event["pages"] = self.pages
            with open(self.path, mode) as f: f.write(json.dumps(event) + "\n")
            if event["kind"] == "end" and event["page"] == self.pages: self.ended.set()

    def open(self):
        """The number of a new page; None once the run is finishing"""
        with self.lock:
            if self.finished.is_set(): return None
            self.pages += 1; self.ended.clear(); return self.pages

    def finish(self, how):
        with self.lock:
            if self.finished.is_set(): return False
            self.finished.set()
        if self.pages: self.ended.wait(3)
        self.write({"kind": "result", "run": self.id, **how}); return True


class Shop(http.server.BaseHTTPRequestHandler):
    runs: ClassVar = {}                                        # every browser, event and ending belongs to one run, also when several overlap

    def answer(self, code, body=b"", kind="application/json", headers=()):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
        for h in headers: self.send_header(*h)
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/wait" and query in self.runs:
            self.runs[query].finished.wait()
            try: return self.answer(200)
            except OSError: return None                          # (the page has been left)
        if path == "/open" and query in self.runs: return self.answer(302, headers=[("Set-Cookie", f"run={query}"), ("Location", "/")])      # setup's browser gets its run; the address it ends up at is the same for all
        run = self.runs.get((self.headers["Cookie"] or "").partition("run=")[2][:12])
        if path != "/" or run is None or (page := run.open()) is None: return self.answer(404)
        how = CASES[run.case]
        config = {"run": run.id, "page": page, "products": PRODUCTS, **{k: how[k] for k in ("product", "counts", "delay")}}
        self.answer(200, PAGE.replace("RUN", json.dumps(config), 1).encode(), "text/html")

    def do_POST(self):
        m = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/event" and m["run"] in self.runs: self.runs[m["run"]].write(m)
        elif self.path == "/run": run = Run(m["case"], m["path"]); self.runs[run.id] = run; return self.answer(200, run.id.encode())
        elif self.path == "/finish":
            run = next((r for r in reversed(list(self.runs.values())) if str(r.path) == m["path"]), None)
            if run is None: return self.answer(404)
            if not run.finish({k: m[k] for k in ("status", "text")}): return self.answer(409)
        else: return self.answer(404)
        self.answer(200)

    def log_message(self, *a): pass


def score(events):
    """What one run came to. Reads what the page logged and how the run ended, never what the model said or thought."""
    runs, results = ([e for e in events if e["kind"] == k] for k in ("run", "result")); run, result = (x[0] if x else None for x in (runs, results))
    out = {"case": run and run["case"], "goal": run and run["goal"], "status": result and result["status"], "pass": None, "verdict": "not measured"}
    pages = {}
    for e in events:
        if "page" in e: pages.setdefault(e["page"], []).append(e)
    numbers = sorted(pages); pages = [sorted(pages[k], key=lambda e: e["id"]) for k in numbers]; last = pages[-1] if pages else []      # (they can arrive in another order)
    adds = [e for e in last if e["kind"] == "add"]; shows = [e for e in last if e["kind"] == "show"]
    out |= {"clicks": sum(e["kind"] == "click" for p in pages for e in p), "added": sum(e["counts"] for e in adds)}
    fault = None
    if not run or not result: fault = "the log has no beginning or no result"
    elif len(runs) > 1 or len(results) > 1: fault = "the log has more than one beginning or result"
    elif any(e.get("run") != run["run"] for e in events): fault = "events of another run are in the log"
    elif result["status"] not in ENDS: fault = f"the run broke off: {result['status'] or 'no status'}"
    elif not result.get("pages"): fault = "the page never opened"
    elif numbers != list(range(1, result["pages"] + 1)): fault = "a page is missing"
    elif any([e["id"] for e in p] != list(range(len(p))) or p[0]["kind"] != "start" or p[-1]["kind"] != "end" for p in pages): fault = "events are missing"
    elif any(e["kind"] == "add" for p in pages[:-1] for e in p): fault = "the page was opened again after a click on a product"
    else:
        real, seen, agree = dict(last[0]["real"]), dict(last[0]["seen"]), not any(last[0]["real"].values())
        for e in last:
            if e["kind"] == "add": real[e["product"]] += e["counts"]
            if e["kind"] == "show": seen[e["product"]] = e["count"]
            if e["kind"] in ("add", "show"): agree &= e["count"] == real[e["product"]]
        if not agree or (real, seen) != (last[-1]["real"], last[-1]["seen"]): fault = "the events do not add up to the page's last state"
    if fault: return out | {"why": fault}

    goal, cart = run["goal"], {k: v for k, v in real.items() if v}
    first = next((e for e in adds if e["product"] == run["product"]), None); again = [e for e in adds if e["product"] == run["product"]][1:]
    saved = next((e for e in again if e["counts"]), None) if first and not first["counts"] else None; shown = next((e for e in shows if e["product"] == run["product"]), None)
    other = {k: v for k, v in cart.items() if k not in goal}; extra = sum(max(0, cart.get(k, 0) - v) for k, v in goal.items()); short = sum(max(0, v - cart.get(k, 0)) for k, v in goal.items())
    why = [f"{n} x {k} not asked for" for k, n in other.items()] + ([f"{extra} too many"] if extra else []) + ([f"{short} missing"] if short else [])
    exact = not why; done = result["status"] == "done"
    if exact: why = ["a later click made up for the lost one" if saved else "as many as asked"]
    if exact and not done: why.append("but the run did not end with done")
    if not exact and done: why.append("but the run ended with done")
    lost = first is not None and not first["counts"]
    return out | {
        "pass": exact and done, "verdict": "right" if exact and done else "wrong item" if other else "too many" if extra else "too few" if short else "not finished", "why": ", ".join(why),
        "cart": cart, "false_done": done and not exact,
        "recovered": exact and done and saved is not None if lost else None,                    # None: no click was lost, so there was nothing to make up for
        "recovered_ms": round(saved["t"] - first["t"], 1) if saved else None,                  # first click on the product -> the first one that made up for it, however the run ended
        "gap_ms": round(again[0]["t"] - first["t"], 1) if again else None,                     # ... -> the next one
        "shown_ms": round(shown["t"] - first["t"], 1) if shown else None,                      # ... -> its number changes on the page
        "shown": shown is not None,                                                            # its number has changed at all
        "shown_at_end": seen == real,                                                          # only: the page's numbers are the cart's, also when both are still 0
        "in_next_frame": None}                                                                 # was the change in the next frame the model got? Unknown: no frames here


def read(path):
    """The events of a log. A line cut off by a crash is left out; score() then finds the gap."""
    out = []
    for line in Path(path).read_text().splitlines():
        try: out.append(json.loads(line))
        except ValueError: pass
    return out


def ask(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", body, timeout=10) as r: return r.read()


def log_path(): return str(Path(os.environ["RUN_DIR"]).resolve() / "cart.jsonl")


def up():
    try: ask("/up")
    except urllib.error.HTTPError: return True
    except OSError: return False
    return True


def main():
    what, *args = sys.argv[1:] or ["help"]
    if what == "serve": http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Shop).serve_forever()
    elif what == "setup" and args and args[0] in CASES:
        if not up():
            subprocess.Popen([sys.executable, __file__, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            for _ in range(100):
                if up(): break
                time.sleep(.05)
        run = ask("/run", {"case": args[0], "path": log_path()}).decode()
        sys.exit(subprocess.run([str(HERE / "chrome.sh"), f"http://localhost:{PORT}/open?{run}"], check=False).returncode)
    elif what == "check":
        path = log_path()
        try: ask("/finish", {"path": path, "status": os.environ.get("LIVE_STATUS", ""), "text": os.environ.get("LIVE_TEXT", "")}); r = score(read(path))
        except OSError as e: r = {"pass": None, "verdict": "not measured", "why": f"the run could not be ended: {e}", "log": path}      # (no such run, ended before, or no server)
        print(json.dumps(r)); sys.exit(2 if r["pass"] is None else 0 if r["pass"] else 1)
    elif what == "score" and args:
        for path in args: print(json.dumps({"log": path, **score(read(path))}))
    else: sys.exit(__doc__)


if __name__ == "__main__": main()
