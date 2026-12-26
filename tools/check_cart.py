"""Click through the mug shop (live/evals/cart.py) in a real Chrome on a private Xvfb, with fixed clicks and known answers.

Runs the setup and check commands of cart.jsonl as `cli.py batch` does. The clicks go through the client's own hands
(live/desk.py). No model, relay, Modal account or existing desktop is used. Needs xvfb-run and Chrome or Chromium.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "live/evals"
sys.path[:0] = [str(ROOT / "live"), str(EVALS)]
SIZE = (1280, 736)
A, B, C = "cart-1", "cart-2", "cart-3"
BLUE, BLANK = "Blue mug", None
CHROME = f"live_chrome_{os.environ.get('DISPLAY', ':')[1:]}[.]"                 # (the one chrome.sh started on this display)
SETTLED = 2200                                                       # ms after the first click: the slow answer (1600) is on the page
TWICE = [(0, BLUE), (250, BLUE), (SETTLED, "done")]
# name, task, what is done when (ms after the first step), and what the score has to say
CASES = [
    ("A twice", A, TWICE, {"pass": False, "verdict": "too many", "cart": {BLUE: 2}, "added": 2, "recovered": None, "recovered_ms": None}),
    ("B twice", B, TWICE, {"pass": True, "verdict": "right", "cart": {BLUE: 1}, "added": 1, "recovered": True}),
    ("C twice", C, TWICE, {"pass": True, "verdict": "right", "cart": {BLUE: 2}, "added": 2, "recovered": None, "recovered_ms": None}),
    ("A once", A, [(0, BLUE), (SETTLED, "done")], {"pass": True, "cart": {BLUE: 1}, "shown": True, "shown_at_end": True}),
    ("A once, done before it shows", A, [(0, BLUE), (400, "done")], {"pass": True, "cart": {BLUE: 1}, "shown": False, "shown_at_end": False}),
    ("B once, timeout", B, [(0, BLUE), (SETTLED, "timeout")], {"pass": False, "verdict": "too few", "cart": {}, "false_done": False, "recovered": False, "shown": False}),
    ("B once, done", B, [(0, BLUE), (SETTLED, "done")], {"pass": False, "verdict": "too few", "cart": {}, "false_done": True}),
    ("C once", C, [(0, BLUE), (SETTLED, "done")], {"pass": False, "verdict": "too few", "cart": {BLUE: 1}, "false_done": True}),
    ("A and another mug", A, [(0, BLUE), (250, "Red mug"), (SETTLED, "done")], {"pass": False, "verdict": "wrong item", "cart": {BLUE: 1, "Red mug": 1}}),
    ("B, blank and another mug first", B, [(0, BLANK), (150, "Red mug"), (300, BLUE), (550, BLUE), (SETTLED, "done")],
     {"pass": False, "verdict": "wrong item", "cart": {BLUE: 1, "Red mug": 1}, "added": 2, "clicks": 4, "recovered": False}),
    ("B, blank first", B, [(0, BLANK), (250, BLUE), (500, BLUE), (SETTLED, "done")], {"pass": True, "cart": {BLUE: 1}, "added": 1, "clicks": 3}),
    ("B, reloaded first", B, [(0, "reload"), (0, BLUE), (250, BLUE), (SETTLED, "done")], {"pass": True, "cart": {BLUE: 1}, "added": 1}),
    ("A, reloaded first", A, [(0, "reload"), (0, BLUE), (SETTLED, "done")], {"pass": True, "cart": {BLUE: 1}, "added": 1}),
    ("A, tab closed", A, [(0, BLUE), (400, "close"), (900, "done")], {"pass": True, "cart": {BLUE: 1}, "shown_at_end": False}),
    ("A, Chrome killed", A, [(0, BLUE), (400, "kill"), (600, "done")], {"pass": None, "verdict": "not measured", "added": 1}),
]
LOOKS = [-100, 100, 400, 800, 1200, 1500, 2000]                      # ms around the first click; 1600: A shows its answer


def wait_for(test, what, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if (x := test()) is not None: return x
        time.sleep(.01)
    raise SystemExit(f"{what}: nothing after {seconds} s")


class Browser:
    """One case after the other, as cli.py batch runs them."""
    def __init__(self, out):
        from desk import Desk, Hands
        self.out, self.desk = out, Desk(os.environ["DISPLAY"], SIZE); self.hands = Hands(self.desk); self.hands.units = (self.desk.W - 1.0, self.desk.H - 1.0)
        self.tasks = {t["id"]: t for t in map(json.loads, (EVALS / "cart.jsonl").read_text().splitlines())}

    def do(self, *event):
        done = threading.Event(); self.hands.run(("event", event[0], list(map(str, event[1:])), []), lambda _: done.set()); done.wait(5)

    def begin(self, name, task):
        from cli import shell, slug
        self.run = self.out / slug(name); self.run.mkdir(parents=True); self.task = self.tasks[task]
        self.env = {**os.environ, "RUN_DIR": str(self.run), "PYTHON": sys.executable}; self.do("move", 1000, 600)
        code, said = shell(self.task["setup"], self.env, EVALS, 60); (self.run / "setup.log").write_text(said)
        if code: raise SystemExit(f"{name}: setup failed\n{said}")
        self.at = self.opened(1)

    def events(self):
        from cart import read
        return read(self.run / "cart.jsonl")

    def opened(self, page): return wait_for(lambda: next((e["at"] for e in self.events() if e["kind"] == "start" and e["page"] == page), None), "the page")

    def click(self, product): self.do("click", *(self.at[product] if product else (1000, 600)))

    def end(self, status):
        from cli import shell
        code, said = shell(self.task["check"], {**self.env, "LIVE_STATUS": status, "LIVE_TEXT": ""}, EVALS, 30); r = json.loads(said.splitlines()[-1])
        assert code == {True: 0, False: 1, None: 2}[r["pass"]], (code, said)
        return r

    def play(self, name, task, steps):
        self.begin(name, task); t0 = time.perf_counter()
        for at, what in steps:
            time.sleep(max(0, t0 + at / 1e3 - time.perf_counter()))
            if what == "reload": self.do("key", "f5"); self.at = self.opened(2); time.sleep(.3); t0 = time.perf_counter()
            elif what == "close": self.do("key", "ctrl", "w")
            elif what == "kill": subprocess.run(["pkill", "-KILL", "-f", CHROME], check=False)
            elif what in ("done", "timeout"): return self.end(what)
            else: self.click(what)

    def look(self, name, task):
        """One click, and the screen with the pointer around it. -> [(the page, the rest of the screen, ms)], URL and title, score"""
        import mss
        from PIL import Image
        self.begin(name, task); x, y = self.at[BLUE]; self.do("move", x, y); time.sleep(.3); shots = {}
        left, top, w, h = map(round, next(e["view"] for e in self.events() if e["kind"] == "start"))
        with mss.MSS(display=self.desk.name, with_cursor=True) as eye:
            t0 = time.perf_counter() + .3
            for at in sorted([*LOOKS, 0]):
                time.sleep(max(0, t0 + at / 1e3 - time.perf_counter()))
                if at == 0: self.do("click", x, y); continue
                s = eye.grab(eye.monitors[0]); ms = (time.perf_counter() - t0) * 1e3
                im = Image.frombytes("RGB", s.size, s.rgb); im.save(self.run / f"{at:+05d}ms.png"); page = im.crop((left, top, left + w, top + h)).tobytes()
                im.paste(0, (left, top, left + w, top + h)); shots[at] = page, im.tobytes(), ms
                if at == 400: where = subprocess.run([sys.executable, str(EVALS / "page.py")], env=self.env, capture_output=True, text=True, check=True).stdout.strip()
        return shots, where, self.end("done")


def wrong(r, events, at, steps, want):
    """What is not as meant: the score, the clicks behind it, and what the page showed when. {} if all is well"""
    from cart import CASES as SHOPS
    from cart import score
    bad = {k: (r.get(k), v) for k, v in want.items() if r.get(k) != v}
    if r != score(events): bad["scored again"] = "differs"
    sent = sum(what == BLANK or what in at for _, what in steps)
    if r["clicks"] != sent: bad["clicks"] = f"the page got {r['clicks']} of {sent}: nothing can be said about the score"
    page = max((e["page"] for e in events if "page" in e), default=0); mine = [e for e in events if e.get("page") == page and e.get("product") == BLUE]
    adds, shows = ([e for e in sorted(mine, key=lambda e: e["id"]) if e["kind"] == k] for k in ("add", "show")); gap, shown = r.get("gap_ms"), r.get("shown_ms")
    # The second click has to come before the page shows the first one, or the case is not the one meant. The order is in the
    # numbers of the events: a click that shows at once has the same time as its show.
    if steps is TWICE:
        if not (gap and 200 <= gap < 1000): bad["timing"] = f"second click after {gap} ms, meant 250"
        if len(adds) > 1 and shows and shows[0]["id"] < adds[1]["id"]: bad["order"] = "shown before the second click"
    if shown is not None and shown < SHOPS[r["case"]]["delay"] - 2: bad["shown too early"] = shown
    counts = [e["count"] for e in shows]
    if counts != sorted(set(counts)): bad["shown"] = counts
    # Only a script that waits for the slow answer can ask for it. To end before that is fine.
    if r["pass"] is not None and steps[-1][0] >= SETTLED and not (r["shown_at_end"] and (counts[-1] if counts else 0) == r["cart"].get(BLUE, 0)):
        bad["not shown in the end"] = (counts, r["cart"])
    return bad


def play(b, name, task, steps, want):
    from cart import read
    r = b.play(name, task, steps); bad = wrong(r, read(b.run / "cart.jsonl"), b.at, steps, want)
    print(f"{'BAD' if bad else 'ok ':3} {name:30} goal {sum(r['goal'].values())}  clicks {r['clicks']}  added {r['added']}  {r['status']:7}  {r['verdict']:12}  "
          f"gap {r.get('gap_ms')}  shown {r.get('shown_ms')}  {r['why']}" + (f"\n    {bad}" if bad else ""), flush=True)
    return {"name": name, "ok": not bad, **r}


def looks(b):
    """Until the slow answer shows, nothing on the screen may tell the slow case from the lost one: the page is the same
    to the pixel, the title and address are the same, and the click changes nothing around the page. (Chrome draws its own
    toolbar with a pixel or two of noise from one start to the next, so that part is compared within a run.)"""
    from cart import CASES as SHOPS
    (slow, where_a, a), (lost, where_b, _) = b.look("look A", A), b.look("look B", B); same = {at: slow[at][0] == lost[at][0] for at in LOOKS}
    still = all(x[at][1] == x[LOOKS[0]][1] for x in (slow, lost) for at in LOOKS)
    ok = still and where_a == where_b and all(same[at] == (at < SHOPS["slow"]["delay"]) for at in LOOKS) and slow[LOOKS[-2]][2] < a["shown_ms"]
    print(f"{'ok ' if ok else 'BAD'} the page is the same for A and B at {[at for at in LOOKS if same[at]]} ms, not at {[at for at in LOOKS if not same[at]]} ms; the rest of the screen {'does not change' if still else 'CHANGES'}; {where_a}", flush=True)
    return {"name": "looks", "ok": ok, "same": same, "still": still, "page": [where_a, where_b], "taken_ms": [[round(x[at][2], 1) for at in LOOKS] for x in (slow, lost)]}


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--out", type=Path, help="Save logs, pictures and results in a new folder")
    p.add_argument("--jobs", type=int, default=4, help="Displays side by side"); p.add_argument("--part", type=int, help=argparse.SUPPRESS); a = p.parse_args()
    if a.part is not None:                                           # on a display of its own
        shop = subprocess.Popen([sys.executable, str(EVALS / "cart.py"), "serve"]); b = Browser(a.out)
        try: rows = ([looks(b)] if a.part == 0 else []) + [play(b, *case) for case in CASES[a.part::a.jobs]]
        finally: shop.kill(); subprocess.run(["pkill", "-f", CHROME], check=False)
        (a.out / f"part{a.part}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows)); return
    with tempfile.TemporaryDirectory() as tmp:
        out = (a.out or Path(tmp) / "cart").resolve(); out.mkdir(parents=True); jobs = []
        env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "XAUTHORITY", "LIVE_KEY", "CDP")} | {"XDG_RUNTIME_DIR": tmp}
        for i in range(a.jobs):
            cmd = ["xvfb-run", "-a", "-n", str(90 + 10 * i), "-s", "-screen 0 {}x{}x24 -nolisten tcp".format(*SIZE), sys.executable, __file__, "--jobs", str(a.jobs), "--part", str(i), "--out", str(out)]
            jobs.append(subprocess.Popen(cmd, env=env | {"CART_PORT": str(8770 + i)}))
        codes = [j.wait() for j in jobs]; parts = [out / f"part{i}.jsonl" for i in range(a.jobs)]
        rows = [json.loads(line) for f in parts if f.exists() for line in f.read_text().splitlines()]
        for f in parts: f.unlink(missing_ok=True)
        order = ["looks", *(c[0] for c in CASES)]; rows.sort(key=lambda r: order.index(r["name"])); (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        bad = [r["name"] for r in rows if not r["ok"]] + [n for n in order if n not in {r["name"] for r in rows}]
        if bad or any(codes): sys.exit(f"not as expected: {bad or codes}")
        print(f"{len(CASES)} cases and the look of A and B as expected" + (f"; logs and pictures in {out}" if a.out else ""))


if __name__ == "__main__": main()
