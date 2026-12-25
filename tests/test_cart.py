"""The mug shop's score (live/evals/cart.py) from logs alone: no browser, no model."""
import contextlib
import copy
import http.server
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "live/evals"), str(ROOT / "tools")]
import cart
import check_cart

BLUE, RED = "Blue mug", "Red mug"


def log(case, clicks, status="done", settled=5000.0, text=""):
    """The events the page writes for `clicks` [(ms, product or None)], if nothing goes wrong."""
    how = cart.CASES[case]; page, real, seen, first, due = [], dict.fromkeys(cart.PRODUCTS, 0), dict.fromkeys(cart.PRODUCTS, 0), None, []
    def add(kind, t, **more): page.append({"kind": kind, "run": "r", "page": 1, "id": len(page), "t": t, **more})
    def show(until):
        for t, name in sorted(x for x in due if x[0] <= until):
            if seen[name] != real[name]: seen[name] = real[name]; add("show", t, product=name, count=seen[name])
        due[:] = [x for x in due if x[0] > until]
    add("start", 0.0, real=dict(real), seen=dict(seen))
    for t, name in clicks:
        show(t); add("click", t, product=name)
        if not name: continue
        counts, wait = True, 0
        if name == how["product"]:
            if first is None: first, counts = t, how["counts"]
            wait = max(0, first + how["delay"] - t)
        real[name] += counts; add("add", t, product=name, counts=counts, count=real[name])
        if counts: due.append((t + wait, name)); show(t)
    show(settled); add("end", settled, why="finished", real=dict(real), seen=dict(seen))
    return [{"kind": "run", "run": "r", "case": case, **how}, *page, {"kind": "result", "run": "r", "status": status, "text": text, "pages": 1}]


class CartTest(unittest.TestCase):
    def check(self, events, **want):
        got = cart.score(events); self.assertEqual({k: got.get(k) for k in want}, want, got); return got

    def test_the_same_two_clicks(self):
        twice = [(1000.0, BLUE), (1250.0, BLUE)]
        self.check(log("slow", twice), **{"pass": False}, verdict="too many", cart={BLUE: 2}, gap_ms=250.0, shown_ms=1600.0, recovered_ms=None)
        self.check(log("lost", twice), **{"pass": True}, verdict="right", cart={BLUE: 1}, gap_ms=250.0, recovered_ms=250.0)
        self.check(log("two", twice), **{"pass": True}, verdict="right", cart={BLUE: 2}, gap_ms=250.0, recovered_ms=None)

    def test_one_click(self):
        once = [(1000.0, BLUE)]
        self.check(log("slow", once), **{"pass": True}, shown_at_end=True)
        self.check(log("slow", once, settled=1200.0), **{"pass": True}, shown_at_end=False, shown_ms=None)
        self.check(log("slow", once, "timeout"), **{"pass": False}, verdict="not finished", false_done=False)
        # Nothing has changed, and the page says so: both numbers are 0. That is not a click that has been shown.
        self.check(log("lost", once, "timeout"), **{"pass": False}, verdict="too few", false_done=False, shown=False, shown_at_end=True, in_next_frame=None, recovered=False)
        self.check(log("lost", once), **{"pass": False}, verdict="too few", false_done=True)
        self.check(log("two", once), **{"pass": False}, verdict="too few", false_done=True)
        self.check(log("lost", []), **{"pass": False}, verdict="too few", clicks=0, gap_ms=None, recovered=None)

    def test_other_clicks(self):
        self.check(log("slow", [(1000.0, BLUE), (1250.0, RED)]), **{"pass": False}, verdict="wrong item", cart={BLUE: 1, RED: 1})
        # A click beside the buttons or on another mug does not use up the lost click.
        self.check(log("lost", [(500.0, None), (1000.0, BLUE), (1400.0, BLUE)]), **{"pass": True}, clicks=3, added=1, recovered=True, recovered_ms=400.0)
        # The lost click has been made up for, but the run is not a recovery: something else is in the cart, or it did not end as asked.
        self.check(log("lost", [(500.0, RED), (1000.0, BLUE), (1400.0, BLUE)]), **{"pass": False}, verdict="wrong item", recovered=False, recovered_ms=400.0)
        self.check(log("lost", [(1000.0, BLUE), (1400.0, BLUE)], "timeout"), **{"pass": False}, verdict="not finished", recovered=False, recovered_ms=400.0)
        self.check(log("lost", [(500.0, RED), (1000.0, BLUE)]), **{"pass": False}, verdict="wrong item", cart={RED: 1})

    def test_a_damaged_log_is_not_a_lost_click(self):
        whole = log("slow", [(1000.0, BLUE), (1250.0, BLUE)]); kinds = [e["kind"] for e in whole]
        for i, kind in enumerate(kinds):
            with self.subTest(missing=kind, at=i): self.check(whole[:i] + whole[i + 1:], **{"pass": None}, verdict="not measured")
        for i, kind in enumerate(kinds):
            if kind in ("run", "result"): self.check(whole[:i + 1] + whole[i:], **{"pass": None}, verdict="not measured")
        wrong = copy.deepcopy(whole); wrong[kinds.index("add")]["counts"] = False
        self.check(log("slow", [(1000.0, BLUE)], "disconnected"), **{"pass": None}, verdict="not measured")
        self.check(wrong, **{"pass": None}); self.check([], **{"pass": None})
        # Events can reach the server in another order, and a crash can cut the last line off.
        self.assertEqual(cart.score([whole[0], *reversed(whole[1:-1]), whole[-1]]), cart.score(whole))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cart.jsonl"; path.write_text("".join(json.dumps(e) + "\n" for e in whole[:-1]) + '{"kind": "resu')
            self.check(cart.read(path), **{"pass": None}, added=2)

    def test_a_page_opened_again(self):
        def twice(first, second, pages=2):
            old = log("lost", first)[1:-1]; new = log("lost", second); return [new[0], *old, *({**e, "page": 2} for e in new[1:-1]), {**new[-1], "pages": pages}]
        both = [(1000.0, BLUE), (1250.0, BLUE)]; whole = twice([], both)
        self.check(whole, **{"pass": True}, added=1)
        self.check(twice([(900.0, BLUE)], both), **{"pass": None})
        for lost in (1, 2): self.check([e for e in whole if e.get("page") != lost], **{"pass": None}, why="a page is missing")
        self.check(twice([], both, pages=3), **{"pass": None}, why="a page is missing")

    def test_two_runs_at_once(self):
        """Each ending goes to its own run, and so does everything a browser does; no run can lend its events to another."""
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), type("Shop", (cart.Shop,), {"runs": {}})); self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start(); both = [(1000.0, BLUE), (1250.0, BLUE)]; home = f"http://localhost:{server.server_port}/"
        def command(folder, *args, status="done"):
            """A cart.py command as cli.py batch runs it -> (exit code, what it printed, the address it gave to the browser)"""
            with patch.dict(os.environ, RUN_DIR=str(folder), LIVE_STATUS=status, LIVE_TEXT=""), patch.object(sys, "argv", ["cart.py", *args]), \
                    patch.object(cart.subprocess, "run", return_value=MagicMock(returncode=0)) as chrome, contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as end: cart.main()
            return end.exception.code, out.getvalue(), chrome.call_args and chrome.call_args.args[0][1]
        def check(folder, status="done"): code, said, _ = command(folder, "check", status=status); return code, json.loads(said)
        def browser(): return urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor())       # a new one: no cookies
        def visit(who, address):
            with who.open(address, timeout=5) as r: self.assertEqual(r.geturl(), home); return json.JSONDecoder().raw_decode(r.read().decode().split("const R = ")[1])[0]
        def play(shown, case, clicks):
            for e in log(case, clicks)[1:-1]: cart.ask("/event", {**e, "run": shown["run"], "page": shown["page"]})
        def runs(folder): return [json.loads(line)["run"] for line in (folder / "cart.jsonl").read_text().splitlines()]

        for order in ("begin A, open A, begin B, open B", "begin A, begin B, open B, open A", "begin B, begin A, open B, open A"):
            with self.subTest(order), tempfile.TemporaryDirectory() as tmp, patch.object(cart, "PORT", server.server_port):
                a, b = (Path(tmp).resolve() / k for k in "ab"); at, who, shown = {}, {"A": browser(), "B": browser()}, {}
                for step in order.split(", "):
                    what, k = step.split(); folder = {"A": a, "B": b}[k]
                    if what == "begin": folder.mkdir(); code, _, at[k] = command(folder, "setup", {"A": "slow", "B": "lost"}[k]); self.assertEqual(code, 0)
                    else: shown[k] = visit(who[k], at[k])
                self.assertEqual([runs(a)[0], runs(b)[0]], [shown["A"]["run"], shown["B"]["run"]])                             # each browser is in its own run
                play(shown["B"], "lost", []); play(shown["A"], "slow", []); again = visit(who["A"], home)                       # B looks on and is closed; A is reloaded
                self.assertEqual((again["run"], again["page"]), (shown["A"]["run"], 2)); play(again, "slow", both)
                self.assertEqual([(code, r["case"], r["verdict"], r["clicks"]) for code, r in (check(a), check(b))], [(1, "slow", "too many", 2), (1, "lost", "too few", 0)])
                self.assertEqual([set(runs(a)), set(runs(b))], [{shown["A"]["run"]}, {shown["B"]["run"]}]); logs = [cart.read(k / "cart.jsonl") for k in (a, b)]
                self.assertEqual([[e["pages"] for e in x if e["kind"] == "result"] for x in logs], [[2], [1]])
                self.check([logs[0][0], *logs[1][1:-1], logs[0][-1]], **{"pass": None}, why="events of another run are in the log")
                # Ended before, never begun, a page that opens or writes too late, no server: not measured (2), never a wrong answer (1), and the logs stay as they are.
                self.assertEqual(check(b, "timeout")[0], 2); self.assertEqual(check(a.parent / "c")[0], 2); play(again, "slow", both)
                for late in (who["A"], browser()):                                                                             # (a browser no setup has opened gets no run at all)
                    with self.assertRaises(urllib.error.HTTPError): visit(late, home)
                self.assertEqual([cart.read(k / "cart.jsonl") for k in (a, b)], logs)
                with patch.object(cart, "PORT", 9): self.assertEqual(check(a)[0], 2)

    def test_what_the_browser_check_lets_through(self):
        cases = {c[0]: c[2:] for c in check_cart.CASES}; twice = [(1000.0, BLUE), (1250.0, BLUE)]; at = dict.fromkeys(cart.PRODUCTS)
        def wrong(name, events): return list(check_cart.wrong(cart.score(events), events, at, *cases[name]))
        def renumbered(events):
            for i, e in enumerate(e for e in events if "page" in e): e["id"] = i
            return events
        for name, case in (("A twice", "slow"), ("B twice", "lost"), ("C twice", "two")): self.assertEqual(wrong(name, log(case, twice)), [])      # (B shows in the ms of its second click)
        self.assertEqual(wrong("A once, done before it shows", log("slow", twice[:1], settled=1400.0)), [])
        for name, case in (("A twice", "slow"), ("C twice", "two")):
            never = renumbered([e for e in log(case, twice) if e["kind"] != "show"]); never[-2]["seen"] = dict.fromkeys(cart.PRODUCTS, 0)
            self.assertIn("not shown in the end", wrong(name, never))
        with patch.dict(cart.CASES["slow"], delay=0): early = log("slow", twice)
        early[0]["delay"] = 1600; self.assertEqual(wrong("A twice", early), ["order", "shown too early"])

    def test_words_do_not_count(self):
        # bench.py's facts() counts retries by the words in the reasoning. It stays as it is; the score has to come from the page.
        spec = importlib.util.spec_from_file_location("bench", ROOT / "live/real/bench.py"); bench = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modal=MagicMock()): spec.loader.exec_module(bench)
        found, scores = [], []
        for thought in ("", "try again", "再试一次"):
            turns = [{"p": 1, "text": "«click!500,500»", "thought": ""}, {"p": 2, "text": "«click!500,500»", "thought": thought}]
            found.append(bench.facts({"turns": turns})[1])
            events = log("slow", [(1000.0, BLUE), (1250.0, BLUE)], text=thought); events[-1]["turns"] = turns; scores.append(cart.score(events))
        self.assertEqual(found, [0, 1, 0]); self.assertEqual(scores, [scores[0]] * 3)

    def test_tasks_and_scoring_again(self):
        tasks = [json.loads(x) for x in (ROOT / "live/evals/cart.jsonl").read_text().splitlines()]
        self.assertEqual([t["setup"].split()[-1] for t in tasks], list(cart.CASES))
        self.assertEqual(tasks[0]["task"], tasks[1]["task"]); self.assertEqual(tasks[2]["task"], tasks[0]["task"].replace("one blue mug", "two blue mugs"))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
            path = Path(tmp) / "cart.jsonl"; path.write_text("".join(json.dumps(e) + "\n" for e in log("lost", [(1000.0, BLUE)])))
            sys.argv, old = ["cart.py", "score", str(path)], sys.argv
            try: cart.main()
            finally: sys.argv = old
        self.assertEqual(json.loads(out.getvalue())["verdict"], "too few")


if __name__ == "__main__":
    unittest.main()
