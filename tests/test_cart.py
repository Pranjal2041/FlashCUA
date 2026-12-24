"""The mug shop's score (live/evals/cart.py) from logs alone: no browser, no model."""
import contextlib
import copy
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live/evals"))
import cart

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
    return [{"kind": "run", "run": "r", "case": case, **how}, *page, {"kind": "result", "run": "r", "status": status, "text": text}]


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
        self.check(log("lost", once, "timeout"), **{"pass": False}, verdict="too few", false_done=False)
        self.check(log("lost", once), **{"pass": False}, verdict="too few", false_done=True)
        self.check(log("two", once), **{"pass": False}, verdict="too few", false_done=True)
        self.check(log("lost", []), **{"pass": False}, verdict="too few", clicks=0, gap_ms=None)

    def test_other_clicks(self):
        self.check(log("slow", [(1000.0, BLUE), (1250.0, RED)]), **{"pass": False}, verdict="wrong item", cart={BLUE: 1, RED: 1})
        # A click beside the buttons or on another mug does not use up the lost click.
        self.check(log("lost", [(500.0, None), (1000.0, BLUE), (1400.0, BLUE)]), **{"pass": True}, clicks=3, added=1, recovered_ms=400.0)
        self.check(log("lost", [(500.0, RED), (1000.0, BLUE)]), **{"pass": False}, verdict="wrong item", cart={RED: 1})

    def test_a_damaged_log_is_not_a_lost_click(self):
        whole = log("slow", [(1000.0, BLUE), (1250.0, BLUE)]); kinds = [e["kind"] for e in whole]
        for i, kind in enumerate(kinds):
            with self.subTest(missing=kind, at=i): self.check(whole[:i] + whole[i + 1:], **{"pass": None}, verdict="not measured")
        wrong = copy.deepcopy(whole); wrong[kinds.index("add")]["counts"] = False
        self.check(log("slow", [(1000.0, BLUE)], "disconnected"), **{"pass": None}, verdict="not measured")
        self.check(wrong, **{"pass": None}); self.check([], **{"pass": None})
        # Events can reach the server in another order, and a crash can cut the last line off.
        self.assertEqual(cart.score([whole[0], *reversed(whole[1:-1]), whole[-1]]), cart.score(whole))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cart.jsonl"; path.write_text("".join(json.dumps(e) + "\n" for e in whole[:-1]) + '{"kind": "resu')
            self.check(cart.read(path), **{"pass": None}, added=2)

    def test_a_page_opened_again(self):
        def twice(first, second):
            old = [{**e, "page": 0} for e in log("lost", first)[1:-1]]; new = log("lost", second); return [new[0], *old, *new[1:]]
        both = [(1000.0, BLUE), (1250.0, BLUE)]
        self.check(twice([], both), **{"pass": True}, added=1)
        self.check(twice([(900.0, BLUE)], both), **{"pass": None})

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
