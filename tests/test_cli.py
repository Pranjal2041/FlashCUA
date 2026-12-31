"""Desktop client checks without a display, a server or model weights."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live"))
import cli
import wire


class BatchTest(unittest.TestCase):
    def test_colliding_ids_keep_separate_reports_across_resume(self):
        def run(a, task, out, *args):
            return dict(task=task, status="done", seconds=1, dir=str(out))

        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "one", side_effect=run) as one, patch.object(cli.time, "sleep"):
            root = Path(tmp)
            tasks = root / "tasks.jsonl"
            ids = ["cart/1", "cart-1", "cart-1-2", "搜索", "结算"]
            tasks.write_text("".join(json.dumps(dict(id=i, task=i)) + "\n" for i in ids))
            a = SimpleNamespace(file=tasks, out=root, relay="test", timeout=1, only=ids[0])
            desk = SimpleNamespace(name="test")
            cli.run_batch(a, {}, desk, None)
            a.only = None
            cli.run_batch(a, {}, desk, None)
            self.assertEqual(one.call_count, len(ids))
            results = list(map(json.loads, (root / "results.jsonl").read_text().splitlines()))
            self.assertEqual(Path(results[0]["dir"]), root / "cart-1")
            page = (root / "index.html").read_text(encoding="utf-8")
            for r in results:
                out = Path(r["dir"])
                self.assertEqual(json.loads((out / "run.json").read_text())["id"], r["id"])
                self.assertIn(f"href='{out.name}/index.html'>{r['id']}</a>", page)

    def test_duplicate_id_is_rejected_before_running(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "one") as one:
            tasks = Path(tmp) / "tasks.jsonl"
            tasks.write_text('{"task":"first"}\n{"id":"0","task":"second"}\n')
            a = SimpleNamespace(file=tasks, out=tmp, relay="test", timeout=1, only=None)
            with self.assertRaisesRegex(SystemExit, "duplicate task id"):
                cli.run_batch(a, {}, SimpleNamespace(name="test"), None)
            one.assert_not_called()


class FrameTest(unittest.TestCase):
    def test_unknown_recording_mode_does_not_silently_disable_screenshots(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "recording mode"):
            cli.Run(SimpleNamespace(frames="changes"), "test", Path(tmp), None, None)

    def test_action_finishing_during_frame(self):
        # An action on frame 0 completes either while taking frame 1 or
        # while sending it. Only frame 2 can show the result in either case.
        for phase in ("capture", "send"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as tmp:
                sent = []
                pixels = np.zeros((32, 32, 3), dtype=np.uint8)

                def look():
                    taken = time.perf_counter()
                    if len(sent) == 1 and phase == "capture":
                        run.carried(1, time.perf_counter())
                    return pixels, taken

                def send(kind, data):
                    if kind != wire.FRAME:
                        return
                    sent.append(wire.parse_frame(data)[5])
                    if len(sent) == 1:
                        run.kick.set()
                    elif len(sent) == 2 and phase == "send":
                        run.carried(1, time.perf_counter())
                    elif len(sent) == 3:
                        run.finish("done")

                desk = SimpleNamespace(name="test", W=32, H=32, size=(32, 32),
                                       look=look, pointer=lambda: None, grab=lambda: None)
                run = cli.Run(SimpleNamespace(frames="none"), "test", Path(tmp), desk, None)
                run.link = SimpleNamespace(waiting=lambda: False, send=send, close=lambda: None)
                with patch.object(cli.time, "sleep"):
                    result = run.play(5)
                self.assertEqual(result["changed"], 1)
                self.assertEqual(result["saved"], 0)
                events = (Path(tmp) / "events.jsonl").read_text().splitlines()
                logged = [e["acted"] for e in map(json.loads, events) if e["kind"] == "frame"]
                self.assertEqual(sent, [0, 0, 1])
                self.assertEqual(logged, sent)


class RunReportTest(unittest.TestCase):
    def new_run(self, frames="none", hands=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        desk = SimpleNamespace(W=32, H=32, size=(32, 32), grab=lambda: Image.new("RGB", (32, 32)))
        run = cli.Run(SimpleNamespace(frames=frames), "test", Path(tmp.name), desk, hands)
        self.addCleanup(run.ev.close)
        return run

    def test_close_waits_only_when_drop_returns_an_event(self):
        for released in (None, Mock()):
            with self.subTest(released=released):
                run = self.new_run(hands=SimpleNamespace(drop=lambda: released))
                run.finish("done")
                run.close()
                if released is not None:
                    released.wait.assert_called_once_with()
                self.assertEqual(json.loads((run.out / "run.json").read_text())["status"], "done")

    def test_timeout_saves_final_screen_only_for_recorded_runs(self):
        for mode, frames, saved in (("changed", 1, True), ("all", 1, True), ("none", 1, False), ("all", 0, False)):
            with self.subTest(mode=mode, frames=frames), patch.object(cli.time, "sleep"):
                run = self.new_run(mode)
                run.link = Mock()
                run.stats["frames"] = frames
                run.finish("timeout")
                result = run.close()
                run.link.send.assert_called_once_with(wire.CTRL, wire.ctrl(stop=True))
                self.assertEqual(result["final_saved"], saved)
                self.assertEqual((run.out / "final.png").exists(), saved)

    def test_only_the_final_turn_log_is_accepted_after_completion(self):
        run = self.new_run(hands=Mock())
        run.on_act(1, 0, True, '«done!"ok"»', run.ms())

        def messages():
            # The input worker finishes while the receiver waits for the next packet.
            run.carried(1, time.perf_counter())
            yield wire.TOKENS, wire.tokens([(2, 0, True, '«click!30,20»'.encode())])
            yield wire.LOG, wire.ctrl(turn=dict(n=2))
            yield wire.LOG, wire.ctrl(turn=dict(n=1, prompt=157, tokens=6))

        run.link = Mock()
        run.link.recv.side_effect = messages()
        run.receive()
        run.close()
        events = list(map(json.loads, (run.out / "events.jsonl").read_text().splitlines()))
        self.assertEqual([e["act"] for e in events if e["kind"] == "act"], [1])
        self.assertEqual([e["n"] for e in events if e["kind"] == "turn"], [1])
        self.assertIn("157 / 6", (run.out / "index.html").read_text())

    def test_missing_turn_log_cannot_hold_the_connection_open(self):
        run = self.new_run()
        run.link = Mock()
        run.ms = Mock(return_value=0)
        run.acted = 1
        run.completed("answer", "ok")

        def recv(timeout):
            self.assertGreater(timeout, 0)
            run.ms.return_value += timeout
            return wire.LOG, wire.ctrl(turn=dict(n=2))

        run.link.recv.side_effect = recv
        run.receive()
        run.link.recv.assert_called_once_with(100)
        self.assertEqual(run.close()["status"], "answer")
