"""Check the Windows GPU comparison without loading a model or using the desktop."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare_ninfer_gpu import RecordedGrid, compare, report


class ReplayTests(unittest.TestCase):
    def test_grid_advances_over_saved_hits_and_scales_to_the_native_screen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            run = dict(task="Click the blue square.", screen=[3840, 2160], units=[1279, 735], size=[1280, 736])
            clicks = [dict(target=0, frame=0, hit=False), dict(target=0, frame=2, hit=True),
                      dict(target=255, frame=5, hit=True)]
            grid = dict(screen=run["screen"], left=960, top=120, cell_pixels=120,
                        targets=[0, 255], clicks=clicks)
            (path / "run.json").write_text(json.dumps(run))
            (path / "grid.json").write_text(json.dumps(grid))
            (path / "frames").mkdir()
            for n, color in [(2, "black"), (5, "white")]:
                Image.new("RGB", (1280, 736), color).save(path / "frames" / f"{n:06d}.jpg")

            game = RecordedGrid(path, 2)
            self.assertEqual(game.task, run["task"])
            self.assertEqual(game.page.max(), 0)
            self.assertTrue(game.is_hit("«click!340,61»"))
            self.assertFalse(game.is_hit("«click!340,102»"))
            self.assertFalse(game.is_hit("«noop!»"))
            game.move()
            self.assertEqual(game.page.min(), 255)
            self.assertTrue(game.is_hit("«click!940,674»"))
            self.assertFalse(game.is_hit("«click!340,61»"))
            game.move()  # No completion frame is needed to time the final click.
            with self.assertRaises(ValueError):
                RecordedGrid(path, 3)
            grid["targets"].reverse()
            (path / "grid.json").write_text(json.dumps(grid))
            with self.assertRaises(ValueError):
                RecordedGrid(path, 2)

    def test_comparison_requires_identical_work_and_answers(self):
        row = dict(seed=44, stamp=390, ids=[4, 7], generated=2, prompt=4000, new=960, staged=0)
        for key in row:
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, f"Turn 1 differs in {key}"):
                compare([row], [{**row, key: None}])
        with self.assertRaisesRegex(RuntimeError, "Unpaired"):
            compare([row], [])

    def test_rates_exclude_cached_input_and_first_output_and_count_rebuild_time(self):
        seconds = dict(vision=.09, prefill=.16, decode=.04, ttft=.25, total=.29)
        rows = [dict(prompt=4000, new=960, generated=13, seconds=seconds),
                dict(prompt=8200, new=8200, generated=30, seconds=dict(total=1.5))]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            report("test", rows)
        self.assertIn("6000.0 tok/s", out.getvalue())
        self.assertIn("300.0 tok/s", out.getvalue())
        self.assertIn("1.790 s", out.getvalue())
