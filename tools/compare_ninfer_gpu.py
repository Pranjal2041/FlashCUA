"""Compare GPU kernels and MTP settings in a single Windows NInfer build on generated or recorded screens.

Run with the project Python. The service starts afresh for each case. This never
captures the desktop or sends mouse input. Only the benchmark fixes sampling seeds.
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "live"), str(ROOT / "ril")]
import windows
import check_ninfer
from backends import ninfer


class RecordedGrid(check_ninfer.Game):
    """Replay the saved frame of each successful grid click. Never submit input."""

    def __init__(self, folder, turns):
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        grid = json.loads((folder / "grid.json").read_text(encoding="utf-8"))
        self.task = run["task"]
        self.w, self.h = grid["screen"]
        self.pitch = grid["cell_pixels"]
        self.left, self.top = grid["left"], grid["top"]
        hits = [c for c in grid["clicks"] if c["hit"]]
        if len(hits) < turns or [c["target"] for c in hits] != grid["targets"][:len(hits)]:
            raise ValueError("Expected a Windows grid recording with a hit for every requested target")
        if run["size"] != [1280, 736] or run["screen"] != grid["screen"] or run["units"] != [1279, 735]:
            raise ValueError("Expected a 1280x736 grid run with matching screen geometry")
        self.frames = iter((folder / "frames" / f"{c['frame']:06d}.jpg", c["target"]) for c in hits[:turns])
        self.move()

    def move(self):
        frame = next(self.frames, None)
        if frame is None:
            return
        path, self.target = frame
        with Image.open(path) as image:
            if image.size != (1280, 736):
                raise ValueError(f"Unexpected grid image size in {path}")
            self.page = np.asarray(image.convert("RGB"))
        # The native test has 16 columns and scales coordinates to the full screen.
        row, col = divmod(self.target, 16)
        self.x = self.left + (col + .5) * self.pitch
        self.y = self.top + (row + .5) * self.pitch

    def contains(self, x, y):
        col = (round(x) - self.left) // self.pitch
        row = (round(y) - self.top) // self.pitch
        return 0 <= col < 16 and 0 <= row < 16 and 16 * row + col == self.target


class Replay(ninfer.Engine):
    def __init__(self, seed):
        super().__init__(os.environ["NINFER_URL"], os.environ["NINFER_MODEL"], os.environ["NINFER_API_KEY"])
        self.seed = seed
        self.answers = {}

    async def _ask(self, options, prompt):
        if options.get("stream"):
            options = dict(options, seed=self.seed)
            self.seed += 1
        return await super()._ask(options, prompt)

    async def _events(self, response):
        key = int(response.headers["X-FlashCUA-Request"])
        async for event in super()._events(response):
            choice = event["choices"][0]
            if choice.get("token_ids"):
                self.answers[key] = choice["token_ids"]
            yield event


async def play(args):
    async with Replay(args.sample_seed) as engine:
        await engine.check()
        game = RecordedGrid(args.grid_run, args.turns) if args.grid_run else None
        log, actions = await check_ninfer.play(engine, args.turns, 1280, 736, args.seed,
                                               replay_clock=True, game=game)
        # Keep even low-accuracy seeds. Dropping them biases the performance
        # results, and we still require every token (including misses) to match.
        check_ninfer.report(log, actions, 1280, 736, check_accuracy=False)
        if len(engine.answers) != args.turns:
            raise RuntimeError(f"Expected {args.turns} final token sequences, got {len(engine.answers)}")
        return engine.answers, [turn["stamp"] for turn in log]


def read_results(path, answers, stamps):
    records = {}
    for line in (path / "timings.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["event"] == "request_done":
            records[event["request"]["request_id"]] = event
    results = []
    for (key, ids), stamp in zip(answers.items(), stamps, strict=True):
        event = records[key]
        r, t = event["result"], event["timings_seconds"]
        results.append(dict(stamp=stamp, ids=ids, prompt=r["prompt_tokens"], new=r["computed_prefill_tokens"],
                            generated=r["completion_tokens"], seed=event["request"]["sampling"]["seed"],
                            seconds=t, staged=event["vision_overlay"]["staged_bytes"]))
    return results


def compare(before, after):
    if not before or len(before) != len(after):
        raise RuntimeError("Unpaired turns")
    for turn, (a, b) in enumerate(zip(before, after), 1):
        for key in ("seed", "stamp", "ids", "generated", "prompt", "new", "staged"):
            if a[key] != b[key]:
                raise RuntimeError(f"Turn {turn} differs in {key}")
    print(f"Matched token IDs and prompt reuse on all {len(before)} turns.")


def report(label, rows):
    # First prompts and rebuilds are shown separately. The first output
    # token is sampled by prefill, just as in NInfer's own decode rate.
    normal = [r for r in rows if 920 <= r["new"] <= 1024]
    if not normal:
        raise RuntimeError("No single-screenshot turns")
    print(f"{label}   {len(normal)} single-screen turns of {len(rows)}")
    for stage in ("vision", "prefill", "decode", "ttft", "total"):
        ms = median(r["seconds"][stage] for r in normal) * 1000
        print(f"  {stage:8} {ms:7.2f} ms median", end="")
        if stage in ("prefill", "decode"):
            tokens = [r["new"] if stage == "prefill" else r["generated"] - 1 for r in normal]
            seconds = [r["seconds"][stage] for r in normal]
            rates = [n / t for n, t in zip(tokens, seconds) if n > 0 and t > 0]
            print(f"   {median(rates):7.1f} tok/s median   {sum(tokens) / sum(seconds):7.1f} aggregate", end="")
        print()
    print(f"  All turns including initial and rebuilds   {sum(r['seconds']['total'] for r in rows):.3f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=24)
    parser.add_argument("--seed", type=int, default=3090, help="screen generator seed")
    parser.add_argument("--grid-run", type=Path, help="replay a saved Windows grid run instead of generated buttons")
    parser.add_argument("--sample-seed", type=int, default=59000, help="first sampling seed")
    parser.add_argument("--pairs", type=int, default=1, help="alternate the run order across pairs")
    parser.add_argument("--compare", choices=("all", "kernels", "drafting"), default="all",
                        help="compare the complete profiles, just the kernels at three drafts, "
                             "or just the draft settings with optimized kernels")
    args = parser.parse_args()
    if args.turns < 3 or args.pairs < 1 or args.seed < 0 or args.sample_seed < 0:
        parser.error("use at least three turns, one pair and nonnegative seeds")
    windows.check_ports("benchmark")
    root = ROOT / ".build" / "gpu" / f"compare-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    print(f"NInfer logs in {root}")
    mode = windows.vision_residency()
    print(f"Vision weights use {mode} mode throughout.")
    os.environ.update(LIVE_PROFILE="1", NINFER_VISION_RESIDENCY=mode)
    # The extra reference encodings would invalidate latency measurements.
    os.environ.pop("NINFER_FLASHCUA_VERIFY_BATCH", None)
    samples = {"original": [], "optimized": []}
    for i in range(args.pairs):
        pair = {}
        for label in list(samples)[::1 if i % 2 == 0 else -1]:
            path = root / f"{i}-{label}"
            path.mkdir(parents=True)
            kernels = label == "optimized" or args.compare == "drafting"
            drafting = label == "optimized" and args.compare != "kernels"
            os.environ.update(LIVE_RUN=str(path), NINFER_FLASHCUA_AMPERE="1" if kernels else "0",
                              NINFER_DRAFT_TOKENS="5" if drafting else "3",
                              NINFER_DRAFT_MIN_P="0.75" if drafting else "0")
            print(f"Pair {i + 1} {label}   optimized kernels {kernels}   "
                  f"MTP {'up to 5, cutoff 0.75' if drafting else 'fixed 3'}")
            with windows.inference(path):
                answers, stamps = asyncio.run(play(args))
            pair[label] = read_results(path, answers, stamps)
            samples[label].extend(pair[label])
        compare(pair["original"], pair["optimized"])
    for label, rows in samples.items():
        report(label, rows)


if __name__ == "__main__":
    main()
