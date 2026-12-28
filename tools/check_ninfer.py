"""Check the local profile with the real model, on a running ninfer server.

  python tools/check_ninfer.py [--turns 60] [--size 1280x736]

First it compares how fast the model types with the action grammar and without it.
Then the model clicks a green button that moves after every click. The screens are drawn here, so no
time goes into a real desktop. The report has the hits, how many tokens ninfer had to read in a turn, and
the time from the arrival of a screenshot to the complete action.

Use --turns 230 to reach the point where the oldest screenshots are collapsed.

The model does not answer the same way twice. At 1920x1088 it misjudged a button and then repeated the
mistake in about one run of ten, so repeat a bad run before you look for its cause.

The server is named by NINFER_URL, NINFER_MODEL and NINFER_API_KEY, as for live/local.sh. The
requests compete with its other users and can push their cached prompts out.
"""
import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "live"), str(ROOT / "ril")]
from backends import ninfer
import wire
from frame_codec import delta_frame
from session import now

STORY = "A text editor is open and focused. Type a story of about 300 words about a lighthouse, in one type! event."
GAME = ("Click the green Next button. It moves to a new place after each click: keep clicking it, "
        "one click for each screenshot, and never finish by yourself.")
BUTTON = 60, 24         # half of its width and height, in pixels
LETTERS = np.array(list("abcdefghijklmnopqrstuvwxyz"))


async def typing_speed(engine, grammar):
    """Tokens per second in one long type! event."""
    context = ninfer.Context(ninfer.Frames(engine))
    context.start((ROOT / "live/prompt.txt").read_text(encoding="utf-8"), False, "qwen4", "tool", "low")
    pieces, shown, _ = context.prompt(0, 0, say=STORY)
    prompt = context.parts(pieces, shown)
    sampling = {"temperature": 1.0, "top_p": .95, "top_k": 20}

    first = None
    async with asyncio.timeout(15):
        async for output in engine.generate(prompt, 300, sampling, thinking=True, grammar=grammar):
            first = first or now()
    return 1e3 * output.answer_tokens / (now() - first)


async def check_typing(engine):
    free, held = [], []
    for _ in range(2):
        free.append(await typing_speed(engine, None))
        held.append(await typing_speed(engine, ninfer.GRAMMAR))
    print(f"typed text   {max(held):.0f} tokens/s with the grammar, {max(free):.0f} without")
    assert max(held) > max(free) / 3, "the grammar slows typed text down: see GRAMMAR in live/backends/ninfer.py"


class Game:
    """A page of text with a green button."""

    task = GAME

    def __init__(self, w, h, seed=None):
        self.w, self.h = w, h
        self.random = np.random.default_rng(seed)
        self.move()

    def move(self):
        self.x = int(self.random.integers(80, self.w - 80))
        self.y = int(self.random.integers(40, self.h - 40))
        image = Image.new("RGB", (self.w, self.h), (240, 241, 244))
        draw = ImageDraw.Draw(image)
        for y in range(20, self.h - 20, 24):
            words = ("".join(self.random.choice(LETTERS, length)) for length in self.random.integers(3, 9, 24))
            draw.text((30, y), " ".join(words), fill=(90, 94, 104))
        dx, dy = BUTTON
        draw.rectangle((self.x - dx, self.y - dy, self.x + dx, self.y + dy), fill=(28, 150, 70))
        draw.text((self.x - 16, self.y - 6), "Next", fill="white")
        self.page = np.asarray(image)

    def is_hit(self, action):
        click = re.fullmatch(r"«click!(\d+),(\d+)(?:,\(.*\))?»", action)
        if not click:
            return False
        # The model's coordinates go up to 1279 and 735 whatever the size of the screen is.
        x = int(click[1]) * (self.w - 1) / 1279
        y = int(click[2]) * (self.h - 1) / 735
        return self.contains(x, y)

    def contains(self, x, y):
        return abs(x - self.x) <= BUTTON[0] and abs(y - self.y) <= BUTTON[1]


class Client:
    """The client's end of a session. It only collects the finished turns."""

    def __init__(self):
        self.turns = asyncio.Queue()

    def rtt(self):
        return 0.0

    def recv(self, ms):
        time.sleep(ms / 1e3)

    def send(self, kind, data):
        if kind == wire.LOG and "turn" in (message := json.loads(data)):
            # Capture these alongside the log. An idle prime can shrink the
            # history before the consumer gets a chance to inspect it.
            turn = message["turn"]
            turn["history"] = len(self.ctx.turns)
            turn["full_from"] = self.ctx.full_from
            self.turns.put_nowait(turn)


async def play(engine, turns, w, h, seed=None, *, replay_clock=False, game=None):
    """-> the turns as the session logs them, and how often the model did what"""
    if game is None:
        game = Game(w, h, seed)
    client, did, log = Client(), Counter(), []
    machine = "a Windows computer" if sys.platform == "win32" else "an Ubuntu Linux computer"
    options = {"dump": False, "machine": machine, "settle_ms": 0}
    if sys.platform == "win32":
        options.update(ninfer.windows_history(w, h))
    session = ninfer.Session(engine, client, ninfer.Frames(engine), options)
    client.ctx = session.ctx
    session._say(now(), 0, game.task)
    # An error in the session also ends the loop below.
    async with asyncio.TaskGroup() as group:
        group.create_task(session.run())
        before = None
        # Only the synthetic client clock is scripted in paired runs. A wait
        # keeps the previous action's time. Wall time would then put the speed
        # of the previous decode into the next prompt, changing the task.
        start = now()
        for n in range(turns):
            page = game.page
            if before is None:
                payload, base = wire.whole(page.tobytes()), wire.NONE
            else:
                payload, base = delta_frame(page, before, "", "")[1], n - 1
            captured = start + 400 * n if replay_clock else now()
            session._pixels(now(), wire.frame(n, captured, base, w, h, n, payload, 500, 500))
            before = page

            async with asyncio.timeout(20):
                turn = await client.turns.get()
            log.append(turn)
            if session.resting:
                # Sometimes the model has had enough, although the game has no end.
                did["stops"] += 1
                session._say(now(), 0, "Please go on clicking.")
            elif turn["text"] == "«noop!»":
                did["waits"] += 1
            elif game.is_hit(turn["text"]):
                did["hits"] += 1
                game.move()
            else:
                did["misses"] += 1
                print(f"  not on the button at {game.x},{game.y}: {turn['text']}")
            done = captured + 390 if replay_clock else now()
            session._ctrl(now(), wire.ctrl(did=n + 1, done=done))
        session.closed = True
        session.wake.set()
    return log, did


def report(log, did, w, h, *, check_accuracy=True):
    # Usually a turn goes on from the prompt before it. ninfer has to read more when a batch of
    # screenshots has become small, and nearly everything when the oldest ones have been collapsed.
    kinds = {"ordinary": [], "made small": [], "collapsed": []}
    for n, turn in enumerate(log[1:], 1):
        turn["read"] = turn["prompt"] - turn["cached"]
        prev = log[n - 1]
        # A trim can remove turns and leave cut unchanged.
        if turn["cut"] != prev["cut"] or turn["history"] != prev["history"] + 1:
            kinds["collapsed"].append(turn)
        elif turn["full_from"] != prev["full_from"]:
            kinds["made small"].append(turn)
        else:
            kinds["ordinary"].append(turn)

    counts = ", ".join(f"{count} {what}" for what, count in did.items())
    print(f"session      {len(log)} turns: {counts}; the prompt grew to {max(turn['prompt'] for turn in log)} tokens")
    for name, turns in kinds.items():
        if turns:
            read = [turn["read"] for turn in turns]
            first = [turn["first"] - turn["got"] for turn in turns]
            complete = [turn["end"] - turn["got"] for turn in turns]
            print(f"  {name:10} {len(turns):3} turns   read: median {median(read):.0f}, most {max(read)} tokens"
                  f"   frame to first token: median {median(first):.0f}, longest {max(first):.0f} ms"
                  f"   frame to complete action: median {median(complete):.0f}, longest {max(complete):.0f} ms")

    room_for_words = 280
    read = median(turn["read"] for turn in kinds["ordinary"])
    assert read < ninfer.image_tokens(w, h) + room_for_words, "ninfer did not go on from the prompt before"
    clicks = did["hits"] + did["misses"]
    if did["hits"] < max(.8 * clicks, len(log) / 2):
        if check_accuracy:
            raise AssertionError("the clicks miss the button")
        print("  Accuracy below the benchmark threshold. Retaining these turns for paired comparison.")


async def main(turns, size, seed=None):
    w, h = map(int, size.split("x"))
    if seed is None:
        seed = int(time.time())
    print(f"test screens {w}x{h}, seed {seed}")
    async with ninfer.client() as engine:
        await check_typing(engine)
        report(*await play(engine, turns, w, h, seed), w, h)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable Python assertions for these checks")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--turns", type=int, default=60)
    parser.add_argument("--size", default="1280x736", help="of the screens")
    parser.add_argument("--seed", type=int, help="repeat the same button positions and screen text")
    args = parser.parse_args()
    if args.turns < 2:
        parser.error("at least two turns are needed to test prompt reuse")
    asyncio.run(main(args.turns, args.size, args.seed))
