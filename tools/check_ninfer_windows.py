"""Integration checks for the FlashCUA Windows NInfer build. Run against a local test server."""
import asyncio
import os
from pathlib import Path
import secrets
import sys

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live"))
from backends import ninfer
from session import Frame


async def check(engine):
    base = engine.url
    route = base + ninfer.ROUTE
    model = engine.model
    args = {"model": model, "temperature": 0.0, "max_tokens": 64,
            "stream": True, "timings_per_token": True, "starts_in_reasoning": False}
    if engine.headers:
        async with aiohttp.ClientSession() as guest:
            async with guest.post(route, json={"model": model, "prompt": ["hello"]}) as reply:
                assert reply.status in (401, 403), reply.status

    # Do not let serialized input change the public chat route or vice versa.
    async with engine.http.post(base + "/v1/chat/completions",
                                json={"model": model, "messages": [{"role": "user", "content": "Hello."}],
                                      "max_tokens": 4}) as reply:
        assert reply.status == 200, await reply.text()
        assert "token_ids" not in (await reply.json())["choices"][0]

    def image():
        ident = secrets.token_hex(16)
        return Frame(1, 0, 448, 256, 0, ident, None, 0, sent=True, raw=bytes([29, 151, 72]) * 448 * 256)

    f = image()
    ref = engine._as_json(f, {})
    name = "ninfer-flashcua-" + secrets.token_hex(16)
    for bad in ([], [[-1]], [[2**32]], [dict(ref, width=0)], [dict(ref, height=33)],
                [dict(ref, pixels={"shared_memory": "unrelated", "offset": 0})],
                [dict(ref, pixels={"shared_memory": name[:-1] + "x", "offset": 0})],
                [dict(ref, pixels={"shared_memory": name, "offset": 1, "immutable": True})],
                [dict(ref, pixels={"shared_memory": name, "offset": 0, "immutable": "true"})],
                [dict(ref, pixels={"shared_memory": name, "offset": 2**31})]):
        async with engine.http.post(route, json={**args, "prompt": bad}) as reply:
            assert reply.status == 400, (bad, reply.status, await reply.text())

    prefix = ["<|im_start|>user\n<|vision_start|>", f, "<|vision_end|>\nSay OK.<|im_end|>\n",
              ninfer.CACHE_MARK, "<|im_start|>assistant\n<think></think>"]
    try:
        await engine._post(args, prefix)
    except ninfer.NinferError as error:
        assert error.status == 409, error
    else:
        raise AssertionError("An image that was never uploaded was accepted")

    async def stream(parts, word="OK"):
        opts = {**args, "structured_outputs": {"grammar": f'root ::= "«answer!\\"{word}\\"»"'}}
        response = await engine._ask(opts, parts)
        engine.can_preencode = response.headers.get("X-FlashCUA-Preencode") == "1"
        answer = ninfer.Answer(False)
        chunks = 0
        async with response:
            async for event in engine._events(response):
                chunks += bool(answer.add(event))
                if answer.finished:
                    break
        assert answer.text == f'«answer!"{word}"»' and chunks > 1, (answer.text, chunks)
        ids = event["choices"][0]["token_ids"]
        assert answer.finished and answer.tokens and answer.tokens == ids[:-1]
        assert all(type(n) is int for n in ids)
        assert answer.answer_tokens == len(ids), (answer.answer_tokens, ids)
        return answer

    first = await stream(prefix)  # retry the 409 with a real Win32 mapping
    assert f.sent and first.prompt_tokens
    if os.getenv("NINFER_FLASHCUA_PREENCODE") == "1":
        assert engine.can_preencode
    if engine.can_preencode:
        # Image-only work between two replies should leave the endpoint
        # in place and generate no tokens of its own.
        thumbnail = image()
        thumbnail.sent = False
        trace = await engine.preencode(thumbnail)
        assert trace["thumbnail"] and trace["request"] and thumbnail.sent
        for parts in (["text"], [ref, ref], [ref, "text"]):
            async with engine.http.post(route, json={"model": model, "preencode": True,
                                        "max_tokens": 1, "prompt": parts}) as reply:
                assert reply.status == 400, (reply.status, await reply.text())
    extra = "<|im_end|>\n<|im_start|>user\nAgain.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    second = await stream([*prefix, first, extra])  # id only plus the actual sampled token ids
    assert second.prompt_tokens > first.prompt_tokens
    if engine.can_preencode:
        assert second.cached_tokens >= first.prompt_tokens, second.cached_tokens
        print("Verified thumbnail pre-encoding between two turns with an intact prompt cache.")
    # A cached syntax check must never approve a different grammar or
    # return a matcher that still holds the last response's state.
    async with engine.http.post(route, json={**args, "prompt": ["hello"],
                                             "structured_outputs": {"grammar": 'root ::= "broken'}}) as reply:
        assert reply.status == 400, (reply.status, await reply.text())
    repeated = await stream(prefix, "NO")
    assert repeated.prompt_tokens == first.prompt_tokens
    # An exact text hit must still fit in the remaining context. Changing
    # one piece must leave the other pieces' token boundaries intact.
    extra_words = " More text. Ω 漢字" * 16
    changed = await stream([*prefix[:2], prefix[2] + extra_words, *prefix[3:]])
    assert changed.prompt_tokens > first.prompt_tokens
    repeated = await stream(prefix)
    assert repeated.prompt_tokens == first.prompt_tokens
    async with engine.http.post(route, json={"model": model, "max_tokens": 1,
                                "prompt": [[0] * (engine.context - 1), prefix[2]]}) as reply:
        assert reply.status == 400, (reply.status, (await reply.text())[:200])
    print(f"Verified image retry, id reuse, streamed grammar, {len(first.tokens)} answer tokens and chat route.")

    # A local screen is published once. Close the client's mapping, then
    # reuse the image id with a different prefix that can't hit the old KV.
    from win32desk import ScreenMap
    screen = image()
    pixels = ScreenMap.allocate(screen.w, screen.h)
    pixels[:] = [189, 68, 54]
    pixels.setflags(write=False)
    screen.raw = memoryview(pixels).cast("B")
    screen.sent = False
    with ninfer.shared_pixels([screen]) as places:
        assert places[screen.ident]["immutable"]
    await stream([prefix[0], screen, *prefix[2:]])
    assert screen.sent
    screen.raw.release()
    screen.raw = None
    section = pixels.base
    del pixels
    section.close()
    await stream(["<|im_start|>user\nInspect this picture.\n<|vision_start|>", screen, *prefix[2:]])
    print("Verified immutable screenshot reuse after the client closed its mapping.")

    # Force cancellation while the server is still decoding. The next call
    # must be usable without restarting the process or opening a new client.
    long = ["<|im_start|>user\nWrite 500 numbers, starting at 1.<|im_end|>\n<|im_start|>assistant\n<think></think>"]
    gen = engine.generate(long, 1024, {"temperature": 0.0}, thinking=False)
    try:
        first_chunk = await anext(gen)
        assert first_chunk.text and not first_chunk.finished
    finally:
        await gen.aclose()
    await stream(prefix)
    print("Verified stream cancellation and a subsequent successful request.")

    if os.getenv("NINFER_FLASHCUA_VERIFY_BATCH") == "1":
        # The native checker runs the same pixels through the original
        # single-image ops and requires identical BF16 results. Give each
        # picture a new ID, even when its contents match an earlier test.
        import numpy as np
        rng = np.random.default_rng(3090)
        for count in (1, 2, 4, 8):
            w, h = (1280, 736) if count == 1 else (448, 256)
            parts = ["<|im_start|>user\n"]
            for i in range(count):
                rgb = rng.integers(0, 256, (h, w, 3), np.uint8)
                picture = Frame(i, 0, w, h, 0, secrets.token_hex(16), None, 0,
                                raw=memoryview(rgb).cast("B"))
                parts.extend(["<|vision_start|>", picture, "<|vision_end|>"])
            parts.extend(["\nSay OK.<|im_end|>\n", "<|im_start|>assistant\n<think></think>"])
            await stream(parts)
        print("Submitted the full screenshot and 2, 4 and 8 image batches for native comparison.")


async def main():
    async with ninfer.client() as engine:
        async with asyncio.timeout(45):
            await check(engine)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable Python assertions for these checks")
    asyncio.run(main())
