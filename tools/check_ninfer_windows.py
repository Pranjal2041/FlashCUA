"""Integration checks for the FlashCUA Windows NInfer build. Run against a local test server."""
import asyncio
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

    async def stream(parts):
        opts = {**args, "structured_outputs": {"grammar": 'root ::= "«answer!\\"OK\\"»"'}}
        response = await engine._ask(opts, parts)
        answer = ninfer.Answer(False)
        chunks = 0
        async with response:
            async for event in engine._events(response):
                chunks += bool(answer.add(event))
                if answer.finished:
                    break
        assert answer.text == '«answer!"OK"»' and chunks > 1, (answer.text, chunks)
        ids = event["choices"][0]["token_ids"]
        assert answer.finished and answer.tokens and answer.tokens == ids[:-1]
        assert all(type(n) is int for n in ids)
        assert answer.answer_tokens == len(ids), (answer.answer_tokens, ids)
        return answer

    first = await stream(prefix)  # retry the 409 with a real Win32 mapping
    assert f.sent and first.prompt_tokens
    extra = "<|im_end|>\n<|im_start|>user\nAgain.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    second = await stream([*prefix, first, extra])  # id only plus the actual sampled token ids
    assert second.prompt_tokens > first.prompt_tokens
    print(f"Verified image retry, id reuse, streamed grammar, {len(first.tokens)} answer tokens and chat route.")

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


async def main():
    async with ninfer.client() as engine:
        async with asyncio.timeout(45):
            await check(engine)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable Python assertions for these checks")
    asyncio.run(main())
