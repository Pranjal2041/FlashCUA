"""Measure single-click turns in a Windows client session or guarded grid.

An ordinary client directory gives timings through input submission. For a
native breakdown, run with LIVE_PROFILE=1 and supply timings.jsonl as well.
This tool needs no GPU, screenshots or prompts to print a timing summary.
"""

import argparse
import json
from pathlib import Path
import statistics


def records(path):
    with path.open(encoding="utf8") as log:
        for line in log:
            if line.strip():
                yield json.loads(line)


def receiver_clicks(events, receipts):
    """Align a separate Windows receiver using the shared perf_counter clock."""
    origin = next(e["monotonic_ms"] for e in events if e["kind"] == "open")
    actions = {e["act"]: e["frame"] for e in events if e["kind"] == "act"}
    steps = [e for e in events if e["kind"] == "step" and e["step"][:2] == ["event", "click"]]
    if len(steps) != len(receipts):
        raise ValueError(f"Cannot pair {len(steps)} client clicks with {len(receipts)} target receipts")
    for step, receipt in zip(steps, receipts):
        n = step["act"]
        at = receipt["pressed"] * 1000 - origin
        if not -.03 <= at - step["got"] < 250:
            raise ValueError(f"Receiver and client clocks disagree at action {n}")
        click = dict(act=n, frame=actions[n], at_ms=at, hit=receipt["hit"])
        for kind in ("mouse", "pointer"):
            if kind in receipt:
                click[kind + "_ms"] = receipt[kind] * 1000 - origin
        yield click


def measurements(events, native=None, clicks=None):
    frames, turns, requests, prefixes, steps, engine = {}, {}, {}, {}, {}, {}
    actions, other = {}, set()
    origin = None
    for event in events:
        kind = event["kind"]
        if kind == "open":
            origin = event["monotonic_ms"]
        elif kind == "frame":
            frames[event["n"]] = event
        elif kind == "turn":
            turns[event["n"]] = event
        elif kind == "server" and "ninfer" in event:
            trace = event["ninfer"]
            requests[trace["turn"]] = trace
        elif kind == "server" and "prefix" in event:
            trace = event["prefix"]
            prefixes[trace["turn"]] = trace
        elif kind == "act":
            actions[event["act"]] = event["frame"]
        elif kind == "step":
            n = event["act"]
            if n in steps or event.get("error") or event["step"][:2] != ["event", "click"]:
                other.add(n)
            else:
                steps[n] = event
    if origin is None:
        raise ValueError("Missing local client's monotonic clock origin")
    for entry in native or ():
        if "timings_seconds" in entry:
            engine[entry["request"]["request_id"]] = entry

    if clicks is None:
        # An ordinary app can't observe input delivery in another process.
        # Report only complete turns with exactly one successful click.
        clicks = (dict(act=n, frame=frame) for n, frame in actions.items()
                  if n in steps and n not in other and n in requests and n in turns and frame in frames)
    previous = None
    for click in clicks:
        n = click["act"]
        if n in other:
            raise ValueError(f"Expected one successful click at action {n}")
        step, turn, r = steps[n], turns[n], requests[n]
        frame = frames[turn["frame"]]
        if turn["frame"] != click["frame"]:
            raise ValueError(f"Client and action frames disagree at action {n}")
        if native is not None:
            record = engine.get(r["request"])
            if not record or (record["result"]["prompt_tokens"] != turn["prompt"]
                             or record["result"]["prefix_cache_hit_tokens"] != turn["cached"]):
                raise ValueError(f"Client and NInfer traces disagree at action {n}")
            timing = {k: 1000 * v for k, v in record["timings_seconds"].items()}
        start = frame.get("requested", frame["taken"])
        setup = frame["taken"] - start
        wait = frame["present_wait"]
        capture = frame["captured"] - frame["taken"] - wait
        transport = turn["got"] - origin - frame["captured"]
        prefix = prefixes.get(n)
        prefix_vision = prefix_prefill = blocked = prefix_compute = prefix_during_capture = 0.
        thumbnail = prefix and prefix.get("thumbnail")
        if prefix:
            if native is not None:
                prior = engine[prefix["request"]]["timings_seconds"]
                prefix_vision, prefix_prefill = prior["vision"] * 1000, prior["prefill"] * 1000
            if prefix["closed"] > r["begin"]:
                raise ValueError(f"Overlapping NInfer requests at action {n}")
            # Count only the part of the history stream still running when
            # this picture arrived. Keep any pre-stream dispatch costs.
            def overlap(begin, duration):
                end = min(prefix["closed"], prefix["headers"] + duration)
                return max(0., end - max(prefix["headers"], begin))

            blocked = overlap(turn["got"], float("inf"))
            prefix_compute = overlap(turn["got"], prefix_vision + prefix_prefill)
            prefix_during_capture = overlap(origin + start, prefix_vision + prefix_prefill)
        dispatch = r["begin"] - turn["got"] - blocked
        headers = r["headers"] - r["begin"]
        # The last streamed action delta is what releases the input worker.
        # Tail tokens and native cleanup can finish after the target was hit.
        delivery = step["got"] + origin - r["last"]
        submit = step["done"] - step["got"]
        output = r["last"] - r["first"]
        if min(setup, wait, capture, transport, dispatch, headers, delivery, submit, output) < -.03:
            raise ValueError(f"Invalid single-click timing at action {n}")
        active = setup + capture + transport + dispatch + headers + delivery
        # NInfer's final decode timer can extend beyond the click. Use its
        # cumulative observation at the action delta. Older logs have only
        # the visible stream interval and charge early tokens to residual.
        decode = r.get("decode_ms", output)
        uncached = turn["prompt"] - turn["cached"]
        row = {
            "action": n,
            "request": r["request"],
            "uncached_tokens": uncached,
            "rebuild": bool(prefix and not thumbnail),
            "setup": setup,
            "wait_for_frame": wait,
            "capture": capture,
            "local_transfer": transport,
            "capture_and_transfer": capture + transport,
            "thumbnail_wait": blocked if thumbnail else 0.,
            "history_stream_wait": 0. if thumbnail else blocked,
            "dispatch": dispatch,
            "capture_to_headers": active - delivery,
            "decode_to_action": decode,
            "first_delta_to_action": output,
            "stream_to_action": r["last"] - r["headers"],
            "return": delivery,
            "submit_input": submit,
            "active_to_submit": active + submit,
            "capture_to_submit": step["done"] - start,
        }
        if native is not None:
            row.update(
                thumbnail_vision=prefix_vision if thumbnail else 0.,
                history_vision=0. if thumbnail else prefix_vision,
                history_prefill=prefix_prefill,
                ninfer_prepare=timing["prepare"],
                request_overhead=headers - timing["prepare"],
                vision=timing["vision"], prefill=timing["prefill"], decode=timing["decode"],
                engine_remainder=timing["ttft"] - timing["prepare"] - timing["vision"] - timing["prefill"],
            )
        if "prepared" in r:
            if not r["begin"] <= r["received"] <= r["prepared"] <= r["headers"]:
                raise ValueError(f"NInfer and client clocks disagree at action {n}")
            row.update(
                request_to_ninfer=r["received"] - r["begin"],
                capture_to_ninfer=setup + capture + transport + dispatch + r["received"] - r["begin"],
                wall_to_ninfer=r["received"] - origin - start,
                native_admission=r["prepared"] - r["received"],
                headers_back=r["headers"] - r["prepared"],
                capture_to_admission=setup + capture + transport + dispatch + r["prepared"] - r["begin"],
            )
        if "at_ms" in click:
            receive = click["at_ms"] - step["got"]
            if receive < -.03:
                raise ValueError(f"Invalid single-click timing at action {n}")
            wall = click["at_ms"] - start
            row.update(hit=click["hit"], input_to_receipt=receive, return_and_input=delivery + receive,
                       active_to_receipt=active + receive, capture_to_receipt=wall)
            for name in ("pointer", "mouse"):
                if name + "_ms" in click:
                    elapsed = click[name + "_ms"] - step["got"]
                    if not -.03 <= elapsed <= receive + .03:
                        raise ValueError(f"Invalid {name} timing at action {n}")
                    row["input_to_" + name] = elapsed
                    row["active_to_" + name] = active + elapsed
            if "pointer_ms" in click and "mouse_ms" in click:
                row["pointer_to_mouse"] = click["mouse_ms"] - click["pointer_ms"]
            if native is not None:
                remaining = wall - timing["vision"] - timing["prefill"] - decode
                row.update(residual_to_receipt=remaining - wait - prefix_compute,
                           outside_model_wall=remaining - prefix_during_capture)
            if previous is not None:
                row["between_clicks"] = click["at_ms"] - previous
            previous = click["at_ms"]
        yield row


def percentiles(values):
    p95 = statistics.quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
    return statistics.median(values), p95


def client_summary(events):
    """Single-click medians and p95s available to the app without native profiling."""
    rows = list(measurements(events))
    if not rows:
        return 0, []
    stages = [
        ("Desktop wait", "wait_for_frame"),
        ("Active capture", "capture"),
        ("Local handoff", "local_transfer"),
        ("Model stream", "stream_to_action"),
        ("Input submission", "submit_input"),
        ("Active overhead", "active_to_submit"),
        ("Total to submission", "capture_to_submit"),
    ]
    return len(rows), [(label, *percentiles([row[name] for row in rows])) for label, name in stages]


def summary(rows, label):
    if not rows:
        return
    print(f"\n{label} ({len(rows)} clicks, milliseconds)")
    print(f"{'Stage':24} {'mean':>9} {'median':>9} {'p95':>9} {'max':>9}")
    for name in dict.fromkeys(key for row in rows for key in row):
        if name in ("action", "request", "uncached_tokens", "hit", "rebuild"):
            continue
        values = [r[name] for r in rows if name in r]
        median, p95 = percentiles(values)
        count = f"  ({len(values)} samples)" if len(values) != len(rows) else ""
        print(f"{name:24} {statistics.mean(values):9.2f} {median:9.2f}"
              f" {p95:9.2f} {max(values):9.2f}{count}")


def report(directory, timings=None, receiver=None):
    grid = directory / "grid.json"
    run = json.loads((directory / "run.json").read_text(encoding="utf8"))
    if run.get("transport") != "local":
        raise ValueError("Expected a local NInfer client run")
    events = list(records(directory / "events.jsonl"))
    if receiver:
        clicks = receiver_clicks(events, json.loads(receiver.read_text(encoding="utf8"))["clicks"])
    else:
        clicks = json.loads(grid.read_text(encoding="utf8"))["clicks"] if grid.is_file() else None
    native = records(timings) if timings else None
    rows = list(measurements(events, native, clicks))
    if not rows:
        raise ValueError("No complete single-click turns in this run")
    w, h = run["size"]
    limit = w * h // 1024 + 256
    if clicks is None:
        print(f"{run['capture']} {w}x{h}, {len(rows)} single clicks submitted. Target receipt and hits unknown.")
    else:
        print(f"{run['capture']} {w}x{h}, {sum(row['hit'] for row in rows)}/{len(rows)} hits")
    print("Active includes setup, capture, dispatch, request through HTTP headers, streamed return and input.")
    print("History wait counts only the part of an earlier prefix stream blocking the new picture.")
    if native is not None and clicks is not None:
        print("Residual subtracts frame wait, vision, prefill (including unhidden history) and decode to action.")
        print("Outside-model wall time includes presentation waits, KV restores and first-token delays.")
        print("The two history overlaps are estimates from stream times and native vision and prefill totals.")
    summary(rows, "All clicks")
    summary(rows[:1], "First click")
    summary([r for r in rows[1:] if not r["rebuild"] and r["uncached_tokens"] <= limit],
            f"Incremental turns, at most {limit} uncached tokens")
    summary([r for r in rows[1:] if r["rebuild"] or r["uncached_tokens"] > limit],
            "Long prefills including history rebuilds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="local client or grid run directory")
    parser.add_argument("timings", nargs="?", type=Path, help="corresponding NInfer timings.jsonl, if available")
    parser.add_argument("--receiver", type=Path, help="packaged bar test from tools/windows_grid.py")
    args = parser.parse_args()
    report(args.directory, args.timings, args.receiver)
