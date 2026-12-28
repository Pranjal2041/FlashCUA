"""Exercise the clock alignment and totals without a desktop or GPU."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from windows_latency import client_summary, measurements, receiver_clicks


class LatencyTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            dict(kind="open", monotonic_ms=5000),
            dict(kind="frame", n=4, requested=8, taken=10, captured=41, present_wait=30),
            dict(kind="turn", n=2, frame=4, got=5041.25, prompt=3820, cached=2820),
            dict(kind="server", ninfer=dict(turn=2, request=26, begin=5041.5, headers=5043.5,
                                            first=5347.5, last=5417.5)),
            dict(kind="step", act=2, step=["event", "click"], got=417.75, done=418.5),
        ]
        self.native = [
            dict(request=dict(request_id=26), result=dict(prompt_tokens=3820, prefix_cache_hit_tokens=2820),
                 timings_seconds=dict(prepare=.0005, vision=.1, prefill=.2, ttft=.304, decode=.08))
        ]
        self.clicks = [dict(act=2, frame=4, at_ms=420.25, hit=True)]

    def test_end_to_end_and_overlapping_decode(self):
        row, = measurements(self.events, self.native, self.clicks)
        self.assertEqual(row["capture_and_transfer"], 1.25)
        self.assertEqual(row["request_overhead"], 1.5)
        self.assertEqual(row["capture_to_receipt"], 412.25)
        self.assertEqual(row["active_to_submit"], 6.5)
        self.assertEqual(row["active_to_receipt"], 8.25)
        self.assertEqual(row["residual_to_receipt"], 12.25)
        self.assertEqual(row["outside_model_wall"], 42.25)
        self.assertEqual(row["return_and_input"], 2.75)
        self.assertEqual(row["first_delta_to_action"], 70)
        self.assertEqual(row["decode"], 80)

    def test_mismatched_traces(self):
        self.native[0]["result"]["prefix_cache_hit_tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "disagree at action 2"):
            list(measurements(self.events, self.native, self.clicks))

    def test_ordinary_app_reports_submission_without_claiming_target_receipt(self):
        self.events.append(dict(kind="act", act=2, frame=4))
        row, = measurements(self.events)
        self.assertEqual(row["capture_to_headers"], 5.5)
        self.assertEqual(row["active_to_submit"], 6.5)
        self.assertEqual(row["capture_to_submit"], 410.5)
        for key in ("active_to_receipt", "outside_model_wall", "hit", "vision", "history_prefill"):
            self.assertNotIn(key, row)
        profiled, = measurements(self.events, self.native)
        self.assertEqual(profiled["vision"], 100)
        self.assertEqual(profiled["active_to_submit"], 6.5)
        self.assertNotIn("active_to_receipt", profiled)

    def test_summary_reports_separate_wait_and_submission_costs(self):
        self.assertEqual(client_summary(self.events), (0, []))
        self.events.append(dict(kind="act", act=2, frame=4))
        count, stages = client_summary(self.events)
        self.assertEqual(count, 1)
        result = {label: (median, p95) for label, median, p95 in stages}
        self.assertEqual(result["Desktop wait"], (30, 30))
        self.assertEqual(result["Active capture"], (1, 1))
        self.assertEqual(result["Local handoff"], (.25, .25))
        self.assertEqual(result["Active overhead"], (6.5, 6.5))
        self.assertEqual(result["Total to submission"], (410.5, 410.5))

    def test_app_skips_failed_and_compound_actions(self):
        self.events.append(dict(kind="act", act=2, frame=4))
        self.events[4]["error"] = "cancelled"
        self.assertEqual(list(measurements(self.events)), [])
        del self.events[4]["error"]
        self.events.append(dict(kind="step", act=2, step=["event", "type"]))
        self.assertEqual(list(measurements(self.events)), [])
        with self.assertRaisesRegex(ValueError, "one successful click"):
            list(measurements(self.events, self.native, self.clicks))

    def test_app_and_grid_without_native_timings_report_unhidden_wait(self):
        self.events.append(dict(kind="act", act=2, frame=4))
        self.events.append(dict(kind="server", prefix=dict(turn=2, request=25,
                                                           headers=5001.25, closed=5041.5)))
        row, = measurements(self.events)
        self.assertTrue(row["rebuild"])
        self.assertEqual(row["history_stream_wait"], .25)
        self.assertEqual(row["active_to_submit"], 6.25)
        grid, = measurements(self.events, None, self.clicks)
        self.assertEqual(grid["active_to_receipt"], 8)
        self.assertNotIn("residual_to_receipt", grid)

    def test_decode_before_first_visible_delta_and_after_action(self):
        self.events[3]["ninfer"]["decode_ms"] = 72
        row, = measurements(self.events, self.native, self.clicks)
        self.assertEqual(row["residual_to_receipt"], 10.25)
        self.assertEqual(row["decode_to_action"], 72)
        self.assertEqual(row["first_delta_to_action"], 70)
        self.assertEqual(row["decode"], 80)

    def test_charge_only_the_unhidden_part_of_a_rebuild(self):
        self.native.append(dict(request=dict(request_id=25),
                                timings_seconds=dict(vision=.1, prefill=.3)))
        self.events.append(dict(kind="server", prefix=dict(turn=2, request=25,
                                                           headers=5001.25, closed=5411.25)))
        trace = self.events[3]["ninfer"]
        for name in ("begin", "headers", "first", "last"):
            trace[name] += 370
        self.events[4]["got"] += 370
        self.events[4]["done"] += 370
        self.clicks[0]["at_ms"] += 370
        row, = measurements(self.events, self.native, self.clicks)
        self.assertEqual(row["history_stream_wait"], 370)
        self.assertEqual(row["dispatch"], .25)
        self.assertEqual(row["capture_to_receipt"], 782.25)
        self.assertEqual(row["active_to_receipt"], 8.25)
        self.assertEqual(row["residual_to_receipt"], 22.25)
        self.assertEqual(row["outside_model_wall"], 19)

    def test_early_input_fails(self):
        self.clicks[0]["at_ms"] = 411
        with self.assertRaisesRegex(ValueError, "Invalid single-click timing"):
            list(measurements(self.events, self.native, self.clicks))

    def test_separate_receiver_includes_native_and_translated_input(self):
        self.events.append(dict(kind="act", act=2, frame=4))
        receipt = dict(pressed=5.430, pointer=5.420, mouse=5.4295, hit=True)
        clicks = receiver_clicks(self.events, [receipt])
        row, = measurements(self.events, self.native, clicks)
        self.assertAlmostEqual(row["active_to_pointer"], 8)
        self.assertAlmostEqual(row["active_to_mouse"], 17.5)
        self.assertAlmostEqual(row["active_to_receipt"], 18)
        self.assertAlmostEqual(row["pointer_to_mouse"], 9.5)
        with self.assertRaisesRegex(ValueError, "Cannot pair"):
            list(receiver_clicks(self.events, []))
        with self.assertRaisesRegex(ValueError, "clocks disagree"):
            list(receiver_clicks(self.events, [dict(receipt, pressed=65)]))
        with self.assertRaisesRegex(ValueError, "Invalid pointer"):
            list(measurements(self.events, self.native,
                              receiver_clicks(self.events, [dict(receipt, pointer=5.432)])))

    def test_thumbnail_done_during_redraw_is_not_charged_twice(self):
        self.events.append(dict(kind="server", prefix=dict(turn=2, request=25, thumbnail=True,
                                                           headers=5010, closed=5022)))
        self.native.append(dict(request=dict(request_id=25), timings_seconds=dict(vision=.011, prefill=0)))
        row, = measurements(self.events, self.native, self.clicks)
        self.assertEqual(row["thumbnail_vision"], 11)
        self.assertEqual(row["thumbnail_wait"], 0)
        self.assertEqual(row["history_vision"], 0)
        self.assertEqual(row["active_to_receipt"], 8.25)
        self.assertEqual(row["outside_model_wall"], 31.25)

    def test_server_receipt_and_admission_use_same_clock(self):
        trace = self.events[3]["ninfer"]
        trace.update(received=5042, prepared=5043)
        row, = measurements(self.events, self.native, self.clicks)
        self.assertEqual(row["capture_to_ninfer"], 4)
        self.assertEqual(row["wall_to_ninfer"], 34)
        self.assertEqual(row["capture_to_admission"], 5)
        self.assertEqual(row["headers_back"], .5)
        trace["received"] = 0
        with self.assertRaisesRegex(ValueError, "clocks disagree"):
            list(measurements(self.events, self.native, self.clicks))
