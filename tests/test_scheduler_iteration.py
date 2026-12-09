"""Exercise the iteration planner without loading an engine or allocating KV tensors."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path

from relicllm.scheduler.iteration import AdmissionRefused, IterationPlanner, SlotHandle, TickPlan


class TestIterationPlanner(unittest.TestCase):
    def next_tick(self, planner: IterationPlanner) -> TickPlan:
        tick = planner.plan_next()
        assert tick is not None
        return tick

    def test_admission_reserves_four_full_contexts(self) -> None:
        planner = IterationPlanner()
        window = 1_048_576
        with self.assertRaisesRegex(AdmissionRefused, "per-request limit"):
            planner.admit("too-long", window, 1)

        handles = [planner.admit(str(i), window - 128, 128) for i in range(4)]
        self.assertEqual(handles, [SlotHandle(str(i), i, 1) for i in range(4)])
        self.assertEqual(planner.live_count, 4)
        self.assertEqual(planner.reserved_positions, 4 * window)
        with self.assertRaisesRegex(AdmissionRefused, "slots are occupied"):
            planner.admit("extra", 1, 0)
        self.assertEqual(planner.live_count, 4)
        self.assertEqual(planner.reserved_positions, 4 * window)

    def test_admission_checks_total_budget_and_validates_inputs(self) -> None:
        planner = IterationPlanner(max_context_positions=8, total_kv_positions=12)
        first = planner.admit("a", 4, 3)
        with self.assertRaisesRegex(AdmissionRefused, "already live"):
            planner.admit("a", 1, 0)
        with self.assertRaisesRegex(AdmissionRefused, "only 5 of 12 total KV positions"):
            planner.admit("b", 2, 4)
        self.assertEqual(planner.reserved_positions, 7)
        second = planner.admit("b", 2, 3)
        self.assertEqual(second, SlotHandle("b", 1, 1))
        self.assertEqual(planner.reserved_positions, 12)
        for args in [("", 1, 1), ("c", 0, 1), ("c", 1, -1), ("c", 1.5, 1), ("c", True, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                planner.admit(*args)
        self.assertEqual(planner.live_count, 2)
        self.assertTrue(planner.cancel(first))
        self.assertEqual(planner.reserved_positions, 5)
        self.assertEqual(planner.admit("c", 7, 0), SlotHandle("c", 0, 2))
        self.assertEqual(planner.reserved_positions, 12)

    def test_invalid_configuration(self) -> None:
        for key, value in [
            ("max_live_requests", 0),
            ("max_context_positions", -1),
            ("total_kv_positions", 0),
            ("prefill_chunk_tokens", 1.5),
            ("max_decode_ticks_before_prefill", False),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                IterationPlanner(**{key: value})

    def test_prefill_emits_first_token_and_budget_tracks_outputs_not_kv_writes(self) -> None:
        planner = IterationPlanner(max_context_positions=8, prefill_chunk_tokens=2)
        handle = planner.admit("a", 5, 3)
        expected = [
            ("prefill", 0, 2, False),
            ("prefill", 2, 2, False),
            ("prefill", 4, 1, True),
            ("decode", 5, 1, True),
            ("decode", 6, 1, True),
        ]
        for i, row in enumerate(expected, 1):
            tick = self.next_tick(planner)
            self.assertEqual(tick.tick_id, i)
            (span,) = tick.spans
            self.assertEqual(span.handle, handle)
            self.assertEqual((tick.kind, span.start, span.length, span.emit), row)
            self.assertEqual(planner.reserved_positions, 8)
            self.assertEqual(planner.complete(tick), (handle,) if i == len(expected) else ())
        self.assertIsNone(planner.plan_next())
        self.assertEqual(planner.reserved_positions, 0)

    def test_zero_or_one_output_finishes_without_decode(self) -> None:
        for outputs in (0, 1):
            with self.subTest(outputs=outputs):
                planner = IterationPlanner(max_context_positions=3, prefill_chunk_tokens=4)
                handle = planner.admit("a", 3 - outputs, outputs)
                tick = self.next_tick(planner)
                (span,) = tick.spans
                self.assertEqual(tick.kind, "prefill")
                self.assertEqual((span.start, span.length, span.emit), (0, 3 - outputs, bool(outputs)))
                self.assertEqual(planner.complete(tick), (handle,))
                self.assertEqual(planner.live_count, 0)
                self.assertIsNone(planner.plan_next())

    def test_four_full_contexts_share_decode_ticks_without_padding(self) -> None:
        # Plan the real position counts, not actual tokens or model state.
        window = 1_048_576
        chunk = 128
        planner = IterationPlanner(prefill_chunk_tokens=chunk)
        budgets = [113, 117, 121, 125]
        prompts = [window - budget for budget in budgets]
        handles = [planner.admit(str(i), prompts[i], budgets[i]) for i in range(4)]
        consumed = [0] * 4
        emitted = [0] * 4
        saw_full_batch = False
        while (tick := planner.plan_next()) is not None:
            if tick.kind == "decode":
                slots = [span.slot for span in tick.spans]
                self.assertEqual(slots, sorted(set(slots)))
                self.assertEqual(slots, [i for i in range(4) if 0 < emitted[i] < budgets[i]])
                if len(slots) == 4:
                    # Staggered final prefill and prompt lengths give distinct absolute positions.
                    self.assertEqual(len({span.start for span in tick.spans}), 4)
                    saw_full_batch = True
            done = []
            for span in tick.spans:
                slot = span.slot
                self.assertEqual(span.handle, handles[slot])
                self.assertEqual(span.start, consumed[slot])
                if tick.kind == "decode":
                    self.assertEqual((span.length, span.emit), (1, True))
                    self.assertEqual(span.start, prompts[slot] + emitted[slot] - 1)
                else:
                    self.assertEqual(span.length, min(chunk, prompts[slot] - span.start))
                    self.assertEqual(span.emit, span.start + span.length == prompts[slot])
                consumed[slot] += span.length
                emitted[slot] += int(span.emit)
                self.assertLessEqual(consumed[slot], window)
                if emitted[slot] == budgets[slot]:
                    done.append(handles[slot])
            self.assertEqual(planner.complete(tick), tuple(done))
            self.assertEqual(planner.reserved_positions, sum(e < b for e, b in zip(emitted, budgets)) * window)
        self.assertTrue(saw_full_batch)
        self.assertEqual(consumed, [window - 1] * 4)
        self.assertEqual(emitted, budgets)
        self.assertEqual(planner.live_count, 0)

    def test_prefill_is_chunked_round_robin_with_a_bound_under_decode(self) -> None:
        planner = IterationPlanner(prefill_chunk_tokens=2, max_decode_ticks_before_prefill=2)
        decode = planner.admit("decode", 1, 100)
        planner.complete(self.next_tick(planner))
        a = planner.admit("a", 5, 0)
        b = planner.admit("b", 6, 0)
        for handle, start, length in [(a, 0, 2), (b, 0, 2), (a, 2, 2), (b, 2, 2), (a, 4, 1), (b, 4, 2)]:
            for _ in range(2):
                tick = self.next_tick(planner)
                self.assertEqual(tick.kind, "decode")
                self.assertEqual([span.handle for span in tick.spans], [decode])
                self.assertEqual(planner.complete(tick), ())
            tick = self.next_tick(planner)
            (span,) = tick.spans
            self.assertEqual(tick.kind, "prefill")
            self.assertEqual((span.handle, span.start, span.length, span.emit), (handle, start, length, False))
            self.assertEqual(planner.complete(tick), (handle,) if start == 4 else ())
        self.assertEqual(planner.live_count, 1)

    def test_only_the_original_pending_tick_can_be_committed(self) -> None:
        planner = IterationPlanner()
        handle = planner.admit("a", 1, 2)
        tick = self.next_tick(planner)
        with self.assertRaises(FrozenInstanceError):
            tick.tick_id = 9
        with self.assertRaises(FrozenInstanceError):
            tick.spans[0].start = 9
        self.assertEqual(json.loads(json.dumps(asdict(tick))), {
            "tick_id": 1,
            "kind": "prefill",
            "spans": [{"request_id": "a", "slot": 0, "epoch": 1, "start": 0, "length": 1, "emit": True}],
        })
        with self.assertRaisesRegex(RuntimeError, "still in flight"):
            planner.plan_next()
        clone = replace(tick)
        self.assertEqual(tick, clone)
        with self.assertRaisesRegex(RuntimeError, "not the current"):
            planner.complete(clone)
        self.assertEqual(planner.complete(tick), ())
        next_tick = self.next_tick(planner)
        with self.assertRaisesRegex(RuntimeError, "not the current"):
            planner.abort(tick)
        self.assertEqual(planner.complete(next_tick), (handle,))
        self.assertIsNone(planner.plan_next())

    def test_batched_stop_failure_and_cancellation_retire_only_their_rows(self) -> None:
        planner = IterationPlanner()
        handles = [planner.admit(str(i), 1, 10) for i in range(4)]
        while len((tick := self.next_tick(planner)).spans) < 4:
            self.assertEqual(planner.complete(tick), ())
        self.assertEqual(tick.kind, "decode")
        self.assertFalse(planner.cancel(handles[0]))
        self.assertEqual(planner.live_count, 4)
        self.assertEqual(planner.reserved_positions, 44)
        with self.assertRaises(AdmissionRefused):
            planner.admit("new", 1, 0)

        retired = planner.complete(tick, finished=(handles[1],), failed=(handles[2],))
        self.assertEqual(retired, tuple(handles[:3]))
        self.assertEqual(planner.live_count, 1)
        self.assertEqual(planner.reserved_positions, 11)
        next_tick = self.next_tick(planner)
        (span,) = next_tick.spans
        self.assertEqual(span.handle, handles[3])
        self.assertEqual(span.start, tick.spans[3].start + 1)
        self.assertEqual(planner.abort(next_tick), (handles[3],))
        self.assertIsNone(planner.plan_next())
        self.assertEqual(planner.reserved_positions, 0)

    def test_reused_slot_rejects_stale_cancellation_and_completion(self) -> None:
        planner = IterationPlanner()
        unrelated = planner.admit("unrelated", 3, 1)
        old = planner.admit("reused", 3, 1)
        tick = self.next_tick(planner)
        self.assertEqual(tick.spans[0].handle, unrelated)
        self.assertTrue(planner.cancel(old))
        new = planner.admit("reused", 3, 1)
        self.assertEqual((new.slot, new.epoch), (old.slot, old.epoch + 1))
        self.assertFalse(planner.cancel(old))
        self.assertFalse(planner.cancel(SlotHandle("invalid", -1, 1)))
        with self.assertRaisesRegex(ValueError, "not scheduled"):
            planner.complete(tick, failed=(old,))
        with self.assertRaisesRegex(ValueError, "not scheduled"):
            planner.complete(tick, finished=(new,))
        with self.assertRaisesRegex(ValueError, "both finished and failed"):
            planner.complete(tick, finished=(unrelated,), failed=(unrelated,))
        self.assertEqual(planner.reserved_positions, 8)
        self.assertEqual(planner.abort(tick), (unrelated,))
        self.assertEqual(planner.live_count, 1)
        self.assertEqual(planner.reserved_positions, 4)
        next_tick = self.next_tick(planner)
        self.assertEqual(next_tick.spans[0].handle, new)
        self.assertEqual(next_tick.spans[0].start, 0)
        self.assertEqual(planner.complete(next_tick, finished=(new,)), (new,))
        self.assertFalse(planner.cancel(new))
        self.assertEqual(planner.reserved_positions, 0)

    def test_public_import_needs_no_model_or_torch(self) -> None:
        program = (
            "import sys; from relicllm.scheduler.iteration import IterationPlanner; "
            "assert IterationPlanner().live_count == 0; "
            "assert not any(n == 'torch' or n.startswith(('torch.', 'relicllm.models', 'relic_core')) "
            "for n in sys.modules)"
        )
        subprocess.run(
            [sys.executable, "-B", "-c", program], cwd=Path(__file__).resolve().parents[1], check=True,
        )
