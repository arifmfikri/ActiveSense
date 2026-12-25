"""Unit tests for src/reminder.py using SYNTHETIC TEST DATA ONLY.

These synthetic sequences verify state-machine logic and are NOT UCI HAR experimental results.
"""

import math
import unittest

from src.reminder import ReminderConfig, SittingReminder

SITTING = 4
STANDING = 5
LAYING = 6
WALKING = 1
STRIDE = 1.28


def feed_sequence(rem: SittingReminder, start_ts: float, labels: list[int | None], stride: float = STRIDE):
    events = []
    ts = start_ts
    for lbl in labels:
        events.append(rem.update(ts, lbl))
        ts += stride
    return events, ts


class TestSittingReminder(unittest.TestCase):
    def test_01_continuous_sitting_accumulates_with_stride(self):
        rem = SittingReminder()
        events, _ = feed_sequence(rem, 0.0, [SITTING] * 100)
        # Steps 0..1 have <3/5 sitting; steps 2..99 (98 steps) are confirmed sitting.
        self.assertEqual(rem.state, "SITTING_CONFIRMED")
        self.assertAlmostEqual(rem.sitting_duration_sec, 98 * STRIDE, places=6)
        self.assertFalse(any(e.triggered for e in events))

    def test_02_transition_to_walking_resets_after_grace(self):
        rem = SittingReminder()
        _, ts = feed_sequence(rem, 0.0, [SITTING] * 200)
        self.assertGreater(rem.sitting_duration_sec, 200.0)
        # Feed WALKING long enough to flip smoothing AND pass 60 s grace period.
        _, ts = feed_sequence(rem, ts, [WALKING] * 55)
        self.assertEqual(rem.state, "IDLE_ACTIVE")
        self.assertEqual(rem.sitting_duration_sec, 0.0)

    def test_03_standing_grace_period_preserves_then_resets(self):
        rem = SittingReminder()
        _, ts = feed_sequence(rem, 0.0, [SITTING] * 100)
        before = rem.sitting_duration_sec
        # 25 windows * 1.28 s = 32 s (< 60 s grace): must NOT reset.
        _, ts = feed_sequence(rem, ts, [STANDING] * 25)
        self.assertGreater(rem.sitting_duration_sec, before - 1e-6)
        self.assertNotEqual(rem.state, "IDLE_ACTIVE")
        # Resume sitting: duration continues upward.
        _, ts = feed_sequence(rem, ts, [SITTING] * 10)
        self.assertGreater(rem.sitting_duration_sec, before)
        # Sustained STANDING >= 60 s resets timer.
        _, ts = feed_sequence(rem, ts, [STANDING] * 55)
        self.assertEqual(rem.state, "IDLE_ACTIVE")
        self.assertEqual(rem.sitting_duration_sec, 0.0)

    def test_04_transition_to_laying_resets_after_grace(self):
        rem = SittingReminder()
        _, ts = feed_sequence(rem, 0.0, [SITTING] * 100)
        _, ts = feed_sequence(rem, ts, [LAYING] * 55)
        self.assertEqual(rem.state, "IDLE_ACTIVE")
        self.assertEqual(rem.sitting_duration_sec, 0.0)

    def test_05_brief_false_sitting_filtered_by_smoothing(self):
        rem = SittingReminder()
        seq = [WALKING] * 10 + [SITTING, SITTING] + [WALKING] * 10 + [SITTING] + [WALKING] * 5
        events, _ = feed_sequence(rem, 0.0, seq)
        self.assertEqual(rem.state, "IDLE_ACTIVE")
        self.assertEqual(rem.sitting_duration_sec, 0.0)
        self.assertFalse(any(e.smoothed_sitting for e in events))

    def test_06_threshold_45_min_triggers_exactly_at_2700s(self):
        rem = SittingReminder()
        # 2700 / 1.28 = 2109.375 -> 2110 confirmed increments => 2700.8 s.
        n_steps = 2 + math.ceil(2700.0 / STRIDE) + 1
        events, _ = feed_sequence(rem, 0.0, [SITTING] * n_steps)
        trig = [e for e in events if e.triggered]
        self.assertEqual(len(trig), 1)
        self.assertGreaterEqual(trig[0].sitting_duration_sec, 2700.0)
        self.assertLess(trig[0].sitting_duration_sec - STRIDE, 2700.0)
        self.assertEqual(trig[0].state, "COOLDOWN")

    def test_07_cooldown_suppresses_repeats_then_retriggers(self):
        rem = SittingReminder()
        # Trigger once around step 2112, then continue 500 s (< 600 s cooldown): no repeat.
        n_first = 2 + math.ceil(2700.0 / STRIDE) + 1
        events1, ts = feed_sequence(rem, 0.0, [SITTING] * n_first)
        self.assertEqual(sum(e.triggered for e in events1), 1)
        events2, ts = feed_sequence(rem, ts, [SITTING] * 390)  # 499.2 s
        self.assertEqual(sum(e.triggered for e in events2), 0)
        # Next 100 steps (128 s) finish 600 s cooldown -> triggers second reminder.
        events3, _ = feed_sequence(rem, ts, [SITTING] * 100)
        self.assertEqual(sum(e.triggered for e in events3), 1)
        self.assertEqual(rem.trigger_count, 2)

    def test_08_missing_predictions_pause_and_long_gap_resets(self):
        rem = SittingReminder()
        _, ts = feed_sequence(rem, 0.0, [SITTING] * 100)
        dur_before = rem.sitting_duration_sec
        # Short gap (30 s: > 5 s, <= 300 s) pauses and freezes duration.
        ev_gap = rem.update(ts + 30.0, SITTING)
        self.assertTrue(ev_gap.is_missing)
        self.assertEqual(ev_gap.state, "PAUSED_MISSING")
        self.assertAlmostEqual(ev_gap.sitting_duration_sec, dur_before, places=6)
        # Explicit None prediction also pauses.
        ev_none = rem.update(ts + 31.28, None)
        self.assertTrue(ev_none.is_missing)
        self.assertAlmostEqual(ev_none.sitting_duration_sec, dur_before, places=6)
        # Resume sitting -> adds only 1.28 s, not 30 s.
        ev_res = rem.update(ts + 32.56, SITTING)
        self.assertAlmostEqual(ev_res.sitting_duration_sec, dur_before + STRIDE, places=6)
        # Long gap (> 300 s) resets timer completely.
        ev_long = rem.update(ts + 32.56 + 305.0, SITTING)
        self.assertEqual(ev_long.state, "IDLE_ACTIVE")
        self.assertEqual(ev_long.sitting_duration_sec, 0.0)

    def test_09_anti_double_count_overlap_and_bad_timestamp(self):
        rem = SittingReminder()
        # Even if caller feeds 2.56 s spacing (< max_gap 5 s), dt_eff caps at 1.28 s.
        events, _ = feed_sequence(rem, 0.0, [SITTING] * 10, stride=2.56)
        # Steps 0..1 have <3/5 sitting; steps 2..9 (8 steps) cap dt_eff at 1.28 s.
        self.assertAlmostEqual(rem.sitting_duration_sec, 8 * STRIDE, places=6)
        self.assertNotAlmostEqual(rem.sitting_duration_sec, 8 * 2.56, places=2)
        with self.assertRaises(ValueError):
            rem.update(0.0, SITTING)

    def test_10_low_confidence_gate_optional(self):
        rem = SittingReminder(ReminderConfig(min_confidence=0.60))
        for i in range(10):
            ev = rem.update(i * STRIDE, SITTING, confidence=0.40)
        self.assertEqual(ev.sitting_duration_sec, 0.0)
        self.assertEqual(ev.state, "IDLE_ACTIVE")


if __name__ == "__main__":
    unittest.main()
