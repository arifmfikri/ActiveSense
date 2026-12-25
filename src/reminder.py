"""Isolated, testable sitting-duration reminder state machine.

Decoupled from ML training/evaluation pipelines.
Default threshold (45 min / 2700 s) is an engineering simulation parameter,
NOT a medical or clinical recommendation.
"""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ReminderConfig:
    sitting_label: int = 4
    window_stride_sec: float = 1.28  # 50% overlap of 2.56 s window -> avoid double-counting
    smooth_window: int = 5
    smooth_required: int = 3
    sitting_threshold_sec: float = 2700.0
    reset_grace_sec: float = 60.0
    cooldown_sec: float = 600.0
    max_gap_sec: float = 5.0
    gap_reset_sec: float = 300.0
    min_confidence: float | None = None

    def __post_init__(self) -> None:
        if self.window_stride_sec <= 0:
            raise ValueError("window_stride_sec must be > 0")
        if not (1 <= self.smooth_required <= self.smooth_window):
            raise ValueError("smooth_required must satisfy 1 <= smooth_required <= smooth_window")
        if self.max_gap_sec <= 0 or self.gap_reset_sec < self.max_gap_sec:
            raise ValueError("Require 0 < max_gap_sec <= gap_reset_sec")


@dataclass(frozen=True)
class ReminderEvent:
    timestamp_sec: float
    state: str
    raw_prediction: int | None
    smoothed_sitting: bool
    sitting_duration_sec: float
    non_sitting_duration_sec: float
    cooldown_remaining_sec: float
    triggered: bool
    is_missing: bool


class SittingReminder:
    """Activity prediction -> 3/5 smoothing -> duration accumulation -> reminder trigger."""

    def __init__(self, config: ReminderConfig | None = None) -> None:
        self.config = config or ReminderConfig()
        self._buffer: deque[int] = deque(maxlen=self.config.smooth_window)
        self._last_ts: float | None = None
        self.state: str = "IDLE_ACTIVE"
        self.sitting_duration_sec: float = 0.0
        self.non_sitting_duration_sec: float = 0.0
        self.cooldown_remaining_sec: float = 0.0
        self.trigger_count: int = 0

    def reset(self) -> None:
        self._buffer.clear()
        self.state = "IDLE_ACTIVE"
        self.sitting_duration_sec = 0.0
        self.non_sitting_duration_sec = 0.0
        self.cooldown_remaining_sec = 0.0

    def update(
        self,
        timestamp_sec: float,
        prediction: int | None,
        confidence: float | None = None,
    ) -> ReminderEvent:
        if self._last_ts is not None and timestamp_sec < self._last_ts:
            raise ValueError(f"Non-monotonic timestamp: {timestamp_sec} < {self._last_ts}")

        cfg = self.config
        dt = 0.0 if self._last_ts is None else (timestamp_sec - self._last_ts)
        self._last_ts = timestamp_sec

        if dt > cfg.gap_reset_sec:
            self.reset()
            return ReminderEvent(
                timestamp_sec, self.state, prediction, False,
                self.sitting_duration_sec, self.non_sitting_duration_sec,
                self.cooldown_remaining_sec, False, True,
            )

        if prediction is None or dt > cfg.max_gap_sec:
            if self.state != "IDLE_ACTIVE":
                self.state = "PAUSED_MISSING"
            return ReminderEvent(
                timestamp_sec, self.state, prediction, False,
                self.sitting_duration_sec, self.non_sitting_duration_sec,
                self.cooldown_remaining_sec, False, True,
            )

        if cfg.min_confidence is not None and confidence is not None and confidence < cfg.min_confidence:
            return ReminderEvent(
                timestamp_sec, self.state, prediction, False,
                self.sitting_duration_sec, self.non_sitting_duration_sec,
                self.cooldown_remaining_sec, False, False,
            )

        # Cap dt_eff to window_stride_sec to prevent double-counting 50%-overlapping windows.
        dt_eff = min(dt, cfg.window_stride_sec)
        self._buffer.append(int(prediction))
        smoothed_sitting = sum(1 for v in self._buffer if v == cfg.sitting_label) >= cfg.smooth_required

        if self.cooldown_remaining_sec > 0.0:
            self.cooldown_remaining_sec = max(0.0, self.cooldown_remaining_sec - dt_eff)
            if self.cooldown_remaining_sec == 0.0 and self.state == "COOLDOWN":
                self.state = "SITTING_CONFIRMED"

        triggered = False
        if smoothed_sitting:
            self.non_sitting_duration_sec = 0.0
            if self.state in ("IDLE_ACTIVE", "PAUSED_MISSING"):
                self.state = "COOLDOWN" if self.cooldown_remaining_sec > 0.0 else "SITTING_CONFIRMED"
            self.sitting_duration_sec += dt_eff
            if self.cooldown_remaining_sec == 0.0 and self.sitting_duration_sec >= cfg.sitting_threshold_sec:
                triggered = True
                self.trigger_count += 1
                self.state = "COOLDOWN"
                self.cooldown_remaining_sec = cfg.cooldown_sec
        else:
            if self.state != "IDLE_ACTIVE":
                self.non_sitting_duration_sec += dt_eff
                if self.non_sitting_duration_sec >= cfg.reset_grace_sec:
                    self.reset()

        return ReminderEvent(
            timestamp_sec, self.state, prediction, smoothed_sitting,
            self.sitting_duration_sec, self.non_sitting_duration_sec,
            self.cooldown_remaining_sec, triggered, False,
        )
