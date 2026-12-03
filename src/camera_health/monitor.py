"""Frame sharpness measurement and video-time blur state transitions.

The score is a scene-dependent signal, not a diagnosis of lens occlusion,
lighting failure, or the reason a person tracker lost an ID.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
from typing import Literal
from uuid import uuid4

import cv2
import numpy as np


QualityStatus = Literal["WAITING", "NORMAL", "BLUR_SUSPECTED"]
QualityEventType = Literal["BLUR_STARTED", "BLUR_RECOVERED"]
QualityCheckKind = Literal["BLUR_CHECK", "RECOVERY_CHECK"]


@dataclass(frozen=True)
class QualityConfig:
    """Thresholds must be calibrated against the intended camera and scene."""

    analysis_width: int = 640
    sample_interval_sec: float = 1.0
    blur_threshold: float = 80.0
    recover_threshold: float = 120.0
    min_blur_duration_sec: float = 2.0
    min_recover_duration_sec: float = 2.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.analysis_width, bool)
            or not isinstance(self.analysis_width, int)
            or self.analysis_width < 2
        ):
            raise ValueError("analysis_width must be an integer of at least 2")
        for name in (
            "sample_interval_sec",
            "blur_threshold",
            "recover_threshold",
            "min_blur_duration_sec",
            "min_recover_duration_sec",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.sample_interval_sec <= 0:
            raise ValueError("sample_interval_sec must be positive")
        if self.blur_threshold < 0:
            raise ValueError("blur_threshold cannot be negative")
        if self.recover_threshold <= self.blur_threshold:
            raise ValueError("recover_threshold must exceed blur_threshold")
        if self.min_blur_duration_sec < 0 or self.min_recover_duration_sec < 0:
            raise ValueError("minimum durations cannot be negative")


@dataclass(frozen=True)
class QualityEvent:
    event_id: str
    camera_id: str
    event_type: QualityEventType
    video_time_sec: float
    sharpness_score: float

    def to_dict(self) -> dict[str, str | float]:
        """Return the local event shape; no wall-clock time is inferred."""

        return {
            "event_id": self.event_id,
            "camera_id": self.camera_id,
            "event_type": self.event_type,
            "video_time_sec": self.video_time_sec,
            "sharpness_score": self.sharpness_score,
        }


@dataclass(frozen=True)
class QualityCheck:
    kind: QualityCheckKind
    elapsed_sec: float
    required_sec: float


@dataclass(frozen=True)
class QualityResult:
    status: QualityStatus
    score: float | None
    sampled: bool
    event: QualityEvent | None
    check: QualityCheck | None = None


def laplacian_variance(frame: np.ndarray, analysis_width: int = 640) -> float:
    """Measure edge energy after conversion to gray at one analysis width."""

    if isinstance(analysis_width, bool) or not isinstance(analysis_width, int) or analysis_width < 2:
        raise ValueError("analysis_width must be an integer of at least 2")
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        raise ValueError("frame must be a uint8 numpy array")
    if frame.size == 0 or frame.ndim not in (2, 3):
        raise ValueError("frame must be a nonempty grayscale, BGR, or BGRA image")
    if frame.ndim == 2:
        gray = frame
    elif frame.shape[2] == 1:
        gray = frame[:, :, 0]
    elif frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif frame.shape[2] == 4:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("frame must have 1, 3, or 4 channels")
    height, width = gray.shape
    if height < 2 or width < 2:
        raise ValueError("frame must be at least 2 by 2 pixels")
    if width != analysis_width:
        target_height = max(2, round(height * analysis_width / width))
        interpolation = cv2.INTER_AREA if width > analysis_width else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (analysis_width, target_height), interpolation=interpolation)
    return float(np.var(cv2.Laplacian(gray, cv2.CV_64F)))


class BlurMonitor:
    """Emit one event when sustained blur starts and one when it recovers.

    ``run_id`` identifies the recording/run. Reusing it on a replay gives the
    same event IDs; leaving it out gives a fresh ID namespace for this run.
    """

    def __init__(
        self,
        camera_id: str,
        config: QualityConfig | None = None,
        *,
        run_id: str | None = None,
    ) -> None:
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise ValueError("camera_id must be a nonempty string")
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            raise ValueError("run_id must be a nonempty string")
        self.camera_id = camera_id
        self.config = config if config is not None else QualityConfig()
        if not isinstance(self.config, QualityConfig):
            raise TypeError("config must be QualityConfig")
        self.run_id = run_id if run_id is not None else uuid4().hex
        self.status: QualityStatus = "WAITING"
        self.score: float | None = None
        self._last_frame_time: float | None = None
        self._last_sample_time: float | None = None
        self._next_sample_time: float | None = None
        self._blur_since: float | None = None
        self._recover_since: float | None = None

    def process(self, frame: np.ndarray, video_time_sec: float) -> QualityResult:
        """Inspect an unmodified frame using its timestamp within the video."""

        if isinstance(video_time_sec, bool) or not isinstance(video_time_sec, (int, float)):
            raise ValueError("video_time_sec must be a nonnegative finite number")
        timestamp = float(video_time_sec)
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("video_time_sec must be a nonnegative finite number")
        if self._last_frame_time is not None and timestamp < self._last_frame_time - 1e-9:
            raise ValueError("video_time_sec must not move backwards")
        self._last_frame_time = timestamp

        if self._next_sample_time is not None and timestamp + 1e-9 < self._next_sample_time:
            return self._result(sampled=False)

        # A long gap has no measurements proving that a candidate condition
        # stayed continuous, so it begins a fresh confirmation period.
        if (
            self._last_sample_time is not None
            and timestamp - self._last_sample_time > self.config.sample_interval_sec * 1.5
        ):
            self._blur_since = None
            self._recover_since = None

        score = laplacian_variance(frame, self.config.analysis_width)
        self.score = score
        self._last_sample_time = timestamp
        self._next_sample_time = timestamp + self.config.sample_interval_sec
        event: QualityEvent | None = None

        if self.status == "WAITING":
            if score < self.config.blur_threshold:
                self._blur_since = timestamp if self._blur_since is None else self._blur_since
                if timestamp - self._blur_since >= self.config.min_blur_duration_sec:
                    self.status = "BLUR_SUSPECTED"
                    self._blur_since = None
                    event = self._event("BLUR_STARTED", timestamp, score)
            else:
                self.status = "NORMAL"
                self._blur_since = None
        elif self.status == "NORMAL":
            if score < self.config.blur_threshold:
                self._blur_since = timestamp if self._blur_since is None else self._blur_since
                if timestamp - self._blur_since >= self.config.min_blur_duration_sec:
                    self.status = "BLUR_SUSPECTED"
                    self._blur_since = None
                    event = self._event("BLUR_STARTED", timestamp, score)
            else:
                self._blur_since = None
        else:
            if score >= self.config.recover_threshold:
                self._recover_since = timestamp if self._recover_since is None else self._recover_since
                if timestamp - self._recover_since >= self.config.min_recover_duration_sec:
                    self.status = "NORMAL"
                    self._recover_since = None
                    event = self._event("BLUR_RECOVERED", timestamp, score)
            else:
                self._recover_since = None

        return self._result(sampled=True, event=event)

    def _result(self, *, sampled: bool, event: QualityEvent | None = None) -> QualityResult:
        check = None
        if self._last_sample_time is not None:
            if self._blur_since is not None:
                check = QualityCheck(
                    "BLUR_CHECK", self._last_sample_time - self._blur_since,
                    self.config.min_blur_duration_sec,
                )
            elif self._recover_since is not None:
                check = QualityCheck(
                    "RECOVERY_CHECK", self._last_sample_time - self._recover_since,
                    self.config.min_recover_duration_sec,
                )
        return QualityResult(self.status, self.score, sampled, event, check)

    def _event(self, event_type: QualityEventType, timestamp: float, score: float) -> QualityEvent:
        key = f"{self.run_id}\x00{self.camera_id}\x00{event_type}\x00{timestamp:.6f}"
        event_id = "evt-" + sha256(key.encode("utf-8")).hexdigest()[:24]
        return QualityEvent(event_id, self.camera_id, event_type, timestamp, score)
