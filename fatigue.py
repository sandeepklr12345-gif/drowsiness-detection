"""Timed, observable eye closure from a single face."""
import math

import numpy as np


def eye_ratio(eye):
    width = np.linalg.norm(eye[0] - eye[3])
    if width == 0:
        return math.nan
    return (np.linalg.norm(eye[1] - eye[5]) + np.linalg.norm(eye[2] - eye[4])) / (2 * width)


class ClosureMonitor:
    def __init__(self):
        self.start = None
        self.last = None

    def update(self, ear, now):
        if self.last is None or not 0 <= now - self.last <= 1:
            self.start = None
        self.last = now
        if ear is None or not math.isfinite(ear):
            self.start = None
            return "Tracking unavailable", 0.0
        if ear >= 0.25:
            self.start = None
            return "Eyes open", 0.0
        if self.start is None:
            self.start = now
        duration = now - self.start
        return ("Prolonged eye closure" if duration >= 1.5 else "Eyes closing"), duration
