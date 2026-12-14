# SPDX-License-Identifier: GPL-3.0-only
"""Rolling camera observations for conversation. No ROS or motion commands here."""

import asyncio
from dataclasses import dataclass
import queue
import threading
import time

import numpy as np


@dataclass
class SceneFrame:
    captured: float  # monotonic seconds, including any known camera delivery delay
    preview: np.ndarray  # small BGR thumbnail
    image: object  # full resolution, only retained for the request


class SceneMonitor:
    """The voice event loop owns the state. Workers only return observations."""

    def __init__(self, read_frame, describe, log, *, interval=4.0, max_age=4.0,
                 max_inflight=2, pause_during_motion=True):
        self.read_frame = read_frame
        self.describe = describe
        self.log = log
        self.interval = interval
        self.max_age = max_age
        self.max_inflight = max_inflight
        self.pause_during_motion = pause_during_motion
        self.paused = False
        self.completed = queue.SimpleQueue()
        self.inflight = 0
        self.after = self.next_due = 0.0
        self.reference = None
        self.latest = -1.0
        self.summary = self.sent = None
        self.sent_preview = None

    def _invalidate(self, after):
        # Reject even a successful response from before a turn or camera outage.
        self.after = self.next_due = after
        self.reference = self.summary = None

    def motion(self, active):
        self.paused = active and self.pause_during_motion
        self._invalidate(time.monotonic())

    def _request(self, frame):
        try:
            result = self.describe(frame.image)
        except Exception as exc:
            result = exc
        self.completed.put((frame.captured, frame.preview, result))

    def update(self, frame, now):
        """Consume all ready results and return at most one silent context change."""
        if self.paused or frame is None:
            self._invalidate(now)
        elif frame.captured >= self.after:
            # Compare to the original view so gradual camera pans also invalidate it.
            if self.reference is not None and _changed(self.reference, frame.preview, 0.15):
                self._invalidate(frame.captured)
            if self.reference is None:
                self.reference = frame.preview

        while not self.completed.empty():
            captured, preview, result = self.completed.get_nowait()
            self.inflight -= 1
            age = now - captured
            if isinstance(result, Exception):
                self.log.warning(f'Background vision failed: {type(result).__name__}')
                continue
            if captured < self.after or captured <= self.latest or age >= self.max_age:
                continue
            # Astra may paraphrase a static picture on each request. Refresh its
            # timestamp locally without filling the conversation with duplicates.
            if self.summary is None or _changed(self.sent_preview, preview, 0.01):
                # Allow for Live context delivery. A new observation with only
                # milliseconds left would immediately be followed by a retraction.
                if self.max_age - age < min(0.75, self.max_age / 4):
                    continue
                self.summary = result
                self.sent_preview = preview
            self.latest = captured
            self.log.debug(f'Scene frame age {age:.2f} s')

        if now - self.latest >= self.max_age:
            self.summary = None

        if (not self.paused and frame is not None and frame.captured >= self.after
                and now >= self.next_due and self.inflight < self.max_inflight):
            self.inflight += 1
            self.next_due = now + self.interval
            threading.Thread(target=self._request, args=(frame,), daemon=True).start()

        if self.summary != self.sent:
            self.sent = self.summary
            if self.summary is None:
                self.log.info('Background camera view expired')
                if self.paused:
                    return 'All camera views expired. Motion command pending. No outcome yet.'
                return 'Current camera view unavailable. All previous camera observations expired.'
            self.log.info(f'Background camera view updated (frame age {now - self.latest:.2f} s)')
            return 'Current camera view (partial, replaces prior views, unlisted items unknown): ' + self.summary

    async def run(self, publish):
        while True:
            try:
                frame = None if self.paused else await asyncio.to_thread(self.read_frame)
            except Exception as exc:
                self.log.warning(f'Background camera failed: {type(exc).__name__}')
                frame = None
            change = self.update(frame, time.monotonic())
            if change:
                await publish(change)
            await asyncio.sleep(0.1)


def _changed(before, after, fraction):
    """Fraction of thumbnail pixels with a substantial change in any channel."""
    delta = np.abs(before.astype(np.int16) - after)
    return np.mean(np.max(delta, axis=2) > 35) >= fraction
