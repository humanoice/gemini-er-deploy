# SPDX-License-Identifier: GPL-3.0-only
"""Simulated camera time, delayed Astra responses and motion boundaries."""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from er_goto.scene import SceneFrame, SceneMonitor


def frame(at, color=0):
    return SceneFrame(at, np.full((48, 64, 3), color, dtype=np.uint8), f'image {at}')


@pytest.fixture
def scene():
    # Use overlapping observations to exercise ordering and renewal before expiry.
    monitor = SceneMonitor(Mock(), Mock(), Mock(), interval=2.0)
    # Run individual worker callbacks manually, in any order.
    with patch('er_goto.scene.threading.Thread') as thread:
        monitor.requests = []
        thread.side_effect = lambda target, args, daemon: Mock(
            start=lambda: monitor.requests.append(args[0]))
        yield monitor


def finish(scene, index, answer):
    scene.describe.return_value = answer
    scene._request(scene.requests[index])


def test_default_background_interval_is_four_seconds():
    monitor = SceneMonitor(Mock(), Mock(), Mock())
    with patch('er_goto.scene.threading.Thread') as thread:
        for t in (0, 2, 3.99):
            monitor.update(frame(t), t)
        assert thread.call_count == 1
        monitor.update(frame(4), 4)
        assert thread.call_count == 2


def test_orders_by_capture_limits_inflight_and_skips_backlog(scene):
    for t in (0, 1, 2, 3, 4, 5):
        assert scene.update(frame(t), t) is None
    assert [f.captured for f in scene.requests] == [0, 2]
    finish(scene, 1, 'chair')
    assert 'chair' in scene.update(frame(5.1), 5.1)
    assert scene.requests[-1].captured == 5.1
    finish(scene, 0, 'old')
    assert scene.update(frame(5.2), 5.2) is None
    assert scene.summary == 'chair'
    assert 'expired' in scene.update(frame(6), 6)
    assert scene.update(frame(6.1), 6.1) is None


def test_older_in_age_limit_cannot_overwrite_newer(scene):
    scene.update(frame(0), 0)
    scene.update(frame(2), 2)
    finish(scene, 1, 'new')
    finish(scene, 0, 'old')
    assert 'new' in scene.update(frame(3), 3)


@pytest.mark.parametrize('delivery', [3.95, 4.1])
def test_too_late_to_deliver_or_already_expired(scene, delivery):
    scene.update(frame(0), 0.4)
    finish(scene, 0, 'stale')
    assert scene.update(frame(delivery), delivery) is None
    assert scene.summary is None


def test_changed_detail_in_same_room_sends_updated_observation(scene):
    scene.update(frame(0), 0)
    finish(scene, 0, 'chair')
    updated = frame(2)
    updated.preview[:4] = 255
    assert 'chair' in scene.update(updated, 2)
    finish(scene, 1, 'chair and bag')
    assert 'bag' in scene.update(updated, 2.5)


def test_static_view_renews_without_repeating_paraphrases(scene):
    scene.update(frame(0), 0)
    finish(scene, 0, 'red chair')
    assert 'red chair' in scene.update(frame(2), 2)
    finish(scene, 1, 'a crimson chair')
    assert scene.update(frame(3, 4), 3) is None
    assert scene.update(frame(5), 5) is None
    assert scene.latest == 2
    assert 'expired' in scene.update(frame(6), 6)


@pytest.mark.parametrize('changed', [frame(3, 255), None])
def test_view_change_or_camera_loss_invalidates_pending_and_current(scene, changed):
    scene.update(frame(0), 0)
    finish(scene, 0, 'chair')
    scene.update(frame(2), 2)
    assert 'expired' in scene.update(changed, 3)
    finish(scene, 1, 'old chair')
    assert scene.update(frame(3.2, 255), 3.2) is None
    finish(scene, 2, 'sofa')
    assert 'sofa' in scene.update(frame(3.3, 255), 3.3)


def test_motion_discards_outstanding_and_requires_post_stop_picture(scene):
    scene.update(frame(0), 0)
    finish(scene, 0, 'chair')
    scene.update(frame(2), 2)
    with patch('er_goto.scene.time.monotonic', side_effect=[2.5, 5]):
        scene.motion(True)
        assert 'expired' in scene.update(None, 2.6)
        assert scene.update(frame(4), 4) is None
        scene.motion(False)
    finish(scene, 1, 'chair')
    assert scene.update(frame(4.9), 5.1) is None
    assert len(scene.requests) == 2
    scene.update(frame(5.2), 5.2)
    finish(scene, 2, 'desk')
    assert 'desk' in scene.update(frame(5.3), 5.3)


def test_error_releases_worker_and_recovers(scene):
    scene.update(frame(0), 0)
    scene.describe.side_effect = RuntimeError('offline')
    scene._request(scene.requests[0])
    assert scene.update(frame(1), 1) is None
    assert scene.inflight == 0
    scene.describe.side_effect = None
    scene.update(frame(2), 2)
    finish(scene, 1, 'recovered')
    assert 'recovered' in scene.update(frame(3), 3)
