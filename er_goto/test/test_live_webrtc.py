# SPDX-License-Identifier: GPL-3.0-only
"""Run real local WebRTC peers without ROS, devices or an API key."""

import asyncio
import json
import threading
import time
from unittest.mock import Mock

from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
import numpy as np
import pytest

from er_goto import live_webrtc as rtc
from er_goto.voice import SESSION, VoiceCommands, _conversation


@pytest.mark.parametrize('with_camera', [True, False])
def test_duplex_media_and_session_lifecycle(monkeypatch, with_camera):
    async def exercise():
        server = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        events = []
        tracks = {}
        started = threading.Event()
        logging = threading.Event()
        uploaded = threading.Event()
        broken = threading.Event()
        audio = Mock()
        log = Mock()

        def block_first_log(message):
            if 'listening' in message:
                logging.set()
                uploaded.wait(2)

        def read():
            if broken.is_set():
                raise RuntimeError('microphone disconnected')
            time.sleep(0.02)
            if logging.is_set():
                uploaded.set()
            return b'\x01\x00' * 320

        image = np.zeros((120, 160, 3), dtype=np.uint8)
        image[:, :, 2] = 255
        camera = Mock(side_effect=lambda: (time.monotonic(), image))
        log.info.side_effect = block_first_log
        audio.read.side_effect = read
        peer = rtc.LivePeer(audio, camera if with_camera else None, log)

        @server.on('track')
        def on_track(track):
            tracks[track.kind] = track

        @server.on('datachannel')
        def on_channel(channel):
            assert channel.label == 'oai-events'

            @channel.on('message')
            def receive(raw):
                event = json.loads(raw)
                events.append(event['type'])
                if event['type'] == 'session.close':
                    channel.send('{"type":"session.closed"}')

            channel.send('{"type":"session.started"}')
            started.set()

        async def answer(session, sdp):
            assert session['model'] == 'gpt-live-1.2' and 'audio' not in session
            assert 'm=audio' in sdp and 'm=application' in sdp
            assert ('m=video' in sdp) == with_camera
            if with_camera:
                assert 'H264/90000' in sdp and 'VP8/' not in sdp and 'a=sendonly' in sdp
            await server.setRemoteDescription(RTCSessionDescription(type='offer', sdp=sdp))
            server.addTrack(AudioStreamTrack())
            await server.setLocalDescription(await server.createAnswer())
            return server.localDescription

        monkeypatch.setattr(rtc, '_answer', answer)
        try:
            await peer.connect(SESSION)
            assert started.is_set()
            camera.assert_not_called()
            audio.start.assert_not_called()
            conversation = asyncio.create_task(_conversation(peer, VoiceCommands(), log, Mock()))
            try:
                frame = await asyncio.wait_for(tracks['audio'].recv(), 3)
                assert frame.sample_rate == 48000 and uploaded.is_set()
                if with_camera:
                    frame = await asyncio.wait_for(tracks['video'].recv(), 3)
                    assert frame.to_ndarray(format='rgb24')[50, 50, 0] > 235
                else:
                    assert 'video' not in tracks
                assert audio.play.called
                assert len(audio.play.call_args.args[0]) == 640
                broken.set()
                with pytest.raises(RuntimeError, match='microphone disconnected'):
                    await asyncio.wait_for(conversation, 1)
            finally:
                conversation.cancel()
                await asyncio.gather(conversation, return_exceptions=True)
            await peer.close()
            assert peer.closed.is_set()
            assert events == (['session.thinking.append'] if with_camera else []) + ['session.close']
        finally:
            await peer.pc.close()
            await server.close()

    asyncio.run(exercise())


def test_camera_skips_duplicates_and_outages_until_a_new_frame():
    async def exercise():
        bgr = np.zeros((10, 10, 3), dtype=np.uint8)
        read = Mock(side_effect=[(1, bgr), (1, bgr), None, RuntimeError('lost'), (2, bgr)])
        changes = []
        camera = rtc.Camera(read, changes.append)
        first = await camera.recv()
        second = await asyncio.wait_for(camera.recv(), 1)
        assert changes == [True, False, True]
        assert second.pts - first.pts == 90000

    asyncio.run(exercise())


@pytest.mark.parametrize('event, message', [
    ({'type': 'error', 'error': {'message': 'session rejected'}}, 'session rejected'),
    ({'type': 'session.closed'}, 'closed during startup'),
])
def test_failed_startup_never_starts_devices(event, message):
    async def exercise():
        audio, camera = Mock(), Mock()
        peer = rtc.LivePeer(audio, camera, Mock())
        try:
            peer._message(json.dumps(event))
            with pytest.raises((ConnectionError, RuntimeError), match=message):
                await peer._wait_started()
            audio.start.assert_not_called()
            camera.assert_not_called()
        finally:
            await peer.close()

    asyncio.run(exercise())


def test_monitor_detects_a_silent_network_failure(monkeypatch):
    async def exercise():
        peer = rtc.LivePeer(Mock(), None, Mock())
        peer.mic = rtc.Microphone(peer.audio, peer.fail)
        peer.mic.ready.set()
        clock = Mock()
        clock.monotonic.side_effect = [0, 1, 2, 3, 4, 5]
        monkeypatch.setattr(rtc, 'time', clock)

        async def stats():
            return {'link': Mock(type='transport', packetsReceived=20)}

        async def tick(seconds):
            assert seconds == 1

        monkeypatch.setattr(peer.pc, 'getStats', stats)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(asyncio, 'sleep', tick)
                with pytest.raises(ConnectionError, match='No incoming WebRTC packets'):
                    await peer.monitor()
            assert clock.monotonic.call_count == 6
        finally:
            await peer.close()

    asyncio.run(exercise())
