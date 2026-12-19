# SPDX-License-Identifier: GPL-3.0-only
"""One GPT-Live peer for duplex reSpeaker audio, RealSense video and JSON events."""

import asyncio
from fractions import Fraction
import json
import time

from aiortc import (AudioStreamTrack, RTCConfiguration, RTCPeerConnection,
                    RTCRtpSender, RTCSessionDescription, VideoStreamTrack)
from aiortc.mediastreams import MediaStreamError
import av
import openai


class Microphone(AudioStreamTrack):
    def __init__(self, audio, fail):
        super().__init__()
        self.audio = audio
        self.fail = fail
        self.samples = 0
        self.ready = asyncio.Event()

    async def recv(self):
        try:
            pcm = await asyncio.to_thread(self.audio.read)
            frame = av.AudioFrame(format='s16', layout='mono', samples=len(pcm) // 2)
            frame.planes[0].update(pcm)
            frame.sample_rate = 16000
            frame.time_base = Fraction(1, frame.sample_rate)
            frame.pts = self.samples
            self.samples += frame.samples
            self.ready.set()
            return frame
        except Exception as exc:
            # aiortc consumes sender exceptions. Notify the command loop immediately.
            self.fail(exc)
            raise MediaStreamError from exc


class Camera(VideoStreamTrack):
    """Pull the newest frame only. Slow encoding must never queue old video."""

    def __init__(self, read, on_change):
        super().__init__()
        self.read = read
        self.on_change = on_change
        self.available = None
        self.last_timestamp = None
        self.next_read = 0

    async def recv(self):
        while True:
            await asyncio.sleep(max(0, self.next_read - time.monotonic()))
            self.next_read = time.monotonic() + 0.1  # cap software H.264 at 10 fps
            try:
                image = await asyncio.to_thread(self.read)
            except Exception:
                image = None
            available = image is not None
            if self.available != available:
                self.on_change(available)
                self.available = available
            if available:
                timestamp, bgr = image
                if self.last_timestamp is None or timestamp > self.last_timestamp:
                    break
        self.last_timestamp = timestamp
        frame = av.VideoFrame.from_ndarray(bgr, format='bgr24')
        frame.pts = round(timestamp * 90000)
        frame.time_base = Fraction(1, 90000)
        return frame


async def _answer(session, sdp):
    # The X5 system Brotli is too old for the SDK's HTTP decoder.
    async with openai.AsyncOpenAI(timeout=12, max_retries=0,
                                  default_headers={'Accept-Encoding': 'gzip, deflate'}) as client:
        result = await client.live.create(session=session, transport={'type': 'webrtc', 'sdp': sdp})
        return RTCSessionDescription(type='answer', sdp=result.transport.sdp)


class LivePeer:
    def __init__(self, audio, camera, log):
        self.audio = audio
        self.camera = camera
        self.log = log
        self.inbox = asyncio.Queue()
        self.closed = asyncio.Event()
        # OpenAI supplies public ICE candidates. No third-party STUN server needed.
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.sound = self.pc.addTransceiver('audio', direction='sendrecv')
        self.video = None
        if camera is not None:
            self.video = self.pc.addTransceiver('video', direction='sendonly')
            codecs = RTCRtpSender.getCapabilities('video').codecs
            self.video.setCodecPreferences([c for c in codecs if c.mimeType == 'video/H264'])
        self.channel = self.pc.createDataChannel('oai-events')
        self.channel.on('message', self._message)
        self.channel.on('close', lambda: self.fail(ConnectionError('Live event channel closed')))
        self.pc.on('connectionstatechange', self._state_changed)

    def _state_changed(self):
        if self.pc.connectionState in ('failed', 'disconnected', 'closed'):
            self.fail(ConnectionError(f'WebRTC connection {self.pc.connectionState}'))

    def fail(self, exc):
        self.inbox.put_nowait(exc)

    def _message(self, raw):
        try:
            event = json.loads(raw)
            if event['type'] == 'session.closed':
                self.closed.set()
            self.inbox.put_nowait(event)
        except (ValueError, TypeError, KeyError) as exc:
            self.fail(exc)

    async def recv(self):
        event = await self.inbox.get()
        if isinstance(event, Exception):
            raise event
        return event

    def send(self, event):
        self.channel.send(json.dumps(event))

    async def connect(self, session):
        await self.pc.setLocalDescription(await self.pc.createOffer())
        answer = await _answer(session, self.pc.localDescription.sdp)
        await self.pc.setRemoteDescription(answer)
        if self.sound.currentDirection != 'sendrecv':
            raise ConnectionError('GPT-Live did not accept duplex audio')
        if self.video and self.video.currentDirection != 'sendonly':
            raise ConnectionError('GPT-Live did not accept H.264 video')
        try:
            await asyncio.wait_for(self._wait_started(), 15)
        except asyncio.TimeoutError as exc:
            raise ConnectionError(f'GPT-Live startup timed out (WebRTC {self.pc.connectionState})') from exc

    async def _wait_started(self):
        while True:
            event = await self.recv()
            if event['type'] == 'session.started':
                return
            if event['type'] == 'error':
                raise RuntimeError(event['error']['message'])
            if event['type'] == 'session.closed':
                raise ConnectionError('Live session closed during startup')

    def _video_changed(self, available):
        content = ('Live video active. Use new frames for the current view.' if available else
                   'Live video unavailable. Earlier frames are stale. Delegate questions to look.')
        self.send({'type': 'session.thinking.append', 'delegation_id': None, 'content': content})

    def start(self):
        self.audio.start()
        self.mic = Microphone(self.audio, self.fail)
        self.mic.on('ended', lambda: self.fail(ConnectionError('WebRTC microphone ended')))
        self.sound.sender.replaceTrack(self.mic)
        if self.video:
            video = Camera(self.camera, self._video_changed)
            video.on('ended', lambda: self.fail(ConnectionError('WebRTC video sender ended')))
            self.video.sender.replaceTrack(video)

    async def playback(self):
        resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)
        while True:
            frame = await self.sound.receiver.track.recv()
            for chunk in resampler.resample(frame):
                self.audio.play(chunk.to_ndarray().tobytes())

    async def monitor(self):
        # The first ROS log on the X5 can take the entire 500 ms microphone buffer.
        # Wait for real capture, then keep sending while it logs on a worker.
        await asyncio.wait_for(self.mic.ready.wait(), 2)
        await asyncio.to_thread(self.log.info, 'GPT-Live is listening. Ctrl+C stops and exits.')
        # ICE consent alone can take tens of seconds to detect a lost voice link.
        previous = 0
        last_packet = time.monotonic()
        streaming = False
        while True:
            await asyncio.sleep(1)
            stats = (await self.pc.getStats()).values()
            received = sum(s.packetsReceived for s in stats if s.type == 'transport')
            if received != previous:
                last_packet = time.monotonic()
                previous = received
            elif time.monotonic() - last_packet >= 4:
                raise ConnectionError('No incoming WebRTC packets for 4 seconds')
            if self.video:
                active = self.video.sender.track and self.video.sender.track.available
                if active and not streaming and any(s.type == 'outbound-rtp' and s.kind == 'video'
                                                    and s.bytesSent for s in stats):
                    streaming = True
                    await asyncio.to_thread(self.log.info, 'GPT-Live video streaming (H.264)')
                elif not active and streaming:
                    streaming = False
                    await asyncio.to_thread(self.log.warning, 'GPT-Live video paused, no fresh RGB frame')

    async def close(self):
        try:
            if self.channel.readyState == 'open' and not self.closed.is_set():
                self.send({'type': 'session.close'})
                try:
                    await asyncio.wait_for(self.closed.wait(), 1)
                except asyncio.TimeoutError:
                    self.log.warning('GPT-Live did not confirm session closure')
        finally:
            await self.pc.close()
