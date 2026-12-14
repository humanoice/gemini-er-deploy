# SPDX-License-Identifier: GPL-3.0-only
"""Exercise voice navigation with simulated audio, Live events and a stationary robot."""

import asyncio
import base64
import json
import logging
import queue
import sys
import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest

from er_goto import voice
from er_goto.commands import Command, NewCommand, command_loop
from er_goto.voice import LiveEvents, VoiceCommands, _conversation
from er_goto.voice_audio import RobotAudio


def args(action, target=''):
    return json.dumps({'action': action, 'target': target})


def delegation(offset):
    return {'type': 'session.delegation.created', 'delegation': {'id': str(offset)},
            'offset_ms': offset}


def call(offset, call_id, arguments, name='walk_to'):
    return {'type': 'response.event', 'delegation_id': str(offset),
            'event': {'type': 'response.output_item.done',
                      'item': {'type': 'function_call', 'name': name,
                               'call_id': call_id, 'arguments': arguments}}}


def test_only_completed_valid_calls_can_move():
    commands = VoiceCommands()
    events = LiveEvents(commands)
    events.handle(delegation(10))
    for event in [
        {'type': 'session.input_transcript.delta', 'delta': 'เดินไปที่เก้าอี้'},
        {'type': 'response.event', 'event': {'type': 'response.function_call_arguments.delta'}},
        call(10, 'a', args('go')), call(10, 'b', 'broken'), call(10, 'c', args('quit')),
        call(10, 'd', args('go', 'chair'), name='other'), call(8, 'e', args('go', 'chair')),
    ]:
        events.handle(event)
        assert commands.get() is None
    event = call(10, 'f', args('go', 'เก้าอี้สีแดง'))
    result, continuation = events.handle(event)
    assert json.loads(result['item']['output']) == {'status': 'accepted'}
    assert result['item']['call_id'] == 'f'
    assert continuation == {'type': 'response.create'}
    assert commands.get() == Command('go', 'เก้าอี้สีแดง', 10)
    assert events.handle(event) == []
    assert commands.get() is None


def test_stop_invalidates_old_calls_and_precedes_a_fresh_target():
    commands = VoiceCommands()
    commands.submit(1, args('go', 'chair'))
    commands.submit(3, args('stop'))
    assert commands.submit(2, args('go', 'table')) == 'superseded'
    assert commands.submit(3, args('go', 'table')) == 'superseded'
    commands.submit(4, args('go', 'desk'))
    assert commands.get().action == 'stop'
    assert commands.get().target == 'desk'
    assert commands.get() is None


@pytest.mark.parametrize('disconnect', [True, False])
def test_active_walk_zeroed_before_next_target_or_disconnect(disconnect):
    commands = VoiceCommands()
    commands.submit(1, args('go', 'chair'))
    node = Mock()
    actions = []

    def walk(target, poll):
        actions.append(target)
        if target == 'chair':
            commands.submit(2, args('go', 'desk'))
            if disconnect:
                commands.disconnect('lost microphone')
            raise NewCommand(poll())
        return 0

    node.run.side_effect = walk
    node.publish_zero.side_effect = lambda **kwargs: actions.append('zero')

    def report(command, status):
        actions.append(status)
        commands.disconnect('done')

    with pytest.raises(ConnectionError):
        command_loop(node, commands.get, report)
    expected = ['chair', 'zero', 'failed'] if disconnect else [
        'chair', 'zero', 'desk', 'zero', 'arrived']
    assert actions == expected
    assert commands.submit(4, args('go', 'desk')) == 'superseded'


def test_duplex_callback_selects_processed_mic_and_plays_on_both_channels():
    audio = RobotAudio()
    audio.error = None
    audio.lock = threading.Lock()
    audio.input = queue.Queue()
    audio.output = bytearray()
    outgoing = np.ones((4, 2), dtype=np.int16)
    microphones = np.arange(24, dtype=np.int16).reshape(4, 6)
    audio.play(np.array([100, -200], dtype='<i2').tobytes())
    audio._callback(microphones, outgoing, 4, None, None)
    assert np.frombuffer(audio.input.get(), dtype='<i2').tolist() == [0, 6, 12, 18]
    assert outgoing.tolist() == [[100, 100], [-200, -200], [0, 0], [0, 0]]


def test_mic_ignores_startup_burst_but_fails_on_live_overflow(monkeypatch):
    sd = Mock()
    sd.query_devices.return_value = [
        {'name': 'reSpeaker', 'max_input_channels': 2, 'max_output_channels': 2}]
    monkeypatch.setitem(sys.modules, 'sounddevice', sd)
    monkeypatch.delenv('RESPEAKER_DEVICE', raising=False)

    with RobotAudio() as audio:
        def capture(value):
            block = np.full((320, 2), value, dtype=np.int16)
            audio._callback(block, np.empty_like(block), 320, None, None)

        audio.start()
        for _ in range(26):
            capture(1)

        async def first_read():
            reader = asyncio.create_task(asyncio.to_thread(audio.read))
            while audio.input is None and not reader.done():
                await asyncio.sleep(0.001)
            capture(2)
            return await reader

        assert asyncio.run(first_read()) == b'\x02\x00' * 320
        for _ in range(26):
            capture(3)
        with pytest.raises(RuntimeError, match='microphone stream fell behind .*25 blocks'):
            audio.read()


def test_read_takes_the_whole_microphone_backlog():
    audio = RobotAudio()
    audio.error = None
    audio.stream = Mock(active=True)
    audio.input = queue.Queue()
    for block in (b'\x01\x00', b'\x02\x00', b'\x03\x00'):
        audio.input.put(block)
    assert audio.read() == b'\x01\x00\x02\x00\x03\x00'
    assert audio.input.empty()


def test_live_session_streams_audio_and_delivers_actual_navigation_outcome():
    async def exercise():
        sent = []
        inbox = asyncio.Queue()
        commands = VoiceCommands()
        pcm = b'\x01\x00' * 320
        audio = Mock()
        audio.read.return_value = pcm

        class Socket:
            async def send(self, raw):
                event = json.loads(raw)
                sent.append(event)
                if event['type'] == 'session.start':
                    inbox.put_nowait({'type': 'session.started'})
                elif event['type'] == 'session.input_audio.append' and len(sent) == 2:
                    inbox.put_nowait({'type': 'session.output_audio.delta', 'delta': event['audio']})
                    inbox.put_nowait(delegation(5))
                    inbox.put_nowait(call(5, 'abc', args('go', 'chair')))
                elif event['type'] == 'response.create':
                    commands.report(commands.get(), 'arrived')
                elif event['type'] == 'session.commentary.append':
                    inbox.put_nowait({'type': 'session.closed'})

            async def recv(self):
                return json.dumps(await inbox.get())

            def __aiter__(self):
                return self

            __anext__ = recv

        with pytest.raises(ConnectionError, match='closed'):
            await asyncio.wait_for(_conversation(Socket(), audio, commands, logging.getLogger()), 2)
        audio.play.assert_called_once_with(pcm)
        assert base64.b64decode(sent[1]['audio']) == pcm
        comment = next(e for e in sent if e['type'] == 'session.commentary.append')
        assert json.loads(comment['content']) == {'target': 'chair', 'navigation': 'arrived'}

    asyncio.run(exercise())


def test_stop_interrupts_navigation_before_reporting_stopped():
    commands = VoiceCommands()
    commands.submit(1, args('go', 'chair'))
    node = Mock()
    actions = []

    def waiting_for_vision(target, poll):
        commands.submit(2, args('stop'))
        raise NewCommand(poll())

    def report(command, status):
        actions.append(status)
        commands.disconnect('test complete')

    node.run.side_effect = waiting_for_vision
    node.publish_zero.side_effect = lambda **kwargs: actions.append('zero')
    with pytest.raises(ConnectionError):
        command_loop(node, commands.get, report)
    node.run.assert_called_once()
    assert actions == ['zero', 'zero', 'stopped']


def test_missing_microphone_frames_end_session():
    async def exercise():
        class OpenSocket:
            async def send(self, raw):
                pass

            async def recv(self):
                return '{"type":"session.started"}'

            def __aiter__(self):
                return self

            async def __anext__(self):
                await asyncio.Event().wait()

        audio = Mock()
        audio.read.side_effect = RuntimeError('microphone disconnected')
        log = Mock()
        with pytest.raises(RuntimeError, match='microphone disconnected'):
            await asyncio.wait_for(_conversation(OpenSocket(), audio, VoiceCommands(), log), 1)
        log.info.assert_not_called()
    asyncio.run(exercise())


def test_failed_session_names_its_cause_and_finishes_closing(monkeypatch):
    closed = threading.Event()

    class Socket:
        async def send(self, raw):
            pass

        async def recv(self):
            return '{"type":"session.started"}'

        def __aiter__(self):
            return self

        async def __anext__(self):
            await asyncio.Event().wait()

    class Connect:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return Socket()

        async def __aexit__(self, *exc):
            await asyncio.sleep(0.2)  # the close handshake outlasts the main thread's cleanup
            closed.set()

    class Audio:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def start(self):
            pass

        def read(self):
            raise RuntimeError('microphone stream fell behind')

    monkeypatch.setattr('websockets.asyncio.client.connect', Connect)
    monkeypatch.setattr(voice, 'RobotAudio', Audio)
    monkeypatch.setenv('OPENAI_API_KEY', 'test')
    log = Mock()
    session = voice.VoiceSession(log)
    session.start()
    with pytest.raises(ConnectionError, match='microphone stream fell behind'):
        session.commands.get(2)
    session.close()
    assert closed.is_set() and not session.thread.is_alive()
    assert 'microphone stream fell behind' in log.error.call_args.args[0]


def test_voice_cannot_request_a_wave():
    commands = VoiceCommands()
    events = LiveEvents(commands)
    tools = {tool['name']: tool for tool in voice.SESSION['delegation']['responses']['tools']}
    assert set(tools) == {'walk_to', 'find', 'look'}
    assert tools['walk_to']['parameters']['properties']['action']['enum'] == ['go', 'stop']
    events.handle(delegation(1))
    for call_id, arguments, name in [('a', '{}', 'wave'), ('b', args('go_and_wave', 'chair'), 'walk_to'),
                                     ('c', args('wave'), 'walk_to')]:
        result, _ = events.handle(call(1, call_id, arguments, name))
        assert json.loads(result['item']['output'])['status'] != 'accepted'
    assert commands.get() is None


def enqueue(commands, action, target='', offset=0):
    """Hand command_loop a wave command, which voice no longer offers."""
    with commands.condition:
        commands.latest = offset
        commands.pending = Command(action, target, offset)
        commands.condition.notify()


@pytest.mark.parametrize('compound', [False, True])
@pytest.mark.parametrize('arrival', [False, True])
def test_wave_is_conditional_on_arrival(compound, arrival):
    commands = VoiceCommands()
    node = Mock()
    trace = []
    node.publish_zero.side_effect = lambda **kwargs: trace.append('zero')
    node.start_wave.side_effect = lambda: trace.append('wave') or 'wave started'
    enqueue(commands, 'go_and_wave' if compound else 'go', 'chair', 1)

    def walk(target, poll):
        trace.append(target)
        if not compound:
            enqueue(commands, 'wave', offset=2)
            assert poll() is None
        return 0 if arrival else 1

    def report(command, status):
        assert command.target == 'chair'
        assert command.offset == (1 if compound else 2)
        trace.append(status)
        commands.disconnect('done')

    node.run.side_effect = walk
    with pytest.raises(ConnectionError):
        command_loop(node, commands.get, report)
    assert trace == ['chair', 'zero'] + (['wave', 'wave started'] if arrival else ['failed'])


@pytest.mark.parametrize('replacement', ['stop', 'go'])
def test_replacement_during_arrival_cleanup_discards_greeting(replacement):
    commands = VoiceCommands()
    enqueue(commands, 'go_and_wave', 'chair', 1)
    node = Mock()
    node.run.return_value = 0

    def replace(**kwargs):
        if commands.latest == 1:
            commands.submit(2, args(replacement, 'desk' if replacement == 'go' else ''))

    node.publish_zero.side_effect = replace
    outcomes = []

    def report(command, status):
        outcomes.append(status)
        commands.disconnect('done')

    with pytest.raises(ConnectionError):
        command_loop(node, commands.get, report)
    node.start_wave.assert_not_called()
    assert outcomes == ['stopped' if replacement == 'stop' else 'arrived']


def test_standalone_wave_and_stop_do_not_start_a_walk():
    commands = VoiceCommands()
    enqueue(commands, 'wave', offset=1)
    node = Mock()
    node.start_wave.return_value = 'wave started'
    outcomes = []

    def report(command, status):
        outcomes.append(status)
        if command.action == 'wave':
            commands.submit(2, args('stop'))
        else:
            commands.disconnect('done')

    with pytest.raises(ConnectionError):
        command_loop(node, commands.get, report)
    assert outcomes == ['wave started', 'stopped']
    node.run.assert_not_called()
    node.cancel_wave.assert_called_once()


def test_camera_failure_discards_wave_received_while_stopping():
    commands = VoiceCommands()
    commands.submit(1, args('go', 'chair'))
    node = Mock()
    node.run.side_effect = RuntimeError('camera disconnected')
    node.publish_zero.side_effect = lambda **_: enqueue(commands, 'wave', offset=2)
    outcomes = []

    def report(command, status):
        outcomes.append((command.target, command.offset, status))
        commands.disconnect('done')

    with pytest.raises(ConnectionError):
        command_loop(node, commands.get, report)
    assert outcomes == [('chair', 2, 'failed')]
    node.start_wave.assert_not_called()


def find_args(target):
    return json.dumps({'target': target})


def look_call(offset, call_id, question):
    return call(offset, call_id, json.dumps({'question': question}), name='look')


@pytest.mark.parametrize('outcome', ['found, 2.1 m away', 'found', 'not found', 'failed'])
def test_find_turns_without_walking_and_reports_its_outcome(outcome):
    commands = VoiceCommands()
    events = LiveEvents(commands)
    events.handle(delegation(1))
    for call_id, arguments, name in [('a', find_args(''), 'find'), ('b', args('go', 'chair'), 'find'),
                                     ('c', args('find', 'chair'), 'walk_to'),
                                     ('d', find_args('x' * 301), 'find')]:
        result, _ = events.handle(call(1, call_id, arguments, name))
        assert json.loads(result['item']['output'])['status'] != 'accepted'
    assert commands.get() is None
    result, _ = events.handle(call(1, 'e', find_args(' เก้าอี้สีแดง '), 'find'))
    assert json.loads(result['item']['output']) == {'status': 'accepted'}

    node = Mock()
    node.find.return_value = outcome
    outcomes = []

    def report(command, status):
        outcomes.append((command, status))
        commands.disconnect('done')

    with pytest.raises(ConnectionError):
        command_loop(node, commands.get, report)
    assert outcomes == [(Command('find', 'เก้าอี้สีแดง', 1), outcome)]
    node.run.assert_not_called()
    node.publish_zero.assert_called_once_with(count=10)


@pytest.mark.parametrize('replacement', ['stop', 'go'])
def test_stop_or_a_walk_ends_a_search(replacement):
    commands = VoiceCommands()
    commands.submit(1, find_args('chair'), 'find')
    node = Mock()
    node.run.return_value = 0
    actions = []

    def searching(target, poll):
        actions.append('search')
        commands.submit(2, args(replacement, 'desk' if replacement == 'go' else ''))
        raise NewCommand(poll())

    def report(command, status):
        actions.append(status)
        commands.disconnect('done')

    node.find.side_effect = searching
    node.publish_zero.side_effect = lambda **kwargs: actions.append('zero')
    with pytest.raises(ConnectionError):
        command_loop(node, commands.get, report)
    assert actions == ['search', 'zero', 'zero', 'stopped' if replacement == 'stop' else 'arrived']


def test_camera_failure_during_a_search_is_reported_as_failed():
    commands = VoiceCommands()
    commands.submit(1, find_args('chair'), 'find')
    node = Mock()
    node.find.side_effect = RuntimeError('camera stopped sending frames')
    outcomes = []

    def report(command, status):
        outcomes.append(status)
        commands.disconnect('done')

    with pytest.raises(ConnectionError):
        command_loop(node, commands.get, report)
    assert outcomes == ['failed']
    node.publish_zero.assert_called_once_with(count=10)


def converse(calls, look, log=None, close_after=None):
    """Run a session that receives these tool calls; returns (sent events, commands).

    The session closes after the first spoken outcome, or once close_after() holds.
    """
    async def exercise():
        sent = []
        inbox = asyncio.Queue()
        commands = VoiceCommands()
        audio = Mock()

        def read():
            time.sleep(0.005)
            return b'\x00\x00' * 320

        audio.read.side_effect = read
        closing = []

        class Socket:
            async def send(self, raw):
                event = json.loads(raw)
                sent.append(event)
                if event['type'] == 'session.start':
                    inbox.put_nowait({'type': 'session.started'})
                elif event['type'] == 'session.input_audio.append' and len(sent) == 2:
                    for incoming in calls:
                        inbox.put_nowait(incoming)
                elif event['type'] == 'session.input_audio.append' and close_after:
                    if close_after():
                        closing.append(event)
                    if len(closing) == 5:  # answers are sent after each microphone chunk
                        inbox.put_nowait({'type': 'session.closed'})
                elif event['type'] == 'session.commentary.append' and not close_after:
                    inbox.put_nowait({'type': 'session.closed'})

            async def recv(self):
                return json.dumps(await inbox.get())

            def __aiter__(self):
                return self

            __anext__ = recv

        with pytest.raises(ConnectionError, match='closed'):
            await asyncio.wait_for(_conversation(Socket(), audio, commands,
                                                 log or logging.getLogger(), look), 5)
        return sent, commands

    return asyncio.run(exercise())


def test_audio_upload_continues_while_first_ros_log_blocks():
    logging_started = threading.Event()
    uploaded = threading.Event()
    log = Mock()

    def slow_log(message):
        logging_started.set()
        assert uploaded.wait(2), 'startup logging blocked the microphone uploader'

    def on_upload():
        if logging_started.is_set():
            uploaded.set()
        return uploaded.is_set()

    log.info.side_effect = slow_log
    converse([], None, log, close_after=on_upload)
    assert uploaded.is_set()


def outputs(sent):
    return [json.loads(e['item']['output'])['status'] for e in sent
            if e['type'] == 'response.item.create']


def comments(sent):
    return [json.loads(e['content']) for e in sent if e['type'] == 'session.commentary.append']


def test_look_answers_from_the_camera_without_touching_navigation():
    asked = []

    def look(question):
        asked.append(question)
        return 'Yes, a red chair by the window.'

    sent, commands = converse([delegation(5), look_call(5, 'a', ' เห็นเก้าอี้ไหม ')], look)
    assert asked == ['เห็นเก้าอี้ไหม']
    assert outputs(sent) == ['looking']  # answered at once, before Astra
    assert comments(sent) == [{'question': 'เห็นเก้าอี้ไหม',
                               'seen': 'Yes, a red chair by the window.'}]
    assert commands.get() is None and commands.latest == -1  # a walk would go on undisturbed


def test_failed_look_is_spoken_and_keeps_the_session():
    log = Mock()
    sent, _ = converse([delegation(5), look_call(5, 'a', 'what do you see?')],
                       Mock(side_effect=RuntimeError('no camera picture in the last 2 s')), log)
    [comment] = comments(sent)
    assert comment['seen'].startswith('failed')
    assert 'no camera picture' in log.error.call_args.args[0]


def test_only_the_newest_look_is_spoken():
    newer_answered = threading.Event()
    older_answered = threading.Event()

    def look(question):
        if question == 'older':
            newer_answered.wait(2)
            older_answered.set()
            return 'a chair'
        newer_answered.set()
        return 'a desk'

    sent, _ = converse([delegation(5), look_call(5, 'a', 'older'), look_call(5, 'b', 'newer')],
                       look, close_after=older_answered.is_set)
    assert outputs(sent) == ['looking', 'looking']
    assert comments(sent) == [{'question': 'newer', 'seen': 'a desk'}]


def test_invalid_or_unanswerable_looks_start_nothing():
    look = Mock()
    calls = [delegation(5), look_call(5, 'a', '  '), look_call(5, 'b', 'x' * 301),
             call(5, 'c', args('go', 'chair'), name='look'), look_call(9, 'd', 'what do you see?'),
             call(5, 'e', args('stop'))]
    sent, _ = converse(calls, look, close_after=lambda: True)
    assert outputs(sent) == ['invalid question', 'invalid question', 'invalid arguments',
                             'unknown tool or delegation', 'accepted']
    look.assert_not_called()
    sent, _ = converse([delegation(5), look_call(5, 'a', 'what do you see?')], None,
                       close_after=lambda: True)
    assert outputs(sent) == ['camera unavailable']


def test_silent_scene_refresh_stop_and_shutdown_with_pending_vision():
    from er_goto.scene import SceneFrame, SceneMonitor

    async def exercise():
        inbox = asyncio.Queue()
        commands = VoiceCommands()
        calls, spoken, observations = [], [], []
        release = threading.Event()
        audio = Mock()
        audio.read.side_effect = lambda: time.sleep(0.005) or b'\0' * 640
        preview = np.zeros((48, 64, 3), dtype=np.uint8)

        def describe(image):
            calls.append(image)
            if len(calls) == 2:
                release.wait(3)
                return 'old view'
            return 'chair' if len(calls) == 1 else 'desk'

        scene = SceneMonitor(lambda: SceneFrame(time.monotonic(), preview, 'picture'),
                             describe, logging.getLogger(), interval=0.2)

        class Socket:
            async def send(self, raw):
                event = json.loads(raw)
                kind = event['type']
                if kind == 'session.start':
                    inbox.put_nowait({'type': 'session.started'})
                elif kind == 'session.thinking.append':
                    assert event['delegation_id'] is None
                    observations.append(event['content'])
                    if 'expired' in event['content']:
                        assert scene.paused
                        inbox.put_nowait(call(1, 'b', args('stop')))
                    elif 'desk' in event['content']:
                        inbox.put_nowait({'type': 'session.closed'})
                elif kind == 'session.input_audio.append' and len(calls) == 2 and not commands.current:
                    inbox.put_nowait(delegation(1))
                    inbox.put_nowait(call(1, 'a', '{"target":"chair"}', name='find'))
                elif kind == 'response.create':
                    command = commands.get()
                    assert scene.paused
                    if command.action == 'find':
                        self.search = command
                    else:
                        assert command.action == 'stop'
                        # Even a late result at the same offset cannot resume the camera.
                        commands.report(self.search, 'found')
                        commands.report(command, 'stopped')
                elif kind == 'session.commentary.append':
                    spoken.append(json.loads(event['content']))

            async def recv(self):
                return json.dumps(await inbox.get())

            def __aiter__(self):
                return self

            __anext__ = recv

        try:
            with pytest.raises(ConnectionError, match='closed'):
                await asyncio.wait_for(_conversation(Socket(), audio, commands,
                                                     logging.getLogger(), scene=scene), 2)
            assert len(observations) == 3
            assert 'chair' in observations[0] and 'expired' in observations[1]
            assert 'desk' in observations[2]
            assert spoken == [{'target': '', 'navigation': 'stopped'}]
            assert scene.inflight == 1
        finally:
            release.set()

    asyncio.run(exercise())
