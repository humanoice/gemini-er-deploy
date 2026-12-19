# SPDX-License-Identifier: GPL-3.0-only
"""Exercise voice navigation with simulated audio, Live events and a stationary robot."""

import asyncio
import json
import logging
import queue
import sys
import threading
from unittest.mock import AsyncMock, MagicMock, Mock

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
    events = LiveEvents(commands, Mock())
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
    assert commands.get() == Command('go', 'เก้าอี้สีแดง')
    assert events.handle(event) == []
    assert commands.get() is None


def test_stop_invalidates_old_calls_and_precedes_a_fresh_target():
    commands = VoiceCommands()
    commands.submit(1, 'go', 'chair')
    commands.submit(3, 'stop', '')
    assert commands.submit(2, 'go', 'table') == 'superseded'
    assert commands.submit(3, 'go', 'table') == 'superseded'
    commands.submit(4, 'go', 'desk')
    assert commands.get().action == 'stop'
    assert commands.get().target == 'desk'
    assert commands.get() is None


@pytest.mark.parametrize('disconnect', [True, False])
def test_active_walk_zeroed_before_next_target_or_disconnect(disconnect):
    commands = VoiceCommands()
    commands.submit(1, 'go', 'chair')
    node = Mock()
    actions = []

    def walk(target, poll):
        actions.append(target)
        if target == 'chair':
            commands.submit(2, 'go', 'desk')
            if disconnect:
                commands.disconnect('lost microphone')
            raise NewCommand(poll())
        return 'arrived'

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
    assert commands.submit(4, 'go', 'desk') == 'superseded'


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


def test_read_keeps_queued_opus_frames_separate():
    audio = RobotAudio()
    audio.error = None
    audio.stream = Mock(active=True)
    audio.input = queue.Queue()
    for block in (b'\x01\x00', b'\x02\x00', b'\x03\x00'):
        audio.input.put(block)
    assert [audio.read() for _ in range(3)] == [b'\x01\x00', b'\x02\x00', b'\x03\x00']
    assert audio.input.empty()


def test_live_session_delivers_only_current_navigation_outcome():
    def report(commands):
        command = commands.get()
        if command.action == 'stop':
            commands.report(search[0], 'found')
            commands.report(command, 'stopped')
        else:
            search.append(command)

    search = []
    sent, _ = converse([delegation(5), call(5, 'a', find_args('chair'), name='find'),
                        call(5, 'b', args('stop'))], None, on_reply=report)
    assert outputs(sent) == ['accepted', 'accepted']
    assert comments(sent) == [{'target': '', 'navigation': 'stopped'}]


def test_stop_interrupts_navigation_before_reporting_stopped():
    commands = VoiceCommands()
    commands.submit(1, 'go', 'chair')
    node = Mock()
    actions = []

    def waiting_for_vision(target, poll):
        commands.submit(2, 'stop', '')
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


def test_failed_session_names_its_cause_and_finishes_closing(monkeypatch):
    closed = threading.Event()

    async def finish():
        await asyncio.sleep(0.1)
        closed.set()

    peer = Mock()
    peer.connect = AsyncMock()
    peer.close = finish
    peer.recv = AsyncMock(side_effect=RuntimeError('microphone stream fell behind'))
    peer.playback = peer.monitor = AsyncMock()
    monkeypatch.setattr(voice, 'LivePeer', Mock(return_value=peer))
    monkeypatch.setattr(voice, 'RobotAudio', MagicMock())
    log = Mock()
    session = voice.VoiceSession(log, Mock())
    session.start()
    with pytest.raises(ConnectionError, match='microphone stream fell behind'):
        session.commands.get(2)
    session.close()
    assert 'Live video is off' in peer.connect.call_args.args[0]['instructions']
    assert closed.is_set() and not session.thread.is_alive()
    assert 'microphone stream fell behind' in log.error.call_args.args[0]


def test_voice_cannot_request_a_wave():
    commands = VoiceCommands()
    events = LiveEvents(commands, Mock())
    tools = {tool['name']: tool for tool in voice.SESSION['delegation']['responses']['tools']}
    assert set(tools) == {'walk_to', 'find', 'look'}
    assert tools['walk_to']['parameters']['properties']['action']['enum'] == ['go', 'stop']
    events.handle(delegation(1))
    for call_id, arguments, name in [('a', '{}', 'wave'), ('b', args('go_and_wave', 'chair'), 'walk_to'),
                                     ('c', args('wave'), 'walk_to')]:
        result, _ = events.handle(call(1, call_id, arguments, name))
        assert json.loads(result['item']['output'])['status'] != 'accepted'
    assert commands.get() is None


def find_args(target):
    return json.dumps({'target': target})


def look_call(offset, call_id, question):
    return call(offset, call_id, json.dumps({'question': question}), name='look')


@pytest.mark.parametrize('outcome', ['found, 2.1 m away', 'found', 'not found', 'failed'])
def test_find_turns_without_walking_and_reports_its_outcome(outcome):
    commands = VoiceCommands()
    events = LiveEvents(commands, Mock())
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
    assert outcomes == [(Command('find', 'เก้าอี้สีแดง'), outcome)]
    node.run.assert_not_called()
    node.publish_zero.assert_called_once_with(count=10)


@pytest.mark.parametrize('replacement', ['stop', 'go'])
def test_stop_or_a_walk_ends_a_search(replacement):
    commands = VoiceCommands()
    commands.submit(1, 'find', 'chair')
    node = Mock()
    node.run.return_value = 'arrived'
    actions = []

    def searching(target, poll):
        actions.append('search')
        commands.submit(2, replacement, 'desk' if replacement == 'go' else '')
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
    commands.submit(1, 'find', 'chair')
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


def converse(calls, look, log=None, close_after=None, on_reply=None):
    """Run the application protocol without a network connection."""
    async def exercise():
        sent = []
        inbox = asyncio.Queue()
        commands = VoiceCommands()
        for event in calls:
            inbox.put_nowait(event)

        def send(event):
            sent.append(event)
            if event['type'] == 'response.create' and on_reply:
                on_reply(commands)
            if event['type'] == 'session.commentary.append' and not close_after:
                inbox.put_nowait({'type': 'session.closed'})

        async def monitor():
            if close_after:
                while not close_after():
                    await asyncio.sleep(0.005)
                await asyncio.sleep(0.08)
                inbox.put_nowait({'type': 'session.closed'})

        peer = Mock(send=send, recv=inbox.get, monitor=monitor, playback=AsyncMock())
        with pytest.raises(ConnectionError, match='closed'):
            await asyncio.wait_for(_conversation(peer, commands, log or logging.getLogger(), look), 3)
        return sent, commands

    return asyncio.run(exercise())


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
