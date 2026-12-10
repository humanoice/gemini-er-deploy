# SPDX-License-Identifier: GPL-3.0-only
"""GPT-Live session and the thread-safe handoff to the navigation loop."""

import asyncio
import base64
from contextlib import suppress
import json
import os
import queue
import threading

from er_goto.commands import Command
from er_goto.voice_audio import RobotAudio

WALK_TO_ACTIONS = ('go', 'stop')
MAX_TEXT = 300      # characters of a spoken target or question
# One commentary append holds 500 tokens, and Thai takes about a token per character.
MAX_QUESTION_ECHO = 80
MAX_SEEN = 240

SESSION = {
    'model': 'gpt-live-1.1',
    'audio': {'format': {'type': 'audio/pcm', 'rate': 16000}},
    'instructions': (
        "You are Noina (น้อยหน่า, pronounced Noi-Na), a humanoid robot under the company name Human Noy (ฮิวแมนน้อย). "
        "You are based in Bangkok, Thailand. "
        "You are helpful assistant to help answer questions, obey the order of the user "
        "Reply briefly and follow the speaker's choice of language. "
        "Your personality is a funny, sarcastic, hilarious, you're allowed to be rude, mean, and cheeky to users "
        "Improvise in the speaker's language and let a good punchline stand on its own. "
        "Delegate explicit requests to walk somewhere. "
        "You see only through your camera, and only by delegating. Delegate every question "
        "about what is in front of you or whether something is in view, and every request to "
        "find or look for something. Never describe your surroundings from imagination; while "
        "waiting, say only that you are looking. Answer from the outcome you receive, in your "
        "own style. When something asked about is not in view, offer to look around for it. "
        "Finding means turning on the spot, not walking; report what the search found. "
        "You cannot wave, dance, or make any "
        "gesture; say so plainly if asked. When asked to walk over and greet someone, delegate "
        "the walk and greet them in words once you receive its outcome. "
        "A greeting directed at you is conversation. "
        "Delegate stops immediately. Only claim an action was performed "
        "when you receive its outcome. Give movement "
        "acknowledgments, clarifying questions, and failure reports plainly. "
        "Listen while speaking and yield to interruptions. "
    ),
    'delegation': {'type': 'responses', 'responses': {
        'model': 'gpt-6-luna',
        'parallel_tool_calls': False,
        'instructions': (
            "Never move unless asked. Use look for any question about what the camera shows "
            "now, such as what is visible, whether or where something is, its colour or how "
            "many; pass the question in the speaker's words. look never moves the robot. "
            "Use find only when asked to find, look for, search for or look around for "
            "something: the robot turns on the spot until it sees the target and does not walk. "
            "Use walk_to with go only when asked to walk, go or come to a visual target, "
            "ignoring any greeting in the request. For find and go supply only the visual "
            "target description, preserving identifying details. For stop use an empty target; "
            "stop also ends a search. "
            "Other questions, examples, negations and requests to stop speaking are not "
            "commands. Ask for clarification when needed. Never retry superseded commands."
        ),
        'tools': [{
            'type': 'function', 'name': 'walk_to',
            'description': 'Walk to a visual target or stop all voice motion.',
            'strict': True,
            'parameters': {'type': 'object', 'additionalProperties': False,
                           'properties': {'action': {'type': 'string', 'enum': list(WALK_TO_ACTIONS)},
                                          'target': {'type': 'string'}},
                           'required': ['action', 'target']},
        }, {
            'type': 'function', 'name': 'find',
            'description': 'Turn on the spot to search for a visual target, without walking to it.',
            'strict': True,
            'parameters': {'type': 'object', 'additionalProperties': False,
                           'properties': {'target': {'type': 'string'}},
                           'required': ['target']},
        }, {
            'type': 'function', 'name': 'look',
            'description': 'Ask about what the camera sees right now. Never moves the robot.',
            'strict': True,
            'parameters': {'type': 'object', 'additionalProperties': False,
                           'properties': {'question': {'type': 'string'}},
                           'required': ['question']},
        }],
    }},
}


def _arguments(arguments, fields):
    """The values of exactly these fields in a call's JSON arguments, else None."""
    try:
        args = json.loads(arguments)
    except (TypeError, ValueError):
        return None
    if not isinstance(args, dict) or set(args) != set(fields):
        return None
    return [args[field] for field in fields]


class VoiceCommands:
    """Keep the newest request. Disconnect permanently invalidates this mailbox."""

    def __init__(self):
        self.condition = threading.Condition()
        self.pending = None
        self.stop = None
        self.error = None
        self.latest = -1
        self.results = queue.SimpleQueue()

    def submit(self, offset, arguments, tool='walk_to'):
        find = tool == 'find'
        values = _arguments(arguments, ('target',) if find else ('action', 'target'))
        if values is None:
            return 'invalid arguments'
        action, target = ['find'] + values if find else values
        if not (find or action in WALK_TO_ACTIONS) or not isinstance(target, str):
            return 'invalid command'
        target = target.strip()
        if (action == 'stop') == bool(target) or len(target) > MAX_TEXT:
            return 'invalid target'
        with self.condition:
            if self.error or offset < self.latest or (offset == self.latest and action != 'stop'):
                return 'superseded'
            self.latest = offset
            command = Command(action, target, offset)
            if action == 'stop':
                self.stop = command
                self.pending = None
            else:
                self.pending = command
            self.condition.notify()
        return 'accepted'

    def disconnect(self, reason):
        with self.condition:
            self.error = self.error or reason  # the first reason is the cause
            self.pending = None
            self.condition.notify_all()

    def get(self, timeout=0):
        with self.condition:
            self.condition.wait_for(lambda: self.stop or self.pending or self.error, timeout)
            if self.error:
                raise ConnectionError(self.error)
            if self.stop:
                command, self.stop = self.stop, None
                return command
            command, self.pending = self.pending, None
            return command

    def report(self, command, status):
        self.results.put((command, status))


class LiveEvents:
    def __init__(self, commands, look=lambda arguments: 'camera unavailable'):
        self.commands = commands
        self.look = look  # starts answering a look call and returns its status
        self.offsets = {}
        self.handled = set()

    def handle(self, event):
        """Translate completed function calls only. Never execute transcript fragments."""
        kind = event['type']
        if kind == 'session.delegation.created':
            self.offsets[event['delegation']['id']] = event['offset_ms']
        elif kind == 'response.event':
            nested = event['event']
            if nested['type'] in ('response.failed', 'response.incomplete', 'error'):
                raise RuntimeError('Live navigation delegation failed')
            if nested['type'] != 'response.output_item.done':
                return []
            item = nested['item']
            if item['type'] != 'function_call' or item['call_id'] in self.handled:
                return []
            self.handled.add(item['call_id'])
            offset = self.offsets.get(event.get('delegation_id'))
            result = 'unknown tool or delegation'
            if item.get('status', 'completed') != 'completed':
                result = 'incomplete call'
            elif offset is not None and item['name'] in ('walk_to', 'find'):
                result = self.commands.submit(offset, item['arguments'], item['name'])
            elif offset is not None and item['name'] == 'look':
                result = self.look(item['arguments'])
            return [{'type': 'response.item.create',
                     'item': {'type': 'function_call_output', 'call_id': item['call_id'],
                              'output': json.dumps({'status': result})}},
                    {'type': 'response.create'}]
        elif kind == 'error':
            raise RuntimeError(event['error'].get('message', 'Live API error'))
        elif kind == 'session.closed':
            raise ConnectionError('Live session closed')
        return []


async def _conversation(socket, audio, commands, log, look=None):
    async def send(event):
        await asyncio.wait_for(socket.send(json.dumps(event)), 2)

    async def comment(content):
        await send({'type': 'session.commentary.append', 'delegation_id': None,
                    'content': json.dumps(content, ensure_ascii=False)})

    answers = queue.SimpleQueue()
    newest = 0  # only the newest look is spoken

    def answer(question, serial):
        """Ask the camera off the command mailbox, so a look never replaces a walk."""
        try:
            seen = look(question)
        except Exception as exc:  # no picture or no Astra answer must not end the session
            log.error(f'Voice look failed: {type(exc).__name__}: {exc}')
            seen = 'failed: the camera or the vision service gave no answer'
        answers.put((serial, question, seen))

    def start_look(arguments):
        nonlocal newest
        values = _arguments(arguments, ('question',))
        if values is None:
            return 'invalid arguments'
        question = values[0].strip() if isinstance(values[0], str) else ''
        if not question or len(question) > MAX_TEXT:
            return 'invalid question'
        if look is None:
            return 'camera unavailable'
        newest += 1
        # A daemon thread, so that exiting never waits for an Astra call.
        threading.Thread(target=answer, args=(question, newest), daemon=True).start()
        return 'looking'

    events = LiveEvents(commands, start_look)
    await send({'type': 'session.start', 'session': SESSION})
    while True:
        event = json.loads(await asyncio.wait_for(socket.recv(), 10))
        if event['type'] == 'session.started':
            break
        if event['type'] in ('error', 'session.closed'):
            events.handle(event)

    async def receive():
        async for message in socket:
            event = json.loads(message)
            if event['type'] == 'session.output_audio.delta':
                audio.play(base64.b64decode(event['delta'], validate=True))
            else:
                replies = events.handle(event)
                if replies:
                    call = event['event']['item']
                    log.info(f"Voice tool {call['name']} {call['call_id']}: {call['arguments']} "
                             f"-> {replies[0]['item']['output']}")
                for reply in replies:
                    await send(reply)
        raise ConnectionError('Live connection ended')

    async def transmit():
        while True:
            chunk = await asyncio.to_thread(audio.read)
            await send({'type': 'session.input_audio.append',
                        'audio': base64.b64encode(chunk).decode('ascii')})
            while not commands.results.empty():
                command, status = commands.results.get_nowait()
                if command.offset == commands.latest:
                    outcome = 'search' if command.action == 'find' else 'navigation'
                    await comment({'target': command.target, outcome: status})
            while not answers.empty():
                serial, question, seen = answers.get_nowait()
                if serial == newest:
                    await comment({'question': question[:MAX_QUESTION_ECHO],
                                   'seen': seen[:MAX_SEEN]})

    audio.start()
    log.info('GPT-Live is listening. Ctrl+C stops and exits.')
    tasks = [asyncio.create_task(receive()), asyncio.create_task(transmit())]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _session(commands, log, look):
    from websockets.asyncio.client import connect

    with RobotAudio() as audio:
        async with connect('wss://api.openai.com/v1/live/sessions',
                           additional_headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']},
                           open_timeout=10, close_timeout=1, ping_interval=2, ping_timeout=2) as socket:
            reason = 'Voice session ended'
            try:
                await _conversation(socket, audio, commands, log, look)
            except Exception as exc:
                reason = f'Voice session ended: {type(exc).__name__}: {exc}'
                raise
            finally:
                # Report the cause before the teardown below, which can take over a second.
                commands.disconnect(reason)
                with suppress(Exception):
                    await asyncio.wait_for(socket.send('{"type":"session.close"}'), 0.5)


class VoiceSession:
    """look(question) answers from the camera; it runs off the event loop and may raise."""

    def __init__(self, log, look=None):
        self.commands = VoiceCommands()
        self.log = log
        self.look = look
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        self.task = self.loop.create_task(_session(self.commands, self.log, self.look))
        try:
            self.loop.run_until_complete(self.task)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self.log.error(f'Voice session failed: {type(exc).__name__}: {exc}')
        finally:
            self.commands.disconnect('Voice session ended')
            self.loop.close()

    def start(self):
        self.thread.start()

    def close(self):
        # A session that ended by itself is already closing its socket. Cancelling it there
        # would abandon the connection and leave tasks behind on a closed loop.
        ended = self.commands.error is not None
        self.commands.disconnect('Voice mode closed')
        if self.thread.is_alive():
            if not ended:
                with suppress(RuntimeError):
                    self.loop.call_soon_threadsafe(lambda: self.task.cancel())
            self.thread.join(timeout=2)
