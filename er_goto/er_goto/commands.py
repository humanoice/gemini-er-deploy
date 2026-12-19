# SPDX-License-Identifier: GPL-3.0-only
"""Command dispatch shared by the terminal and voice modes."""

from typing import NamedTuple, Optional


class Command(NamedTuple):
    action: str  # 'go', 'find', 'stop', 'help' or 'quit'
    target: Optional[str]


class NewCommand(Exception):
    """Interrupt an active walk so the control loop can process another command."""

    def __init__(self, command):
        super().__init__(command)
        self.command = command


def _navigate(node, command, get_command, report):
    """Walk to (go) or turn to find (find) command.target, then report the outcome.

    An outcome superseded by a newer command is still reported; voice mode speaks
    only the outcome of its current command.
    """
    drive = node.find if command.action == 'find' else node.run
    try:
        status = drive(command.target, get_command)
    except NewCommand:
        raise
    except Exception as exc:
        node.get_logger().error(f'{type(exc).__name__}: {exc}')
        status = 'failed'
    finally:
        node.publish_zero(count=10)
    report(command, status)


def command_loop(node, get_command, report=lambda command, status: None, pending=None,
                 help_text=None):
    """Run pending, then commands until 'quit'. get_command(timeout) returns a Command or None."""
    log = node.get_logger()
    while True:
        command = pending or get_command(0.25)
        pending = None
        if command is None:
            continue
        try:
            if command.action == 'quit':
                return
            if command.action == 'help':
                log.info(help_text)
            elif command.action == 'stop':
                node.publish_zero()
                log.info('Stopped. Waiting for the next command')
                report(command, 'stopped')
            elif command.action in ('go', 'find'):
                _navigate(node, command, get_command, report)
                log.info('Waiting for the next command')
        except NewCommand as exc:
            log.info(f'Leaving "{command.target}" for a new command')
            pending = exc.command
        except Exception as exc:
            log.error(f'{type(exc).__name__}: {exc}')
            report(command, 'failed')
