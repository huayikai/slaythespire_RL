"""CommunicationMod child process. Only control protocol lines go to stdout."""

import ctypes
import json
import os
from pathlib import Path
import sys
import threading


def main():
    work = Path(os.environ['STS_POLICY_LIVE_WORK'])
    encoding = f'cp{ctypes.windll.kernel32.GetACP()}' if os.name == 'nt' else 'utf-8'
    inbox = work / 'command.json'
    stopped = threading.Event()
    lock = threading.Lock()
    revision = 0
    sequence = 0
    destination = sys.stdout.buffer

    with (work / 'events.jsonl').open('ab', buffering=0) as events:
        def emit(message):
            events.write((json.dumps(message, ensure_ascii=True) + '\n').encode('ascii'))

        def commands():
            nonlocal sequence
            while not stopped.wait(0.018):
                try:
                    request = json.loads(inbox.read_text(encoding='ascii'))
                except (FileNotFoundError, PermissionError):
                    continue
                if request['seq'] <= sequence:
                    continue
                sequence = request['seq']
                with lock:
                    if request['revision'] != revision:
                        emit({'error': 'Game state changed before the command could be sent.'})
                        continue
                    destination.write(request['command'].encode(encoding) + b'\n')
                    destination.flush()

        worker = threading.Thread(target=commands, daemon=True)
        worker.start()
        try:
            destination.write(b'ready\n')
            destination.flush()
            for line in sys.stdin.buffer:
                if not line.strip():
                    continue
                state = json.loads(line.decode(encoding, errors='replace'))
                with lock:
                    revision += 1
                    state['_relay_revision'] = revision
                    emit(state)
        finally:
            stopped.set()
            worker.join(timeout=1)


if __name__ == '__main__':
    main()

