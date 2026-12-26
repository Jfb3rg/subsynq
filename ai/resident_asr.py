import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile


class ReaderExited(RuntimeError):
    """The child disappeared before returning a result."""


class ResidentASRProcess:
    def __init__(self, command):
        self.reply, signal = os.pipe()
        try:
            self.process = subprocess.Popen([*command, str(signal)], stdin=subprocess.PIPE, bufsize=0, pass_fds=(signal,))
        except BaseException:
            os.close(self.reply)
            raise
        finally:
            os.close(signal)

    def request(self, *arguments, timeout):
        with tempfile.TemporaryDirectory(prefix='resident-asr-') as folder:
            response = Path(folder)/'response.json'
            command = json.dumps([*arguments, str(response)]).encode() + b'\n'
            try:
                self.process.stdin.write(command)
            except BrokenPipeError as error:
                raise ReaderExited('Modellprocessen avslutades före läsningen.') from error
            ready, _, _ = select.select([self.reply], [], [], timeout)
            if not ready:
                raise TimeoutError('Modellprocessen överskred sin tidsgräns.')
            if os.read(self.reply, 1) != b'1':
                raise ReaderExited('Modellprocessen avslutades utan svar.')
            result = json.loads(response.read_text())
            if result.get('status') != 'ok':
                raise RuntimeError(result.get('error') or 'Modellprocessen lämnade ett ogiltigt svar.')
            return result

    def close(self):
        self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        os.close(self.reply)


def serve_requests(signal, read):
    for line in sys.stdin.buffer:
        *arguments, response = json.loads(line)
        try:
            result = read(*arguments)
        except Exception as error:
            result = {'status': 'error', 'error': f'{type(error).__name__}: {error}'[:500]}
        Path(response).write_text(json.dumps(result))
        os.write(signal, b'1')
