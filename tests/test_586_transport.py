"""586 point 3: a question the engine may have received is sent once, also through the outer retries. A real local test server, no models."""
import io
import json
import socket
import sqlite3
import ssl
import struct
import tempfile
import threading
import time
import unittest
import urllib.error
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import comparison_budget as budget
import job_attempts
import review_recovery
import translation_recovery as transport
import worker as w
from test_578_review import answer, row
from test_581_review import dialogue

DEAD = {'error': 'llama runner process has terminated: exit status 2'}


class Engine:
    """Reads each whole question, then follows a script. The last entry repeats."""

    def __init__(self, *script):
        self.script, self.questions, self.unloads = list(script), [], 0
        self.listener = socket.create_server(('127.0.0.1', 0))
        self.url = f'http://127.0.0.1:{self.listener.getsockname()[1]}/api/generate'
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self):
        while True:
            try:
                link, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self.answer, args=(link,), daemon=True).start()

    def answer(self, link):
        with link:
            link.settimeout(5)
            try:
                self.handle(link)
            except OSError:
                pass

    def handle(self, link):
        data = b''
        while b'\r\n\r\n' not in data:
            part = link.recv(65536)
            if not part:
                return
            data += part
        head, body = data.split(b'\r\n\r\n', 1)
        size = next(int(line.split(b':')[1]) for line in head.split(b'\r\n') if line.lower().startswith(b'content-length'))
        while len(body) < size:
            body += link.recv(65536)
        question = json.loads(body)
        if question.get('keep_alive') == 0:
            self.unloads += 1
            return self.reply(link, 200, {'done': True, 'done_reason': 'unload'})
        self.questions.append(question)
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if step == 'reset':
            link.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
        elif step == 'half':            # a stated length that never comes
            link.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{"done": tr')
        elif step == 'cut':             # no length: the end of the connection is the end of the answer
            link.sendall(b'HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{"done": true, "response": "He')
        elif step == 'silent':
            threading.Event().wait(.6)          # time.sleep is patched
        elif step != 'close':
            self.reply(link, *step)

    @staticmethod
    def reply(link, code, body):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        link.sendall(b'HTTP/1.1 %d x\r\nContent-Length: %d\r\nConnection: close\r\n\r\n' % (code, len(data)) + data)

    def close(self):
        self.listener.close()


def good(**fields):
    return 200, {'model': 'test', 'done': True, 'done_reason': 'stop', 'response': 'Hej.', **fields}


UNCERTAIN = ['close', 'reset', 'half', 'cut', 'silent', (502, {'error': 'bad gateway'}), (502, b'<html>'), (503, {'error': 'busy'}),
             (500, {'error': 'unexpected EOF'}), (500, {'error': 'an error was encountered while running the model: unexpected EOF'}),
             (500, {'error': 'llama runner process has terminated: signal: killed'}), (500, {'error': 'model requires more system memory'})]


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='subsynq586-transport-')
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / 'jobs.db'
        self.state = threading.local()
        self.state.__dict__.update(job_id=7, device='cpu', active_model=None)
        self.allowed = Mock()
        for name, value in dict(DATABASE=self.db, STANDARD_PIPELINE=True, SV_GUARD=False, REVIEW_MODEL_NAME='test', MODEL_NAME='test', MODEL_JOB=self.state,
                                CONTEXT_MODE='off', CPU_GEMMA_CTX=0, FINAL_CONTEXT=False, TRANSLATION_CONTEXT=False, BATCH_TRIAL='0', _CALL_CACHE={},
                                _CLAIMS={}, _UNSETTLED={}, _CONTROL=None, load_glossary=Mock(return_value=[]), check_cancelled=Mock(), require_text_model=self.allowed,
                                require_standard_device=Mock(), cloud_base_url=Mock(return_value=''), log_model_timing=Mock(),
                                shown_model_name=lambda name: name, block_release_due=lambda: False, parallel_workers=lambda *a, **k: 1).items():
            self.enterContext(patch.object(w, name, value))
        self.sleep = self.enterContext(patch.object(w.time, 'sleep'))

        self.claim()

    def claim(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            w._CLAIMS[w.claim_key(7)] = job_attempts.claim(db, 7)

    def claims(self, cases):
        """Each case is a job run of its own."""
        for case in cases:
            self.db.unlink(missing_ok=True)
            self.claim()
            yield case

    def engine(self, *script):
        engine = Engine(*script)
        self.addCleanup(engine.close)
        self.enterContext(patch.object(w, 'TRANSLATE_URL', engine.url))
        return engine

    def quick(self):
        """The real call with a short limit per socket operation, so a silent engine ends at once."""
        real = transport.open_plain
        return patch.object(transport, 'open_plain', lambda request, timeout=900, **kw: real(request, timeout=min(timeout, .2), **kw))

    def ask(self, prompt='x', **fields):
        return w.call_ollama({'model': 'test', 'prompt': prompt, **fields})


class Questions(Base):
    def test_an_uncertain_question_is_sent_once_even_when_the_caller_asks_again(self):
        for step in self.claims(UNCERTAIN):
            with self.subTest(step=step), self.quick():
                engine = self.engine(step)
                for _ in range(3):
                    with self.assertRaises(RuntimeError) as raised:
                        self.ask()
                self.assertEqual(len(engine.questions), 1)
                self.assertIn('Sparade utkast kan prövas', str(raised.exception))
                with self.assertRaises(RuntimeError):
                    self.ask('another question')
                self.assertEqual(len(engine.questions), 2, 'another question is its own decision')
        self.sleep.assert_not_called()

    def test_only_the_next_claim_may_ask_again(self):
        engine = self.engine('close', good())
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                self.ask()
        self.claim()            # the user started the job again
        self.assertEqual(self.ask()['response'], 'Hej.')
        self.assertEqual((len(engine.questions), len(w._UNSETTLED)), (2, 1))

    def test_a_development_run_without_a_claim_keeps_no_memory(self):
        w._CLAIMS.clear()
        engine = self.engine('close', good())
        with self.assertRaises(RuntimeError):
            self.ask()
        self.assertEqual(len(engine.questions), 1)
        self.assertEqual(self.ask()['response'], 'Hej.')
        self.assertEqual(w._UNSETTLED, {})

    def test_parallel_parts_share_what_was_sent(self):
        engine = self.engine('close')

        def part():
            with self.assertRaises(RuntimeError):
                self.ask()
        w.run_parallel([part], 1)
        part()
        self.assertEqual(len(engine.questions), 1)

    def test_a_named_process_crash_is_asked_again_at_most_twice(self):
        engine = self.engine((500, DEAD), (500, DEAD), good())
        self.assertEqual(self.ask()['response'], 'Hej.')
        self.assertEqual((len(engine.questions), [call.args for call in self.sleep.call_args_list]), (3, [(5,), (10,)]))
        engine = self.engine((500, DEAD))
        with self.assertRaisesRegex(RuntimeError, 'HTTP 500') as raised:
            self.ask('again')
        self.assertEqual(len(engine.questions), 3)
        self.assertNotIn('kan ha tagits emot', str(raised.exception))

    def test_a_refused_connection_never_carried_the_question(self):
        with socket.create_server(('127.0.0.1', 0)) as listener:
            port = listener.getsockname()[1]
        engine = self.engine(good())
        address = engine.url
        self.sleep.side_effect = lambda seconds: setattr(w, 'TRANSLATE_URL', address)
        with patch.object(w, 'TRANSLATE_URL', f'http://127.0.0.1:{port}/api/generate'):
            self.assertEqual(self.ask()['response'], 'Hej.')
        self.assertEqual((len(engine.questions), self.sleep.call_count), (1, 1))

    def test_certificate_failures_are_not_repeated(self):
        for error in self.claims((urllib.error.URLError(ssl.SSLCertVerificationError('bad')), urllib.error.URLError(ssl.SSLError('x')),
                                                    ssl.SSLEOFError('while waiting for the answer'))):
            with self.subTest(error=error), patch.object(w.urllib.request, 'urlopen', side_effect=error) as send, self.assertRaises(RuntimeError):
                self.ask()
            self.assertEqual(send.call_count, 1)

    def test_a_complete_but_unacceptable_answer_is_the_callers_decision(self):
        for body in (b'[]', b'{"done":true,"done":true}'):
            engine = self.engine((200, body))
            for _ in range(2):
                with self.assertRaises(ValueError):
                    self.ask(body.decode())
            self.assertEqual(len(engine.questions), 2)

    def test_pause_cancellation_and_a_new_owner_stop_the_next_attempt(self):
        def taken(seconds):
            with closing(sqlite3.connect(self.db)) as db, db:
                job_attempts.claim(db, 7)

        def paused(seconds):
            self.allowed.side_effect = RuntimeError('pausad')

        def stopped(seconds):
            w.check_cancelled.side_effect = w.JobCancelled('stop')
        for happens, expected in ((paused, 'pausad'), (stopped, 'stop'), (taken, 'tagits över')):
            with self.subTest(expected=expected):
                self.allowed.side_effect = w.check_cancelled.side_effect = None
                self.sleep.side_effect = happens
                engine = self.engine((500, DEAD), good())
                with self.assertRaisesRegex(RuntimeError, expected):
                    self.ask()
                self.assertEqual(len(engine.questions), 1)

    def test_time_and_rental_are_not_extended_by_a_new_attempt(self):
        clock = [100.0]
        real = time.monotonic
        with patch.object(w.time, 'monotonic', lambda: clock[0] + real() * 0):
            engine = self.engine((500, DEAD), good())
            self.sleep.side_effect = lambda seconds: clock.__setitem__(0, clock[0] + 1000)
            with self.assertRaisesRegex(RuntimeError, 'Tiden för ett nytt försök'):
                self.ask()
            self.assertEqual(len(engine.questions), 1)
        self.sleep.side_effect = None
        self.state.device = 'cloud-cpu-vast'
        for left, sent in ((62, 1), (600, 2)):
            with self.subTest(left=left), patch.object(w, '_CONTROL', SimpleNamespace(server={'expires': time.time() + left})), \
                    patch.object(w, 'is_cloud_cpu', return_value=True):
                engine = self.engine((500, DEAD), good())
                if sent == 1:
                    with self.assertRaises(RuntimeError):
                        self.ask()
                else:
                    self.assertEqual(self.ask()['response'], 'Hej.')
                self.assertEqual(len(engine.questions), sent)

    def test_gpu_placement_is_proved_again_and_never_falls_back(self):
        self.state.device = 'cloud-vast'
        engine = self.engine((500, DEAD), good())
        checks = []

        def placed(url, request, actual, allowed):
            checks.append(actual)
            if len(checks) == 2 and self.partial:
                raise RuntimeError('CPU-reserv är inte tillåten')
            return {**request, 'options': {'num_gpu': 999}}
        with patch('gpu_policy.require_cloud_gpu', placed), patch.object(w, 'cloud_base_url', return_value='https://cloud.invalid'):
            self.partial = False
            self.assertEqual(self.ask()['response'], 'Hej.')
            self.assertEqual((len(checks), len(engine.questions)), (2, 2))
            self.assertTrue(all(item['options']['num_gpu'] == 999 for item in engine.questions))
            self.partial = True
            checks.clear()
            engine = self.engine((500, DEAD), good())
            with self.assertRaisesRegex(RuntimeError, 'CPU-reserv'):
                self.ask('two')
            self.assertEqual(len(engine.questions), 1)

    def test_a_failed_preload_never_carried_the_question(self):
        self.state.device = 'cloud-vast'
        engine = self.engine(good())
        placed = Mock(side_effect=[ConnectionResetError('preload'), {'model': 'test', 'prompt': 'x'}])
        with patch('gpu_policy.require_cloud_gpu', placed), patch.object(w, 'cloud_base_url', return_value='https://cloud.invalid'):
            self.assertEqual(self.ask()['response'], 'Hej.')
            self.assertEqual((placed.call_count, len(engine.questions)), (2, 1))
            placed.side_effect = urllib.error.URLError(ssl.SSLCertVerificationError('bad'))
            with self.assertRaises(RuntimeError):
                self.ask('two')
            self.assertEqual(placed.call_count, 3)

    def test_an_unload_keeps_its_own_retries(self):
        reply = io.BytesIO(b'{"done":true,"done_reason":"unload"}')
        with patch.object(w.urllib.request, 'urlopen', side_effect=[ConnectionResetError(), ConnectionResetError(), reply]) as send:
            self.assertEqual(w.call_ollama({'model': 'test', 'keep_alive': 0})['done_reason'], 'unload')
        self.assertEqual(send.call_count, 3)


class Reviews(Base):
    def review(self, engine, recovery, rows=12):
        return w.assess_translation_quality(dialogue(rows), audit=[], whole_file=True, recovery=recovery)

    def drained(self, *script):
        engine = self.engine(*script)
        recovery = review_recovery.Recovery()
        with self.quick():
            self.review(engine, recovery)
            w.assess_translation_quality(dialogue(12), audit=[], whole_file=True, recovery=recovery, retry_only=True)
        return engine, recovery

    def test_optional_review_loses_the_block_instead_of_asking_twice(self):
        for w._CLAIMS[w.claim_key(7)], step in enumerate(UNCERTAIN):
            with self.subTest(step=step):
                engine, recovery = self.drained(step)
                self.assertEqual(len(engine.questions), 1)
                self.assertEqual({item['reason'] for item in recovery.summary()['missing']}, {'transport'})
                self.assertEqual((len(recovery.summary()['missing']), recovery.summary()['extra']), (12, 0))

    def test_optional_review_asks_again_after_a_named_crash(self):
        engine, recovery = self.drained((500, DEAD))
        self.assertEqual((len(engine.questions), recovery.summary()['extra']), (2, 1))

    def test_mandatory_review_stops_and_is_never_skipped(self):
        for step in self.claims(UNCERTAIN):
            with self.subTest(step=step), self.quick():
                engine = self.engine(step)
                with self.assertRaises(RuntimeError):
                    self.review(engine, None)
                self.assertEqual(len(engine.questions), 1)

    def test_mandatory_source_audit_sends_once(self):
        rows = [dict(id=i, source='Turn back now, please.', start=i, end=i + 1) for i in range(4)]
        for step in self.claims(('close', 'cut', (502, b''), (500, {'error': 'unexpected EOF'}))):
            engine = self.engine(step)
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    w.assess_source_quality(rows, 'film.mkv')
            self.assertEqual(len(engine.questions), 1)


class Comparisons(Base):
    def setUp(self):
        super().setUp()
        self.job = dict(id=7, _budgeted_comparisons=True)
        self.before = [row(1, 'Turn back now!', 'Vänd!')]
        self.after = [dict(self.before[0], sv='Vänd om nu!')]
        self.records = []

    def compare(self):
        return w.compare_repair_proposal(self.job, self.before, self.after, {1}, record=self.records.append)

    def spent(self):
        with closing(sqlite3.connect(self.db)) as db:
            return (db.execute('SELECT target,row_id,calls FROM comparison_calls_v1 ORDER BY target').fetchall(),
                    db.execute('SELECT COALESCE(SUM(places),0) FROM comparison_reserved_v1').fetchone()[0])

    def test_a_lost_comparison_keeps_the_text_and_is_never_asked_again(self):
        for step in self.claims(('close', 'reset', 'half', 'cut', (500, {'error': 'unexpected EOF'}))):
            with self.subTest(step=step):
                engine = self.engine(step)
                for _ in range(2):              # a later repair round proposes the same edit
                    self.assertEqual(self.compare(), self.before)
                    self.assertEqual((self.records[-1]['error_kind'], self.records[-1]['outcomes']), ('transport', {1: 'kept_transport_error'}))
                self.assertEqual(len(engine.questions), 1)
                self.assertEqual(self.spent(), ([('sv', 1, 1)], 0))

    def test_other_uncertain_failures_still_stop_after_one_question(self):
        for step in self.claims(('silent', (502, {'error': 'bad gateway'}), (500, {'error': 'out of memory'}))):
            with self.subTest(step=step), self.quick():
                engine = self.engine(step)
                with self.assertRaises(RuntimeError) as raised:
                    self.compare()
                self.assertNotIsInstance(raised.exception, budget.ComparisonUnavailable)
                self.assertEqual(len(engine.questions), 1)

    def test_a_named_crash_uses_the_ordinary_allowance(self):
        verdicts = [(200, {'model': 'test', 'done': True, **answer([1], choice)}) for choice in 'ba']
        engine = self.engine((500, DEAD), *verdicts)
        self.assertEqual(self.compare(), self.after)
        self.assertEqual((len(engine.questions), self.spent()), (3, ([('*', -1, 1), ('sv', 1, 3)], 0)))


class Rule(unittest.TestCase):
    def test_one_rule_for_every_category(self):
        self.assertEqual({c for c in transport.CATEGORIES if transport.may_resend(c)}, set(transport.RETRYABLE))
        self.assertEqual({c for c in transport.CATEGORIES if not transport.may_resend(c, sent=False)}, {'tls'})

    def test_only_an_unfinished_document_is_cut_short(self):
        self.assertTrue(all(transport.cut_short(body) for body in (b'', b'{"a', b'{"a":1', b'\xff')))
        self.assertFalse(any(transport.cut_short(body) for body in (b'{}', b'[]', b'{"a":1,"a":2}', b'null')))


if __name__ == '__main__':
    unittest.main()
