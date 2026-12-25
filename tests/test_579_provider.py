import json
import socket
import ssl
import sys
import threading
import unittest
import urllib.request
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import cloud_gpu
import cloud_provider as cp

KEY = 'synthetic-key-123'
LABEL = 'sq-install1-attempt1'
IDS = {'vast': 77, 'runpod': 'pod77'}
OFFERS = {'vast': {'id': '42', 'price': 0.30}, 'runpod': {'id': 'NVIDIA Test', 'price': 0.30}}
DROP = object()


class Simulator:

    def __init__(self):
        self.calls, self.answer = [], None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def handle_any(self):
                raw = self.rfile.read(int(self.headers.get('Content-Length') or 0))
                parts = urlsplit(self.path)
                body = json.loads(raw) if raw else None
                outer.calls.append((self.command, parts.path, body, self.headers.get('Authorization')))
                result = outer.answer(self.command, parts.path, parse_qs(parts.query), body)
                if result is DROP:
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                status, payload, *rest = result
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                for name, value in (rest[0] if rest else {}).items():
                    self.send_header(name, value)
                if status != 204:
                    self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                if status != 204:
                    self.wfile.write(data)

            do_GET = do_PUT = do_POST = do_DELETE = handle_any

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


class ProviderCase(unittest.TestCase):
    def setUp(self):
        self.sim = Simulator()
        self.addCleanup(self.sim.close)
        for target, name, value in ((cloud_gpu, 'VAST_API', '/api/v0'), (cloud_gpu, 'RUNPOD_API', '/v1'),
                                    (cp, 'VAST_LIST_API', '/api/v1')):
            self.enterContext(patch.object(target, name, self.sim.url + value))
        self.enterContext(patch.dict('os.environ', {'no_proxy': '*', 'NO_PROXY': '*'}))
        self.enterContext(patch.object(cp, '_seen', set()))

    def reply(self, *result):
        self.sim.answer = lambda *_: result if len(result) > 1 else result[0]

    def create(self, provider, label=LABEL):
        return cp.create(provider, KEY, OFFERS[provider], 'echo hi\n', device='cuda', label=label)

    def methods(self):
        return [call[0] for call in self.sim.calls]


class CreateTests(ProviderCase):
    def test_one_labelled_request_returns_the_id(self):
        self.reply(200, {'success': True, 'new_contract': 77})
        self.assertEqual(self.create('vast'), (77, 0.30))
        method, path, body, auth = self.sim.calls[0]
        self.assertEqual((method, path, body['label'], auth), ('PUT', '/api/v0/asks/42/', LABEL, f'Bearer {KEY}'))
        self.reply(201, {'id': 'pod77', 'costPerHr': '9.00'})
        self.assertEqual(self.create('runpod'), ('pod77', 9.0))
        method, path, body, _auth = self.sim.calls[1]
        self.assertEqual((method, path, body['name'], body['gpuTypeIds']), ('POST', '/v1/pods', LABEL, ['NVIDIA Test']))
        self.assertEqual(len(self.sim.calls), 2)

    def test_explicit_refusals(self):
        for provider, status, body in (
                ('vast', 200, {'success': False, 'error': 'no_such_ask', 'msg': 'gone'}),
                ('vast', 400, {'success': False, 'error': 'invalid_args', 'msg': 'x'}),
                ('vast', 401, b'<html>login</html>'),
                ('runpod', 400, [{'error': 'bad field', 'problems': ['x']}]),
                ('runpod', 401, b''),
                ('runpod', 403, {'error': 'forbidden'})):
            with self.subTest(provider=provider, status=status):
                self.reply(status, body)
                with self.assertRaises(cp.Refused) as caught:
                    self.create(provider)
                self.assertEqual(caught.exception.status, status)
        self.reply(429, {'error': 'rate'}, {'Retry-After': '12'})
        with self.assertRaises(cp.Refused) as caught:
            self.create('vast')
        self.assertEqual(caught.exception.retry_after, 12)

    def test_everything_else_is_unknown_and_never_repeated(self):
        for provider in IDS:
            for case in (DROP, (200, b'{"success": tr'), (200, b''), (200, {}), (200, {'success': True}),
                         (200, []), (202, {'status': 'queued'}), (400, b'<html>proxy</html>'), (404, b'not found'),
                         (408, {'error': 'timeout'}), (409, {'error': 'conflict'}),
                         (500, {'error': 'no instances available'}), (502, b'bad gateway'),
                         (307, b'', {'Location': self.sim.url + '/elsewhere'})):
                with self.subTest(provider=provider, case=case):
                    self.sim.calls.clear()
                    self.sim.answer = lambda *_args, case=case: case
                    with self.assertRaises(cp.UnknownOutcome) as caught:
                        self.create(provider)
                    self.assertNotIsInstance(caught.exception, cp.Refused)
                    self.assertEqual(len(self.sim.calls), 1)

    def test_an_id_in_an_odd_answer_is_not_lost(self):
        self.reply(200, {'success': False, 'error': 'odd', 'new_contract': 77})
        self.assertEqual(self.create('vast')[0], 77)
        self.reply(400, {'error': 'odd', 'new_contract': 77})
        with self.assertRaises(cp.UnknownOutcome):
            self.create('vast')

    def test_proven_unsent(self):
        for bad in ('', 'två ord', 'a' * 121, None):
            with self.assertRaises(cp.NotSent):
                self.create('vast', label=bad)
        with self.assertRaises(cp.NotSent):
            cp.create('vast', 'bad\r\nkey', OFFERS['vast'], 'x', device='cuda', label=LABEL)
        with self.assertRaises(cp.NotSent):
            cp.create('vast', KEY, {}, 'x', device='cuda', label=LABEL)
        for reason in (socket.gaierror('dns'), ConnectionRefusedError(), ssl.SSLCertVerificationError('cert')):
            with patch.object(cloud_gpu, 'urlopen', side_effect=URLError(reason)), self.assertRaises(cp.NotSent):
                self.create('vast')
        self.assertEqual(self.sim.calls, [])

    def test_ambiguous_transport_errors_are_unknown(self):
        for error in (URLError(TimeoutError()), URLError(ConnectionResetError()), URLError(OSError('x')),
                      TimeoutError(), ConnectionResetError(), URLError(ssl.SSLError('eof'))):
            with self.subTest(error=error), patch.object(cloud_gpu, 'urlopen', side_effect=error) as call:
                with self.assertRaises(cp.UnknownOutcome):
                    self.create('runpod')
                self.assertEqual(call.call_count, 1)

    def test_errors_hold_neither_key_nor_provider_text(self):
        self.reply(400, {'error': f'secret {KEY}', 'msg': 'private text'})
        with self.assertRaises(cp.Refused) as caught:
            self.create('vast')
        for part in (KEY, 'private'):
            self.assertNotIn(part, str(caught.exception) + repr(caught.exception.code))


class IsolationTests(ProviderCase):
    def test_the_process_wide_opener_is_neither_used_nor_changed(self):
        self.reply(200, {'instances': {'id': 77, 'label': LABEL}})
        previous = urllib.request._opener
        self.addCleanup(setattr, urllib.request, '_opener', previous)

        class Poisoned:
            def open(self, *args, **kwargs):
                raise AssertionError('the shared opener was used')
        poisoned = Poisoned()
        urllib.request.install_opener(poisoned)
        self.assertTrue(cp.verify('vast', KEY, 77, LABEL))
        self.assertEqual(cloud_gpu.show_chain_instance('vast', KEY, 77)['id'], 77)
        self.assertIs(urllib.request._opener, poisoned)

    def test_a_redirect_never_carries_the_key_on(self):
        self.reply(302, b'', {'Location': self.sim.url + '/elsewhere'})
        with self.assertRaises(cp.ProviderError):
            cp.discover('vast', KEY, LABEL)
        self.assertEqual(len(self.sim.calls), 1)


class DiscoverTests(ProviderCase):
    def vast_pages(self, pages):
        def answer(_method, path, query, _body):
            self.assertEqual(path, '/api/v1/instances/')
            return 200, pages[query.get('after_token', [None])[0]]
        self.sim.answer = answer

    def test_reads_every_page_and_matches_exactly(self):
        self.vast_pages({
            None: {'success': True, 'instances': [{'id': 1, 'label': LABEL + 'x'}, {'id': 2, 'label': None}], 'next_token': 't 1'},
            't 1': {'success': True, 'instances': [{'id': 3, 'label': LABEL}], 'next_token': 't2'},
            't2': {'success': True, 'instances': [{'id': 4, 'label': LABEL}, {'id': 5, 'label': LABEL.upper()}], 'next_token': None}})
        self.assertEqual(cp.discover('vast', KEY, LABEL), [3, 4])
        self.assertEqual(len(self.sim.calls), 3)
        self.reply(200, [{'id': 'a', 'name': LABEL}, {'id': 'b', 'name': 'other'}])
        self.assertEqual(cp.discover('runpod', KEY, LABEL), ['a'])

    def test_an_incomplete_list_is_an_error_not_an_empty_answer(self):
        row = {'id': 1, 'label': 'other'}
        for body in ({'instances': [row], 'next_token': 'same'}, {'instances': [row]}, {'instances': [row], 'total_instances': 2},
                     {'instances': [{'label': LABEL}], 'next_token': None}, {'instances': None, 'next_token': None},
                     {'success': False, 'instances': [], 'next_token': None}, [], {}, b'{', b''):
            with self.subTest(body=body):
                self.reply(200, body)
                with self.assertRaises(cp.ProviderError):
                    cp.discover('vast', KEY, LABEL)
        for status, body in ((200, {'pods': []}), (200, [{'name': LABEL}]), (401, b''), (500, {}), (204, b'')):
            with self.subTest(status=status, body=body):
                self.reply(status, body)
                with self.assertRaises(cp.ProviderError):
                    cp.discover('runpod', KEY, LABEL)
        self.reply(200, {'instances': [row], 'total_instances': 1})
        self.assertEqual(cp.discover('vast', KEY, LABEL), [])


class VerifyAndRateTests(ProviderCase):
    def test_verify_needs_the_right_id_and_label(self):
        self.reply(200, {'instances': {'id': 77, 'label': LABEL}})
        self.assertTrue(cp.verify('vast', KEY, '77', LABEL))
        self.assertFalse(cp.verify('vast', KEY, 77, 'someone-else'))
        with self.assertRaises(cp.ProviderError):
            cp.verify('vast', KEY, 78, LABEL)
        self.reply(200, {'id': 'pod77', 'name': LABEL})
        self.assertTrue(cp.verify('runpod', KEY, 'pod77', LABEL))
        self.reply(404, {'error': 'pod not found'})
        self.assertFalse(cp.verify('runpod', KEY, 'pod77', LABEL))
        for status, body in ((401, b''), (403, {'error': 'API key not found'}), (404, {'error': 'API key not found'}),
                             (404, b'<html>not found</html>'), (200, b'{')):
            with self.subTest(status=status, body=body):
                self.reply(status, body)
                with self.assertRaises(cp.ProviderError):
                    cp.verify('runpod', KEY, 'pod77', LABEL)

    def test_rate_is_the_servers_own_and_exact(self):
        for provider, field in (('vast', 'dph_total'), ('runpod', 'costPerHr')):
            for value, expected in ((9.0, '9'), ('9.00', '9'), (0.5, '0.5'), ('0.500000001', '0.500000001'), (2, '2')):
                self.assertEqual(cp.rate(provider, {field: value, 'price': 0.3}), Decimal(expected))
            for value in (None, True, 0, -1, '-1', '', ' 1', '1 USD', 'nan', float('nan'), float('inf'), [], {}):
                self.assertIsNone(cp.rate(provider, {field: value, 'price': 0.3}), value)
            self.assertGreater(cp.rate(provider, {field: '0.5000001'}), Decimal('0.50'))
            self.assertIsNone(cp.rate(provider, {'price': 0.3}))
            self.assertIsNone(cp.rate(provider, None))

    def test_instance_status_gives_only_the_labelled_server(self):
        row = {'id': 77, 'label': LABEL, 'dph_total': 9.0}
        self.reply(200, {'instances': row})
        self.assertEqual(cp.rate('vast', cp.instance_status('vast', KEY, 77, LABEL)), Decimal('9'))
        with self.assertRaises(ValueError):
            cp.instance_status('vast', KEY, 77, 'someone-else')
        with self.assertRaises(cp.ProviderError):
            cp.instance_status('vast', KEY, 78, LABEL)
        self.reply(200, {'instances': None})
        self.assertIsNone(cp.instance_status('vast', KEY, 77, LABEL))

    def test_status_of_another_server_is_not_accepted(self):
        for provider, body in (('vast', {'instances': {'id': 78, 'dph_total': .1}}), ('runpod', {'id': 'other', 'costPerHr': .1})):
            self.reply(200, body)
            with self.assertRaises(RuntimeError):
                cloud_gpu.show_chain_instance(provider, KEY, IDS[provider])


class DestroyTests(ProviderCase):
    def world(self, provider, *, deleted, shown, listed=()):
        def answer(method, path, _query, _body):
            if method == 'DELETE':
                return deleted
            if path in ('/v1/pods', '/api/v1/instances/'):
                rows = [{'id': item} for item in listed]
                return 200, rows if provider == 'runpod' else {'instances': rows, 'next_token': None}
            return shown
        self.sim.answer = answer

    def present(self, provider):
        row = {'id': IDS[provider]}
        return 200, {'instances': row} if provider == 'vast' else {**row, 'desiredStatus': 'EXITED'}

    def missing(self, provider):
        return (200, {'instances': None}) if provider == 'vast' else (404, {'error': 'pod not found'})

    DONE = {'vast': (200, {'success': True}), 'runpod': (204, b'')}

    def test_documented_confirmation(self):
        for provider in IDS:
            self.sim.calls.clear()
            self.world(provider, deleted=self.DONE[provider], shown=self.present(provider))
            self.assertIs(cp.destroy(provider, KEY, IDS[provider]), True)
            self.assertEqual(self.methods().count('DELETE'), 1)

    def test_uncertain_answers_never_confirm(self):
        cases = [(401, b''), (401, {'error': 'x'}), (403, {'error': 'API key not found'}), (404, b'<html>not found</html>'),
                 (404, {'error': 'not found'}), (404, {'error': 'API key not found'}), (200, b'{"succ'), (200, b''),
                 (200, {'success': False, 'error': 'busy'}), (200, {'success': 'true'}), (200, {}),
                 (202, {'status': 'deleting'}), (429, {}), (500, {}), DROP]
        for provider in IDS:
            for deleted in cases:
                for shown, listed in ((self.present(provider), (IDS[provider],)), ((404, b'not found'), ()),
                                      ((500, {}), ()), ((404, {'error': 'API key not found'}), ())):
                    with self.subTest(provider=provider, deleted=deleted, shown=shown):
                        self.world(provider, deleted=deleted, shown=shown, listed=listed)
                        try:
                            result = cp.destroy(provider, KEY, IDS[provider])
                        except cp.ProviderError:
                            result = False
                        self.assertIs(result, False)

    def test_an_asynchronous_answer_is_checked_again(self):
        for provider in IDS:
            cp._seen.clear()
            cp._remember(provider, KEY, IDS[provider])
            self.world(provider, deleted=(202, {}), shown=self.missing(provider))
            self.assertTrue(cp.destroy(provider, KEY, IDS[provider]))
            self.world(provider, deleted=(202, {}), shown=self.missing(provider), listed=(IDS[provider],))
            self.assertFalse(cp.destroy(provider, KEY, IDS[provider]))
        self.world('runpod', deleted=(202, {}), shown=(200, {'id': 'pod77', 'desiredStatus': 'TERMINATED'}))
        self.assertTrue(cp.destroy('runpod', KEY, 'pod77'))

    def test_not_found_with_an_unproven_account_is_no_confirmation(self):
        for provider in IDS:
            self.world(provider, deleted=(404, {'error': 'no_such_instance'}), shown=self.missing(provider))
            with self.assertRaises(cp.ProviderError):
                cp.destroy(provider, KEY, IDS[provider])
            self.assertTrue(cp.destroy(provider, KEY, IDS[provider], account_verified=True))

    def test_a_lost_answer_is_settled_on_the_next_try_but_not_with_another_key(self):
        for provider in IDS:
            gone = []

            def answer(method, path, _query, _body, provider=provider, gone=gone):
                if method == 'DELETE' and not gone:
                    gone.append(True)
                    return DROP
                if gone and len(gone) < 2:
                    gone.append(True)
                    return 500, {}
                if path in ('/v1/pods', '/api/v1/instances/'):
                    return 200, [] if provider == 'runpod' else {'instances': [], 'next_token': None}
                if method == 'DELETE':
                    return 404, {'error': 'no_such_instance'}
                return self.missing(provider) if gone else self.present(provider)
            self.sim.answer = answer
            with self.assertRaises(cp.ProviderError):
                cp.destroy(provider, KEY, IDS[provider])
            with self.assertRaises(cp.ProviderError):
                cp.destroy(provider, 'another-account-key', IDS[provider])
            self.assertTrue(cp.destroy(provider, KEY, IDS[provider]))

    def test_a_failed_lookup_does_not_hold_up_the_removal(self):
        for provider in IDS:
            self.world(provider, deleted=self.DONE[provider], shown=(500, {}))
            self.assertTrue(cp.destroy(provider, KEY, IDS[provider]))

    def test_confirmation_for_another_id_and_bad_ids(self):
        self.world('vast', deleted=(200, {'success': True, 'id': 78}), shown=self.present('vast'), listed=(77,))
        self.assertFalse(cp.destroy('vast', KEY, 77))
        self.sim.calls.clear()
        for provider, bad in (('vast', 'abc'), ('vast', 0), ('vast', True), ('runpod', ''), ('runpod', 7), ('other', 1)):
            with self.assertRaises(ValueError):
                cp.destroy(provider, KEY, bad)
        self.assertEqual(self.sim.calls, [])

    def test_wait_request_is_passed_on(self):
        self.world('vast', deleted=(429, {}, {'Retry-After': '30'}), shown=self.present('vast'))
        with self.assertRaises(cp.ProviderError) as caught:
            cp.destroy('vast', KEY, 77)
        self.assertEqual(caught.exception.retry_after, 30)


if __name__ == '__main__':
    unittest.main()
