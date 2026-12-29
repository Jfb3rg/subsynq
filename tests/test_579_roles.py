import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT / 'ai')]
import cloud_cpu_service as gateway
import gpu_policy
import model_pause
import specialist_translation as st
import worker

BASE = 'https://cloud.invalid/token'
HOME = 'gemma4:12b'
CARDS = ((16, HOME), (24, 'gemma4:26b'), (32, 'gemma4:31b'))


class Engine:

    def __init__(self, aliases=None, home_up=True):
        self.aliases, self.home_up = aliases or {}, home_up
        self.loaded, self.partial, self.crashes = set(), False, 0
        self.log, self.on_preload, self.answer_model, self.after_crash = [], None, None, None
        self.response = 'Hej.'

    def __call__(self, request, timeout=0):
        url = request if isinstance(request, str) else request.full_url
        cloud = url.startswith(BASE)
        if not cloud:
            self.log.append(('home', json.loads(request.data)['model']))
            if not self.home_up:
                raise urllib.error.URLError('home engine is down')
        elif url.endswith('/ps'):
            self.log.append(('ps', None))
            return self.reply({'models': [{'name': name, 'size': 100, 'size_vram': 50 if self.partial else 100} for name in sorted(self.loaded)]})
        body = json.loads(request.data)
        model = self.aliases.get(body['model'], body['model']) if cloud else body['model']
        if body.get('keep_alive') == 0:
            if cloud:
                self.log.append(('unload', model))
            self.loaded.discard(model)
            return self.reply({'done_reason': 'unload', 'model': model})
        if 'prompt' not in body:
            self.log.append(('preload', model))
            self.loaded.add(model)
            if self.on_preload:
                self.on_preload()
            return self.reply({'done': True, 'done_reason': 'load', 'model': model})
        self.log.append(('prompt', model))
        if self.crashes:
            self.crashes -= 1
            self.loaded.clear()
            if self.after_crash:
                self.after_crash()
            raise urllib.error.HTTPError(url, 500, 'x', {}, io.BytesIO(b'{"error":"llama runner process has terminated: exit status 2"}'))
        return self.reply({'done': True, 'done_reason': 'stop', 'response': self.response, 'model': self.answer_model or model})

    @staticmethod
    def reply(payload):
        return io.BytesIO(json.dumps(payload).encode())

    def names(self, kind):
        return [name for what, name in self.log if what == kind]


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='subsynq579-roles-')
        self.addCleanup(folder.cleanup)
        self.config = Path(folder.name)
        rows = [{'id': 'review', 'kind': 'ollama', 'name': HOME}, {'id': 'big', 'kind': 'ollama', 'name': 'gemma4:26b'},
                {'id': 'other', 'kind': 'ollama', 'name': 'translategemma:12b'}, {'id': 'helper', 'kind': 'ollama', 'name': 'helper:7b'}]
        (self.config / 'models.json').write_text(json.dumps({'models': rows}))
        (self.config / 'models-status.json').write_text(json.dumps({'models': [dict(row, state='present', enabled=True) for row in rows]}))
        self.cancelled = False
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name, value in dict(STANDARD_PIPELINE=True, CONFIG=self.config, MODEL_NAME=HOME, REVIEW_MODEL_NAME=HOME, SPECIALIST_TRANSLATION_MODEL=HOME,
                                CLOUD_TRANSLATION_MODEL='', CLOUD_REVIEW_MODEL='auto', ALTERNATIVE_MODEL_NAME='', CANDIDATE_ENABLED=False,
                                MODEL_JOB=threading.local(), _CALL_CACHE={}, check_cancelled=self.check, CONTEXT_MODE='off', CPU_GEMMA_CTX=0,
                                FINAL_CONTEXT=False, TRANSLATION_CONTEXT=False, BATCH_TRIAL='0').items():
            stack.enter_context(patch.object(worker, name, value))
        stack.enter_context(patch.dict('os.environ', {key: '' for key in ('SUBSYNQ_TRANSLATION_MODEL', 'SUBSYNQ_REVIEW_MODEL')}))
        for name in ('install_tls_opener', 'reset_opener', 'log_model_timing'):
            stack.enter_context(patch.object(worker, name))
        stack.enter_context(patch.object(worker.time, 'sleep'))
        self.printed = stack.enter_context(patch('builtins.print'))
        self.stack = stack

    def check(self, job_id):
        if self.cancelled:
            raise worker.JobCancelled('stop')

    def pause(self, name, value=True):
        model_pause.set_paused(self.config, name, value)

    def start(self, engine, *, vram=24, job=1, device='cloud-vast'):
        models, aliases, _ = worker.cloud_model_plan('cuda', vram)
        engine.aliases = aliases
        worker.MODEL_JOB.__dict__.update(job_id=job, used=False, active_model=None, phase=None, device=device, cloud_models=tuple(models))
        self.stack.enter_context(patch.object(worker.urllib.request, 'urlopen', engine))
        self.stack.enter_context(patch.object(worker, 'TRANSLATE_URL', BASE + '/ollama/api/generate'))
        return models

    def ask(self, model=HOME, prompt='Hello', **options):
        return worker.call_ollama({'model': model, 'prompt': prompt, 'options': options})

    def cleanup_records(self):
        records = [json.loads(call.args[0]) for call in self.printed.call_args_list if call.args and str(call.args[0]).startswith('{')]
        return [record for record in records if record.get('event') == 'model_cleanup']


class GpuCheckTests(Base):
    def test_a_crash_is_followed_by_a_new_check_and_too_little_memory_stops_the_second_prompt(self):
        engine = Engine()
        self.start(engine)
        engine.crashes, engine.after_crash = 1, lambda: setattr(engine, 'partial', True)
        with self.assertRaisesRegex(RuntimeError, 'CPU-reserv'):
            self.ask()
        self.assertEqual(engine.names('prompt'), ['gemma4:26b'], 'only the first attempt was sent')
        self.assertEqual(len(engine.names('ps')), 2)
        self.assertEqual(engine.loaded, set(), 'the badly placed model is unloaded')

    def test_a_crash_with_enough_memory_recovers(self):
        engine = Engine()
        self.start(engine)
        engine.crashes = 1
        self.assertEqual(self.ask()['response'], 'Hej.')
        self.assertEqual([what for what, _ in engine.log], ['preload', 'ps', 'prompt'] * 2)

    def test_the_old_model_is_unloaded_before_the_new_one_is_preloaded(self):
        worker.SPECIALIST_TRANSLATION_MODEL = 'translategemma:12b'
        engine = Engine()
        self.start(engine)
        self.ask('translategemma:12b')
        self.ask()
        self.assertEqual([entry for entry in engine.log if entry[0] in ('preload', 'unload')],
                         [('preload', 'translategemma:12b'), ('unload', 'translategemma:12b'), ('preload', 'gemma4:26b')])

    def test_an_unclear_status_or_the_wrong_model_never_gets_the_prompt(self):
        good = {'models': [{'name': 'a:1', 'size': 10, 'size_vram': 10}]}
        for loaded, status in (({'done': True}, {'models': None}), ({'done': True}, []), ({'done': True}, {'models': [{'name': 'b:1', 'size': 1, 'size_vram': 1}]}),
                               ({'done': True}, {'models': [{'name': 'a:1', 'size': True, 'size_vram': True}]}), ({'model': 'b:1'}, good), ([], good)):
            with self.subTest(loaded=loaded, status=status), \
                    patch('urllib.request.urlopen', side_effect=[Engine.reply(item) for item in (loaded, status, {})]):
                with self.assertRaises(RuntimeError):
                    gpu_policy.require_cloud_gpu(BASE + '/ollama/api/generate', {'model': 'a:1', 'prompt': 'x'}, 'a:1')

    def test_another_model_waits_until_the_shared_one_is_free(self):
        order, inside, release = [], threading.Event(), threading.Event()

        def first():
            with worker.cloud_text_owner('a', lambda: None):
                inside.set()
                release.wait(5)
                order.append('a done')

        def second():
            with worker.cloud_text_owner('b', lambda: None):
                order.append('b')
        one, two = threading.Thread(target=first), threading.Thread(target=second)
        one.start()
        self.assertTrue(inside.wait(5))
        with worker.cloud_text_owner('a', lambda: None):
            order.append('a shared')
        two.start()
        release.set()
        one.join(5), two.join(5)
        self.assertEqual(order, ['a shared', 'a done', 'b'])
        self.assertEqual(worker._CLOUD_TEXT_OWNER['count'], 0)


class CancelTests(Base):
    def test_a_job_cancelled_before_the_preload_starts_nothing(self):
        engine = Engine()
        self.start(engine)
        self.cancelled = True
        with self.assertRaises(worker.JobCancelled):
            self.ask()
        self.assertEqual(engine.log, [])

    def test_a_cancel_during_the_preload_stops_new_work_and_the_model_is_still_unloaded(self):
        engine = Engine()
        models = self.start(engine)
        engine.on_preload = lambda: setattr(self, 'cancelled', True)
        with self.assertRaises(worker.JobCancelled):
            self.ask()
        self.assertEqual(engine.log, [('preload', 'gemma4:26b')])
        self.assertTrue(worker.unload_cloud_models(BASE, 'ctx', models))
        self.assertEqual(engine.loaded, set())
        self.assertEqual([r['model'] for r in self.cleanup_records()], ['gemma4:26b'])


class CleanupTests(Base):
    def finish(self, engine, models, job=1):
        self.assertTrue(worker.unload_cloud_models(BASE, 'ctx', models))
        with patch.object(worker, 'TRANSLATE_URL', 'http://home.invalid/api/generate'), patch.object(worker.performance, 'cleanup') as cleanup:
            worker.finish_model_job(job)
        return cleanup.call_args.args[0]

    def test_every_loaded_model_is_closed_once_helpers_included_and_home_is_not_asked(self):
        worker.ALTERNATIVE_MODEL_NAME = 'helper:7b'
        engine = Engine()
        models = self.start(engine)
        self.ask()
        self.ask('helper:7b')
        engine.loaded.add('unexpected:1b')
        self.assertEqual(self.finish(engine, models), 'confirmed')
        records = self.cleanup_records()
        self.assertEqual(sorted(r['model'] for r in records), ['gemma4:26b', 'helper:7b', 'unexpected:1b'])
        self.assertEqual({(r['status'], r['place']) for r in records}, {('ok', 'cloud')})
        self.assertEqual(engine.names('home'), [])
        self.assertEqual(engine.loaded, set())
        self.assertIsNone(worker.MODEL_JOB.cloud_cleanup)

    def test_a_model_that_never_leaves_is_a_failure(self):
        engine = Engine()
        models = self.start(engine)
        self.ask()
        engine.loaded = type('Stuck', (set,), {'discard': lambda self, name: None})(engine.loaded)
        self.assertFalse(worker.unload_cloud_models(BASE, 'ctx', models))
        self.assertEqual({r['status'] for r in self.cleanup_records()}, {'error'})

    def test_two_cloud_jobs_run_while_the_home_engine_is_down(self):
        engine = Engine(home_up=False)
        for job in (1, 2):
            models = self.start(engine, job=job)
            with patch.object(worker, 'TRANSLATE_URL', 'http://home.invalid/api/generate'):
                worker.release_language_model_before_asr()
            self.assertEqual(self.ask()['response'], 'Hej.')
            self.finish(engine, models, job)
            self.assertIsNone(getattr(worker.MODEL_JOB, 'cleanup_pending', None))
        self.assertEqual(engine.names('home'), [])

    def test_a_pending_home_cleanup_waits_for_the_next_local_job(self):
        engine = Engine()
        self.start(engine)
        worker.MODEL_JOB.cleanup_pending = HOME
        with patch.object(worker, 'TRANSLATE_URL', 'http://home.invalid/api/generate'):
            worker.release_language_model_before_asr()
            self.assertEqual((engine.log, worker.MODEL_JOB.cleanup_pending), ([], HOME))
            worker.MODEL_JOB.__dict__.update(device='cpu', cloud_models=None)
            worker.release_language_model_before_asr()
        self.assertEqual(engine.log, [('home', HOME)])
        self.assertIsNone(worker.MODEL_JOB.cleanup_pending)

    def test_a_destroyed_server_needs_no_unload_and_an_unreported_one_is_not_called_confirmed(self):
        for status, expected in (('destroyed', 'confirmed'), (None, 'unknown')):
            with self.subTest(status=status):
                engine = Engine()
                self.start(engine)
                self.ask()
                if status:
                    worker.record_cloud_cleanup(status)
                with patch.object(worker.performance, 'cleanup') as cleanup:
                    worker.finish_model_job(1)
                self.assertEqual(cleanup.call_args.args[0], expected)
                self.assertEqual(engine.names('home') + engine.names('unload'), [])


class PauseTests(Base):
    def test_a_paused_model_behind_the_name_stops_the_plan_only_on_cards_that_use_it(self):
        self.pause('big')
        with self.assertRaises(model_pause.ModelPaused):
            worker.cloud_model_plan('cuda', 24)
        self.assertEqual(worker.cloud_model_plan('cuda', 32)[0], ['gemma4:31b'] * 2)

    def test_a_pause_during_the_job_stops_it_also_from_memory_while_another_role_works(self):
        worker.SPECIALIST_TRANSLATION_MODEL = 'translategemma:12b'
        engine = Engine()
        self.start(engine)
        self.ask(temperature=0, seed=1)
        self.ask(temperature=0, seed=1)
        self.assertEqual(len(engine.names('prompt')), 1, 'the second answer came from memory')
        self.pause('big')
        for seed in (1, 2):
            with self.subTest(seed=seed), self.assertRaises(model_pause.ModelPaused):
                self.ask(temperature=0, seed=seed)
        self.assertEqual(engine.names('prompt'), ['gemma4:26b'])
        self.assertEqual(self.ask('translategemma:12b')['response'], 'Hej.')

    def test_a_pause_during_the_preload_or_between_attempts_stops_the_prompt(self):
        for when in ('preload', 'crash'):
            with self.subTest(when=when):
                self.pause('big', False)
                engine = Engine()
                self.start(engine)
                if when == 'preload':
                    engine.on_preload = lambda: self.pause('big')
                else:
                    engine.crashes, engine.after_crash = 1, lambda: self.pause('big')
                with self.assertRaises(model_pause.ModelPaused):
                    self.ask()
                self.assertEqual(len(engine.names('prompt')), 0 if when == 'preload' else 1)
                self.assertEqual(len(engine.names('preload')), 1)

    def test_an_unreadable_pause_file_stops_and_a_paused_model_can_still_be_unloaded(self):
        engine = Engine()
        models = self.start(engine)
        self.ask()
        (self.config / model_pause.FILE).write_text('{broken')
        with self.assertRaises(model_pause.ModelStatusUnknown):
            self.ask(prompt='again')
        self.assertTrue(worker.unload_cloud_models(BASE, 'ctx', models))

    def test_a_paused_helper_is_not_fetched_but_stays_protected_from_removal(self):
        worker.ALTERNATIVE_MODEL_NAME = 'helper:7b'
        self.assertEqual(worker.cloud_optional_models(), ['helper:7b'])
        self.pause('helper')
        self.assertEqual(worker.cloud_optional_models(), [])
        self.assertIn('helper:7b', worker.configured_ollama_models())


class RoleTests(Base):
    def test_one_name_for_two_different_cloud_models_is_refused(self):
        worker.CLOUD_TRANSLATION_MODEL = 'gemma3:27b'
        with self.assertRaisesRegex(worker.ModelRoleConflict, 'Inget hyrdes'):
            worker.cloud_role_map('cuda', 24)

    def test_the_same_cloud_model_for_both_roles_works_and_is_one_family(self):
        for vram, model in CARDS:
            with self.subTest(vram=vram):
                roles = worker.cloud_role_map('cuda', vram)
                self.assertEqual([role['role'] for role in roles], ['translation', 'source', 'review'])
                self.assertEqual({(role['local'], role['model'], role['family']) for role in roles}, {(HOME, model, 'gemma')})
        worker.CLOUD_TRANSLATION_MODEL = 'gemma4:26b'
        self.assertEqual(worker.cloud_model_plan('cuda', 24)[:2], (['gemma4:26b'] * 2, {HOME: 'gemma4:26b'}))

    def test_separate_names_are_resolved_separately(self):
        worker.SPECIALIST_TRANSLATION_MODEL, worker.CLOUD_TRANSLATION_MODEL = 'translategemma:12b', 'gemma3:27b'
        self.assertEqual({role['role']: role['model'] for role in worker.cloud_role_map('cuda', 24)},
                         {'translation': 'gemma3:27b', 'source': 'gemma4:26b', 'review': 'gemma4:26b'})

    def test_a_cloud_model_that_is_itself_a_forwarded_name_is_refused(self):
        worker.SPECIALIST_TRANSLATION_MODEL, worker.CLOUD_TRANSLATION_MODEL = 'translategemma:12b', HOME
        with self.assertRaises(worker.ModelRoleConflict):
            worker.cloud_model_plan('cuda', 24)

    def test_the_gateway_forwards_exactly_the_plans_names(self):
        _, aliases, _ = worker.cloud_model_plan('cuda', 24)
        parsed = gateway.parse_model_aliases(','.join(f'{local}={remote}' for local, remote in aliases.items()))
        self.assertEqual(parsed, aliases)
        self.assertEqual(json.loads(gateway.apply_model_alias(json.dumps({'model': HOME}).encode(), parsed))['model'], 'gemma4:26b')


class ReportTests(Base):
    ROW = {'id': 0, 'start': 0.0, 'end': 1.0, 'source': 'Where are you going now?', 'sv': 'Vart ska du?', 'source_language': 'en'}

    def test_the_rendering_step_names_the_model_that_answered_on_every_card(self):
        flags = [{'id': 0, 'reason': 'x', 'category': 'meaning', 'source_quote': self.ROW['source'], 'target_quote': self.ROW['sv']}]
        answer = [{'id': 0, 'edits': [{'before': 'Vart ska du?', 'after': 'Vart?'}], 'intended_meaning': 'Where are you going at this moment?'}]
        for vram, model in CARDS:
            with self.subTest(vram=vram):
                engine = Engine()
                self.start(engine, vram=vram)
                engine.response = json.dumps({'rows': [{'id': 0, 'after': 'Vart är du på väg nu?'}]})
                records = []
                worker.render_whole_cue_meanings({'id': 1}, [dict(self.ROW)], flags, answer, 'sv', 'Swedish', records.append)
                self.assertEqual([(r['stage'], r['model']) for r in records], [('phrase_render', model)])
                self.assertEqual(engine.names('prompt'), [model])
                self.assertEqual((worker.shown_model_name(worker.REVIEW_MODEL_NAME), worker.shown_model_name(worker.translation_model_name())), (model, model))

    def test_a_fresh_wording_names_the_answering_model(self):
        def run(answer, shown=None):
            return st.fresh_wording([(HOME, lambda request: answer)], 'Hello there.', 'en', 'sv', forbidden=(), cancelled=lambda: None, shown=shown)[0]['model']
        answer = {'response': 'Hej där.', 'done_reason': 'stop'}
        self.assertEqual(run({**answer, 'model': 'gemma4:31b'}), 'gemma4:31b')
        self.assertEqual(run(answer, shown=lambda name: 'gemma4:26b'), 'gemma4:26b')
        self.assertEqual(run(answer), HOME)

    def test_the_candidate_step_names_the_answering_model_on_every_card(self):
        for vram, model in CARDS:
            with self.subTest(vram=vram):
                engine = Engine()
                self.start(engine, vram=vram)
                engine.response = 'Vart är du på väg nu?'
                records = []
                worker.candidate_wordings({'id': 1, 'audio_choice': {'language': 'en'}}, [dict(self.ROW)], {0}, record=records.append)
                self.assertEqual([(r['stage'], r['model'], r['models']) for r in records], [('candidate_wording', model, {0: model})])

    def test_an_answer_from_another_model_is_not_used(self):
        engine = Engine()
        self.start(engine)
        engine.answer_model = HOME
        with self.assertRaisesRegex(RuntimeError, 'fel modell'):
            self.ask()

    def test_at_home_every_name_is_the_model_itself(self):
        worker.MODEL_NAME = 'gemma3:12b'
        worker.MODEL_JOB.cloud_models = None
        self.assertEqual([worker.shown_model_name(name) for name in ('gemma3:12b', HOME)], ['gemma3:12b', HOME])


if __name__ == '__main__':
    unittest.main()
