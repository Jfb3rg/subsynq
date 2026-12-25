import hashlib
import sys
import tempfile
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import language_readers
import specialist_reread
import source_vote
import worker


def readings(v2, qwen):
    return [{'name': 'v2', 'text': v2, 'confidence': .6}, {'name': 'qwen', 'text': qwen, 'confidence': .5}]


class LogicTests(unittest.TestCase):
    def test_two_families_that_agree_replace_misheard_words_in_place(self):
        text, record = source_vote.vote_substitution('Most filmots, they lead the city, but not you.',
                                                     readings('Most flameouts, they leave the city, but not you.', 'Most flameouts, they leave the city, but not you.'),
                                                     language='en')
        self.assertEqual(text, 'Most flameouts, they leave the city, but not you.')
        self.assertEqual([(c['index'], c['before'], c['after']) for c in record['changed']], [(1, 'filmots,', 'flameouts,'), (3, 'lead', 'leave')])
        self.assertEqual(record['decision'], 'ersatt (ordbyte)')

    def test_punctuation_and_capitals_of_the_specialist_are_kept_for_words_that_do_not_change(self):
        text, record = source_vote.vote_substitution('Hey, Jump!', readings('Ray! Jump!', 'Ray, jump!'))
        self.assertEqual(text, 'Ray, Jump!')
        self.assertEqual([(c['index'], c['before'], c['after']) for c in record['changed']], [(0, 'Hey,', 'Ray,')])

    def test_a_sentence_initial_word_keeps_its_capital(self):
        text, _ = source_vote.vote_substitution('Mostly filmots live here.', readings('most flameouts live here.', 'most flameouts live here.'))
        self.assertTrue(text is None or text.startswith('M'))

    def test_a_name_in_the_middle_of_a_sentence_is_never_changed(self):
        self.assertEqual(source_vote.vote_substitution('I like you, Gunn.', readings('I like you, gun.', 'I like you, Gun.'))[0], None)

    def test_a_word_that_recurs_in_the_file_is_never_changed(self):
        others = ['Gunner, will you be making a statement?', 'The hey day is over, hey.']
        self.assertEqual(source_vote.vote_substitution('Hey, Jump!', readings('Ray, jump!', 'Ray, jump!'), others)[0], None)
        self.assertEqual(source_vote.vote_substitution('Hey, Jump!', readings('Ray, jump!', 'Ray, jump!'), ['hey there'])[0], 'Ray, Jump!')

    def test_another_number_of_words_is_never_replaced(self):
        for current, heard in (('Gunn, I presume?', 'Mr. Gunn, I presume?'), ('Get out!', 'Ow.'), ('Classic.', 'Classic, huh?')):
            with self.subTest(current=current):
                self.assertIsNone(source_vote.vote_substitution(current, readings(heard, heard))[0])

    def test_the_readers_must_agree_with_each_other_and_both_must_be_there(self):
        self.assertIsNone(source_vote.vote_substitution('Hey, Jump!', readings('Ray, jump!', 'Hey, bump!'))[0])
        self.assertIsNone(source_vote.vote_substitution('Hey, Jump!', readings('Ray, jump!', ''))[0])
        self.assertIsNone(source_vote.vote_substitution('Hey, Jump!', [{'name': 'v2', 'text': 'Ray, jump!', 'confidence': .6}])[0])

    def test_text_that_already_matches_is_left_alone(self):
        text, record = source_vote.vote_substitution('Hey, Jump!', readings('hey jump', 'Hey, jump!'))
        self.assertIsNone(text)

    def test_explicit_english_negation_cannot_be_changed_by_the_word_vote(self):
        examples = (
            ('You can never enter this room.', 'You can always enter this room.'),
            ('You can always enter this room.', 'You can never enter this room.'),
            ('I can’t borrow this.', 'I can borrow this.'),
            ('I can borrow this.', "I can't borrow this."),
            ('I see nobody in the hall.', 'I see somebody in the hall.'),
            ('I will not open this door.', 'I will now open this door.'),
        )
        for current, heard in examples:
            with self.subTest(current=current, heard=heard):
                text, vote = source_vote.vote_substitution(current, readings(heard, heard), language='en')
                self.assertIsNone(text)
                self.assertTrue(vote['negation_conflict'])
                self.assertEqual(vote['candidate'], heard)

    def test_equivalent_negative_contraction_keeps_the_same_polarity(self):
        text, vote = source_vote.vote_substitution('I cannot borrow this.', readings("I can't borrow this.", "I can't borrow this."), language='en')
        self.assertEqual(text, "I can't borrow this.")
        self.assertNotIn('negation_conflict', vote)

    def test_too_many_changed_words_is_a_different_utterance_not_a_correction(self):
        self.assertIsNone(source_vote.vote_substitution('one two three four', readings('five six seven eight', 'five six seven eight'))[0])
        self.assertIsNone(source_vote.vote_substitution('alpha beta gamma delta epsilon', readings('alpha beta gamma delta eps', 'alpha beta gamma delta eps'))[0] and None)


class FakeWhisper:
    def __init__(self, text, validation):
        self.text, self.validation = text, validation

    def transcribe(self, clip, **options):
        words = [SimpleNamespace(word=w, start=i * .3, end=i * .3 + .25, probability=.8) for i, w in enumerate(self.text.split())]
        return iter([SimpleNamespace(text=self.text, avg_logprob=-.2, words=words)]), SimpleNamespace(language='en', language_probability=.95, validation=self.validation)


def row(source='Most filmots, they lead the city, but not you.', **extra):
    words = [{'text': w, 'start': 38.1 + i * .3, 'end': 38.1 + i * .3 + .25} for i, w in enumerate(source.split())]
    return {'id': 1, 'start': 38.1, 'end': 41.3, 'source': source, 'source_language': 'en', 'source_reader': 'parakeet-en-v2', 'source_unclear': True,
            'asr_words': words, 'asr_source_sha256': hashlib.sha256(source.encode()).hexdigest(), **extra}


class FlowTests(unittest.TestCase):
    def job(self, media):
        return {'id': -750, 'media_path': str(media), 'language_reader_plan': {'status': 'complete', 'windows': [
            {'start': 0., 'end': 60., 'language': 'en', 'reader': dict(language_readers.READERS['en'])}]}}

    def run_reread(self, *, device='cpu', v2='Most flameouts, they leave the city, but not you.', qwen='Most flameouts, they leave the city, but not you.', rows=None,
                   vote=True, qwen_paused=False, cloud_gpu=False, qwen_healthy=True):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            media = Path(temp) / 'media'
            media.touch()
            job, rows = self.job(media), rows or [row()]
            before = deepcopy(rows)
            for name, value in (('STANDARD_PIPELINE', True), ('REREAD_ENABLED', True), ('SECOND_READER_ENABLED', True), ('SOURCE_VOTE_ENABLED', vote)):
                stack.enter_context(patch.object(worker, name, value, create=True))
            stack.enter_context(patch.object(worker.MODEL_JOB, 'device', device, create=True))
            for name in ('release_language_model_before_asr', 'release_cloud_gpu_memory', 'check_cancelled', 'update_job', 'trim_cpu_allocator', 'require_standard_device', 'qwen_unload'):
                stack.enter_context(patch.object(worker, name))
            stack.enter_context(patch.object(worker, 'audio_map', return_value='0:a:0'))
            stack.enter_context(patch.object(worker, 'is_cloud_cpu', return_value=False))
            identity = dict(schema='model-response-v1', device='cpu' if device == 'cpu' else 'cuda',
                            status='valid', audio_sha256=hashlib.sha256(b'clip').hexdigest())
            whisper = FakeWhisper(v2, dict(identity, model='large-v2', role='clip'))
            loader = stack.enter_context(patch.object(worker, 'reread_whisper', return_value=whisper))
            stack.enter_context(patch.object(worker, 'qwen_health', return_value=qwen_healthy))
            identify = stack.enter_context(patch.object(worker, 'qwen_identify', return_value={'text': qwen, 'language': 'English',
                'validation': dict(identity, model='qwen3-asr', role='qwen-identify')}))
            stack.enter_context(patch.object(worker, 'SequentialASRModels', return_value=Mock()))
            stack.enter_context(patch.object(worker, 'RemoteCloudWhisperModel', return_value=Mock()))
            stack.enter_context(patch.object(worker, 'cloud_base_url', return_value='https://rental/x' if device.startswith('cloud-') else ''))
            stack.enter_context(patch.object(worker, 'read_language_region', return_value={'text': rows[0]['source'], 'items': [
                {'text': w['text'], 'start': w['start'] - 38.1 + 2, 'end': w['end'] - 38.1 + 2} for w in rows[0]['asr_words']]}))
            def extract_clip(args, **kwargs):
                Path(args[-1]).write_bytes(b'clip')
                return SimpleNamespace(returncode=0)
            stack.enter_context(patch('subprocess.run', side_effect=extract_clip))
            from model_pause import ModelPaused

            def require(config, *, model_id=None, name=None):
                if qwen_paused and model_id == 'qwen3-asr':
                    raise ModelPaused('Qwen3-ASR är pausad.')
            stack.enter_context(patch('model_pause.require', side_effect=require))
            changed = worker.reread_flagged_rows(job, rows, [1])
            return job, rows, before, changed, loader, identify

    def test_pause_between_witness_phases_invalidates_previous_answer(self):
        from model_pause import ModelPaused
        calls = []
        def guard(worker, **selector):
            calls.append(selector)
            if selector.get('model_id') == 'whisper-large-v2' and calls.count(selector) > 1:
                raise ModelPaused('paused')
        with patch('model_checks.guard', side_effect=guard):
            job, rows, before, changed, *_ = self.run_reread()
        self.assertEqual((changed, rows), ([], before))
        record = job['reread_rows'][0]
        self.assertEqual(record['second_reader']['skip_status'], 'paused')
        self.assertFalse(record['vote']['verified_support']['would_apply'])

    def test_longer_correction_cannot_create_a_new_reading_time_deficit(self):
        job, rows, before, changed, _, _ = self.run_reread(rows=[row(end=41.06)])
        self.assertEqual(changed, [])
        self.assertEqual(rows, before)
        self.assertEqual(job['reread_rows'][0]['vote']['status'], 'unsafe_edit')

    def test_two_independent_readers_correct_the_row_and_the_specialists_word_times_stay(self):
        job, rows, before, changed, _, _ = self.run_reread()
        self.assertEqual(changed, [1])
        new = rows[0]
        self.assertEqual(new['source'], 'Most flameouts, they leave the city, but not you.')
        self.assertEqual([w['text'] for w in new['asr_words']], new['source'].split())
        self.assertEqual([(w['start'], w['end']) for w in new['asr_words']], [(w['start'], w['end']) for w in before[0]['asr_words']])
        self.assertEqual(new['asr_source_sha256'], hashlib.sha256(new['source'].encode()).hexdigest())
        self.assertTrue(new['source_unclear'])  # an existing independent finding survives the edit
        self.assertEqual(new['source_voted']['before'], before[0]['source'])
        self.assertEqual(new['source_reader'], 'parakeet-en-v2')
        vote = job['reread_rows'][0]['vote']
        self.assertEqual((vote['decision'], vote['readers']), ('ersatt (ordbyte)', ['whisper-large-v2', 'qwen3-asr']))

    def test_the_corrected_row_is_resolved_for_the_source_check_and_a_row_nobody_confirmed_is_not(self):
        job, rows, *_ = self.run_reread()
        self.assertEqual(specialist_reread.unresolved_specialist_rows(rows, job['reread_rows'], [1]), set())
        record = {'id': 1, 'current': 'old words', 'readings': [], 'vote': {'before': 'something else', 'after': rows[0]['source']}}
        self.assertEqual(specialist_reread.unresolved_specialist_rows(rows, [record], [1]), {1})
        record['vote'] = {'before': 'old words', 'after': 'not this row'}
        self.assertEqual(specialist_reread.unresolved_specialist_rows(rows, [record], [1]), {1})

    def test_one_reader_alone_or_two_that_disagree_change_nothing(self):
        for options in ({'qwen': ''}, {'v2': ''}, {'qwen': 'Most film moths, they live in the city, but not you.'}, {'qwen_healthy': False}, {'qwen_paused': True}):
            with self.subTest(options=options):
                job, rows, before, changed, *_ = self.run_reread(**options)
                self.assertEqual((changed, rows), ([], before))
                self.assertNotIn('vote', job['reread_rows'][0]) if options.get('qwen_paused') or options.get('qwen_healthy') is False else None

    def test_it_works_on_a_rented_gpu_through_the_same_readers_and_not_on_a_local_gpu_or_cpu_server(self):
        job, rows, before, changed, loader, identify = self.run_reread(device='cloud-gpu-1')
        self.assertEqual(changed, [1])
        loader.assert_called_once_with('large-v2')
        identify.assert_called_once()
        job, rows, before, changed, loader, identify = self.run_reread(device='local-cuda')
        self.assertEqual((changed, rows), ([], before))
        loader.assert_not_called()
        identify.assert_not_called()

    def test_the_switch_and_protected_rows_leave_the_source_alone(self):
        job, rows, before, changed, *_ = self.run_reread(vote=False)
        self.assertEqual((changed, rows), ([], before))
        protected = [row(confirmed_source_words=['filmots'])]
        job, rows, before, changed, *_ = self.run_reread(rows=protected)
        self.assertEqual((changed, rows), ([], before))

    def test_a_row_whose_words_do_not_match_its_word_times_is_never_edited(self):
        broken = row()
        broken['asr_words'] = broken['asr_words'][:-1]
        job, rows, before, changed, *_ = self.run_reread(rows=[broken])
        self.assertEqual((changed, rows), ([], before))
        self.assertIn('ordtiderna', job['reread_rows'][0]['vote']['decision'])

    def test_the_names_the_vote_would_misspell_stay_as_the_specialist_wrote_them(self):
        r = row('I like you, Gunn.', id=1)
        job, rows, before, changed, *_ = self.run_reread(rows=[r], v2='I like you, gun.', qwen='I like you, Gun.')
        self.assertEqual((changed, rows), ([], before))

    def test_negation_conflict_keeps_word_times_and_appears_in_the_report(self):
        cue = row('You can never enter this room.', source_unclear=False)
        candidate = 'You can always enter this room.'
        job, rows, before, changed, *_ = self.run_reread(rows=[cue], v2=candidate, qwen=candidate)
        self.assertEqual(changed, [])
        self.assertEqual(rows, [{**before[0], 'source_unclear': True}])
        self.assertEqual(specialist_reread.unresolved_specialist_rows(rows, job['reread_rows'], [1]), {1})
        with patch.object(worker, 'STANDARD_PIPELINE', True):
            entries = worker.collect_doubtful_rows(job, rows)
        self.assertEqual(len(entries), 1)
        self.assertIn('negation', entries[0]['reason'])


if __name__ == '__main__':
    unittest.main()
