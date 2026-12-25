import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path[:0] = ['/app', '/ai']
import worker


def rows(count=6):
    return [{'id': i, 'start': float(i * 3), 'end': float(i * 3 + 2), 'source': f'Source {i}.', 'sv': f'Svensk rad {i}.'} for i in range(count)]


def flag(row_id, category='meaning', reason='Betydelsen är ändrad i översättningen av raden.'):
    return {'id': row_id, 'category': category, 'source_quote': f'Source {row_id}.', 'target_quote': f'Svensk rad {row_id}.', 'reason': reason}


class ModeTests(unittest.TestCase):
    def test_the_review_is_on_one_check_or_paused_nothing_else(self):
        for value, expected in (('', 'once'), ('once', 'once'), ('full', 'once'), ('nonsense', 'once'), ('off', 'off'), (' OFF ', 'off')):
            with self.subTest(value=value), patch.dict('os.environ', {'SUBSYNQ_TRANSLATION_REVIEW': value}):
                self.assertEqual(worker.translation_review_mode(), expected)
        import os
        with patch.dict('os.environ', {}):
            os.environ.pop('SUBSYNQ_TRANSLATION_REVIEW', None)
            self.assertEqual(worker.translation_review_mode(), 'once')


class LightReviewTests(unittest.TestCase):
    def run_review(self, mode, items=None, *, flags=(), spoken=(), repaired=None, target_key='sv'):
        items = items if items is not None else rows()
        calls = {'assess': 0, 'repair': [], 'ollama': 0}

        def assess(candidate, *, audit=None, **kwargs):
            calls['assess'] += 1
            audit.append({'ids': [r['id'] for r in candidate], 'bad_ids': [f['id'] for f in flags], 'flags': list(flags)})

        def repair(job, candidate, found, **kwargs):
            calls['repair'].append(sorted(f['id'] for f in found))
            return [{**r, target_key: (repaired or {}).get(r['id'], r[target_key])} for r in candidate]
        job = {'id': -780, 'spoken_swedish_ids': list(spoken)}
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', {'SUBSYNQ_TRANSLATION_REVIEW': mode}), patch.object(worker, 'STANDARD_PIPELINE', True), \
                patch.object(worker, 'QUALITY_REPORTS', Path(folder)), patch.object(worker, 'assess_translation_quality', side_effect=assess), \
                patch.object(worker, 'checked_translation_repair', side_effect=repair), patch.object(worker, 'call_ollama', side_effect=lambda r: calls.__setitem__('ollama', calls['ollama'] + 1)), \
                patch.object(worker, 'check_cancelled'):
            worker.review_and_save_translation(job, items, target_key=target_key, target_language='Swedish')
            report = json.loads((Path(folder) / f"job-{job['id']}{'' if target_key == 'sv' else '-' + target_key}.json").read_text(encoding='utf-8'))
        return items, job, report, calls

    def test_paused_review_asks_the_model_nothing_and_writes_the_translation_as_it_is(self):
        items, job, report, calls = self.run_review('off', flags=[flag(2)])
        self.assertEqual((calls['assess'], calls['repair'], calls['ollama']), (0, [], 0))
        self.assertEqual([r['sv'] for r in items], [f'Svensk rad {i}.' for i in range(6)])
        self.assertEqual((report['status'], report['review_mode']), ('usable', 'off'))
        self.assertEqual(job.get('doubtful_rows'), [])

    def test_once_reviews_the_file_one_time_and_repairs_each_flagged_row_once_without_looking_again(self):
        items, job, report, calls = self.run_review('once', flags=[flag(2), flag(4, 'grammar')], repaired={2: 'Bättre rad två.', 4: 'Bättre rad fyra.'})
        self.assertEqual(calls['assess'], 1)
        self.assertEqual(calls['repair'], [[2, 4]])
        self.assertEqual({r['id']: r['sv'] for r in items}[2], 'Bättre rad två.')
        self.assertEqual((report['status'], report['review_mode']), ('usable', 'once'))
        self.assertEqual(sorted(report['reviewed_flags']), [2, 4])
        self.assertEqual(job.get('doubtful_rows'), [])

    def test_once_with_nothing_flagged_makes_no_repair(self):
        _, _, report, calls = self.run_review('once')
        self.assertEqual((calls['assess'], calls['repair']), (1, []))
        self.assertEqual(report['status'], 'usable')

    def test_once_reports_the_same_flagged_wording_after_a_rejected_repair(self):
        items, job, report, calls = self.run_review('once', flags=[flag(2), flag(4)], repaired={4: 'Bättre rad fyra.'})
        self.assertEqual((calls['assess'], calls['repair']), (1, [[2, 4]]))
        self.assertEqual(items[2]['sv'], 'Svensk rad 2.')
        self.assertEqual([row['id'] for row in job['doubtful_rows']], [2])
        self.assertEqual(report['doubtful'], job['doubtful_rows'])
        self.assertEqual(report['status'], 'usable')

    def test_speech_that_is_already_swedish_and_damaged_sources_are_never_sent_to_a_repair(self):
        _, _, _, calls = self.run_review('once', flags=[flag(1), flag(3, 'source_uncertain'), flag(5)], spoken=[1])
        self.assertEqual(calls['repair'], [[5]])

    def test_a_review_that_cannot_answer_does_not_stop_the_job_in_these_modes(self):
        items = rows()
        job = {'id': -781, 'spoken_swedish_ids': []}
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', {'SUBSYNQ_TRANSLATION_REVIEW': 'once'}), patch.object(worker, 'STANDARD_PIPELINE', True), \
                patch.object(worker, 'QUALITY_REPORTS', Path(folder)), patch.object(worker, 'check_cancelled'), \
                patch.object(worker, 'assess_translation_quality', side_effect=worker.SourceQualityError('Granskaren gav inget giltigt svar.')):
            worker.review_and_save_translation(job, items)
            report = json.loads((Path(folder) / 'job--781.json').read_text(encoding='utf-8'))
        self.assertEqual(report['status'], 'usable')
        self.assertIn('Granskaren gav inget giltigt svar.', report['review_error'])

    def test_a_translate_and_review_in_these_modes_never_starts_a_second_attempt(self):
        for mode in ('off', 'once'):
            with self.subTest(mode=mode), patch.dict('os.environ', {'SUBSYNQ_TRANSLATION_REVIEW': mode}), patch.object(worker, 'STANDARD_PIPELINE', True), \
                    patch.object(worker, 'translate', side_effect=lambda job, items, **k: [dict(r, sv=f'Sv {r["id"]}') for r in items]), \
                    patch.object(worker, 'restore_source_punctuation'), patch.object(worker, 'check_cancelled'), \
                    patch.object(worker, 'review_and_save_translation') as review, patch.object(worker, 'retry_translation') as retry:
                result = worker.translate_and_review({'id': -782}, [{'id': 0, 'start': 0., 'end': 1., 'source': 'Hi.'}])
                review.assert_called_once()
                retry.assert_not_called()
                self.assertEqual(result[0]['sv'], 'Sv 0')


class ThreeReadersTests(unittest.TestCase):
    def test_legacy_descriptions_and_replaced_text_are_not_three_verified_readers(self):
        records = [{'id': 36, 'current': 'only only small English him hello', 'vote': {'decision': 'läsningen stämmer med nuvarande text'}},
                   {'id': 351, 'current': 'Amène-moi voir les bonnes soeurs.', 'vote': {'decision': 'ersatt (ordbyte)', 'after': 'Amène-moi voir les bonnes sœurs.'}},
                   {'id': 96, 'current': 'Cautarization', 'vote': {'decision': 'läsarna hörde olika ord'}},
                   {'id': 99, 'current': 'A burla.'}]
        rows_ = [{'id': 36, 'source': 'only only small English him hello'}, {'id': 351, 'source': 'Amène-moi voir les bonnes sœurs.'}, {'id': 96, 'source': 'Cautarization'},
                 {'id': 99, 'source': 'A burla.'}]
        self.assertEqual(worker.rows_confirmed_by_three_readers(rows_, records), set())

    def test_a_row_whose_text_changed_after_the_readers_voted_is_not_counted(self):
        records = [{'id': 36, 'current': 'only only small English him hello', 'vote': {'decision': 'läsningen stämmer med nuvarande text'}}]
        self.assertEqual(worker.rows_confirmed_by_three_readers([{'id': 36, 'source': 'something else entirely'}], records), set())

    def test_nothing_tells_the_user_to_listen(self):
        self.assertNotIn('Lyssna', worker.GENERALIST_REASON)
        import i18n
        for key in ('doubtful_no_speech_intro', 'doubtful_unreadable_intro'):
            for language in ('sv', 'en'):
                self.assertNotRegex(i18n.TEXTS[key][language] if hasattr(i18n, 'TEXTS') else i18n.t(key, language), r'(?i)\b(lyssna|listen)\b')


class UncertainRowsStayVisibleTests(unittest.TestCase):
    def job(self):
        return {'id': 70, 'doubtful_rows': [], 'language_routing': {'units': [{'start': 55.1, 'end': 57.2, 'status': 'generalist'}]}}

    def translated(self):
        return [{'id': 22, 'start': 49.4, 'end': 51.4, 'source': 'Dette er en skjebne!', 'sv': 'Det här är ödet!', 'source_reader': 'nb-norwegian'},
                {'id': 23, 'start': 56.0, 'end': 57.0, 'source': 'Hva er det som har kommet til deg?', 'sv': 'Vad är det som har hänt dig?', 'source_reader': 'whisper-large-v3-generalist'},
                {'id': 24, 'start': 57.1, 'end': 57.2, 'source': 'Det', 'sv': 'Det', 'source_reader': 'whisper-large-v3-generalist'}]

    def test_the_generalist_rows_are_listed_with_the_review_paused(self):
        with patch.dict('os.environ', {'SUBSYNQ_TRANSLATION_REVIEW': 'off'}), patch.object(worker, 'STANDARD_PIPELINE', True):
            listed = worker.collect_doubtful_rows(self.job(), self.translated())
        self.assertEqual([row['id'] for row in listed], [23, 24])
        self.assertEqual(listed[0]['sv'], 'Vad är det som har hänt dig?')
        self.assertNotIn('Lyssna', listed[0]['reason'])
        self.assertTrue(all(row['reader_fallback'] for row in listed))

    def test_a_row_the_review_already_listed_is_not_listed_twice(self):
        job = self.job()
        job['doubtful_rows'] = [{'id': 23, 'start': 56.0, 'end': 57.0, 'source': 'x', 'sv': 'y', 'reason': 'Granskaren tvivlar.'}]
        with patch.object(worker, 'STANDARD_PIPELINE', True):
            listed = worker.collect_doubtful_rows(job, self.translated())
        self.assertEqual(sorted(row['id'] for row in listed), [23, 24])
        self.assertEqual([row['reason'] for row in listed if row['id'] == 23], ['Granskaren tvivlar.'])
        self.assertNotIn('reader_fallback', next(row for row in listed if row['id'] == 23))

    def test_rows_the_source_audit_marked_unclear_are_still_listed(self):
        rows_ = self.translated()
        rows_[0]['source_unclear'] = True
        with patch.object(worker, 'STANDARD_PIPELINE', True):
            listed = worker.collect_doubtful_rows(self.job(), rows_)
        self.assertEqual(sorted(row['id'] for row in listed), [22, 23, 24])

    def test_report_groups_word_conflicts_separately_from_fallback_only_and_review(self):
        from doubtful_report import line_section, render_report_content
        from i18n import t

        fallback = {'id': 1, 'source': 'Opna døren.', 'reason': worker.GENERALIST_REASON,
                    'qwen_reading': {'text': 'Opna døren, takk.'}}
        conflict = {'id': 2, 'source': 'Hey hops.', 'second_reading': {'text': 'I know.'}, 'reader_fallback': True}
        review = {'id': 3, 'source': 'Rätt eller fel?', 'reason': 'Granskningen tvivlar på översättningen.'}
        self.assertEqual(line_section({'reason': 'Specialist för italienska saknas. Raden lästes av Whisper large-v3.'}),
                         'reader_fallback')
        self.assertEqual(line_section({**fallback, 'source_dispute_job_id': 27}), 'reading_conflict')
        self.assertEqual(line_section({**fallback, 'source_cut_off': True}), 'review')
        for language in ('sv', 'en'):
            html = render_report_content({'rows': [fallback, review, conflict]}, language)
            order = ('doubtful_reading_conflict_heading', 'Hey hops.', 'doubtful_heading', 'Rätt eller fel?',
                     'doubtful_reader_fallback_heading', 'Opna døren.')
            positions = [html.index(t(key, language) if key.startswith('doubtful_') else key) for key in order]
            self.assertEqual(positions, sorted(positions))


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        for name in ('engine_slow', 'best_prompt_speed'):
            if hasattr(worker.MODEL_JOB, name):
                delattr(worker.MODEL_JOB, name)

    def test_it_is_never_unloaded_between_blocks_of_a_healthy_engine(self):
        self.assertEqual([worker.block_release_due() for _ in range(200)], [False] * 200)
        self.assertFalse(hasattr(worker, 'BLOCKS_BETWEEN_RELEASES'))

    def timing(self, prompt_tokens, seconds):
        with patch.object(worker.MODEL_JOB, 'job_id', 5, create=True), patch('builtins.print'):
            worker.log_model_timing('model_complete', {'model': 'gemma4:12b', 'options': {}}, 0.0,
                                    result={'prompt_eval_count': prompt_tokens, 'prompt_eval_duration': int(seconds * 1e9), 'eval_count': 10, 'eval_duration': int(1e9)})

    def test_a_slow_engine_is_released_at_the_next_block(self):
        self.timing(4000, 100.)
        self.timing(4000, 105.)
        self.assertFalse(getattr(worker.MODEL_JOB, 'engine_slow', False))
        self.timing(4000, 250.)
        self.assertTrue(worker.MODEL_JOB.engine_slow)
        self.assertTrue(worker.block_release_due())
        self.assertFalse(worker.MODEL_JOB.engine_slow)

    def test_short_prompts_say_nothing_about_the_engine_speed(self):
        self.timing(4000, 100.)
        self.timing(300, 30.)
        self.assertFalse(getattr(worker.MODEL_JOB, 'engine_slow', False))


class PausedSourceCheckTests(unittest.TestCase):
    def quiet(self):
        return [patch.object(worker, 'STANDARD_PIPELINE', True), patch.object(worker, 'unresolved_source_choice_ids', return_value=[]),
                patch.object(worker, 'kana_review_ids', return_value=[]), patch.object(worker, 'one_word_review_ids', return_value=[]),
                patch.object(worker, 'source_audit_language_context', return_value=None)]

    def test_a_paused_review_makes_no_source_audit_and_no_reread(self):
        from contextlib import ExitStack
        with ExitStack() as stack, patch.dict('os.environ', {'SUBSYNQ_TRANSLATION_REVIEW': 'off'}):
            for context in self.quiet():
                stack.enter_context(context)
            audit = stack.enter_context(patch.object(worker, 'assess_source_quality'))
            reread = stack.enter_context(patch.object(worker, 'reread_flagged_rows'))
            model = stack.enter_context(patch.object(worker, 'call_ollama'))
            job = {'id': 1, 'source_reread': {'stale': True}}
            self.assertEqual(worker.assess_source_with_reread(job, rows()), [])
        for mock in (audit, reread, model):
            mock.assert_not_called()
        self.assertNotIn('source_reread', job)
        self.assertTrue(job['source_review_paused'])

    def test_with_the_review_on_the_source_is_audited_as_before(self):
        import os
        from contextlib import ExitStack
        with ExitStack() as stack, patch.dict('os.environ', {}):
            os.environ.pop('SUBSYNQ_TRANSLATION_REVIEW', None)
            for context in self.quiet():
                stack.enter_context(context)
            audit = stack.enter_context(patch.object(worker, 'assess_source_quality'))
            job = {'id': 1}
            self.assertEqual(worker.assess_source_with_reread(job, rows()), [])
        audit.assert_called_once()
        self.assertNotIn('source_review_paused', job)

    def test_the_review_is_paused_only_in_standard_and_only_when_asked(self):
        with patch.dict('os.environ', {'SUBSYNQ_TRANSLATION_REVIEW': 'off'}):
            with patch.object(worker, 'STANDARD_PIPELINE', True):
                self.assertTrue(worker.review_paused())
            with patch.object(worker, 'STANDARD_PIPELINE', False):
                self.assertFalse(worker.review_paused())
        with patch.dict('os.environ', {'SUBSYNQ_TRANSLATION_REVIEW': ''}), patch.object(worker, 'STANDARD_PIPELINE', True):
            self.assertFalse(worker.review_paused())

    def test_the_paused_steps_are_not_shown_to_the_queue_as_a_quality_check(self):
        import inspect
        source = inspect.getsource(worker)
        self.assertIn("update_job(job['id'], 'translating', 60, f'Granskningen är pausad", source)
        self.assertIn("'translating' if review_paused() else 'verifying', 97", source)

    def test_the_job_note_and_the_status_never_claim_a_review_that_does_not_run(self):
        with patch.dict('os.environ', {'SUBSYNQ_TRANSLATION_REVIEW': 'off'}), patch.object(worker, 'STANDARD_PIPELINE', True):
            self.assertIn('pausad', worker.paused_note())
            self.assertEqual(worker.final_review_status(), ('Granskningen är pausad - skriver undertexten', 'Granskning pausad'))
        with patch.dict('os.environ', {'SUBSYNQ_TRANSLATION_REVIEW': ''}), patch.object(worker, 'STANDARD_PIPELINE', True):
            self.assertEqual(worker.paused_note(), '')
            text, model = worker.final_review_status()
            self.assertEqual(text, 'Slutkontrollerar den svenska undertexten')
            self.assertTrue(model.startswith('Granskning med '))


if __name__ == '__main__':
    unittest.main()
