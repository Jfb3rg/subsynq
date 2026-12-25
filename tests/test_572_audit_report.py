import contextlib
import errno
import hashlib
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import source_audit_report as audit
import source_audit_view as view

INSTANCE = 'instance-a'
SHA = hashlib.sha256(b'clip').hexdigest()


def rows(n=4):
    return [dict(id=i, start=float(i), end=i + .8, source=f'line {i}', source_language='en',
                 source_reader='parakeet-en') for i in range(n)]


def reading(text='line 1', status='valid', clip=SHA):
    return dict(name='whisper-large-v2', text=text, language='en', clip_sha256=clip,
                validation=dict(status=status, audio_sha256=SHA, model='whisper-large-v2'))


def record(row_id=1, **extra):
    base = dict(id=row_id, start=float(row_id), end=row_id + .8, current=f'line {row_id}', speaker=0,
                reader='parakeet-en', readings=[dict(name='parakeet-en', text=f'line {row_id}')],
                native_rows=[{'id': row_id}], decision='för få modellfamiljer läste stället',
                second_reader=reading(f'line {row_id}'),
                qwen_reader=dict(name='qwen3-asr', text=f'line {row_id}', language='en', clip_sha256=SHA,
                                 validation=dict(status='valid', audio_sha256=SHA)),
                vote=dict(status='confirmed', applied=False, confirmed=True,
                          verified_support=dict(would_apply=True, rejected={})))
    base.update(extra)
    return base


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ, {'SUBSYNQ_SOURCE_AUDITS': '1'})
        env.start()
        self.addCleanup(env.stop)

    def files(self):
        folder = self.config / audit.FOLDER
        return sorted(p.name for p in folder.iterdir()) if folder.exists() else []

    def raw(self, name):
        return json.loads((self.config / audit.FOLDER / name).read_text())

    def start(self, job=None, attempt=1):
        job = job if job is not None else dict(id=7, status='verifying', audio_stream=1)
        audit.begin(self.config, INSTANCE, job, attempt, '0.8.572', 'cpu')
        return job


class Writing(Base):
    def test_begin_creates_private_versioned_file_and_json_state(self):
        job = self.start()
        self.assertEqual(self.files(), ['job-7-1-001.json'])
        folder = self.config / audit.FOLDER
        self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
        self.assertEqual((folder / 'job-7-1-001.json').stat().st_mode & 0o777, 0o600)
        json.dumps(job[audit.STATE])
        report = self.raw('job-7-1-001.json')
        audit.validate(report)
        self.assertFalse(report['complete'])
        self.assertEqual((report['track'], report['device'], report['version']), (1, 'cpu', '0.8.572'))
        self.assertFalse(report['limit']['empty_source'])

    def test_second_run_in_same_attempt_never_overwrites_first(self):
        first = self.start()
        audit.checkpoint(first, rows(), 'final', 'quality_failed')
        before = (self.config / audit.FOLDER / 'job-7-1-001.json').read_bytes()
        second = self.start(dict(id=7, status='verifying'))
        audit.checkpoint(second, rows(), 'final', 'passed')
        self.assertEqual(self.files(), ['job-7-1-001.json', 'job-7-1-002.json'])
        self.assertEqual((self.config / audit.FOLDER / 'job-7-1-001.json').read_bytes(), before)
        self.assertNotEqual(first[audit.STATE]['run'], second[audit.STATE]['run'])

    def test_foreign_file_at_next_sequence_is_skipped(self):
        self.start()
        other = self.start(dict(id=7, status='verifying'))
        self.assertEqual(other[audit.STATE]['sequence'], 2)

    def test_partial_reread_rows_survive_an_error_before_source_reread(self):
        job = self.start()
        data = rows()
        job['source_audit_findings'] = [dict(id=1, kind='text', stage='initial', status='open')]
        audit.checkpoint(job, data, 'initial')
        job['reread_rows'] = [record(1)]                   # started, then the function raised
        audit.checkpoint(job, data, 'final', 'failed')
        report = self.raw('job-7-1-001.json')
        self.assertEqual([r['id'] for r in report['rows']], [1])
        self.assertTrue(report['complete'])
        self.assertEqual(report['outcome'], 'failed')
        self.assertFalse(report['limit']['decided'])
        self.assertEqual([s['stage'] for s in report['stages']], ['begin', 'initial', 'final'])

    def test_interrupted_process_leaves_latest_partial_marked_incomplete(self):
        job = self.start()
        audit.checkpoint(job, rows(), 'reread')
        report = audit.load(self.config, dict(id=7, status='failed'), INSTANCE)
        self.assertFalse(report['complete'])
        self.assertEqual(audit.current(dict(status='failed'), report), 'incomplete')
        self.assertEqual(audit.current(dict(status='verifying'), report), 'current')

    def test_limit_uses_exact_one_third_rule(self):
        for total, unclear, refused in ((4, 1, False), (4, 2, True), (3, 1, False), (6, 2, False), (6, 3, True)):
            job = self.start(dict(id=8, status='verifying'))
            job['source_reread'] = dict(still_unclear=list(range(unclear)), flagged=[0, 1], changed=[],
                                        readings=[], confirmed_by_three_readers=[1])
            report = audit.checkpoint(job, rows(total), 'decision')
            self.assertEqual((report['limit']['denominator'], report['limit']['unresolved'], report['limit']['refused']),
                             (total, unclear, refused))
            self.assertEqual(report['counts']['confirmed_by_three_readers'], 1)

    def test_pass_without_flags_is_decided_and_paused_review_is_not(self):
        job = self.start()
        report = audit.checkpoint(job, rows(), 'final', 'passed')
        self.assertEqual((report['limit']['decided'], report['limit']['unresolved']), (True, 0))
        job = self.start(dict(id=9, source_review_paused=True))
        report = audit.checkpoint(job, rows(), 'final', 'passed')
        self.assertEqual((report['limit']['decided'], report['limit']['review_paused']), (False, True))
        self.assertIn('källgranskningen pausad', view.summary(report, dict(status='completed')))
        job = self.start(dict(id=10))
        report = audit.checkpoint(job, rows(), 'final', 'failed')        # an error is never a decision
        self.assertFalse(report['limit']['decided'])

    def test_empty_source_is_separate(self):
        job = self.start()
        job['source_reread'] = dict(still_unclear=[])
        report = audit.checkpoint(job, [], 'decision')
        self.assertTrue(report['limit']['empty_source'])
        self.assertFalse(report['limit']['refused'])

    def test_named_fields_only_no_paths_errors_or_free_text(self):
        job = self.start()
        job['source_audit_findings'] = [
            dict(id=1, kind='text', stage='initial', status='open', reason='Modellen säger /config/x.wav är fel',
                 prompt='SECRET PROMPT', cache_hit=True),
            dict(id=2, kind='boundary', stage='decision', status='open', reason='occupied_neighbour', boundary_id=3),
            dict(id='../../etc', kind='text', status='open')]
        job['reread_rows'] = [record(1, error='OSError: /config/models/secret.bin missing', raw_reading={'audio': 'x'},
                                     second_reader=dict(error='Traceback /tmp/clip.wav'))]
        audit.checkpoint(job, rows(), 'final', 'failed')
        text = (self.config / audit.FOLDER / 'job-7-1-001.json').read_text()
        for forbidden in ('/config', '/tmp', 'Traceback', 'SECRET', 'secret.bin', 'Modellen', 'för få', '../'):
            self.assertNotIn(forbidden, text)
        report = json.loads(text)
        self.assertEqual({f['reason'] for f in report['findings']}, {'free_text', 'occupied_neighbour'})
        self.assertEqual(report['omitted']['reasons'], 1)
        self.assertEqual(report['rows'][0]['specialist']['status'], 'error')
        self.assertEqual(report['rows'][0]['readers'][0]['status'], 'error')
        self.assertEqual(report['counts']['cache_hits'], 1)

    def test_reader_states_are_distinguished(self):
        job = self.start()
        job['reread_rows'] = [
            record(0, second_reader=reading('', status='valid'), qwen_reader=dict(skip_status='paused', skipped='model paused')),
            record(1, second_reader=reading('x', status='language_conflict'), qwen_reader=dict(skip_status='unsupported', skipped='unsupported language')),
            record(2, second_reader=dict(skipped='Qwen3-ASR svarar inte'), qwen_reader=reading('y', clip='0' * 64)),
            record(3, readings=[], second_reader=reading('z', status='valid_empty'))]
        del job['reread_rows'][3]['qwen_reader']
        report = audit.checkpoint(job, rows(), 'reread')
        by_id = {r['id']: r for r in report['rows']}
        self.assertEqual([x['status'] for x in by_id[0]['readers']], ['valid_empty', 'paused'])
        self.assertEqual([x['status'] for x in by_id[1]['readers']], ['invalid', 'unsupported'])
        self.assertEqual([x['status'] for x in by_id[2]['readers']], ['unavailable', 'valid'])
        self.assertFalse(by_id[2]['readers'][1]['clip_match'])
        self.assertEqual(by_id[3]['specialist']['status'], 'not_run')
        self.assertEqual([x['role'] for x in by_id[3]['readers']], ['second'])
        self.assertIsNone(by_id[0]['readers'][0]['text'])   # an empty answer is not stored as text
        self.assertEqual(by_id[0]['family'], 'parakeet')

    def test_vote_fields_are_machine_readable(self):
        job = self.start()
        vote = dict(status='unsupported', applied=False, confirmed=False, report_only=True, negation_conflict=True,
                    decision='Otillräckligt verifierat stöd.',
                    verified_support=dict(would_apply=False, rejected={'clip': 'wrong_or_missing_clip', 'Fri text': 1}))
        job['reread_rows'] = [record(1, vote=vote), record(2, vote=dict(status='invalid_timing', applied=False))]
        job['source_reread'] = dict(readings=job['reread_rows'], still_unclear=[1])
        report = audit.checkpoint(job, rows(), 'decision')
        one = next(r for r in report['rows'] if r['id'] == 1)
        self.assertEqual(one['vote'], dict(status='unsupported', applied=False, confirmed=False, report_only=True,
                                           would_apply=False, conflicts=['negation'], rejected=['clip']))
        self.assertTrue(one['unresolved'])
        self.assertEqual(next(r for r in report['rows'] if r['id'] == 2)['timing'], 'invalid')
        self.assertEqual(report['rows'][0]['id'], 1)                # unresolved first

    def test_late_pass_counts_as_second_pass_of_same_row(self):
        job = self.start()
        first, late = record(1), record(1, current='line 1 changed')
        job['source_reread'] = dict(readings=[first], still_unclear=[1], late_flagged=[1], late_changed=[1])
        job['reread_rows'] = [first, late]
        report = audit.checkpoint(job, rows(), 'final', 'quality_failed')
        self.assertEqual([r['pass'] for r in report['rows']], [1, 2])
        self.assertEqual((report['counts']['read_again'], report['counts']['reread_records']), (1, 2))

    def test_bounded_with_totals_and_open_findings_first(self):
        job = self.start()
        many = 3000
        job['source_audit_findings'] = ([dict(id=i, kind='text', stage='initial', status='withdrawn') for i in range(many)]
                                        + [dict(id=9999, kind='conflict', stage='decision', status='open')])
        job['reread_rows'] = [record(i, current='ü' * 2000) for i in range(400)]
        report = audit.checkpoint(job, rows(5000), 'decision')
        raw = (self.config / audit.FOLDER / 'job-7-1-001.json').read_bytes()
        self.assertLessEqual(len(raw), audit.LIMIT)
        self.assertEqual(report['counts']['findings_total'], many + 1)
        self.assertEqual(report['findings'][0]['id'], 9999)
        self.assertGreater(report['omitted']['findings'], 0)
        self.assertGreater(report['omitted']['rows'], 0)
        self.assertGreater(report['omitted']['texts'], 0)
        self.assertTrue(all(len(r['before']) <= audit.MAX_TEXT for r in report['rows']))

    def test_old_jobs_and_switched_off(self):
        audit.checkpoint(dict(id=3), rows(), 'final', 'passed')          # no begin: no-op
        self.assertEqual(self.files(), [])
        with patch.dict(os.environ, {'SUBSYNQ_SOURCE_AUDITS': '0'}):
            job = dict(id=3, source_audit='stale')
            self.assertIsNone(audit.begin(self.config, INSTANCE, job, 1, 'v', 'cpu'))
            self.assertNotIn(audit.STATE, job)
            self.assertIsNone(audit.checkpoint(job, rows(), 'final'))
        self.assertEqual(self.files(), [])
        job = self.start(dict(id=4))
        report = audit.checkpoint(job, rows(), 'final', 'weird')      # unknown outcome is not trusted
        self.assertEqual(report['outcome'], 'failed')


class Failures(Base):
    def test_full_filesystem_keeps_previous_file_and_no_temporaries(self):
        job = self.start()
        audit.checkpoint(job, rows(), 'initial')
        before = (self.config / audit.FOLDER / 'job-7-1-001.json').read_bytes()
        with patch.object(audit.os, 'write', side_effect=OSError(errno.ENOSPC, 'full')):
            with self.assertRaises(OSError):
                audit.checkpoint(job, rows(), 'final', 'failed')
        self.assertEqual((self.config / audit.FOLDER / 'job-7-1-001.json').read_bytes(), before)
        self.assertEqual(self.files(), ['job-7-1-001.json'])
        self.assertEqual(job[audit.STATE]['failed_writes'], 1)

    def test_interrupted_rename_leaves_previous_valid_file(self):
        job = self.start()
        with patch.object(audit.os, 'replace', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                audit.checkpoint(job, rows(), 'initial')
        audit.validate(self.raw('job-7-1-001.json'))
        self.assertEqual(self.files(), ['job-7-1-001.json'])

    def test_competing_writer_is_not_overwritten(self):
        job = self.start()
        path = self.config / audit.FOLDER / 'job-7-1-001.json'
        foreign = self.raw('job-7-1-001.json')
        foreign['run'] = 'f' * 32
        path.write_text(json.dumps(foreign))
        with self.assertRaises(audit.AuditError):
            audit.checkpoint(job, rows(), 'final', 'passed')
        self.assertEqual(self.raw('job-7-1-001.json')['run'], 'f' * 32)

    def test_removed_file_is_recreated_by_the_same_run(self):
        job = self.start()
        audit.delete(self.config, 7)
        audit.checkpoint(job, rows(), 'final', 'passed')
        self.assertEqual(self.raw('job-7-1-001.json')['run'], job[audit.STATE]['run'])

    def test_filesystem_without_hard_links(self):
        with patch.object(audit.os, 'link', side_effect=OSError(errno.EPERM, 'no links')):
            job = self.start()
            audit.checkpoint(job, rows(), 'final', 'passed')
            other = self.start(dict(id=7))
        self.assertEqual(self.files(), ['job-7-1-001.json', 'job-7-1-002.json'])
        self.assertNotEqual(other[audit.STATE]['run'], job[audit.STATE]['run'])

    def test_linked_or_shared_directory_is_refused(self):
        real = self.config / 'elsewhere'
        real.mkdir(mode=0o700)
        (self.config / audit.FOLDER).symlink_to(real)
        with self.assertRaises(OSError):
            self.start()
        (self.config / audit.FOLDER).unlink()
        (self.config / audit.FOLDER).mkdir(mode=0o777)
        os.chmod(self.config / audit.FOLDER, 0o777)
        self.start()                                       # our own directory is tightened, not trusted as is
        self.assertEqual((self.config / audit.FOLDER).stat().st_mode & 0o777, 0o700)


class Reading(Base):
    def setUp(self):
        super().setUp()
        self.job = self.start()
        audit.checkpoint(self.job, rows(), 'final', 'passed')
        self.path = self.config / audit.FOLDER / 'job-7-1-001.json'

    def test_identity_is_checked(self):
        self.assertEqual(audit.load(self.config, dict(id=7), INSTANCE)['run'], self.job[audit.STATE]['run'])
        with self.assertRaises(ValueError):
            audit.load(self.config, dict(id=7), 'other-instance')
        self.assertIsNone(audit.load(self.config, dict(id=8), INSTANCE))
        with self.assertRaises(ValueError):
            audit.load(self.config, dict(id=7), INSTANCE, run='0' * 32)
        renamed = self.config / audit.FOLDER / 'job-8-1-001.json'
        os.link(self.path, renamed)
        with self.assertRaises(ValueError):
            audit.load(self.config, dict(id=8), INSTANCE)

    def test_damaged_large_linked_or_unknown_schema_is_rejected(self):
        good = self.path.read_bytes()
        for damage in (b'{', good[:-1], json.dumps({**json.loads(good), 'extra': 1}).encode(),
                       json.dumps({**json.loads(good), 'schema': 2}).encode(),
                       b' ' * (audit.LIMIT + 1)):
            self.path.write_bytes(damage)
            with self.assertRaises(ValueError):
                audit.load(self.config, dict(id=7), INSTANCE)
        self.path.unlink()
        target = self.config / 'outside.json'
        target.write_bytes(good)
        self.path.symlink_to(target)
        with self.assertRaises(OSError):
            audit.load(self.config, dict(id=7), INSTANCE)

    def test_new_attempt_is_current_and_damaged_newest_never_falls_back(self):
        job = self.start(dict(id=7, status='verifying'), attempt=2)
        report = audit.load(self.config, dict(id=7), INSTANCE)
        self.assertEqual((report['attempt'], report['complete']), (2, False))
        self.assertEqual(audit.load(self.config, dict(id=7), INSTANCE, attempt=1)['outcome'], 'passed')
        (self.config / audit.FOLDER / 'job-7-2-002.json').write_text('{}')
        with self.assertRaises(ValueError):
            audit.load(self.config, dict(id=7), INSTANCE)
        self.assertIsNotNone(job)

    def test_finished_report_of_running_job_is_previous(self):
        report = audit.load(self.config, dict(id=7), INSTANCE)
        self.assertEqual(audit.current(dict(status='transcribing'), report), 'previous')
        self.assertEqual(audit.current(dict(status='completed'), report), 'current')


class Retention(Base):
    def test_delete_removes_only_that_job(self):
        self.start()
        self.start(dict(id=70))
        (self.config / audit.FOLDER / '.job-7-1-001.json.0123456789abcdef.tmp').write_text('x')
        self.assertEqual(audit.delete(self.config, 7), 2)
        self.assertEqual(self.files(), ['job-70-1-001.json'])
        self.assertEqual(audit.delete(Path(self.tmp.name) / 'missing', 7), 0)

    def test_prune_follows_job_retention(self):
        for job_id in (1, 2, 3, 4):
            self.start(dict(id=job_id))
        for _ in range(3):
            self.start(dict(id=3))
        stale = self.config / audit.FOLDER / '.job-9-1-001.json.0123456789abcdef.tmp'
        stale.write_text('x')
        os.utime(stale, (0, 0))
        statuses = {1: ('completed', '2026-12-01'), 2: ('failed', '2026-12-02'), 3: ('completed', '2026-12-03')}
        removed = audit.prune(self.config, statuses, keep_jobs=1, keep_runs=2)

        self.assertEqual(self.files(), ['job-3-1-003.json', 'job-3-1-004.json'])
        self.assertEqual(removed, 6)

    def test_prune_keeps_active_jobs_and_reads_database(self):
        self.start(dict(id=5))
        db = self.config / 'subsynq.db'
        with contextlib.closing(sqlite3.connect(db)) as c, c:
            c.execute('CREATE TABLE subtitle_jobs (id INTEGER PRIMARY KEY, status TEXT, updated_at TEXT)')
            c.execute("INSERT INTO subtitle_jobs VALUES (5, 'transcribing', '2026-12-20')")
        statuses = audit.database_statuses(db)
        self.assertEqual(audit.prune(self.config, statuses, keep_jobs=0), 0)
        self.assertEqual(self.files(), ['job-5-1-001.json'])


class View(Base):
    def report(self, **job_fields):
        job = self.start()
        job['source_audit_findings'] = [dict(id=1, kind='text', stage='initial', status='open', cache_hit=True),
                                        dict(id=2, kind='text', stage='initial', status='withdrawn'),
                                        dict(id=2, kind='<b>new</b>', stage='decision', status='open')]
        job['reread_rows'] = [record(1, second_reader=reading('<script>secret words</script>')),
                              record(2, qwen_reader=dict(skip_status='paused', skipped='Qwen3-ASR är pausad'))]
        job['source_reread'] = dict(readings=job['reread_rows'], still_unclear=[1, 2])
        audit.checkpoint(job, rows(), 'final', 'quality_failed')
        return audit.load(self.config, dict(id=7), INSTANCE)

    def test_short_translated_summary_without_texts(self):
        report = self.report()
        sv = view.render(report, dict(status='failed'), 'sv')
        en = view.render(report, dict(status='failed'), 'en')
        self.assertIn('2 av 4 repliker osäkra', sv)
        self.assertIn('fler än en tredjedel: stopp', sv)
        self.assertIn('stoppad av kvalitetskontrollen', sv)
        self.assertIn('2 of 4 lines unclear', en)
        self.assertIn('stopped by the quality check', en)
        self.assertIn('1 cache hits', en)
        self.assertIn('paused 1', en)
        for html in (sv, en):
            self.assertNotIn('secret', html)
            self.assertNotIn('<script', html)
            self.assertNotIn('<b>', html)
            self.assertNotIn('source_audit_', html)

    def test_queue_summary_handles_missing_damaged_and_disabled(self):
        self.assertEqual(view.queue_summary(self.config, dict(id=7, status='failed'), INSTANCE), '')
        self.report()
        line = view.queue_summary(self.config, dict(id=7, status='failed'), INSTANCE, 'sv')
        self.assertIn('Källkontroll', line)
        self.assertIn('repliker osäkra', view.queue_summary(self.config, dict(id=7, status='cancelled'), INSTANCE))
        self.assertIn('tidigare körning', view.queue_summary(self.config, dict(id=7, status='queued'), INSTANCE))
        (self.config / audit.FOLDER / 'job-7-1-001.json').write_text('{"schema":1}')
        self.assertIn('kunde inte läsas', view.queue_summary(self.config, dict(id=7, status='failed'), INSTANCE))
        self.assertIn('could not be read', view.queue_summary(self.config, dict(id=7), INSTANCE, 'en'))
        with patch.dict(os.environ, {'SUBSYNQ_SOURCE_AUDITS': '0'}):
            self.assertEqual(view.queue_summary(self.config, dict(id=7), INSTANCE), '')
        self.assertEqual(view.queue_summary(self.config, None, INSTANCE), '')

    def test_incomplete_and_undecided(self):
        job = self.start()
        audit.checkpoint(job, rows(), 'initial')
        text = view.summary(audit.load(self.config, dict(id=7), INSTANCE), dict(status='failed'), 'sv')
        self.assertIn('inget slutbeslut ännu', text)
        self.assertIn('ofullständig rapport', text)

    def test_every_audit_key_has_both_languages(self):
        labels = [v for k, v in view.STRINGS.items() if k.startswith('source_audit_')]
        self.assertGreater(len(labels), 30)
        self.assertTrue(all(v['sv'] and v['en'] for v in labels))


def _worker():
    try:
        import worker
        return worker
    except Exception:            # local runs without ctranslate2
        return None


@unittest.skipIf(_worker() is None, 'worker dependencies are not installed')
class WorkerIntegration(Base):
    def setUp(self):
        super().setUp()
        self.worker = _worker()
        db = self.config / 'subsynq.db'
        with contextlib.closing(sqlite3.connect(db)) as c, c:
            c.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
            c.execute("INSERT INTO metadata VALUES ('instance_id', ?)", (INSTANCE,))
        for name, value in (('CONFIG', self.config), ('DATABASE', db), ('STANDARD_PIPELINE', True)):
            p = patch.object(self.worker, name, value)
            p.start()
            self.addCleanup(p.stop)

    def run_with(self, effect):
        job = dict(id=11, status='verifying', reread_rows=['stale'], source_audit_findings=['stale'])
        def assess(job, rows, media_name='', **options):
            job['source_audit_findings'] = [dict(id=1, kind='text', stage='initial', status='open')]
            job['reread_rows'] = [record(1)]
            return effect(job)
        with patch.object(self.worker, 'assess_source_with_reread', side_effect=assess):
            try:
                return job, self.worker.audited_source(job, rows(), 'media')
            except BaseException as error:
                return job, error

    def test_quality_stop_keeps_original_error_and_writes_partial(self):
        error = self.worker.SourceQualityError('stop')
        def fail(job):
            raise error
        job, result = self.run_with(fail)
        self.assertIs(result, error)
        report = audit.load(self.config, dict(id=11), INSTANCE)
        self.assertEqual((report['complete'], report['outcome']), (True, 'quality_failed'))
        self.assertEqual([r['id'] for r in report['rows']], [1])
        self.assertNotIn('_audit_running', job)

    def test_write_failure_never_changes_the_result(self):
        with patch.object(audit, '_publish', side_effect=OSError(errno.ENOSPC, 'full')):
            job, result = self.run_with(lambda job: [3])
        self.assertEqual(result, [3])


if __name__ == '__main__':
    unittest.main()
