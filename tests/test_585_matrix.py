"""Synthetic cross-route comparison and the bounded public progress view."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cpu_performance
import job_performance
import specialist_translation
from subtitle_layout import format_srt
import test_585_session as fixture
from test_job_performance_view import report
import translation_session
import worker


class Matrix(unittest.TestCase):
    def test_new_and_old_reports_keep_first_and_last_faults_after_wrap(self):
        job_performance.validate(report())
        with tempfile.TemporaryDirectory() as root:
            meter = cpu_performance.Meter(Path(root)/'out.json', 'inst-1', dict(id=125), 1, worker.VERSION)
            with patch.object(cpu_performance, '_active', meter):
                for i in range(100):
                    if not i:
                        cpu_performance.draft_value('draft_sv_first', fixture.settings.FAULTS.index('dns'))
                    meter.event('load', 'nb_whisper', 1)
                cpu_performance.draft_value('draft_sv_last', fixture.settings.FAULTS.index('timeout'))
                cpu_performance.add('draft_sv_stored', 229)
                cpu_performance.cleanup('failed')
                meter.tick(save=True)
            job_performance.validate(meter.data)
            self.assertEqual((meter.a['dropped'], meter.a['cleanup']), (36, 'failed'))
            for lang, words in [('sv', ('Namnuppslagning', 'Tidsgräns')), ('en', ('Name resolution', 'Timeout'))]:
                page = job_performance._models(meter.a, lang)
                for word in (*words, '229'):
                    self.assertIn(word, page)

    def test_mixed_language_replay(self):
        for device in ('cpu', worker.native_whisper.DEVICE_ID, 'cloud-runpod', 'cloud-vast'):
            for path in ('movies/feature.mkv', 'tv/S01E01.mkv', 'extra/short.mp4'):
                with self.subTest(device=device, path=path):
                    case = fixture.DraftTests()
                    try:
                        case.setUp()
                        self.compare(case, device, path)
                    finally:
                        case.doCleanups()

    def compare(self, case, device, path):
        case.local.device = device
        if device.startswith('cloud-'):
            worker.TRANSLATE_URL = 'https://invalid/lease/ollama/api/generate'
        media = case.root/path
        media.parent.mkdir()
        media.write_bytes(b'VIDEO')
        case.job['media_path'] = str(media)
        existing = media.with_suffix('.sv.srt')
        existing.write_bytes(b'approved')
        sample = fixture.rows(4)
        for row, lang, text in zip(sample, ('en', 'es', 'fr', 'de'),
                                   ('Look at the sky.', 'Mira el cielo.', 'Regarde le ciel.', 'Schau zum Himmel.')):
            row.update(source_language=lang, source=text,
                       source_reader='generalist' if lang in ('en', 'fr') else 'specialist')

        def render():
            with translation_session.base(worker, case.job, 'sv'):
                translated = specialist_translation.translate_rows(
                    sample, model=case.model, target_key='sv', target_language='Swedish',
                    identify_language=lambda r: r['source_language'], call=worker.call_ollama, cancelled=lambda: None,
                    language_basis={r['id']: r['source_reader'] for r in sample}, context_rows=sample)
            return (format_srt([(r['start'], r['end'], r['sv']) for r in translated]),
                    [r['translation_source_language'] for r in translated])

        with patch('gpu_policy.require_cloud_gpu', side_effect=lambda u, r, *a, **kw: r):
            case.claim(2)
            original = render()
            translation_session.discard(worker, case.job, 'sv')
            case.claim(3)
            case.fail_at = 3
            with self.assertRaises(RuntimeError):
                render()
            case.claim(4)
            case.fail_at = None
            self.assertEqual(original, render())
            self.assertEqual(case.sender.call_count, 2)
            self.assertEqual(existing.read_bytes(), b'approved')
