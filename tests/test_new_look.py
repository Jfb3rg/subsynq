import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = ['/app']
import doubtful_report
import models_card
import server


class ThemeAndLayoutTests(unittest.TestCase):
    def test_every_theme_has_a_label_a_description_a_swatch_and_a_stylesheet_block(self):
        css = Path('/app/index.html').read_text(encoding='utf-8')
        for key, info in server.THEMES.items():
            self.assertTrue(info['label'] and info['desc'] and len(info['swatch']) == 3, key)
            if key != 'auto':
                self.assertIn(f':root[data-theme="{key}"]', css, key)
        for key in ('nordic', 'papper', 'hav', 'grafit', 'biograf', 'amber', 'kontrastm', 'kontrastl', 'farg'):
            self.assertIn(key, server.THEMES)

    def test_the_page_template_carries_the_layout_and_the_strip(self):
        html = Path('/app/index.html').read_text(encoding='utf-8')
        self.assertIn('data-layout="{{layout}}"', html)
        self.assertIn('{{status_strip}}', html)
        self.assertNotIn('.brand {', html.split('/* ---- Utseende')[1])

    def test_every_layout_rule_belongs_to_one_of_the_two_looks(self):
        css = Path('/app/index.html').read_text(encoding='utf-8').split('/* ---- Utseende')[1]
        for line in css.splitlines():
            if line.startswith(':root[data-layout='):
                self.assertTrue(line.startswith((':root[data-layout="modernt"]', ':root[data-layout="oldschool"]')), line[:60])
        self.assertNotIn('data-layout="ny"', css)
        self.assertNotIn('data-layout="nuvarande"', css)

    def test_the_two_looks_are_named_and_the_old_names_still_work(self):
        self.assertEqual(server.LAYOUTS, ('modernt', 'oldschool'))
        self.assertEqual(server.LEGACY_LAYOUTS, {'ny': 'modernt', 'nuvarande': 'oldschool'})
        self.assertEqual(server.t('layout_new', 'sv'), 'Modernt utseende')
        self.assertEqual(server.t('layout_old', 'sv'), 'Old school')

    def test_old_school_is_a_window_look_with_a_bottom_status_bar_and_square_buttons(self):
        css = Path('/app/index.html').read_text(encoding='utf-8')
        block = css.split('/* ---- Old school')[1]
        for needle in ('.status-strip', 'position: fixed', 'bottom: 0', 'border-radius: 0', 'Tahoma', '.card > h2:first-child', 'repeating-linear-gradient'):
            self.assertIn(needle, block, needle)

    def test_every_living_theme_has_gradient_glow_scanlines_and_a_stylesheet_block(self):
        css = Path('/app/index.html').read_text(encoding='utf-8')
        living = [key for key, info in server.THEMES.items() if info.get('immersive')]
        self.assertGreaterEqual(len(living), 9)
        for key in ('y2k', 'vapor', 'synth', 'neon', 'aurora', 'lava', 'glaciar', 'arkad', 'matrix'):
            self.assertIn(key, living)
        for key in living:
            block = css.split(f':root[data-theme="{key}"] {{')[1].split('}')[0]
            for var in ('--ac-grad', '--glow', '--glow2'):
                self.assertIn(var, block, f'{key} {var}')
            self.assertIn(f':root[data-theme="{key}"] .brand', css, key)
            self.assertIn(f':root[data-theme="{key}"] body::after', css, key)
            self.assertTrue(server.THEMES[key]['grad'].startswith('linear-gradient'), key)

    def test_the_theme_page_offers_both_looks_and_keeps_the_choice_in_every_form(self):
        html = server.render_theme_content('mork', '', 'tok', False)
        self.assertIn('Modernt utseende', html)
        self.assertIn('Old school', html)
        self.assertGreaterEqual(html.count("name='layout'"), 3)
        for key in ('neon', 'aurora', 'lava', 'glaciar', 'arkad', 'matrix'):
            self.assertIn(f"value='{key}'", html)


class StatusStripAndBadgesTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.database = str(Path(self.folder.name) / 'subsynq.db')
        with sqlite3.connect(self.database) as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
        self.patch = patch.object(server, 'DATABASE', self.database)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.addCleanup(self.folder.cleanup)
        self.hardware = {'available': [{'id': 'cpu', 'name': 'Testprocessor', 'backend': 'CPU', 'available': True}], 'active': 'cpu'}

    def save(self, key, value):
        with sqlite3.connect(self.database) as db:
            db.execute('INSERT OR REPLACE INTO metadata VALUES (?, ?)', (key, value))

    def test_the_layout_defaults_to_modern_and_unknown_values_fall_back(self):
        self.assertEqual(server.current_layout(), 'modernt')
        self.save('layout', 'oldschool')
        self.assertEqual(server.current_layout(), 'oldschool')
        self.save('layout', 'nuvarande')
        self.assertEqual(server.current_layout(), 'oldschool')
        self.save('layout', 'ny')
        self.assertEqual(server.current_layout(), 'modernt')
        self.save('layout', 'konstigt')
        self.assertEqual(server.current_layout(), 'modernt')

    def test_the_strip_names_where_the_work_runs_and_the_queue(self):
        jobs = {'a': {'status': 'queued'}, 'b': {'status': 'transcribing'}, 'c': {'status': 'completed'}}
        html = server.render_status_strip(jobs, self.hardware)
        self.assertIn('Körs på Testprocessor', html)
        self.assertIn('2 i kön', html)
        self.assertIn("href='/queue'", html)
        self.assertIn('Kön är tom', server.render_status_strip({}, self.hardware))
        self.save('hardware_preference', 'cpu')
        self.assertIn('Körs på CPU', server.render_status_strip({}, self.hardware))

    def test_a_rented_gpu_shows_the_server_state(self):
        self.save('hardware_preference', 'cloud-vast')
        self.assertIn('Körs på hyrd GPU', server.render_status_strip({}, self.hardware))
        self.assertIn('Hyrd server: av', server.render_status_strip({}, self.hardware))
        with patch.object(server.cloud_session, 'load', return_value={'state': 'ready'}):
            self.assertIn('Hyrd server: klar', server.render_status_strip({}, self.hardware))

    def test_a_finished_jobs_message_becomes_pills_and_a_running_jobs_does_not(self):
        message = 'Klar · 487 repliker · 7 repliker kan vara fel (se rapporten)'
        html = server.render_message_badges(message, 'completed')
        self.assertEqual(html.count("class='pill "), 3)
        self.assertIn("pill wn", html)
        self.assertEqual(server.render_message_badges(message, 'transcribing'), '')
        self.assertEqual(server.render_message_badges('Klar', 'completed'), '')
        self.assertIn('…', server.render_message_badges('A · ' + 'x' * 200, 'completed'))

    def test_the_queue_row_keeps_the_sentence_and_adds_the_pills(self):
        job = {'id': 1, 'status': 'completed', 'media_path': '/tv/x.mkv', 'media_name': 'x', 'message': 'Klar · 5 repliker'}
        html = server.render_queue_job_row(job, {}, '', cancellable=False)
        self.assertIn('job-msg-wrap has-badges', html)
        self.assertIn('Klar · 5 repliker', html)
        self.assertIn('msg-badges', html)

    def test_the_pipeline_containers_use_a_class_in_both_looks(self):
        html = server.render_queue_job_row({'id': 2, 'status': 'transcribing', 'progress': 10, 'media_path': '/tv/x.mkv', 'media_name': 'x'},
                                           {}, '', cancellable=True)
        self.assertIn("class='pipeline tight'", html)
        self.assertNotIn('flex-direction:column', html)


class ModelGroupTests(unittest.TestCase):
    MODELS = [{'name': 'large-v3', 'label': 'Whisper large-v3', 'kind': 'faster-whisper', 'size_gb': 2.9},
              {'name': 'Qwen/Qwen3-ASR-1.7B', 'label': 'Qwen3-ASR', 'kind': 'hf', 'size_gb': 4.4},
              {'name': 'gemma3:12b', 'label': 'Gemma 3', 'kind': 'ollama', 'role': 'translation', 'size_gb': 8.1},
              {'name': 'translategemma:12b', 'label': 'TranslateGemma', 'kind': 'ollama', 'role': 'candidate', 'size_gb': 8.1},
              {'name': 'gemma4:12b', 'label': 'Gemma 4', 'kind': 'ollama', 'role': 'review', 'size_gb': 8.0}]
    PIPELINE_MODELS = [dict(MODELS[0], id='whisper-large-v3'), dict(MODELS[1], id='qwen3-asr', role='review'),
                   dict(MODELS[2], id='gemma3-12b'), dict(MODELS[4], id='gemma4-12b')]

    def test_each_model_lands_in_the_group_of_its_function(self):
        self.assertEqual([models_card.model_group(m) for m in self.MODELS], ['audio', 'audio', 'translation', 'translation', 'review'])

    def test_the_cards_hold_every_model_once_under_a_group_heading(self):
        html = models_card.render_model_groups(self.MODELS, standard=False)
        self.assertEqual(html.count("class='mcard'"), len(self.MODELS))
        for m in self.MODELS:
            self.assertEqual(html.count(f"<small class='muted'>{m['name']}</small>"), 1, m['name'])
        for key in ('models_group_audio', 'models_group_translation', 'models_group_review'):
            self.assertIn(f"<h3>{models_card.t(key, 'sv')}</h3>", html)
        self.assertEqual(models_card.render_model_groups([], standard=False), '')

    def test_standard_cards_use_the_same_groups_as_its_table(self):
        html = models_card.render_model_groups(self.PIPELINE_MODELS, standard=True)
        self.assertEqual(html.count("class='mcard'"), len(self.PIPELINE_MODELS))
        for key in ('models_group_audio', 'models_group_review', 'models_group_translation_review'):
            self.assertIn(f"<h3>{models_card.t(key, 'sv')}</h3>", html)
        table = models_card._model_table_body(self.PIPELINE_MODELS, 'sv', True)
        for key in ('models_group_audio', 'models_group_review', 'models_group_translation_review'):
            self.assertIn(models_card.t(key, 'sv'), table)

    def test_the_page_keeps_the_table_for_old_school_in_both_versions(self):
        for env in ({}, {'SUBSYNQ_PIPELINE': 'standard'}):
            with patch.dict('os.environ', env):
                status = {'models': [dict(m, state='present') for m in (self.PIPELINE_MODELS if env else self.MODELS)], 'source': 'x'}
                html = models_card.render_models_page(status, 'tok')
            self.assertIn("class='models-table'", html)
            self.assertIn("class='model-groups'", html)
            self.assertLess(html.index("class='model-groups'"), html.index("class='models-table'"))


class ReportRowTests(unittest.TestCase):
    def test_a_row_has_a_time_cell_and_keeps_its_overflow_guard(self):
        html = doubtful_report.render_report_content({'rows': [{'id': 3, 'start': 75, 'source': 'a', 'sv': 'b', 'reason': 'c', 'source_cut_off': True}], 'media_name': 'f'})
        self.assertIn("class='dr-time'", html)
        self.assertIn('overflow-wrap:anywhere', html)
        self.assertIn("dr-wide", html)


if __name__ == '__main__':
    unittest.main()
