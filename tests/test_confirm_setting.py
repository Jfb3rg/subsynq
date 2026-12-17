import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import server
from hardware import DEFAULT as DEFAULT_HARDWARE


def settings(**kwargs):
    return server.render_settings_content('mork', '', DEFAULT_HARDWARE, 'auto', 'token', False, **kwargs)


class SettingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.database = Path(folder.name) / 'subsynq.db'
        with sqlite3.connect(self.database) as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        patcher = patch.object(server, 'DATABASE', self.database)
        patcher.start()
        self.addCleanup(patcher.stop)

    def set_value(self, value):
        with sqlite3.connect(self.database) as db:
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('confirm_actions', ?)", (value,))

    def test_confirmations_are_on_by_default_and_when_the_setting_is_missing(self):
        self.assertTrue(server.confirm_actions_enabled())

    def test_the_setting_can_be_turned_off_and_on(self):
        self.set_value('0')
        self.assertFalse(server.confirm_actions_enabled())
        self.set_value('1')
        self.assertTrue(server.confirm_actions_enabled())

    def test_an_unreadable_database_keeps_the_confirmations(self):
        with patch.object(server, 'DATABASE', Path('/nonexistent/subsynq.db')):
            self.assertTrue(server.confirm_actions_enabled())

    def test_the_settings_page_has_the_checkbox_with_its_state(self):
        on, off = settings(confirm_actions=True), settings(confirm_actions=False)
        self.assertIn("name='confirm_actions' value='1' checked", on)
        self.assertIn("name='confirm_actions' value='1'", off)
        self.assertNotIn("name='confirm_actions' value='1' checked", off)
        self.assertIn("name='confirm_actions' value='1' checked", settings())
        self.assertIn('bekräfta', on.lower())

    def test_the_page_tells_the_browser_whether_to_ask(self):
        for value, expected in (('1', 'data-confirm="1"'), ('0', 'data-confirm="0"')):
            self.set_value(value)
            with self.subTest(value=value):
                page = server.render_page('t', 'overview', '', 'mork', '', {}, DEFAULT_HARDWARE, 'token')
                self.assertIn(expected, page)

    def test_the_page_script_answers_yes_to_every_confirmation_when_it_is_off(self):
        self.assertIn("dataset.confirm==='0'", server.PAGE.replace(' ', ''))
        self.assertIn('window.confirm=function(){returntrue', server.PAGE.replace(' ', '').replace('\n', ''))
        self.assertLess(server.PAGE.index('window.confirm'), server.PAGE.index('<style>'))

    def test_saving_the_automation_form_keeps_the_choice(self):
        source = Path(server.__file__).read_text(encoding='utf-8')
        self.assertIn("('confirm_actions', confirm_actions)", source)
        self.assertIn("form.get('confirm_actions', [''])[0] == '1'", source)


if __name__ == '__main__':
    unittest.main()
