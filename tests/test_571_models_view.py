import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import language_packs
import model_availability as availability
import model_status
import models_card

LEGACY = 'Shared SubSynq inventory snapshot plus SubSynq specialist files'


def row(model_id, **fields):
    return dict(dict(id=model_id, name=model_id + '-repo', label=model_id.title(), kind='hf-files', size_gb=1.0, state='present'), **fields)


class Files(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, SUBSYNQ_MODEL_AUTODOWNLOAD='1', SUBSYNQ_PIPELINE='standard'))

    def put(self, name, data):
        (self.root / (name + '.json')).write_text(data if isinstance(data, str) else json.dumps(data), encoding='utf-8')

    def write(self, catalogue, rows, pauses=None, packs=None, **status):
        self.put('models', {'models': catalogue})
        self.put('models-status', dict(status, models=rows))
        if pauses is not None:
            self.put('model-pauses', pauses)
        if packs is not None:
            self.put('language-packs', packs)

    def page(self, lang='sv'):
        return models_card.render_models_page(models_card.load_status(self.root), 'tok', lang)


def table_rows(html):
    table = html[html.index("<table class='models-table'>"):html.index('</table>')]
    return {part.split('<br>')[0]: part for part in table.split('<tr><td>')[1:]}


class SharedDecision(Files):

    def test_load_status_is_model_status_load_unchanged(self):
        status = {'models': [row('a', paused=True, enabled=False)], 'read_only': False}
        with patch.object(model_status, 'load', return_value=status) as load:
            self.assertIs(models_card.load_status(self.root), status)
        load.assert_called_once_with(self.root)
        self.assertEqual(status['models'][0], row('a', paused=True, enabled=False))

    def test_unreadable_or_missing_inventory_keeps_the_public_none(self):
        self.assertIsNone(models_card.load_status(self.root))
        self.put('models-status', '{trasig')
        self.assertIsNone(models_card.load_status(self.root))
        with patch.object(model_status, 'load', side_effect=RuntimeError('unexpected')):
            with self.assertRaises(RuntimeError):      # only the known read errors are turned into "no status"
                models_card.load_status(self.root)
        for broken in ({'models': 'x'}, {'models': [1]}, [], None):
            with patch.object(model_status, 'load', return_value=broken):
                self.assertIsNone(models_card.load_status(self.root))
        page = models_card.render_models_page(models_card.load_status(self.root), 'tok')
        self.assertIn('Workern har inte rapporterat modellstatus', page)
        self.assertNotIn('/models/', page)

    def test_every_row_agrees_with_the_queue_and_worker_decision(self):
        catalogue = [dict(id='legacy', name='legacy-repo', kind='hf-files', paused=True),
                     dict(id='kept-off', name='kept-off-repo', kind='hf-files'),
                     dict(id='paused', name='paused-repo', kind='hf-files'),
                     dict(id='inactive', name='inactive-repo', kind='hf-files'),
                     dict(id='fr', name='fr-repo', kind='hf-files', optional=True, language='fr'),
                     dict(id='de', name='de-repo', kind='hf-files', optional=True, language='de'),
                     dict(id='waiting', name='waiting-repo', kind='hf-files')]
        rows = [row('legacy', paused=True, enabled=False), row('kept-off', enabled=False), row('paused'), row('inactive', inactive=True),
                row('fr', optional=True, language='fr'), row('de', optional=True, language='de', paused=True),
                row('waiting', state='pending'), row('gone')]
        self.write(catalogue, rows, pauses={'legacy': False, 'paused': True, 'de': True}, packs={'enabled': ['de']}, source=LEGACY)
        with patch.dict(os.environ, SUBSYNQ_MODEL_AUTODOWNLOAD='0'):
            gui = models_card.load_status(self.root)
            shared = language_packs.load(self.root)
            html = models_card.render_models_page(gui, 'tok')
        expected = {'legacy': 'ready', 'kept-off': 'disabled', 'paused': 'paused', 'inactive': 'disabled', 'fr': 'disabled',
                    'de': 'paused', 'waiting': 'installing', 'gone': 'unsupported'}
        for model in gui['models']:
            with self.subTest(model=model['id']):
                self.assertEqual(models_card._availability(model, gui), expected[model['id']])
                self.assertEqual(availability.model_state(shared, 'cpu', model_id=model['id']), expected[model['id']])
        texts = {key: part.split('<td data-model-state>')[1].split('</td>')[0] for key, part in table_rows(html).items()}
        self.assertEqual(texts['Legacy'], 'klar')
        self.assertEqual(texts['Kept-Off'], 'Avstängd · Finns på disk')
        self.assertEqual(texts['Paused'], 'Pausad · Finns på disk')
        self.assertEqual(texts['Inactive'], 'Ingen aktiv uppgift · Finns på disk')
        self.assertEqual(texts['Fr'], 'av (ligger kvar på disken)')
        self.assertEqual(texts['De'], 'Pausad · Finns på disk')                       # paused, pack still on: the pause is not shown as "off"
        self.assertEqual(texts['Waiting'], 'Saknas i det skrivskyddade modellagret · Inte nedladdad')
        self.assertEqual(texts['Gone'], 'Finns inte i modellkatalogen · Finns på disk')
        de = gui['models'][5]
        self.assertEqual((de['paused'], de['enabled'], de['pack_enabled']), (True, False, True))
        self.assertIn('Kan inte användas', html)

    def test_cards_and_table_say_the_same(self):
        status = {'models': [row('a'), row('b', paused=True), row('c', status_unknown=True), row('d', unsupported=True, enabled=False),
                             row('e', optional=True, language='fr', enabled=False, pack_enabled=False)]}
        for lang in ('sv', 'en'):
            cards = models_card.render_model_groups(status['models'], lang, True, 'tok', status)
            for model in status['models']:
                self.assertIn(f">{models_card._row_state(model, lang, status)}</span>", cards)
        self.assertEqual(models_card._row_state(status['models'][2], 'en', status), 'Unknown status · On disk')


class Protection(Files):
    def status(self, **extra):
        return dict({'models': [row('core'), row('old', inactive=True, update='available'),
                                row('es-1', optional=True, language='es', enabled=True, pack_enabled=True),
                                row('es-2', optional=True, language='es', enabled=False, pack_enabled=True, status_unknown=True),
                                row('lost', inactive=True, unsupported=True, enabled=False, update='available'),
                                row('broken', inactive=True, status_unknown=True, enabled=False, paused=True, update='available')],
                     'obsolete': [dict(key='x|y', label='Old', size_gb=1)]}, **extra)

    def test_no_disk_action_on_an_uncertain_basis(self):
        status = self.status()
        rows = table_rows(models_card.render_models_page(status, 'tok'))
        for label in ('Broken', 'Lost', 'Es-1', 'Es-2'):
            with self.subTest(label=label):
                self.assertNotIn("action='/models/remove'", rows[label])
                self.assertNotIn("action='/models/update'", rows[label])
                self.assertNotIn("name='enabled' value='1'", rows[label])
                self.assertNotIn("name='remove'", rows[label])
                self.assertNotIn('data-remove-pack', rows[label])
                self.assertIn('Diskåtgärder spärrade', rows[label])
        for label in ('Es-1', 'Es-2'):                                                       # only the safe direction: off, files kept
            self.assertIn("action='/models/pack' method='post'><input type='hidden' name='token' value='tok'>"
                          "<input type='hidden' name='language' value='es'><input type='hidden' name='enabled' value='0'>", rows[label])
        self.assertNotIn("action='/models/pack'", rows['Broken'])
        self.assertIn("action='/models/remove'", rows['Old'])                             # a confirmed inactive model keeps its removal
        self.assertIn("name='paused' value='1'", rows['Broken'])                           # only pausing is offered when the pause is not known
        self.assertNotIn('Återuppta', rows['Broken'])
        self.assertNotIn("/models/pause", rows['Lost'])
        page = models_card.render_models_page(status, 'tok')
        update = page[page.index('Nya versioner'):]
        self.assertIn("value='hf-files|old-repo'", update)
        self.assertNotIn("value='hf-files|broken-repo'", update)
        self.assertNotIn("value='hf-files|lost-repo'", update)
        self.assertIn('2 modeller har okänd status', page)

    def test_status_error_locks_every_storage_control(self):
        status = self.status(status_error=True, pause_error=True)
        status['models'] = [dict(m, status_unknown=True, enabled=False) for m in status['models']]
        page = models_card.render_models_page(status, 'tok')
        self.assertIn('Pausvalen kan inte läsas. Modellstatus kan inte läsas.', page)
        self.assertEqual(page.count("<fieldset class='model-preview' disabled>"), 2)
        listed = page.split('Nya versioner')[0]
        for forbidden in ("action='/models/remove'", "name='enabled' value='1'", "name='remove'", "name='fetch'"):
            self.assertNotIn(forbidden, listed)
        self.assertNotIn('Återuppta', page)
        self.assertNotIn("data-tags='installed'", page)
        self.assertIn("data-tags='installed unavailable attention'", page)
        self.assertIn('Okänd status · Finns på disk', page)

    def test_read_only_from_the_shared_status_locks_like_the_environment(self):
        status = {'models': [row('fr', optional=True, language='fr', enabled=False, pack_enabled=False, state='pending'),
                             row('old', inactive=True)], 'read_only': True}
        with patch.object(models_card, 'read_only_models', return_value=False):
            page = models_card.render_models_page(status, 'tok')
            self.assertIn("model-locked' disabled", page)
            self.assertNotIn("action='/models/remove'", page)
            self.assertNotIn("name='enabled' value='1'", page)
            status['read_only'] = False
            self.assertIn("action='/models/remove'", models_card.render_models_page(status, 'tok'))
        with patch.object(models_card, 'read_only_models', return_value=True):      # either source locks; neither unlocks the other
            self.assertNotIn("action='/models/remove'", models_card.render_models_page(status, 'tok'))

    def test_classic_language_card_uses_the_pack_switch_and_locks_uncertain_packs(self):
        status = {'models': [row('core'), row('sv', optional=True, language='sv', paused=True, enabled=False, pack_enabled=True),
                             row('es', optional=True, language='es', enabled=False, status_unknown=True)]}
        html = models_card.render_language_packs(status, 'tok', 'sv')
        swedish = html[html.index('<strong>Svenska</strong>'):html.index('<strong>Spanska</strong>')]
        spanish = html[html.index('<strong>Spanska</strong>'):]
        self.assertIn("name='enabled' value='0'", swedish)                              # a pause is not a switched-off pack
        self.assertNotIn("name='enabled' value='1'", spanish)
        self.assertNotIn('/models/remove', spanish)
        self.assertIn("name='language' value='es'><input type='hidden' name='enabled' value='0'>", spanish)
        self.assertIn('Okänd status · Finns på disk', spanish)
        self.assertIn('Diskåtgärder spärrade', spanish)


class Filters(unittest.TestCase):
    def test_tags_follow_the_decision_and_the_local_disk(self):
        status = {'models': []}
        cases = [(row('a'), 'installed'), (row('b', paused=True), 'installed paused unavailable'),
                 (row('c', status_unknown=True, paused=True), 'installed unavailable attention'),
                 (row('d', unsupported=True), 'installed unavailable attention'),
                 (row('e', state='pending'), 'attention'), (row('f', inactive=True, state='pending'), 'unavailable'),
                 (row('g', optional=True, enabled=False, state='present'), 'installed unavailable')]
        for model, tags in cases:
            with self.subTest(model=model['id']):
                self.assertEqual(models_card._filters(model, status), tags)
        with patch.object(models_card, 'read_only_models', return_value=True):
            self.assertEqual(models_card._filters(row('h', inactive=False, state='pending'), status), 'attention')

    def test_toolbar_offers_the_unavailable_filter_in_both_languages(self):
        self.assertIn("data-filter='unavailable'", models_card._toolbar('sv'))
        self.assertIn('>Kan inte användas<', models_card._toolbar('sv'))
        self.assertIn('>Cannot be used<', models_card._toolbar('en'))


class Updates(unittest.TestCase):

    def test_snapshot_changes_with_every_shown_decision_field(self):
        base = {'state': 'ready', 'models': [row('a', paused=False, enabled=True)]}
        first = models_card.status_snapshot(base)
        for change in ({'paused': True}, {'enabled': False}, {'pack_enabled': False}, {'status_unknown': True}, {'unsupported': True},
                       {'inactive': True}, {'state': 'pending'}, {'update': 'available'}):
            with self.subTest(change=change):
                self.assertNotEqual(models_card.status_snapshot({**base, 'models': [dict(base['models'][0], **change)]}), first)
        for top in ({'status_error': True}, {'read_only': True}, {'notice': 'x'}):
            self.assertNotEqual(models_card.status_snapshot({**base, **top}), first)
        html = models_card.render_models_page(base, 'tok')
        self.assertIn("data-model-fields='" + json.dumps(list(models_card.SNAPSHOT_FIELDS), separators=(',', ':')).replace('"', '&quot;') + "'", html)

    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_the_page_script_builds_the_same_snapshot_as_the_server(self):
        script = Path(models_card.__file__).with_name('index.html').read_text(encoding='utf-8')
        start = script.index('let fields=')
        end = script.index(';', script.index('const snapshot=', start)) + 1
        status = {'state': 'ready', 'notice': 'Klart – ö', 'read_only': True,
                  'models': [row('a', paused=True, enabled=False), row('b', status_unknown=True), {'id': 'c'}]}
        program = ("const library={dataset:{modelFields:" + json.dumps(json.dumps(list(models_card.SNAPSHOT_FIELDS))) + "}};"
                   "const status=" + json.dumps(status, ensure_ascii=False) + ";" + script[start:end] + "process.stdout.write(snapshot);")
        output = subprocess.run(['node', '-e', program], capture_output=True, text=True, timeout=30, check=True).stdout
        self.assertEqual(output, json.dumps(models_card.status_snapshot(status), separators=(',', ':'), ensure_ascii=False))

    def test_the_page_script_reloads_when_the_status_can_no_longer_be_read(self):
        script = Path(models_card.__file__).with_name('index.html').read_text(encoding='utf-8')
        block = script[script.index("const library=document.querySelector('[data-model-library]')"):]
        block = block[:block.index("document.querySelectorAll('[data-webhook-path]')")]
        self.assertIn('const unreadable=!Array.isArray(status.models);', block)
        self.assertLess(block.index('unreadable'), block.index("autoReload('models')"))
        self.assertIn('td[data-model-state]', block)                                   # the status text is searchable too


if __name__ == '__main__':
    unittest.main()
