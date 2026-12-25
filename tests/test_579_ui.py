import re
import sqlite3
import string
import sys
import tempfile
import threading
import unittest
import urllib.request
from html import unescape
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import cloud_session
import server
from cloud_cost import DEFAULT_PROFILE, render_cloud_cost, render_cloud_market
from i18n import LANGUAGES, STRINGS
from jobs import initialize_jobs

APP = Path(__file__).resolve().parents[1] / 'app'
NOW = 1_800_000_000.0
APPROVAL = {'token': 'plan-7f3a', 'provider': 'vast', 'gpu': 'RTX 3090', 'limit': 0.5, 'location': 'SE'}
START, STOP, CHECK = ("action='/cloud/session/start'", "action='/cloud/session/stop'", "action='/cloud/session/check'")


def card(state, preference='cloud-vast', lang='sv', **options):
    return unescape(cloud_session.render(state, preference, 'csrf', now=options.pop('now', NOW), lang=lang, **options))


def ready(**fields):
    return {'state': 'ready', 'provider': 'vast', 'gpu': 'RTX 3090', 'price': 0.3, 'quoted_price': 0.25, 'since': NOW - 3600,
            'ready_at': NOW - 3000, 'last_activity': NOW - 600, 'heartbeat': NOW - 3, **fields}


def button(page, action):
    return re.search(re.escape(action) + r".*?</form>", page, re.S).group(0)


class CatalogTests(unittest.TestCase):
    def test_every_used_text_exists_and_has_the_same_fields_in_both_languages(self):
        fields = lambda value: sorted(name for _, name, _, _ in string.Formatter().parse(value) if name)
        for prefix, source in (('cs_', 'cloud_session.py'), ('cc_', 'cloud_cost.py')):
            code = (APP / source).read_text(encoding='utf-8')
            for key in re.findall(r"\btext\(['\"]([a-z0-9_]+)['\"][,)]", code):
                self.assertIn(prefix + key, STRINGS)
        for key, entry in STRINGS.items():
            if key.startswith(('cs_', 'cc_')):
                self.assertEqual(fields(entry['sv']), fields(entry['en']), key)

    def test_no_state_shows_a_raw_key_or_swedish_letters_in_english(self):
        for state in ('off', 'ready', 'starting', 'failed', 'closing', 'unknown', 'blocked'):
            for extra in ({}, {'stop_requested': True, 'job_id': 7, 'escalated': True, 'access_needed': True, 'plan_changed': True,
                               'pending_count': 2, 'next_retry': NOW + 60, 'last_checked': NOW - 60, 'heartbeat': NOW - 90}):
                page = card(ready(state=state, approval=APPROVAL, **extra), lang='en', always_button=True)
                self.assertNotRegex(page, r'\bc[sc]_[a-z]|[åäöÅÄÖ]', state)
                self.assertNotRegex(card(ready(state=state, approval=APPROVAL, **extra), always_button=True), r'\bc[sc]_[a-z]')


class CardTests(unittest.TestCase):
    def test_an_order_without_an_answer_blocks_a_new_rental(self):
        page = card({'state': 'unknown', 'provider': 'vast', 'since': NOW - 60, 'quoted_price': 0.3, 'approval': APPROVAL}, always_button=True)
        for text in ('Beställningen behöver kontrolleras.', 'Debitering kan pågå', 'Ny hyra är spärrad', 'taxan är inte verifierad', CHECK):
            self.assertIn(text, page)
        self.assertNotIn(START, page)
        self.assertIn("name='token' value='csrf'", button(page, CHECK))

    def test_unknown_status_keeps_the_last_facts_and_is_never_off_or_free(self):
        for state in ({'state': 'unknown'}, {'state': 'something-new'}, ready(state='unknown', price=None, quoted_price=None)):
            page = card(state, always_button=True)
            self.assertIn('Status okänd.', page)
            self.assertIn('Kostnaden är okänd', page)
            self.assertNotIn(START, page)
            self.assertNotIn('>Av<', page)
            self.assertNotIn('0.00 USD', page)
        page = card(ready(state='unknown', last_checked=NOW - 60))
        self.assertIn('Senast kända uppgifter: Vast.ai · RTX 3090', page)
        self.assertIn('Senast kontrollerad', page)
        self.assertIn(STOP, page)

    def test_an_unconfirmed_shutdown_is_not_shown_as_off(self):
        for state in ('closing', 'off', 'failed'):
            page = card(ready(state=state, pending_count=1, next_retry=NOW + 60, approval=APPROVAL), always_button=True)
            for text in ('Avstängning ej bekräftad.', 'Nästa försök', 'ca 0.30 USD', CHECK):
                self.assertIn(text, page, state)
            self.assertNotIn(START, page)
            self.assertNotIn(STOP, page)
        self.assertIn('Nästa försök görs nu', card(ready(state='closing', next_retry=NOW - 1)))
        self.assertIn('API-nyckeln', card(ready(state='closing', access_needed=True)))

    def test_a_confirmed_removal_shows_the_end_time_and_a_frozen_total(self):
        state = ready(state='off', closed_at=NOW - 1800)
        self.assertIn('Servern är borttagen.', card(state))
        self.assertIn('totalkostnad ca 0.15 USD', card(state))
        self.assertIn('totalkostnad ca 0.15 USD', card(state, now=NOW + 7200))
        self.assertIn('Trafik och lagring kan tillkomma', card(state))
        self.assertNotIn('Servern är borttagen', card({'state': 'off'}))

    def test_stop_lets_the_job_finish_and_offers_a_separate_cancel(self):
        page = card(ready(stop_requested=True, job_id=12))
        self.assertIn('Stopp begärt.', page)
        self.assertIn('Pågående jobb körs klart', page)
        self.assertIn("href='/queue'>Avbryt jobb", page)
        self.assertNotIn(STOP, page)
        form = button(card(ready(stop_requested=True, job_id=12, job_media_path="/tv/a'b.mkv")), "action='/jobs/cancel'")
        self.assertIn("name='job_id' value='12'", form)
        self.assertNotIn("a'b", cloud_session.render(ready(stop_requested=True, job_id=12, job_media_path="/tv/a'b.mkv"), 'auto', 'x', now=NOW))
        self.assertNotIn('Avbryt jobb', card(ready(stop_requested=True, job_id=-1)))
        self.assertIn(STOP, card(ready(job_id=12)))

    def test_rates_offers_and_unknown_costs_are_told_apart(self):
        self.assertIn('0.300 USD/h, verifierad taxa', card(ready()))
        self.assertIn('0.250 USD/h enligt erbjudandet', card(ready(price=None)))
        self.assertNotIn('verifierad', card({'state': 'ready', 'price': 0.3, 'since': NOW - 60, 'ready_at': NOW}))
        for bad in (float('nan'), float('inf'), True, -1, 'x', None):
            self.assertIn('Kostnaden är okänd', card(ready(price=bad, quoted_price=None)))

    def test_a_silent_supervisor_blocks_start_after_thirty_seconds(self):
        base = {'state': 'off', 'approval': APPROVAL}
        self.assertNotIn(' disabled', button(card({**base, 'heartbeat': NOW - 30}), START))
        page = card({**base, 'heartbeat': NOW - 31})
        self.assertIn('Tillsynen svarar inte', page)
        self.assertIn(' disabled', button(page, START))
        self.assertIn(CHECK, card(ready(heartbeat=NOW - 31)))

    def test_a_supervisor_that_never_reported_blocks_start_too(self):
        page = card({'state': 'off', 'approval': APPROVAL, 'heartbeat': 0.0})
        self.assertIn('Tillsynen har inte startat', page)
        self.assertIn(' disabled', button(page, START))

    def test_a_blocked_session_with_a_server_still_shows_cost_and_stop(self):
        page = card(ready(state='blocked'))
        for text in (STOP, CHECK, 'Debitering kan pågå', 'ca 0.30 USD'):
            self.assertIn(text, page)
        legacy = card({'state': 'blocked', 'pending_count': 2, 'stop_requested': True, 'since': NOW - 60})
        self.assertIn('Kostnaden är okänd', legacy)
        self.assertNotIn(STOP, legacy)
        self.assertNotIn('Kostnaden är okänd', card({'state': 'blocked'}))

    def test_the_terms_stand_before_start_and_are_sent_as_the_plan_version(self):
        for lang, limit in (('sv', 'högst 0.50 USD/h'), ('en', 'at most 0.50 USD/h')):
            form = button(card({'state': 'off', 'approval': APPROVAL}, lang=lang), START)
            self.assertIn("name='plan_version' value='plan-7f3a'", form)
            self.assertIn("name='token' value='csrf'", form)
            for text in ('Vast.ai', 'RTX 3090', limit, 'SE'):
                self.assertLess(form.index(text), form.index('<button'))
            self.assertNotIn(' disabled', form)

    def test_missing_or_broken_terms_cannot_be_started(self):
        for approval in (None, {}, {**APPROVAL, 'token': ''}, {**APPROVAL, 'gpu': ''}, {**APPROVAL, 'provider': 'other'},
                         *({**APPROVAL, 'limit': bad} for bad in (0, -1, True, 'x', float('nan')))):
            page = card({'state': 'off', 'approval': approval})
            self.assertIn(' disabled', button(page, START))
            self.assertNotIn('plan_version', page)
        for limit in (None, '', 5):
            self.assertIn('högst 2.00 USD/h', card({'state': 'off', 'approval': {**APPROVAL, 'limit': limit}}))

    def test_a_changed_plan_stands_beside_the_running_session(self):
        page = card(ready(plan_changed=True, approval={**APPROVAL, 'provider': 'runpod', 'gpu': 'RTX 4090'}))
        self.assertIn('Gäller nästa start.', page)
        self.assertIn('Aktuell session: Vast.ai · RTX 3090', page)
        self.assertIn('Sparat val: Runpod · RTX 4090 · högst 0.50 USD/h', page)
        self.assertNotIn(START, page)

    def test_idle_time_runs_from_the_last_cloud_job_and_not_the_queue(self):
        state = ready(last_activity=NOW)
        self.assertIn('Stängs automatiskt kl', card(state, now=NOW + 3599))
        self.assertIn('En timme utan molnjobb har gått', card(state, now=NOW + 3600))
        self.assertIn('En väntande köpost ger ingen ny timme', card(state))
        self.assertNotIn('En timme utan molnjobb har gått', card({**state, 'job_id': 3}, now=NOW + 9000))

    def test_escalation_names_the_provider(self):
        self.assertIn('Logga in hos Vast.ai', card(ready(state='closing', escalated=True)))
        self.assertNotIn('Logga in hos', card(ready(state='closing')))

    def test_secrets_and_markup_never_reach_the_page(self):
        secret = 'k' * 40
        message = f'<b>fel</b> https://x.test/a?token=abc api_key={secret} Bearer {secret} /media/film/privat.mkv'
        raw = cloud_session.render({'state': 'failed', 'message': message}, 'cloud-vast', "a'b", now=NOW)
        for gone in ('<b>', 'x.test', secret, 'privat.mkv', "a'b"):
            self.assertNotIn(gone, raw)
        self.assertIn('&lt;b&gt;fel', raw)
        self.assertIn("lang='sv'>Fel", card({'state': 'failed', 'message': 'Fel hos värden'}, lang='en'))
        self.assertIn('Host failed', card({'state': 'failed', 'message': 'Fel', 'message_en': 'Host failed'}, lang='en'))


class CostTests(unittest.TestCase):
    def test_the_minutes_are_only_an_estimate(self):
        plan = {**DEFAULT_PROFILE, 'compute_hourly': 0.6, 'max_minutes': 1}
        self.assertIn('Beräkna kostnad för antal minuter', render_cloud_cost(plan, 't'))
        self.assertIn('För 1 minuter: cirka 0.01 USD', render_cloud_cost(plan, 't'))
        english = render_cloud_cost(plan, 't', lang='en')
        self.assertIn('Estimate the cost for a number of minutes', english)
        self.assertIn('For 1 minutes: about 0.01 USD', english)
        # Two minutes later the session is still there, with the real one-hour limit.
        for lang, text in (('sv', 'Stängs automatiskt kl'), ('en', 'Closes automatically at')):
            page = card(ready(ready_at=NOW, last_activity=NOW), lang=lang, now=NOW + 120)
            self.assertIn(text, page)
            self.assertIn(STOP, page)

    def test_the_english_page_is_english_and_posts_the_same_fields(self):
        offers = [{'id': '1', 'gpu': 'RTX 3090', 'price': 0.2, 'vram_gb': 24.0, 'region': region, 'country': 'NO',
                   'location': 'Norway, NO', 'detail': '24 GB VRAM · lager okänt'} for region in ('europe', 'world', '')]
        results = [{'offers': offers, 'fetched_at': 'now', 'error': None}, {'offers': [], 'error': None}] + [
            {'offers': [], 'error': error} for error in ('Leverantörens katalog nekade åtkomst.', 'Leverantören svarade med felkod 500.',
                                                         'Det gick inte att nå leverantören just nu.', 'Leverantörens svar kunde inte läsas.')]
        names = lambda page: re.findall(r' name="([a-z_]+)"', page)
        pairs = [[render_cloud_market(provider, known, result, 't', '', '', ('24', 'over32'), lang=lang) for lang in LANGUAGES]
                 for provider in ('vast', 'runpod') for known in (True, False) for result in results]
        pairs += [[render_cloud_cost({**DEFAULT_PROFILE, **plan}, 't', True, lang=lang) for lang in LANGUAGES]
                  for plan in ({}, {'compute_hourly': 1, 'country': 'SE', 'machine_id': 5}, {'compute_hourly': 1, 'storage_hourly': 1},
                               {'currency': 'SEK'}, {'vram_gb': 16}, {'vram_gb': 24}, {'vram_gb': 40})]
        for swedish, english in pairs:
            self.assertNotRegex(english, r'[åäöÅÄÖ]|\bcc_[a-z]')
            self.assertNotRegex(swedish, r'\bcc_[a-z]')
            self.assertEqual(names(swedish), names(english))


class PageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        config = Path(folder.name)
        self.database = config / 'subsynq.db'
        initialize_jobs(self.database)
        with sqlite3.connect(self.database) as db:
            db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            db.executemany('INSERT OR REPLACE INTO metadata VALUES (?, ?)', [('instance_id', 'test'), ('created_at', '2026-01-01T00:00:00+00:00')])
        for target, value in (('CONFIG', config), ('DATABASE', self.database),
                              ('catalog', lambda *_a, **_k: {'offers': [], 'fetched_at': 'now', 'error': None})):
            patcher = patch.object(server, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def test_the_three_pages_show_the_same_unconfirmed_session_in_the_chosen_language(self):
        state = {'state': 'closing', 'provider': 'vast', 'gpu': 'RTX 3090', 'pending_count': 1}
        for lang, text in (('sv', 'Avstängning ej bekräftad.'), ('en', 'Shutdown not confirmed.')):
            with sqlite3.connect(self.database) as db:
                db.execute("INSERT OR REPLACE INTO metadata VALUES ('ui_language', ?)", (lang,))
            for path in ('/', '/queue', '/settings/cloud'):
                with self.subTest(lang=lang, path=path), patch.object(server.cloud_session, 'load', return_value=dict(state)):
                    with urllib.request.urlopen(f'http://127.0.0.1:{self.httpd.server_port}{path}', timeout=10) as reply:
                        page = reply.read().decode()
                    self.assertIn(text, page)
                    self.assertIn(CHECK, page)
                    self.assertNotIn(START, page)


if __name__ == '__main__':
    unittest.main()
