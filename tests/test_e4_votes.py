from copy import deepcopy
from types import SimpleNamespace
import unittest

import language_readers
import specialist_reread
import model_families
import model_response
from test_source_vote import row


def readings(device):
    identity = dict(schema=model_response.SCHEMA, status='valid', reasons=[],
                    device=model_response.expected_device(device), audio_sha256='1'*64)
    text = 'I will receive it today.'
    return dict(second_reader=dict(name='whisper-large-v2', text=text,
                                   validation=dict(identity, model='large-v2', role='clip')),
                qwen_reader=dict(name='qwen3-asr', text=text,
                                 validation=dict(identity, model='qwen3-asr', role='qwen-identify')))


class Proof(unittest.TestCase):
    def test_qwen_names_and_codes_have_the_same_verdict_on_each_route(self):
        for device in ('cpu', 'nvidia-cuda', 'cloud-vast'):
            for name, lang in model_families.QWEN_TO_WHISPER.items():
                if lang not in language_readers.READERS:
                    continue
                with self.subTest(device=device, language=lang):
                    pair = readings(device)
                    qwen = pair['qwen_reader']
                    qwen['validation'].update(language=lang, requested_language=lang)
                    def check(label):
                        return model_families.verified_vote(
                            language_readers.READERS[lang]['id'], lang, device, pair['second_reader'],
                            dict(qwen, language=label))
                    self.assertEqual(check(name.title()), check(lang))
                    self.assertEqual(check('unknown-language')['rejected']['qwen3-asr'], 'language_conflict')
                    if lang == 'yue':
                        self.assertTrue(check('Cantonese')['would_apply'])
                        self.assertFalse(check('Chinese')['would_apply'])
                        qwen['validation']['language'] = 'zh'
                        self.assertFalse(check('Cantonese')['would_apply'])


    def apply(self, record, device='cpu', language='en', reader='parakeet-en-v2'):
        item = row('I will recieve it today.', source_reader=reader, source_language=language)
        # A family verdict alone never proves that the clip belongs to this row.
        for reply in record.values():
            reply.update(clip_sha256='1'*64, language=language)
        record.update(id=item['id'], current=item['source'], reader=reader,
                      start=item['start'], end=item['end'], native_rows=[deepcopy(item)])
        before = deepcopy(item)
        worker = SimpleNamespace(SOURCE_VOTE_ENABLED=True, SECOND_READER_ENABLED=True,
                                 MODEL_JOB=SimpleNamespace(device=device))
        changed = specialist_reread.apply_vote(worker, {}, [item], item, record)
        if changed:
            self.assertEqual(item['source'], 'I will receive it today.')
        else:
            self.assertEqual(item, before)
            self.assertTrue(record['vote']['report_only'])
        return changed

    def test_compare_verified_and_report_only_across_catalogue(self):
        for device in ('cpu', 'nvidia-cuda', 'cloud-test'):
            actual = set()
            readers = [*language_readers.READERS.values(), language_readers.SPANISH_MEXICAN, language_readers.GENERALIST]
            for reader in readers:
                lang = reader['language'] or 'en'
                with self.subTest(device=device, lang=lang):
                    record = readings(device)
                    if self.apply(record, device, lang, reader['id']):
                        actual.add((reader['id'], lang))
                    else:
                        self.assertTrue(record['vote']['verified_support']['rejected'])
            # Qwen cannot act as an independent witness for Tamil or Norwegian.
            # Whisper specialists share their family with v2. Never create gaps.
            self.assertEqual(actual, {(r['id'], r['language']) for r in readers
                                      if r['kind'] in ('parakeet', 'sensevoice', 'ctc')})

    def test_unverified_votes_cannot_change_text(self):
        for role in ('second_reader','qwen_reader'):
            for change in ([dict(status=s) for s in model_response.STATUSES if s != 'valid'] +
                           [dict(model='wrong'),dict(role='other'),dict(device='cuda'),dict(audio_sha256='2'*64)]):
                with self.subTest(role=role, change=change):
                    record = readings('cpu')
                    record[role]['validation'].update(change)
                    self.assertFalse(self.apply(record))
            record = readings('cpu')
            del record[role]['validation']
            self.assertFalse(self.apply(record))
        self.assertFalse(self.apply(readings('cpu'), reader='unknown'))
        self.assertFalse(model_families.independent_report('parakeet-en-v2', ['unknown','qwen3-asr'])['would_apply'])
