import hashlib
import json
import unittest
from unittest.mock import patch

import language_evidence as evidence
import translation_qa as qa
import worker
from language_readers import READERS


def row(i, text, lang='da'):
    return dict(id=i, start=i, end=i+1, source=text, source_language=lang,
                source_reader=READERS[lang]['id'], asr_source_sha256=hashlib.sha256(text.encode()).hexdigest())


class SourceFormat(unittest.TestCase):
    def test_acoustic_evidence_is_independent_of_batch_position(self):
        for offset in (38, 39):
            rows = [row(i, 'Færdig.') for i in range(offset)] + [row(offset, 'jeg kommer'), row(offset + 1, 'vi ses')]
            def punctuate(req):
                text = json.loads(req['prompt'])['text']
                return {'response': json.dumps({'text': text.replace('jeg kommer vi ses', 'Jeg kommer. Vi ses.')})}
            with patch.object(worker, 'STANDARD_PIPELINE', True):
                worker.restore_source_punctuation(rows, punctuate)
                local = worker.source_audit_language_context({}, rows)['verified_local_languages']
                self.assertEqual([local[str(r['id'])] for r in rows[-2:]], ['da','da'])
                if offset == 38:
                    self.assertEqual(rows[-2]['source'], 'Jeg kommer.')
                    self.assertEqual(rows[-2]['source_before_punctuation'], 'jeg kommer')
                rows[-2]['source'] = 'Jeg kommer aldrig.'
                self.assertFalse(worker.matches_acoustic_source(rows[-2]))

    def test_formatting_does_not_change_quantities(self):
        for source, bad in [('nu −15', 'nu 15'), ('nu -15', 'nu 15'), ('bara 50%', 'bara 50'),
                            ('cirka €20', 'cirka 20'), ('resultat 5–0', 'resultat 5 0'), ('nu 1.5', 'nu 15')]:
            with self.subTest(source=source):
                rows = [row(0,source),row(1,'vi ses')]
                worker.restore_source_punctuation(rows, lambda req: {'response':json.dumps({'text': bad+'. Vi ses.'})})
                self.assertEqual(rows[0]['source'],source)

    def test_scripts_and_confirmation(self):
        for text in ['vi är här', 'я здесь', 'मैं यहाँ हूँ', '며칠 전에 친구들이랑 사냥을 해나갔었어']:
            self.assertTrue(worker.lacks_punctuation(text))
        for a,b,language in [('Han får gå','Han far ga','sv'), ('वह कल गया','वह कल गयी','hi'),
                             ('nu är temperaturen −15','nu är temperaturen 15','sv')]:
            self.assertLess(evidence.similarity(a,b,language),evidence.MIN_SIMILARITY)
        for word,lang in [('twelve','en'), ('douze','fr'), ('zwölf','de'), ('doce','es')]:
            self.assertEqual(evidence.similarity('12',word,lang),1)
        self.assertNotEqual(evidence.confirmation_text('012','es'),'doce')

    def test_name_needs_local_evidence(self):
        for name, noun, lang in [('Bill','bil','da'),('Bill','bil','no'),('Vila','villa','fr'),('Vila','villa','sv')]:
            for source_lang in ('en',lang):
                rows = [dict(id=1,source='Hello '+name+'.', sv='Hej '+name+'.',source_language=source_lang),
                        dict(id=2,source='En '+noun+'.',sv='En stor '+noun+'.',source_language=lang)]
                self.assertEqual(worker.apply_name_spellings(rows),[])
                self.assertEqual(rows[1]['source'],'En '+noun+'.')
        for gap in (1.50,1.51):
            rows = [dict(source='You are now in Norway.', end=1),dict(source='Norway.',start=1+gap,end=3),
                    dict(source='Are you ready to explore?',start=3.1)]
            self.assertIsNone(qa.direct_address_place_name(rows,1))

    def test_context_blocks_false_meaning_proposals(self):
        for source, target, lang in [('Let us hope so.','Vi får hoppas på det.','en'),
                                     ('It is made from buds.','Det är gjort av knoppar.','en'),
                                     ('Der Tank war leer.','Tanken var tom.','de'),
                                     ('The army fuel tank was empty.','Arméns tank var tom.','en')]:
            self.assertEqual(qa.deterministic_flags([dict(id=1,source=source,sv=target,source_language=lang)]), [])
        self.assertTrue(qa.deterministic_flags([dict(id=2,source='The army used tanks.',sv='Armén använde tankar.',source_language='en')]))
