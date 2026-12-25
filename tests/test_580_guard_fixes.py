import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import speech_inventory
import review_evidence
import scene_preview
from test_578_review import row, flag
import test_578_reading
import test_fragment_translation as fragments
import test_model_call_cache as cache
from translation_qa import outstanding_findings
import worker


class Guards(unittest.TestCase):
    def test_normalize_language_variants_before_fact_and_question_checks(self):
        from sentence_facts import critical_contradiction
        from question_form import supported
        for code in ('no', 'nb', 'nn', 'nb-NO', 'en_US', 'en-GB', 'zh-CN'):
            with self.subTest(code=code):
                self.assertEqual(critical_contradiction('15 EUR', '50 euro', 'sv', code), 'amount_contradiction')
                self.assertIsNone(critical_contradiction('15 EUR', '15 euro', 'sv', code))
        self.assertIsNone(critical_contradiction('15 EUR', '50 euro', 'sv', 'und'))
        self.assertTrue(supported('Hvorfor nå', 'nb_NO'))
        self.assertTrue(supported('Why now', 'en-US'))

    def test_questions_are_local_and_language_bound(self):
        for lang, source, answer in [('de','wo bist du','Wo bist du?'), ('es','cómo estás','¿Cómo estás?'),
                ('ru','где ты','Где ты?'), ('sv','nej tack','Nej, tack.'),
                ('ja','大丈夫 ですか','大丈夫 ですか？'), ('ar','أين أنت','أين أنت؟')]:
            r = dict(source=source, source_language=lang)
            self.assertEqual(worker.formatting_key(source), worker.formatting_key(answer))
            self.assertTrue(worker.punctuation_supported(r, answer), lang)
            if '?' in answer:
                self.assertFalse(worker.punctuation_supported(dict(r,source_unclear=True), answer))
        for lang, text in [('de','Wir fahren?'),('en','Why now? You left?'),('en','No, one left.'),
                           ('zh','我 没什么？'),('de','Wie gesagt?'),(None,'Was gone again?'),(None,'Come here?'),
                           ('sv','Inte, nu.'),('de','Who left?'),('es','¿Vienes hoy?')]:
            self.assertFalse(worker.punctuation_supported(dict(source=text.lower().replace(',',''),source_language=lang),text))

    def test_continuous_measured_words_without_speaker_from_read_to_translation(self):
        test = fragments.JoinedSentenceRowsTests()
        rows = [dict(r) for r in fragments.ROWS[1:3]]
        for r in rows:
            del r['speaker']
        rows[0]['end'] = 120.96
        for r in rows:
            parts = r['source'].split()
            step = (r['end']-r['start'])/len(parts)
            r['asr_words'] = [dict(text=t,start=r['start']+i*step,end=r['start']+(i+1)*step)
                              for i,t in enumerate(parts)]
        speech_inventory.first_readings([dict(reader=dict(id='general'),audio_sha256='a'*64,rows=rows)],{}, {})
        def joined():
            out,_ = test.run_rows(test.ANSWERS,rows)
            return out[47].get('translation_context',{}).get('joined_sentence')
        self.assertTrue(joined())
        for field,value in [('speaker',2),('source_unclear',True),('reading_parents',[]),('break_before',True)]:
            with patch.dict(rows[1], {field:value}):
                self.assertFalse(joined(),field)
        rows[1]['asr_words'][0]['start'] += .15
        self.assertFalse(joined())

    def test_capitals_alone_do_not_require_verbatim_translation(self):
        for source, name, actual, trusted in [('We live in Germany.', 'Germany', 'Vi bor i Tyskland.', []),
                                              ("Take Anna's bag.", 'Anna', 'Ta Annas väska.', ['Anna'])]:
            from translation_facts import proposal_issue
            previous = "Ta Anna's väska." if trusted else "Vi bor i Germany."
            self.assertIsNone(proposal_issue(source,previous,actual,source_language='en'))
            issue = flag(3, name, 'fel')
            review_evidence.bind([issue], [row(3,source,'fel')], 'sv', confirmed=trusted)
            self.assertEqual(bool(issue.get('required_fact')), bool(trusted))
            self.assertFalse(review_evidence.missing_required([issue], actual, 'sv'))
            if trusted:
                self.assertTrue(review_evidence.missing_required([issue], 'Ta Annasens väska.', 'sv'))

    def test_evidence_kept_through_split_and_reopened_if_missing(self):
        before = [row(3,'Call Amalia tomorrow.', 'Ring Amanda.')]
        issue = flag(3,'Amalia','Amanda')
        review_evidence.bind([issue],before,'sv',confirmed=['Amalia'])
        self.assertEqual(issue['required_fact'],'Amalia')
        from repair_comparison import choose_candidate
        chosen, details = choose_candidate(before[0]['sv'], [('bounded','Ring Amelia.'), ('whole','Ring Amalia.')],
                                            [issue], source=before[0]['source'])
        self.assertEqual(chosen, 'Ring Amalia.')
        self.assertEqual(details['rejected'], {'missing_required_fact': 1})
        reviews = [dict(flags=[issue])]
        after = [dict(before[0],sv='Ring Amalia i morgon.')]
        self.assertFalse(outstanding_findings(reviews, after, 'sv', [], before))
        job = {}
        review_evidence.remember(job,reviews,after,'sv')
        for actual, count in [('Amalia',0),('Amalias',1),('någon',1)]:
            review_evidence.recheck(job,after,'sv',[[3],[3]],[(0,1,'Ring'),(1,2,actual)])
            self.assertEqual(len(job['review_findings']['sv']), count)
        issue = flag(3,'1 hour','30 minuter')
        review_evidence.bind([issue],[row(3,'Wait 1 hour','Vänta 30 minuter',source_language='en')],'sv')
        self.assertTrue(review_evidence.satisfied(issue,'Vänta 60 minuter','sv'))
        self.assertFalse(review_evidence.satisfied(issue,'Vänta 160 minuter','sv'))

    def test_transport_missing_fields_and_invalid_ids_never_enter_cache(self):
        t = cache.CallCacheTests()
        t.setUp()
        self.addCleanup(t.doCleanups)
        req = dict(cache.request(),format='json')
        valid = dict(done_reason='stop',done=True,model=req['model'],response='{"ids":[5]}')
        replies = [{k:v for k,v in valid.items() if k != field} for field in ('model','done')]
        replies.extend([dict(valid,response='{"ids":[7]}'),valid])
        with patch('urllib.request.urlopen',side_effect=[io.BytesIO(json.dumps(r).encode()) for r in replies]) as send:
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    worker.call_ollama(req)
            with self.assertRaises(ValueError), worker.validated_review_cache(req):
                if json.loads(worker.call_ollama(req)['response'])['ids'] != [5]:
                    raise ValueError('ids')
            for _ in range(2):
                with worker.validated_review_cache(req):
                    self.assertEqual(worker.call_ollama(req),valid)
            self.assertEqual(send.call_count,4)
        self.assertIsNone(worker.call_cache_key(req))

    def test_scene_cut_measured_on_temporary_video_only_for_inspected_interval(self):
        test = test_578_reading.EarlierStart()
        rows, spans = test.known()
        for r in rows:
            for w in r['words']:
                w['start'] -= 8.96
                w['end'] -= 8.96
            r['start'] -= 8.96
            r['end'] -= 8.96
        rows = rows[-1:]
        spans = [dict(start=1.04,end=1.99)]
        item = test.preview(rows, spans,open_gaps=[])['proposals'][-1]
        with tempfile.TemporaryDirectory() as d:
            clip = Path(d)/'cut.mkv'
            self.assertEqual(scene_preview.measure(clip,[item]),(set(),[]))
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=black:s=160x90:r=25:d=1',
                            '-f','lavfi','-i','color=white:s=160x90:r=25:d=1','-filter_complex',
                            '[0][1]concat=n=2:v=1:a=0','-c:v','ffv1',str(clip)],check=True)
            starts, cuts = scene_preview.measure(clip,[item])
            self.assertEqual((starts,cuts),({1040},[1.0]))
            preview = test.preview(rows,spans,known_edges=cuts,inspected_starts=starts,open_gaps=[])
            self.assertEqual(preview['proposals'][0]['reason'],'clip_boundary')
            self.assertFalse(preview['published'])
            import reading_budget
            job = dict(reading_context=dict(duration=2, spans=spans, open_gaps=[]))
            actual = reading_budget.report(worker,job,rows,'sv',displayed=rows,media=clip)
            measured = actual['unpublished']['earlier_start']
            self.assertEqual(measured['scene_check'],dict(inspected=1,cuts=1,published=False))
            self.assertEqual(measured['proposals'][0]['reason'],'clip_boundary')
            self.assertAlmostEqual(rows[0]['start'],1.04)
            self.assertIn('boundaries_unknown',test.preview(rows,spans,inspected_starts={1041})['proposals'][0]['preview_reasons'])


class CorrectBothWays(unittest.TestCase):
    pairs = [
        ('She saved him.', 'Hon räddade honom.', 'Han räddade henne.'),
        ('I sent it to him.', 'Jag skickade den till honom.', 'Han skickade den till mig.'),
        ('Turn left.', 'Sväng vänster.', 'Sväng höger.'),
        ('We must leave.', 'Vi måste åka.', 'Vi kanske åker.'),
        ('Maybe tomorrow.', 'Kanske i morgon.', 'Kanske i går.'),
        ('Can we go?', 'Kan vi gå?', 'Kan vi gå.'),
        ('Do not enter.', 'Gå inte in.', 'Gå in.'),
        ('Come before me.', 'Kom före mig.', 'Kom efter mig.'),
        ('Only if you want.', 'Bara om du vill.', 'Om du vill.'),
        ('Pay 15 EUR.', 'Betala 15 EUR.', 'Betala 50 EUR.'),
    ]

    def decide(self,before,after,ids):
        from test_578_review import answer
        with patch.object(worker,'STANDARD_PIPELINE',True),patch.object(worker,'check_cancelled'), \
             patch.object(worker,'call_ollama',side_effect=[answer(ids,'b'),answer(ids,'a')]) as call:
            result = worker.compare_repair_proposal(dict(id=580),before,after,[r['id'] for r in before],record=lambda step:None)
            return result,call.call_count

    def test_correcting_a_partial_duration_may_replace_a_digit_from_the_source(self):
        from repair_comparison import choose_candidate
        source = 'an hour and 30 minutes'
        issue = flag(1, source, '30 minuter')
        review_evidence.bind([issue], [row(1,source,'30 minuter',source_language='en')], 'sv')
        for candidate in ('90 minuter', '1,5 timmar', '80 minuter', '90 meter', '90 minuter och 3 timmar'):
            with self.subTest(candidate=candidate):
                chosen, _ = choose_candidate('30 minuter', [('whole',candidate)], [issue],
                                             source=source, source_language='en')
                self.assertEqual(chosen, candidate if candidate in ('90 minuter','1,5 timmar') else None)

    def test_names_and_composite_time_across_source_languages(self):
        from sentence_facts import amounts
        from translation_facts import proposal_issue
        for lang, source, duration in [
                ('de', 'Anna sah Peter.', 'eineinhalb Stunden'),
                ('en', 'Anna saw Peter.', 'an hour and 30 minutes'),
                ('it', 'Anna ha visto Peter.', 'un’ora e mezza'),
                ('es', 'Anna vio a Peter.', 'una hora y media'),
                ('fr', 'Anna a vu Peter.', 'une heure et demie'),
                ('da', 'Anna så Peter.', 'en og en halv time'),
                ('nb', 'Anna så Peter.', 'en og en halv time'),
                ('sv', 'Anna såg Peter.', 'en och en halv timme')]:
            with self.subTest(lang=lang):
                correct, reversed_roles = 'Anna såg Peter.', 'Peter såg Anna.'
                self.assertEqual(proposal_issue(source,correct,reversed_roles,source_language=lang),'roles_changed')
                self.assertIsNone(proposal_issue(source,reversed_roles,correct,source_language=lang))
                self.assertEqual(amounts(duration,lang), amounts('90 minuter','sv'))
                self.assertNotEqual(amounts(duration,lang), amounts('60 minuter','sv'))

    def test_correct_repairs_reach_both_comparisons_and_reverse_errors_never_do(self):
        for source, right, wrong in self.pairs:
            with self.subTest(source=source):
                a, b = [row(1,source,wrong)], [row(1,source,right)]
                self.assertEqual(self.decide(b,a,[1]), (b,0))
                self.assertEqual(self.decide(a,b,[1]), (b,2))

    def test_unrelated_repair_survives_but_adjacent_group_is_atomic(self):
        a,b = self.pairs[0],self.pairs[2]
        before = [row(0,a[0],a[1]),row(1,'Wait.','Vänta.'),row(2,b[0],b[2])]
        after = [dict(before[0],sv=a[2]),before[1],dict(before[2],sv=b[1])]
        self.assertEqual(self.decide(before,after,[2]),([before[0],before[1],after[2]],2))
        self.assertEqual(self.decide(before[::2],after[::2],[2]),(before[::2],0))
