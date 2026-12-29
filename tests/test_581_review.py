from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import sqlite3
from contextlib import closing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import doubtful_report
import review_recovery
import worker as w
from repair_comparison import keep_whole_groups, _packet
from reviewed_layout import remember, signature


def dialogue(n, key='sv'):
    return [dict(id=i, start=i*3., end=i*3.+2., source=f'We leave at gate {i}.',
                 **{key:f'Vi går vid port {i}.'}) for i in range(n)]


class Review(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name,value in [('STANDARD_PIPELINE',True),('QUALITY_REPORTS',self.folder),('FOCUSED_REVIEW',True)]:
            self.enterContext(patch.object(w,name,value))
        for name in ('check_cancelled','save_doubtful_report','update_job','_describe_written','note_report_error'):
            self.enterContext(patch.object(w,name))
        self.real_publish = w.publication.publish
        self.pub = self.enterContext(patch.object(w.publication,'publish'))
        self.media = self.folder/'video.mkv'
        self.media.touch()

    def review(self,n,bad=(),key='sv',mode='once',notes=False,fail=None):
        rows = dialogue(n,key)
        if key=='en':
            for r in rows:
                r['source'], r[key] = r[key], r['source']
        def respond(q):
            ids = q['format']['properties']['comparisons']['items']['properties']['id']['enum']
            if notes:
                self.assertIn('På väg hem.',q['prompt'])
                self.assertNotIn('Oklar källtext',q['prompt'])
            if fail:
                return fail(ids)
            answer = dict(flags=[], comparisons=[dict(id=i,source_meaning=rows[i]['source'],
                target_meaning=rows[i]['source'],meaning_preserved=True,scope_preserved=True) for i in ids])
            return dict(done_reason='stop',response='{}' if set(ids).intersection(bad) else json.dumps(answer))
        job = dict(id=-7,reading_context=dict(duration=n*3+5))
        if notes:
            rows[0][key]='(Oklar källtext.)'
        with patch.object(w,'call_ollama',side_effect=respond) as ask, patch.object(w,'translate',return_value=[{key:'På väg hem.'}]) as retry:
            w.review_light(job,rows,mode,target_key=key,target_language='Swedish' if key=='sv' else 'English')
            self.assertEqual(retry.call_count,int(notes))
        return rows, job, ask.call_count

    def test_isolated_invalid_row_and_actual_export(self):
        rows,job,calls=self.review(600,{5})
        c=job['review_counts']['sv']
        self.assertEqual((c['reviewed'],c['missing'],c['remaining']),(599,1,0))
        self.assertLessEqual(c['extra_requests'],13)
        self.assertLessEqual(calls,74)
        w.write_srt(job,self.media,rows)
        self.assertEqual(self.pub.call_count,1)
        self.assertEqual(job['review_gaps']['sv'][0]['cues'],[6])
        for lang,text in [('sv','599 av 600'),('en','599 of 600')]:
            page = doubtful_report.review_section(job,lang)
            for part in (text,'SRT 6','15.00','17.00'):
                self.assertIn(part,page)

    def test_serialized_export_and_receipts_on_both_targets(self):
        from subtitle_layout import parse_srt
        database=self.folder/'qa.sqlite'
        with closing(sqlite3.connect(database)) as db:
            db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)')
            db.commit()
        self.pub.side_effect=self.real_publish
        with patch.object(w,'DATABASE',database),patch.object(w,'isolated_outputs',return_value=False):
            for target in ('sv','en'):
                rows,job,_=self.review(600,{5},target)
                path=w.write_srt(job,self.media,rows,target_key=target)
                cues=parse_srt(path.read_text())
                self.assertEqual(len(cues),600)
                self.assertEqual(cues[5][2],rows[5][target])
                with closing(sqlite3.connect(database)) as db:
                    receipt=db.execute("""SELECT r.sha,r.quality,o.reviewed,o.planned
                        FROM subtitle_results r JOIN subtitle_outputs o USING(job_id,language,attempt)
                        WHERE language=?""",(target,)).fetchone()
                self.assertEqual(receipt[0],sha256(path.read_bytes()).hexdigest())
                self.assertEqual(json.loads(receipt[1])['review'],job['review_counts'][target])
                self.assertEqual(receipt[2:],(599,600))

    def test_boundaries_targets_clean_first_last_overlap_and_two_faults(self):
        for n,bad in [(1,{0}),(12,{0,8}),(18,{11}),(19,{18}),(32,{10}),(60,{5,45}),(61,set()),(1200,{1199})]:
            for key in ('sv','en'):
                with self.subTest(n=n,key=key):
                    rows,job,_=self.review(n,bad,key)
                    c=job['review_counts'][key]
                    if n == 12:
                        # Two faults in one root can exhaust its allowance.
                        self.assertEqual((c['reviewed'], c['missing'], c['extra_requests']), (8,4,13))
                        self.assertTrue(bad <= {e['id'] for e in job['review_gaps'][key]})
                        continue
                    self.assertEqual(c['reviewed'],n-len(bad))
                    self.assertEqual({e['id'] for e in job['review_gaps'][key]},bad)
                    self.assertLessEqual(c['extra_requests'],26 if bad else 0)

    def test_parallel_shared_recovery(self):
        with patch.object(w,'parallel_workers',return_value=3):
            _,job,_=self.review(60,{21})
        self.assertEqual(job['review_counts']['sv']['reviewed'],59)
        self.assertLessEqual(job['review_counts']['sv']['extra_requests'],26)

    def test_transport_failure_has_one_retry_and_no_verdict(self):
        def down(ids):
            raise w.ReviewTransportError()
        _,job,calls=self.review(12,fail=down)
        self.assertEqual(calls,2)
        self.assertEqual(job['review_counts']['sv']['missing_reasons'],{'transport':12})
        self.assertEqual(job['review_counts']['sv']['remaining'],0)

    def test_http_transport_through_export(self):
        from urllib.error import URLError
        from threading import local
        for error, switch in ((TimeoutError(),False),(URLError(TimeoutError()),False),
                              (ConnectionResetError(),False),(ConnectionResetError(),True),
                              (TimeoutError(),True)):
            timeout = not isinstance(error,ConnectionResetError)
            n = 60 if timeout else 12
            state = local()
            state.device, state.job_id = 'cpu', -7
            if switch:
                state.active_model = 'old-model'
            rows = dialogue(n)
            job = dict(id=-7,reading_context=dict(duration=n*3+5))
            with self.subTest(error=error,switch=switch), patch.object(w,'MODEL_JOB',state), \
                    patch.object(w,'require_text_model'), patch.object(w,'cloud_base_url',return_value=None), \
                    patch.object(w,'parallel_workers',return_value=1), patch.object(w,'block_release_due',return_value=False), \
                    patch.object(w.urllib.request,'urlopen',side_effect=error) as send:
                self.pub.reset_mock()
                w.review_light(job,rows,'once')
                # 586: a lost question is never repeated. The unload before a switch may be: the question had not left.
                self.assertEqual(send.call_count,2 if switch and not timeout else 1)
                if switch:
                    self.assertTrue(all(json.loads(call.args[0].data)['keep_alive']==0 for call in send.call_args_list))
                    self.assertEqual(state.active_model,'old-model')
                counts=job['review_counts']['sv']
                self.assertEqual(counts['missing_reasons'],{'transport':n})
                self.assertEqual((counts['reviewed'],counts['remaining']),(0,0))
                w.write_srt(job,self.media,rows)
                self.pub.assert_called_once()

    def test_optional_timeout_scope_does_not_cover_mandatory_checks(self):
        from threading import local
        state = local()
        state.device = 'cpu'
        request = dict(model='test', truncate=False)
        with patch.object(w,'MODEL_JOB',state), patch.object(w,'require_text_model'), \
                patch.object(w,'cloud_base_url',return_value=None), \
                patch.object(w.urllib.request,'urlopen',side_effect=TimeoutError()):
            with self.assertRaises(w.ReviewTimeout), w.optional_review_transport(review_recovery.Recovery()):
                w._send_ollama(request)
            with self.assertRaises(RuntimeError) as raised, w.validated_review_cache(request):
                w._send_ollama(request)
            self.assertNotIsInstance(raised.exception,w.ReviewTransportError)

    def test_unacknowledged_safety_release_ends_optional_review(self):
        from threading import local
        state = local()
        state.device = 'cpu'
        state.used = True
        recovery = review_recovery.Recovery()
        with patch.object(w,'MODEL_JOB',state), patch.object(w,'require_text_model'), \
                patch.object(w,'cloud_base_url',return_value=None), patch.object(w,'parallel_workers',return_value=1), \
                patch.object(w,'block_release_due',return_value=True), \
                patch.object(w.urllib.request,'urlopen',side_effect=ConnectionResetError()) as send:
            w.assess_translation_quality(dialogue(60), audit=[], whole_file=True, recovery=recovery)
            self.assertEqual(send.call_count,2)
            self.assertEqual(json.loads(send.call_args.args[0].data)['keep_alive'],0)
            self.assertTrue(state.used)
            self.assertTrue(recovery.transport_stopped.is_set())
            self.assertEqual(len(recovery.summary()['missing']),60)

    def test_stopped_transport_preserves_earlier_flag_without_any_repair(self):
        from threading import local
        from test_575_review import flag, comparison, ROWS
        for release in (False,True):
            rows=dialogue(36)
            rows[3].update(source=ROWS[1]['source'],sv=ROWS[1]['sv'])
            job=dict(id=-7,reading_context=dict(duration=115))
            state=local()
            state.device='cpu'
            state.used=True
            def answer(request):
                if request.get('keep_alive')==0:
                    raise w.ReviewTransportError()
                ids=request['format']['properties']['comparisons']['items']['properties']['id']['enum']
                if 3 not in ids:
                    raise w.ReviewTimeout()
                return dict(response=json.dumps(dict(flags=[flag(3)],comparisons=[comparison(i,i!=3) for i in ids])))
            with self.subTest(release=release), patch.object(w,'MODEL_JOB',state), \
                    patch.object(w,'parallel_workers',return_value=1), patch.object(w,'block_release_due',return_value=release), \
                    patch.object(w,'call_ollama',side_effect=answer) as send, patch.object(w,'checked_translation_repair') as repair:
                self.pub.reset_mock()
                repair.side_effect=AssertionError('unexpected repair')
                w.review_light(job,rows,'once')
                repair.assert_not_called()
                self.assertEqual(send.call_count,2)
                self.assertEqual(job['review_counts']['sv']['remaining'],1)
                self.assertGreater(job['review_counts']['sv']['missing'],0)
                self.assertEqual(rows[3]['sv'],ROWS[1]['sv'])
                w.write_srt(job,self.media,rows)
                self.pub.assert_called_once()

    def test_failed_unload_is_not_a_context_split(self):
        from threading import local
        state=local()
        state.device,state.job_id,state.active_model='cpu',-7,'old-model'
        job=dict(id=-7)
        with patch.object(w,'MODEL_JOB',state), patch.object(w,'require_text_model'), \
                patch.object(w,'cloud_base_url',return_value=None), patch.object(w.urllib.request,'urlopen') as send:
            send.return_value.__enter__.return_value.read.return_value=b'{"done":false,"done_reason":"unload"}'
            w.review_light(job,dialogue(12),'once')
            self.assertEqual(send.call_count,2)
            self.assertEqual(state.active_model,'old-model')
            self.assertEqual(job['review_counts']['sv']['missing_reasons'],{'transport':12})

    def test_all_invalid_and_duplicate_keys_never_approve(self):
        _,job,_=self.review(60,fail=lambda ids:dict(response='{"flags":[],"flags":[]}'))
        c=job['review_counts']['sv']
        self.assertEqual((c['reviewed'],c['missing'],c['extra_requests']),(0,60,26))
        self.assertEqual(c['remaining'],0)

    def test_comment_fixed_before_once_or_off_and_never_during_export(self):
        for mode in ('once','off'):
            rows,job,calls=self.review(3,mode=mode,notes=True)
            self.assertEqual(calls,int(mode=='once'))
            if mode=='off':
                self.assertNotIn('utan kontroll',doubtful_report.review_section(job,'sv'))
            rows[0]['sv']+=' (Oklar källtext.)'
            with patch.object(w,'translate') as translate, self.assertRaises(w.ExportQualityError):
                w.write_srt(job,self.media,rows)
            translate.assert_not_called()
            self.pub.assert_not_called()

    def test_rollback_once_on_final_contradiction_only_for_bound_version(self):
        for stale in (True,False):
            old = dialogue(3)
            src='It costs 15 euros.'
            old[0].update(source=src,source_language='en',sv='Det kostar 15 euro.',asr_source_sha256=sha256(src.encode()).hexdigest())
            new = [dict(old[0],sv='Det kostar 50 euro.'),dict(old[1]),dict(old[2])]
            job = dict(id=1,reading_context=dict(duration=12))
            w.record_review(job,dict(review_mode='once',reviews=[dict(reviewed_rows=old,
                flags=[dict(id=0,category='meaning',source_quote=src,target_quote=old[0]['sv'],reason='Review wording.')])]),old,new,'sv')
            new[2]['start']+=.04
            if stale:
                new[0]['speaker_id']=0
                with self.assertRaises(w.ExportQualityError):
                    w.write_srt(job,self.media,new)
                self.pub.assert_not_called()
            else:
                w.write_srt(job,self.media,new)
                self.assertEqual(self.pub.call_count,1)
                self.assertIn('15 euro',self.pub.call_args.args[4])
                self.assertEqual(job['review_counts']['sv']['restored'],1)
                self.assertEqual(job['review_counts']['sv']['remaining'],1)
                self.assertEqual(job['file_outcomes']['sv'],'remarks')


class Evidence(unittest.TestCase):
    def test_shared_budget_across_workers_restarts_and_different_targets(self):
        with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(4) as pool:
            db=Path(d)/'db'
            def charge(i):
                return review_recovery.charge(db,20,'sv',str(i%2))
            self.assertEqual(sum(pool.map(charge,range(40))),26)
            self.assertFalse(review_recovery.charge(db,20,'sv','other'))
            self.assertTrue(review_recovery.charge(db,20,'en','other'))

    def test_four_turns_or_one_utterance_and_frozen_context(self):
        for linked in (False,True):
            old=[dict(r,speaker_id=i%2,speaker_verified=True) for i,r in enumerate(dialogue(4))]
            if linked:
                for r in old:r['source']='When we leave'
            new=[dict(r,sv='Vi åker hem.') for r in old]
            result=keep_whole_groups(old,new,[old[0],*new[1:]],'sv')
            self.assertEqual(result,old if linked else [old[0],*new[1:]])
            packet=_packet(old,new,[0,1,2,3],'sv',False)
            self.assertEqual(packet['rows'][0]['context_b'][0]['sv'],(new if linked else old)[1]['sv'])

    def test_middle_invalidates_both_neighbors_and_late_split(self):
        old=dialogue(3)
        for change in (dict(sv='Vi ses.'),dict(audio_version=5),dict(speaker_id=0),dict(translation_source_language='nn')):
            new=[old[0],dict(old[1],**change),old[2]]
            payload=dict(review_mode='once',reviews=[dict(reviewed_rows=old)])
            job={}
            w.record_review(job,payload,old,new,'sv')
            remember(job,payload,new,'sv')
            c=job['review_counts']['sv']
            self.assertEqual((c['changed'],c['stale_context'],c['current']),(1,2,0))
            self.assertFalse(job['_reviewed_578']['sv'])
        self.assertEqual(signature(old[0],'sv'),signature(dict(old[0],reading_time_source_end=2.,end=2.3),'sv'))

    def test_move_across_unchanged_reply_cannot_be_half_adopted(self):
        old=dialogue(3)
        new=[dict(old[0],sv='Vi går.'), old[1], dict(old[2],sv='Vi går vid port 0.')]
        self.assertEqual(keep_whole_groups(old,new,[old[0],old[1],new[2]],'sv'),old)

    def test_parent_debit_is_shared_and_deduplicated(self):
        from comparison_budget import source_ids
        a,b = dict(id=1,reading_parents=['same']),dict(id=2,reading_parents=['same','same',3])
        self.assertEqual(len(source_ids([a]) & source_ids([b])),1)
        self.assertEqual(len(source_ids([a,b])),4)

    def test_real_retry_queue_at_every_single_fault_position(self):
        for size in [*range(1,101),600,1200]:
            blocks=[]
            for i in range(0,size,10):
                blocks.append(tuple(range(i,min(size,i+12))))
                if i+12>=size:break
            if 18<=size<=60 and len(blocks[-1])!=9:
                blocks.append(tuple(range(size-9,size)))
            for bad in range(size):
                rec=review_recovery.Recovery()
                for ids in blocks:
                    if bad in ids:
                        rec.failed([{'id':i} for i in ids],{},'err','FORMAT')
                    else:
                        rec.accepted(ids)
                for sample,group in rec.next_block():
                    ids=[r['id'] for r in sample]
                    if not rec.permit(sample,group,[ids,group['retry']]):continue
                    if bad in ids:rec.failed(sample,group,'err','FORMAT')
                    else:rec.accepted(ids)
                self.assertEqual((len(rec.checked),rec.isolated),(size-1,{bad}),(size,bad))
                self.assertLessEqual(sum(rec.used.values()),26)
