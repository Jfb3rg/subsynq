from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json

import speech_inventory
from word_check import GpuUnverified
from optional_steps import failure_code
import selected_audio
from speech_coverage import recount_unread
from subtitle_layout import format_srt, parse_srt
import worker


class Boundaries(unittest.TestCase):
    def test_B2_G6_clock_and_srt(self):
        for delta in (-.5, 0., .5):
            p = dict(start_seconds=1., audio=[dict(start_seconds=1.+delta,index=0)],
                     video=[dict(start_seconds=1.)])
            offset = selected_audio.require_clock(selected_audio.clock(p,0))['audio_offset_samples']
            self.assertEqual(offset, round(16000*delta))
            for ms in (199,200,201,999,1000,1001,1199,1200,1201):
                start = selected_audio.video_time(16000,offset)
                end = selected_audio.video_time(16000+16*ms,offset)
                a,b,text = parse_srt(format_srt([(start,end,'OK')]))[0]
                self.assertEqual((round(a*1000),round(b*1000), text),
                                 (1000+delta*1000,1000+delta*1000+ms,'OK'))

    def test_B6_recount_later_words_only_once(self):
        for ms in (399,400,401,584,599,600,601):
            end = 1+ms/1000
            remaining = dict(start=1,end=end,language='de')
            whole = dict(remaining,start=0)
            for lang in ('de','en'):
                summary = dict(specialist_unread=[whole])
                rows = [dict(source='OK',source_language=lang,asr_words=[dict(start=0,end=1)])]
                plan = dict(second_reading=summary)
                for _ in range(2):
                    recount_unread(plan,rows)
                    self.assertEqual(summary['specialist_unread'],
                                     [whole] if lang!='de' else [remaining] if ms>=400 else [])
                self.assertEqual(len(summary.get('found_later',[])),int(lang=='de'))

    def test_C4_simultaneous_identical_readings_remain_distinct(self):
        rows = [dict(source='Yes',start=1,end=2) for _ in range(2)]
        def keys(rev):
            data = speech_inventory.first_readings([dict(reader=dict(revision=rev),rows=rows)],{},{})
            return [r['reading_id'] for r in data]
        a = keys('one')
        self.assertEqual(len(set(a)),2)
        self.assertEqual(keys('one'),a)
        self.assertTrue(set(keys('two')).isdisjoint(a))

    def test_F6_same_row_two_targets_and_bad_metadata(self):
        with tempfile.TemporaryDirectory() as d, patch.object(worker,'QUALITY_REPORTS',Path(d)):
            job = {'id':9}
            for target, suffix in [('sv',''),('en','-en')]:
                reason = 'The missing detail for '+target
                report = dict(target_key=target,reviews=[dict(flags=[dict(id=4,reason=reason)])])
                dest = Path(d)/('job-9'+suffix+'.json')
                dest.write_text(json.dumps(report))
                self.assertEqual(worker.refused_reasons(job,target),{4:reason})
            self.assertEqual(worker.refused_reasons(job),{4:'The missing detail for sv'})
            for wrong in [dict(report,target_key='sv'),dict(reviews=7),None]:
                dest.write_text(json.dumps(wrong))
                self.assertEqual(worker.refused_reasons(job,'en'),{})

    def test_H5_optional_failure_isolated_except_cancel_and_missing_release(self):
        for error,code in [(TimeoutError,'model_timeout'),(MemoryError,'model_memory'),
                           (FileNotFoundError,'missing_clip'),(RuntimeError,'model_error')]:
            self.assertEqual(failure_code(worker,error('private')),code)
        for error in (worker.JobCancelled,GpuUnverified):
            with self.assertRaises(error):
                failure_code(worker,error('stop'))
