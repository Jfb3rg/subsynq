import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import worker as w
from doubtful_report import review_section
from speech_timing import checked_layout, export_check
from subtitle_layout import format_srt


def row(i,a,b,who=None):
    return dict(id=i, start=a/1000, end=b/1000, speaker_id=who, source_language='fr',
                source='Oui.', sv='Ja!', en='Yes!',
                asr_words=[dict(start=a/1000,end=b/1000,text='Oui')])


def probe(rows,key='sv'):
    owners=[]
    cues,_=checked_layout(rows,key,ownership=owners,rescue=True)
    return export_check(format_srt(cues),rows,key,owners,None), owners


class Export(unittest.TestCase):
    def test_only_verified_overlap_and_matching_payload(self):
        rows = [row(0,0,2000),row(1,1900,4000)]
        owners = []
        cues, limits = checked_layout(rows,'sv',ownership=owners,rescue=True)
        payload = format_srt(cues)
        def verify(text, allowed):
            return export_check(text,rows,'sv',owners,4,cues=cues,limits=allowed)
        with self.assertRaises(ValueError):  # overlapping serial cues also fail staging
            verify(payload, limits)
        with self.assertRaises(ValueError):
            verify(payload,[])
        with self.assertRaises(ValueError):
            verify('9'+payload[1:],limits)
        with self.assertRaises(ValueError):
            export_check(payload,rows,'sv',owners,3.8,cues=cues,limits=limits)

    def test_unsupported_words_cannot_be_hidden_by_merge(self):
        from reader_timing import display_evidence
        r = row(0,0,180,0)
        r['source']='Oui encore ici'
        r['asr_words']=[dict(text=t,start=i*.06,end=(i+1)*.06) for i,t in enumerate(r['source'].split())]
        self.assertTrue(probe(display_evidence([r]))[0]['blocked'])
        alternate = dict(r,words=[dict(word=w['text'],start=w['start'],end=w['end']) for w in r['asr_words']])
        alternate.pop('asr_words')
        self.assertTrue(probe(display_evidence([alternate]))[0]['blocked'])
        self.assertTrue(probe(display_evidence([dict(r,asr_words=[None])]))[0]['blocked'])
        r.pop('asr_words')
        self.assertTrue(probe([r,row(1,180,1300,0)])[0]['blocked'])

    def test_no_asr_retry_after_export_failure(self):
        with patch.object(w,'work',side_effect=w.ExportQualityError('bad layout')) as work, \
             patch.object(w,'LANGUAGE_READERS',False):
            with self.assertRaises(w.ExportQualityError):
                w.work_with_swedish_safety_net({'swedish_reader':{'chosen':True}},None,None,None)
            work.assert_called_once()

    def test_invalid_times_and_missing_words(self):
        for ms in (0,-1):
            with self.assertRaises(ValueError):
                probe([row(0,0,ms)])
        for ms in (1,20,80,180,199,200,201,1199,1200,1201):
            for who in (0,None):
                r = row(0,0,ms,who)
                result,_ = probe([r])
                self.assertFalse(result['blocked'])
                self.assertEqual(result['extreme'],int(ms<200))
                self.assertEqual(result['minimum_ms'],max(0,1200-ms))
                r['source']='Oui encore.'
                self.assertEqual(probe([r])[0]['blocked'],int(ms<200))
        r = row(5,0,199)
        r['end']=.19951
        r.pop('asr_words')
        self.assertFalse(probe([r])[0]['extreme'])

    def test_same_rule_all_targets_and_no_borrowing(self):
        for key in ('en','sv'):
            for gap in (79,80,81):
                rows=[row(3,0,180),row(4,180+gap,360+gap)]
                result, owners = probe(rows,key)
                self.assertEqual(result['blocked'],int(gap<=80))
                self.assertEqual(owners,[(3,),(4,)])
            rows = [row(3,0,180,0),row(4,180,1380,0)]
            old=copy.deepcopy(rows)
            result,owners=probe(rows,key)
            self.assertEqual((result['extreme'],owners),(0,[(3,4)]))
            self.assertEqual(rows,old)
            for change in (dict(speaker_id=1),dict(speaker_id=None),dict(track=9),
                           dict(source_language='it'),dict(seam_unmatched=True),
                           dict(protected=True),dict(source_cut_off=True)):
                changed = [rows[0],{**rows[1],**change}]
                self.assertEqual(len(probe(changed,key)[1]),2)

    def test_long_media_and_bounded_summary(self):
        rows=[row(i,2000*i,2000*i+(180 if i==562 else 1500)) for i in range(1800)]
        result,_=probe(rows)
        self.assertEqual((result['extreme'],result['blocked']),(1,0))
        result,_=probe([row(i,i*230,i*230+180) for i in range(71)])
        self.assertEqual((result['rejected'],len(result['events']),result['omitted']),(71,64,7))
        self.assertNotIn('Oui',json.dumps(result))
        self.assertIn('Export stoppad',review_section({'export_checks':{'sv':result}},'sv'))

    def test_previous_file_and_evidence_survive(self):
        rows=[]
        a=133040
        for i,ms in enumerate((600,460,320,240,420,280,180,20,80)):
            rows.append(row(i,a,a+ms))
            a+=ms
        self.assertEqual(a,135640)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            media=root/'video.mkv'
            media.touch()
            with patch.object(w,'DOUBTFUL_REPORTS',root),patch('subtitle_paths.MEDIA_ROOTS',(root,)), \
                 patch.object(w.publication,'publish') as publish,patch.object(w,'update_job'):
                output=w.subtitle_candidates(media,'sv')[0]
                output.write_bytes(b'old subtitle')
                for bad in (rows,[row(1,0,140),row(2,140,160),row(3,160,1760)],
                            [dict(row(3,100,1010),sv='')], [row(0,0,2000),row(1,1999,2100)]):
                    job={'id':1}
                    with self.assertRaises(w.TranslationQualityError):
                        w.write_srt(job,media,bad)
                    report=json.loads((root/'job-1.json').read_text())
                    self.assertTrue(report['export_checks']['sv']['blocked'])
                    self.assertFalse(report['reading_summary'])
                    self.assertEqual(output.read_bytes(),b'old subtitle')
                with self.assertRaises(w.ExportQualityError):
                    w.write_srt(job,media,rows,target_key='en')
                self.assertEqual(output.read_bytes(),b'old subtitle')
                publish.assert_not_called()
