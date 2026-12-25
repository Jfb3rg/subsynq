import copy
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = ['/app','/ai']
import worker
from doubtful_report import quality_section
from job_performance import _timing
from speech_timing import checked_layout, pad_reading_time, written_metrics
from subtitle_layout import _penalty, layout_cues, parse_srt


LONG = 'Vi måste gå om en stund, eftersom det redan börjar bli sent och tåget går om bara fem minuter.'


def row(i,a,b,text):
    return dict(id=i, start=a, end=b, sv=text, source_language='de', speaker='A')


def lead_ins():
    return [row(3, 5., 5.14, 'Nu!'), row(4, 5.14, 5.16, 'Ja!'), row(5, 5.16, 6.76, 'Kom hit!')]


def display(rows):
    spans = [dict(start=r['start'],end=r['end']) for r in rows]
    return pad_reading_time(rows,spans,10.,readable=True)[0]


class DisplayTests(unittest.TestCase):
    def test_split_improves_both_screen_lengths_without_moving_outer_bounds(self):
        rows = display([row(4,1.,4.9,LONG),row(5,4.9,6.6,'Slut.')])
        original = copy.deepcopy(rows)
        old = layout_cues([(r['start'],r['end'],r['sv']) for r in rows])
        self.assertLess(old[0][1]-old[0][0],1.2)
        cues, limits = checked_layout(rows,duration=10.)
        self.assertEqual(len(cues),3)
        self.assertLessEqual(_penalty(LONG.split(),len(cues[0][2].split())),
                             _penalty(LONG.split(),len(old[0][2].split())))
        self.assertEqual((cues[0][0],cues[1][1],cues[2]),(1.,4.9,old[2]))
        self.assertEqual(cues[0][1],cues[1][0])
        self.assertTrue(all(b-a>=1.2 for a,b,_ in cues))
        self.assertTrue(all(len(line)<=42 for _,_,s in cues for line in s.splitlines()))
        self.assertEqual(' '.join(t for _,_,t in cues[:2]).split(),LONG.split())
        self.assertTrue(all(x['ids']==[4] and x['reason']=='layout_split' for x in limits))
        self.assertEqual(rows,original)
        self.assertEqual(checked_layout(rows,duration=10.),(cues,limits))

    def test_no_change_without_room_or_permission(self):
        for text,seconds,extra in [(LONG,2.2,{}),(LONG,3.9,dict(locked=True)),
                                   ('<i>'+LONG+'</i>',3.9,{}),(LONG,3.9,dict(reading_time_limit='no_speech_evidence'))]:
            r = dict(display([row(1,0.,seconds,text),row(2,seconds,6.,"Slut.")])[0],**extra)
            self.assertEqual(checked_layout([r],duration=10.)[0],layout_cues([(0.,seconds,text)]))
        r = dict(row(1,0.,3.9,LONG),en=LONG)
        self.assertEqual(checked_layout([r],'en',10.)[0],layout_cues([(0.,3.9,LONG)]))

    def test_separate_by_default_and_only_whole_matching_rows_can_join(self):
        rows = display(lead_ins())
        before = copy.deepcopy(rows)
        plain,limits = checked_layout(rows,duration=10.)
        self.assertEqual(len(plain),3)
        self.assertEqual([x['reason'] for x in limits],['next_cue']*2)
        self.assertEqual([x['ids'] for x in limits],[[3],[4]])
        self.assertEqual(checked_layout(rows,duration=10.,join_short=True),([(5.,6.76,'Nu! Ja! Kom hit!')],[]))
        self.assertEqual(rows,before)

    def test_no_join_for_uncertain_or_incompatible_dialogue(self):
        for attrs in [dict(speaker=None),dict(speaker='B'),dict(source_language='fr'),
                      dict(speaker='unknown'),dict(source_language='und'),dict(locked=True),
                      dict(sv='– Ja!'),dict(sv='♪ Ja!'),dict(sv='<b>Ja!</b>'),
                      dict(sv='Ja?'),dict(reading_time_limit='next_voice'),
                      dict(end=5.15),dict(start=5.13),dict(reading_time_source_end=5.15)]:
            with self.subTest(attrs=attrs):
                rows=display(lead_ins())
                rows[1].update(attrs)
                self.assertEqual(checked_layout(rows,duration=10.,join_short=True),
                                 checked_layout(rows,duration=10.))

    def test_missing_or_unknown_labels_must_not_be_treated_as_a_match(self):
        for key,value in [('speaker','unknown'),('speaker','SPEAKER_00'),('speaker',None),('source_language','und'),('speaker',' ')]:
            rows=display(lead_ins())
            for r in rows:
                r[key]=value
            self.assertEqual(len(checked_layout(rows,join_short=True)[0]),3)

    def test_no_new_overlaps_and_no_excess_text(self):
        rows=display(lead_ins())
        rows[-1]['sv']='Den här långa raden skulle inte bli läsbar på så kort tid.'
        self.assertEqual(len(checked_layout(rows,join_short=True)[0]),3)
        rows=display(lead_ins())
        rows[0]['reading_time_source_end']=5.12
        rows[0]['end']=5.15
        with self.assertRaises(ValueError):
            checked_layout(rows,join_short=True)

    def test_export_and_report_from_synthetic_database(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            db=root/'test.db'
            with sqlite3.connect(db) as conn:
                conn.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
            conn.close()
            with patch.object(worker,'DATABASE',db), patch.object(worker,'update_job'), \
                 patch.object(worker,'STANDARD_PIPELINE',True), patch.object(worker.word_check,'READABLE',True), \
                 patch.object(worker,'isolated_outputs',return_value=False):
                for flag in ('0','1'):
                    with patch.dict(os.environ,{'SUBSYNQ_JOIN_SHORT':flag}):
                        job = dict(id=1,reading_context=dict(duration=10.))
                        # Exercise the optional lead-in layout above the extreme-time gate.
                        shown=display([row(3,5.,5.24,'Nu!'),row(4,5.24,5.46,'Ja!'),row(5,5.46,7.06,'Kom hit!')])
                        out=worker.write_srt(job,root/('sample'+flag+'.mp4'),shown)
                        data=out.read_text()
                        self.assertEqual(len(parse_srt(data)),1 if flag=='1' else 3)
                        self.assertEqual(job['written_metrics'],written_metrics(data)[0])
                        self.assertEqual(job['written_metrics']['overlap'],0)
                        checks=worker.display_checks(job)
                        if flag=='0':
                            self.assertEqual([r['srt'] for r in checks],[1,2])
                            self.assertEqual([r['chars'] for r in checks],[3,3])
                            html=quality_section(dict(quality_checks=checks),'sv')
                            for label in ('240 ms','220 ms','13,6 tecken/s','SRT 2'):
                                self.assertIn(label,html)
                            self.assertNotIn('Nu!',html)
                        else:
                            self.assertEqual(checks,[])

    def test_actual_speaker_change_and_known_time_boundary(self):
        rows = display(lead_ins())
        rows[-1]['speaker'] = 'B'
        self.assertEqual(len(checked_layout(rows,join_short=True)[0]),3)
        rows[-1]['speaker'] = 'A'
        rows[-1]['reading_time_limit'] = 'next_voice'
        self.assertEqual(len(checked_layout(rows,join_short=True)[0]),3)

    def test_old_quality_report_has_durations_without_invented_rates(self):
        old={'quality_checks':[dict(kind='reading',start=1.01,end=1.03,status='next_cue')]}
        page=quality_section(old,'en')
        self.assertIn('20 ms',page)
        old['quality_checks'][0]['chars']=3
        self.assertIn('150.0 chars/s',quality_section(old,'en'))
        self.assertNotIn('chars/s',page)

    def test_total_time_excludes_retry_queue(self):
        first=dict(number=1,elapsed_ms=19000,queue_ms=7000,phases={})
        second=dict(number=2,elapsed_ms=46000,queue_ms=2000,phases={})
        self.assertIn('minst 1:05',_timing([first,second],'sv'))
        self.assertIn('at least 1:05',_timing([first,second],'en'))
        self.assertNotIn('Sammanlagd',_timing([first],'sv'))
