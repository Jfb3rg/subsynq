import sqlite3
import tempfile
import unittest
import wave
import subprocess
from pathlib import Path
from unittest.mock import patch
import selected_audio as audio
import job_attempts
import track_choice
import standard_edges
import speech_inventory
from region_routing import _same_word, _pair
from language_evidence import language_agreement
from source_change import family_evidence, examine
from optional_steps import failure_code
import worker


class Audio(unittest.TestCase):
    def test_move_track_but_not_role(self):
        track = dict(index=2,language='eng',channels=6,title='Original')
        chosen = track_choice.identity(track)
        tracks = [dict(track,index=5),dict(index=2,language='swe')]
        self.assertEqual(track_choice.identify(tracks,chosen)['index'],5)
        self.assertIsNone(track_choice.identify(tracks+[dict(track,index=4)],chosen))

    def test_measured_clock_and_unknown_origin(self):
        probe=dict(audio=[dict(index=4,start_seconds=1.625)],start_seconds=1.5,video=[dict(start_seconds=1.5)])
        self.assertEqual(audio.clock(probe,4)['audio_offset_samples'],2000)
        self.assertEqual(audio.video_time(16000,2000),1.125)
        probe['start_seconds']=None
        with self.assertRaises(audio.UnknownClock):
            audio.require_clock(audio.clock(probe,4))

    def test_pcm_delayed_track_and_cut(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/'silence.wav'
            with wave.open(str(base),'wb') as f:
                f.setparams((1,2,16000,0,'NONE',''))
                f.writeframes(bytes(32000))
            media,full,clip=[Path(d)/name for name in ('mux.mkv','full.wav','cut.wav')]
            subprocess.run(['ffmpeg','-loglevel','error','-i',str(base),'-itsoffset','0.25','-i',str(base),
                            '-map','0:a','-map','1:a','-c:a','pcm_s16le',str(media)],check=True)
            subprocess.run(audio.decode_command(media,'0:1',full),check=True)
            with wave.open(str(full)) as f:
                self.assertEqual(f.getnframes(),20000)
            self.assertEqual(audio.cut(full,clip,.125,.5),(.125,.5))
            with wave.open(str(clip)) as f:
                self.assertEqual(f.getnframes(),6000)

    def test_identity_before_edits(self):
        w=dict(start=1,end=2,text='Stop')
        row=dict(source='Stop',speaker=0,asr_words=[w])
        readings=speech_inventory.first_readings([dict(rows=[row])],{'audio_stream':2},{})
        w['text']='Go'
        self.assertEqual(readings[0]['words'][0]['text'],'Stop')
        self.assertEqual(row['reading_parents'],[readings[0]['reading_id']])
        self.assertNotEqual(standard_edges._word_ids(dict(words=[w]),2),standard_edges._word_ids(dict(words=[w]),3))

    def test_values_repetition_and_speakers(self):
        a=dict(text='15',start=1,end=1.3,speaker=0)
        for text in ['-15','15%','15€','1.5']:
            self.assertFalse(_same_word(a,dict(a,text=text)))
        self.assertFalse(_same_word(a,dict(a,speaker=1)))
        self.assertTrue(_same_word(dict(a,text='1,5'),dict(a,text='1.5')))
        self.assertFalse(_pair([a],[dict(a,start=2,end=2.3)]))
        self.assertEqual(standard_edges.match_row([a],dict(asr_words=[a,a]))[0],'ambiguous')

    def test_weak_or_conflicting_third_language_never_adds_a_vote(self):
        unit=dict(start=1,end=2,whisper=dict(language='sv',probability=.97),third=dict(language='sv',probability=.2))
        witness=dict(v2_no_speech_prob=.01,v2_language='sv',v2='En ny mening.')
        with patch('language_evidence.v2_speech',return_value=True):
            self.assertIsNone(language_agreement(unit,witness,{'sv'}))
            unit['third']['probability']=.95
            self.assertEqual(language_agreement(unit,witness,{'sv'}),'sv')
            unit['native_observations']=[dict(language='fr',language_probability=.98,start=1,end=2)]
            self.assertIsNone(language_agreement(unit,witness,{'sv'}))

    def test_dispute_survives_timeout(self):
        record=dict(reader='parakeet-en-v2',qwen_reader=dict(error='timeout'))
        evidence=family_evidence(record,'Wait','Wait',{'qwen':dict(verdict='contradiction',text='Go')})
        self.assertTrue(evidence['qwen']['carried'])
        self.assertEqual(examine('Pay 40','Pay 4','en')['decision'],'keep_open')
        self.assertEqual(examine('Pay 40','Pay 4','en',families=2)['decision'],'replace')
        with self.assertRaises(worker.JobCancelled):
            failure_code(worker,worker.JobCancelled('stop'))

    def test_one_interruption_per_job_and_no_stale_owner(self):
        with sqlite3.connect(':memory:') as db:
            db.execute('create table subtitle_jobs (id integer primary key,status,progress,message,updated_at)')
            db.execute("insert into subtitle_jobs values (1,'transcribing',0,NULL,NULL)")
            first=job_attempts.claim(db,1)
            job_attempts.stop_repeated(db,'t1')
            self.assertFalse(job_attempts.owns(db,1,first))
            job_attempts.claim(db,1)
            self.assertFalse(job_attempts.owns(db,1,first))
            job_attempts.stop_repeated(db,'t2')
            self.assertEqual(db.execute('select status from subtitle_jobs').fetchone()[0],'failed')
