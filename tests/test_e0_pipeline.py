import contextlib
import hashlib
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import generalist_reader
from language_readers import GENERALIST, timed_rows
import e0_harness as probe
import jobs
import subtitle_publication as pub
import worker


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()


def decision(rows, cues):
    links = []
    for a, b, text in cues:
        words = tuple(w['id'] for row in rows for w in row['asr_words'] if a < w['end'] and w['start'] < b)
        links.append((round(a * 16000), round(b * 16000), words, fingerprint(text)))
    return links


class Pipeline(unittest.TestCase):
    def simulate(self, route, index):
        start = time.monotonic()
        device = probe.ROUTES[route]
        with tempfile.TemporaryDirectory() as name, contextlib.ExitStack() as stack:
            folder = Path(name)
            stack.enter_context(patch.dict(os.environ, SUBSYNQ_OUTPUT_MODE='preview'))
            stack.enter_context(patch('subtitle_paths.MEDIA_ROOTS', (folder,)))
            db = folder / 'db'
            stack.enter_context(patch.multiple(worker, DATABASE=db, CONFIG=folder, STANDARD_PIPELINE=True))
            stack.enter_context(patch.object(generalist_reader, 'capture_segment_languages', return_value=contextlib.nullcontext()))
            media = folder / ('movie.mkv', 'episode.mp4', 'extra.webm')[index]
            pcm = folder / 'pcm.wav'
            pcm.write_bytes(probe.synthetic_wav(3))
            media.write_bytes(pcm.read_bytes())
            audio = hashlib.sha256(pcm.read_bytes()).hexdigest()
            jobs.initialize_jobs(db)
            with pub.connection(db) as conn:
                conn.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)')
                conn.execute("INSERT INTO sqlite_sequence(name,seq) VALUES('subtitle_jobs',?)", (index * 27,))
            job = {'id': jobs.enqueue_job(db, str(media), media.stem), 'audio_stream': 1}
            pub.preflight(db, job, media)
            observed = []
            def decode(path, **options):
                assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == audio
                observed.append('decode')
                words = [SimpleNamespace(word=t, start=.2 + .37*i, end=.5 + .37*i, probability=.95)
                         for i,t in enumerate((' I', "'m", ' not', ' going', ' home.'))]
                return iter([SimpleNamespace(language='en', words=words, language_probability=.95)]), None
            engine = SimpleNamespace(transcribe=decode)
            def create(model, **kwargs):
                self.assertEqual(model, GENERALIST['name'])
                self.assertEqual(kwargs.get('device'), {'cpu':'cpu', 'local_nvidia':'cuda', 'cloud_gpu':None}[route])
                observed.append('load')
                return engine
            models = SimpleNamespace(create_whisper=create, active=engine)
            facade = SimpleNamespace(native_whisper=worker.native_whisper, require_active_model=lambda **k: None)
            region = dict(reader=GENERALIST, language='da', start=0., end=3., generalist=True)
            reading = generalist_reader.read(facade, job, media, models, device, region, folder/'probe.wav', pcm)
            self.assertEqual(reading['text'], "I'm not going home.")
            rows = timed_rows(reading, region)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row['source_language'], 'en')
            self.assertEqual(row['source'], "I'm not going home.")
            reading_id = fingerprint(f'{audio}:1:0:48000:{GENERALIST["id"]}')
            for i, word in enumerate(row['asr_words']):
                word['id'] = fingerprint(f'{reading_id}:{i}')
            row.update(id=1, sv='Jag går inte hem.')
            output = worker.write_srt(job, media, rows)
            with pub.connection(db) as conn:
                record = conn.execute('SELECT state,new_sha FROM subtitle_outputs WHERE job_id=?', (job['id'],)).fetchone()
                self.assertEqual(tuple(record), ('published', hashlib.sha256(output.read_bytes()).hexdigest()))
            cues = probe.parse_srt(output.read_text())
            self.assertEqual([text for _, _, text in cues], [row['sv']])
            trace = decision(rows, cues)
            self.assertEqual(len(trace[0][2]), 4)
            self.assertNotEqual(trace, decision(rows, [(cues[0][0], cues[0][1], 'Jag går hem.')]))
            self.assertEqual(observed, ['load', 'decode'])
            metrics = {'seconds_per_minute': (time.monotonic() - start)*20,
                       'maxrss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       'vram': None, 'loads': observed.count('load'), 'calls': observed.count('decode')}
            self.assertGreater(metrics['maxrss_kib'], 0)
            return trace, observed

    def test_equivalent_routes_and_changed_titles(self):
        decisions = [self.simulate(route, index) for index, route in enumerate(probe.ROUTES)]
        self.assertEqual(decisions, [decisions[0]] * 3)
