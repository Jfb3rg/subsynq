import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import cloud_runtime
import language_readers as catalog
import model_response as mr
from test_model_response_a06 import answer, SHA, AUDIO


class Readers(unittest.TestCase):
    def test_catalogue_route_matrix(self):
        configurations = [*catalog.READERS.items(), ('es', catalog.SPANISH_MEXICAN),
                          (None,catalog.GENERALIST)]
        for language, reader in configurations:
            for device in ('cpu','nvidia-cuda','cloud-vast'):
                with self.subTest(reader=reader['id'],language=language,device=device):
                    request = mr.request(reader['id'],'reader',device,language=language,
                                         audio_sha256=SHA,audio_bytes=len(AUDIO),start_sample=0,
                                         end_sample=1600,revision=reader.get('revision','fixture'))
                    a = answer(model=reader['name'],device='cpu' if device=='cpu' else 'cuda',
                               revision=request['revision'],language=language)
                    verdict = mr.validate(request,a)
                    self.assertEqual(verdict['status'],mr.VALID,verdict)
                    for bad in [dict(device='other'),dict(role='other'),dict(revision='changed'),
                                dict(end_sample=1599),dict(source_sha256='wrong')]:
                        self.assertFalse(mr.may_store(mr.validate(request,{**a,**bad})))
                    if language:
                        for lang in catalog.READERS:
                            allowed = catalog.reader_for(lang,reader['id'])
                            self.assertEqual(bool(allowed), reader['id']==catalog.READERS[lang]['id']
                                             or lang=='es' and reader==catalog.SPANISH_MEXICAN)
        for alias in ('NbAiLab/nb-whisper-large','nb-norwegian','whisper-nb-norwegian'):
            for lang in catalog.READERS.keys()-{'no','nn'}:
                result = mr.validate(mr.request(alias,'reader','cuda',language=lang),
                                     answer(model=alias,language=lang))
                self.assertIn('language_outside_model',result['reasons'])

    def test_memory_handler_in_packaged_runtime(self):
        source = json.loads(cloud_runtime.package()['payload'])['cloud_full_track.py']
        env = {'__name__':'isolated_cloud'}
        exec(compile(source,'cloud_full_track.py','exec'),env)
        h = Mock()
        with patch('parakeet_process.owner_memory',return_value={'sample':1}), \
             patch('parakeet_process.whisper_cuda_memory',return_value={}), \
             patch('parakeet_process.idle_cuda_memory',return_value={'sample':2}):
            env['handle'](h,'/full/memory',dict(DEVICE='cuda', full_operations=SimpleNamespace(unusable=False)))
        h.respond.assert_called_once_with(200,dict(status='ok',memory=dict(cgroup_after={'sample':1},cuda={'sample':2})))

    def test_ambiguous_idle_device_cannot_grant_headroom(self):
        from parakeet_process import idle_cuda_memory
        with patch('subprocess.run',return_value=SimpleNamespace(stdout='1,2\n3,4\n')):
            self.assertEqual(idle_cuda_memory(),{})


class OutputParity(unittest.TestCase):
    def test_same_question_warning_and_srt_after_packaged_clip_validation(self):
        import os
        import sys
        import tempfile
        from pathlib import Path
        import worker
        from translation_facts import proposal_issue
        from translation_qa import outstanding_findings
        from test_578_review import flag
        from test_model_response_a06 import wav_bytes

        text = 'Where is Amalia'
        segments = [dict(start=0., end=3., text=text)]
        source = json.loads(cloud_runtime.package()['payload'])['cloud_full_track.py']
        env = {'__name__': 'isolated_cloud'}
        exec(compile(source,'cloud_full_track.py','exec'),env)
        info = SimpleNamespace(language='en',language_probability=.98,duration=3.)
        model = SimpleNamespace(model=SimpleNamespace(device='cuda'),transcribe=lambda *a,**k:(iter(segments),info))
        service = SimpleNamespace(DEVICE='cuda',whisper_revision='fixture',serialize_segments=list)
        results = []
        with tempfile.TemporaryDirectory() as d:
            audio = Path(d)/'silence.wav'
            audio.write_bytes(wav_bytes(48000))
            for route in ('cpu','nvidia-cuda','cloud-vast'):
                if route == 'cloud-vast':
                    with patch.dict(os.environ, SUBSYNQ_CLOUD_WEIGHT_PROOF='0'), \
                         patch.dict(sys.modules,cloud_cpu_service=service,ctranslate2=SimpleNamespace(get_cuda_device_count=lambda:1)), \
                         patch.dict(env,activate_native=lambda *args:model):
                        reply = env['infer_clip'](str(audio),{},'large-v3','cuda','fixture')
                else:
                    reply = dict(model='large-v3',role='clip',status='ok',time_source='whisper',
                                 sample_rate=16000,samples=48000,device='cpu' if route=='cpu' else 'cuda',
                                 language='en',revision='fixture',generator_exhausted=True,transcribe_calls=1,segments=segments)
                req = mr.request('large-v3','clip',route,revision='fixture',language='en',sample_rate=16000,samples=48000)
                self.assertEqual(mr.validate(req,reply)['status'],mr.VALID)
                self.assertFalse(mr.may_store(mr.validate(req,dict(reply,generator_exhausted=False))))
                segment = reply['segments'][0]
                r = dict(id=1,start=segment['start'],end=segment['end'],source=segment['text'],source_language=reply['language'])
                self.assertTrue(worker.punctuation_supported(r,text+'?'))
                r.update(source=text+'?',sv='Var är Amalia?')
                issue = proposal_issue(r['source'],r['sv'],'Amalia är här.')
                self.assertTrue(issue)
                problem = flag(1,'Amalia','Amalia')
                remaining = outstanding_findings([dict(flags=[problem])],[r],'sv',[],[r])
                self.assertEqual(remaining,[problem])
                job = dict(id=580,execution_device=route,reading_context=dict(duration=4),review_findings=dict(sv=remaining))
                output = Path(d)/'out.srt'
                media = Path(d)/'input.mkv'
                media.touch()
                def publish(db, job, media, key, candidate, *args):
                    output.write_text(candidate, encoding='utf-8')
                    return output
                with patch.object(worker.MODEL_JOB,'device',route,create=True),patch.object(worker,'update_job'), \
                     patch.object(worker.publication,'publish',side_effect=publish),patch.object(worker,'_describe_written'), \
                     patch.object(worker,'note_report_error'):
                    worker.write_srt(job,media,[r])
                self.assertIn('Var är Amalia?',output.read_text())
                results.append((issue,job['review_findings'],job['export_checks'],output.read_bytes()))
        self.assertEqual(results, [results[0]]*3)
