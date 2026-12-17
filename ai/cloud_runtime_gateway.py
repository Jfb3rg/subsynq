def install_runtime_gateway(namespace, root=None):
    import hashlib
    import json
    import os
    from pathlib import Path
    handler = namespace['Handler']
    original = handler.do_POST
    original_get = handler.do_GET
    expected = os.environ['SUBSYNQ_CLOUD_RUNTIME_SHA256']
    root = Path('/root') if root is None else Path(root)
    names = {'cloud_full_track.py', 'resident_asr.py', 'parakeet_process.py', 'full_track_whisper.py', 'cloud_children.py', 'cloud_readers.json', 'forced_alignment.py', 'ctc_specialists.py', 'ctc_model_files.json', 'sensevoice.py', 'sensevoice_files.json', 'qwen_languages.py', 'requirements-ruamel-clib.txt', 'cloud_mrx.py', 'mrx_audio.py'}

    def post(self):
        path = self.route()
        if path is None:
            return
        if path == '/runtime':
            try:
                body = self.read_body(256*1024)
                if hashlib.sha256(body).hexdigest() != expected:
                    raise ValueError('Molnruntimens versionshash stämmer inte.')
                files = json.loads(body)
                if set(files) != names or not all(isinstance(value, str) for value in files.values()):
                    raise ValueError('Ogiltigt runtimepaket.')
                for name, source in files.items():
                    if name.endswith('.py'):
                        compile(source, name, 'exec')
                    target = root/name
                    partial = target.with_suffix('.tmp')
                    partial.write_text(source, encoding='utf-8')
                    os.replace(partial, target)
                (root/'subsynq-runtime.sha256').write_text(expected, encoding='ascii')
                self.respond(200, {'status':'ok', 'runtime_sha256':expected})
            except (ValueError, OSError, SyntaxError) as error:
                self.respond(400, {'status':'error', 'error':str(error)[:300]})
        elif path.startswith('/full/'):
            marker = root/'subsynq-runtime.sha256'
            if not marker.is_file() or marker.read_text() != expected:
                self.respond(503, {'status':'error', 'error':'Helfilsruntimen är inte installerad.'})
                return
            import cloud_full_track
            cloud_full_track.handle(self, path, namespace)
        else:
            original(self)

    def get(self):
        path = self.route()
        if path is None:return
        if path == '/runtime':
            self.respond(200, {'status':'ok','runtime_sha256':expected})
        else:original_get(self)

    handler.do_GET = get
    handler.do_POST = post
