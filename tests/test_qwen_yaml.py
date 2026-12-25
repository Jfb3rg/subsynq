"""Verify the VoxLingua runtime contract without loading models."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = ['/app', '/ai', str(ROOT/'ai')]
import cloud_preflight
import cloud_runtime
import qwen_languages as languages

LOCK = 'requirements-ruamel-clib.txt'


class QwenYamlTests(unittest.TestCase):
    def test_builds_check_dependencies_and_c_parser_after_last_install(self):
        if not (ROOT/'Dockerfile.qwen3-asr').exists():
            self.skipTest('source tree not mounted')
        for name in ('Dockerfile.qwen3-asr', 'Dockerfile.qwen3-asr-cuda'):
            text = (ROOT/name).read_text()
            with self.subTest(name=name):
                self.assertIn('COPY ai/'+LOCK+' /tmp/'+LOCK, text)
                last = text[text.rindex('pip install'):]
                self.assertIn('--no-deps --only-binary=:all: --require-hashes -r /tmp/'+LOCK, last)
                self.assertLess(last.index('pip check'), last.index('_ruamel_yaml.CParser'))

    def test_cloud_package_supplies_lock_and_gateway_accepts_it(self):
        package = cloud_runtime.package()
        lock = json.loads(package['payload'])[LOCK]
        self.assertEqual(lock, Path(languages.__file__).with_name(LOCK).read_text())
        # The gateway authenticates the whole manifest. Exercise its actual
        # installer instead of searching for a duplicate filename in the hook.
        namespace = {}
        exec(package['gateway_hook'], namespace)
        handler = type('Handler', (), {'do_POST': Mock(), 'do_GET': Mock()})
        request = Mock()
        request.route.return_value = '/runtime'
        request.read_body.return_value = package['payload']
        with tempfile.TemporaryDirectory() as root, patch.dict(
                'os.environ', SUBSYNQ_CLOUD_RUNTIME_SHA256=package['sha256']):
            namespace['install_runtime_gateway']({'Handler': handler}, root)
            handler.do_POST(request)
            request.respond.assert_called_once_with(200, {'status': 'ok', 'runtime_sha256': package['sha256']})
            self.assertEqual((Path(root)/LOCK).read_text(), lock)
        self.assertIn('ruamel.yaml.clib==0.2.15', lock)
        self.assertIn('python_version < "3.13"', lock)
        self.assertEqual(lock.count('--hash=sha256:'), 4)

    def test_prepared_cloud_checks_qwen_interpreter(self):
        with patch.object(cloud_preflight.subprocess, 'run') as run:
            cloud_preflight.check_qwen_yaml()
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:2], ['/opt/qwen/bin/python', '-c'])
        self.assertIn('_ruamel_yaml.CParser', cmd[2])
        self.assertTrue(run.call_args.kwargs['check'])
        self.assertTrue(run.call_args.kwargs['env']['LD_LIBRARY_PATH'].startswith('/opt/qwen/lib:'))

    @patch.object(languages, 'NEEDS_YAML_CLIB', True)
    def test_local_never_installs_a_missing_extension(self):
        run = Mock()
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules, {'_ruamel_yaml': None}):
            with self.assertRaisesRegex(RuntimeError, 'ruamel.yaml.clib'):
                languages.voxlingua_ready(Path(root), run)
        run.assert_not_called()

    @patch.object(languages, 'NEEDS_YAML_CLIB', False)
    def test_platform_without_dependency_skips_install(self):
        run = Mock()
        with patch.dict(sys.modules, {'_ruamel_yaml': None}):
            languages.ensure_yaml_clib('/missing', run)
        run.assert_not_called()

    @patch.object(languages, 'NEEDS_YAML_CLIB', True)
    def test_extension_is_loaded_only_after_provisioning_yaml(self):
        def provision(*args):
            sys.modules['_ruamel_yaml'] = Mock()

        with patch.dict(sys.modules, {'_ruamel_yaml': None}), patch.object(
                languages, 'ensure_speechbrain', side_effect=provision):
            languages.voxlingua_ready('/absent', Mock())

    @patch.object(languages, 'NEEDS_YAML_CLIB', True)
    def test_cloud_installs_only_if_missing_and_reuses_target_in_fresh_process(self):
        run = Mock()
        with tempfile.TemporaryDirectory() as root, patch.object(sys, 'path', sys.path.copy()):
            target = Path(root)/'clib'
            local = Path(root)/'absent'
            with patch.object(languages, 'YAML_TARGET', target), patch.object(
                    languages.importlib.util, 'find_spec', side_effect=[None, Mock()]):
                languages.ensure_yaml_clib(local, run)
                self.assertEqual(sys.path.pop(0), str(target))
                target.mkdir()
                languages.ensure_yaml_clib(local, run)
                self.assertEqual(sys.path[0], str(target))
        run.assert_called_once()
        cmd = run.call_args.args[0]
        self.assertIn('--require-hashes', cmd)
        self.assertIn('--only-binary=:all:', cmd)
        self.assertIn('--no-deps', cmd)
        self.assertEqual(cmd[-4:], ['--target', str(target), '-r', str(Path(languages.__file__).with_name(LOCK))])
        self.assertTrue(run.call_args.kwargs['check'])
