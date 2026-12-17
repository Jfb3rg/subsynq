import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path[:0] = ['/app', '/ai']
import worker


def models_for(remote):
    return worker.SequentialASRModels(remote)


class RuntimeBeforeQwenTests(unittest.TestCase):
    def test_a_qwen_request_to_a_rented_server_installs_the_runtime_first(self):
        remote = MagicMock(spec=worker.RemoteCloudWhisperModel)
        order = []
        remote.ensure_runtime.side_effect = lambda: order.append('runtime')
        request = MagicMock(side_effect=lambda *args: order.append('request') or 'answer')
        with patch.object(worker, 'DEV1_EXPERIMENT', True), patch.object(worker, 'DEV1_LANGUAGE_READERS', True):
            self.assertEqual(models_for(remote).qwen(request, 1, 2), 'answer')
        self.assertEqual(order, ['runtime', 'request'])
        request.assert_called_once_with(1, 2)

    def test_the_runtime_is_asked_for_before_every_request_and_the_remote_remembers_it_has_it(self):
        remote = worker.RemoteCloudWhisperModel('https://cloud:1/t', 'cloud')
        with patch('cloud_runtime.install') as install, patch.object(worker, 'DEV1_EXPERIMENT', True), patch.object(worker, 'DEV1_LANGUAGE_READERS', True):
            models = models_for(remote)
            for _ in range(3):
                models.qwen(lambda: 'ok')
        install.assert_called_once_with('https://cloud:1/t')

    def test_a_failed_installation_stops_the_request_with_its_own_message(self):
        remote = MagicMock(spec=worker.RemoteCloudWhisperModel)
        remote.ensure_runtime.side_effect = RuntimeError('Molntjänsten avvisade överföringen: x')
        request = MagicMock()
        with patch.object(worker, 'DEV1_EXPERIMENT', True), patch.object(worker, 'DEV1_LANGUAGE_READERS', True):
            with self.assertRaisesRegex(RuntimeError, 'avvisade överföringen'):
                models_for(remote).qwen(request)
        request.assert_not_called()

    def test_a_job_on_this_machine_installs_nothing(self):
        request = MagicMock(return_value='local')
        with patch.object(worker, 'DEV1_EXPERIMENT', True), patch.object(worker, 'DEV1_LANGUAGE_READERS', True):
            self.assertEqual(models_for(None).qwen(request), 'local')

    def test_the_other_app_has_no_runtime_to_install(self):
        remote = MagicMock(spec=worker.RemoteCloudWhisperModel)
        for experiment, readers in ((False, True), (True, False), (False, False)):
            with self.subTest(experiment=experiment, readers=readers), patch.object(worker, 'DEV1_EXPERIMENT', experiment), \
                    patch.object(worker, 'DEV1_LANGUAGE_READERS', readers):
                models_for(remote).qwen(lambda: 'ok')
            remote.ensure_runtime.assert_not_called()


if __name__ == '__main__':
    unittest.main()
