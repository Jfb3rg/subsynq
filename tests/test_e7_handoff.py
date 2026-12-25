import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import reader_reuse
from language_readers import PARAKEET
import load_policy
import worker
from test_svc559_model_loads import load_service


GIB = 1024**3
MEMORY = {"cuda": {"device_free_bytes": 4 * GIB, "device_total_bytes": 8 * GIB},
          "cgroup_after": {"current_bytes": 3 * GIB, "limit_bytes": 8 * GIB, "available_bytes": 4 * GIB,
                           "anon_bytes": GIB, "file_bytes": GIB, "inactive_file_bytes": 0, "oom": 0, "oom_kill": 0}}


class Handoff(unittest.TestCase):
    def test_remote_budget_must_be_fresh(self):
        proof = {"memory": MEMORY, "measured": 100.0}
        models = SimpleNamespace(remote=SimpleNamespace(runtime_state={"last_clip": proof}))
        window = reader_reuse._Window(models, "gap", 1, {}, "cuda")
        for now, expected in ((99.9, "stale"), (100, None), (105, None), (105.001, "stale")):
            with patch.object(reader_reuse, "monotonic", return_value=now):
                self.assertEqual(window.margin_reason(), expected)

    def test_parakeet_modes_and_next_use(self):
        service = load_service("e7_service", None, None)
        route = "/specialist/parakeet-en-v2"
        job = {"id": 77}
        entry = dict(model="parakeet_en_v2", event="load", owner="resident", uses=1)
        self.enterContext(patch.object(worker, "MODEL_JOB", SimpleNamespace(job_id=77, attempt=1)))
        self.enterContext(patch.object(worker, "STANDARD_PIPELINE", True))
        self.enterContext(patch.object(worker.performance, "memory", return_value={"available": 4 * GIB}))
        for device, backend in (("cpu", "cpu"), ("nvidia-cuda", "cuda"), ("cloud-gpu", "cuda")):
            data = dict(schema="subsynq.service_perf/1", service="qwen-asr", route=route, mode="resident",
                        device=backend, instance="a", seq=1, models=[entry], memory=MEMORY)
            for flag in ("1", "0"):
                for mode in ("0", "retry", "gap", "both"):
                    with self.subTest(device=device, mode=mode, perf=flag), \
                            patch.dict(os.environ, SUBSYNQ_REUSE_MODELS=mode, SUBSYNQ_QWEN_PERF=flag), \
                            patch("parakeet_process.ServiceMeter"), patch("parakeet_process.read") as read:
                        service.run_child(route, "sample.wav", None)
                        measured = "perf" in read.call_args.kwargs
                        self.assertEqual(measured, flag == "1")
                        models = worker.SequentialASRModels(None)
                        if device == "cloud-gpu":
                            models.remote = object()
                        models.qwen_pending = True
                        models.service_info = load_policy.proof(data) if measured else None
                        offered = models.keep_for_next(job, device, PARAKEET, dict(PARAKEET))
                        self.assertEqual(offered, measured and mode in ("gap", "both"))
                        if not offered:
                            continue
                        next_read = dict(data, seq=2, process_start=False, models=[dict(entry, event="reuse", uses=2)])
                        def accepted(result=next_read, reader=PARAKEET, number=1, job_id=77):
                            return load_policy.received(models.offered, result, job_id, number, reader, backend)
                        self.assertTrue(accepted())
                        for wrong in (dict(next_read, instance="b"), dict(next_read, seq=3),
                                      dict(next_read, process_start=True), dict(next_read, models=[entry])):
                            self.assertFalse(accepted(wrong))
                        self.assertFalse(accepted(number=2))
                        self.assertFalse(accepted(job_id=78))
                        for field in ("language", "revision", "name"):
                            self.assertFalse(accepted(reader=dict(PARAKEET, **{field: "changed"})))
