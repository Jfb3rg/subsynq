import cpu_performance
from model_pause import ModelPaused, ModelStatusUnknown

LABELS = {'whisper-large-v2': 'Whisper large-v2', 'qwen3-asr': 'Qwen3-ASR'}
REASONS = {'paused': 'pausad', 'disabled': 'avstängd', 'unknown': 'okänd modellstatus',
           'installing': 'saknas lokalt', 'unsupported': 'saknar stöd', 'load_failed': 'kunde inte laddas',
           'request_failed': 'kontrolläsningen misslyckades', 'invalid_response': 'ogiltigt svar',
           'setting_off': 'kontrollen är avstängd', 'missing': 'saknat svar',
           'device_unsupported': 'körmiljön stöds inte',
           'gpu_reader_unverified': 'läsarens GPU kunde inte verifieras',
           'gpu_witness_unverified': 'kontrolläsarens GPU kunde inte verifieras'}


class RequiredCheckFailed(RuntimeError):
    def __init__(self, checks):
        first = checks[0]
        self.model_id, self.reason = first['model'], first['reason']
        self.checks = checks
        spans = sorted({(x['start'], x['end']) for x in checks})
        times = ', '.join(f'{int(t//60):02}:{t%60:04.1f}' for t, _ in spans[:5])
        label = LABELS.get(self.model_id, self.model_id)
        super().__init__(f'Språkkontrollen saknar svar för {len(spans)} klipp vid {times}. '
                         f'{label} ({REASONS[self.reason]}). Kontrollera Modeller och jobbrapporten.')


def guard(worker, **selector):

    if getattr(getattr(worker, 'MODEL_JOB', None), 'device', None):
        worker.require_active_model(**selector)


def failure_reason(error):
    if isinstance(error, ModelPaused):
        return 'paused'
    if isinstance(error, ModelStatusUnknown):
        return getattr(error, 'reason', 'unknown')
    if isinstance(error, ValueError):
        return 'invalid_response'
    return 'request_failed'


class Checks:
    def __init__(self, info, device):
        self.info = info
        self.device = device
        self.blocked = {}
        self.affected = set()
        self.reported = set()
        info.update(requested=0, completed=0, failed=0, skipped_checks=0, cached=0, affected_clips=0, checks=[])

    def record(self, unit, model, outcome, reason=None, *, cached=False, stage='word_evidence'):
        start, end = unit['start'], unit['end']
        row = dict(start=start, end=end, model=model, device=self.device, stage=stage,
                   outcome=outcome, cached=cached, reason=reason)
        self.info['checks'].append(row)
        self.info['requested'] += 1
        self.info[outcome] += 1
        self.info['cached'] += int(cached)
        for key in ('requested', outcome):
            cpu_performance.add('evidence_' + key)
        if cached:
            cpu_performance.add('evidence_cached')
        if reason:
            if reason in REASONS and (model, reason) not in self.reported:
                cpu_performance.evidence_problem(model, reason)
                self.reported.add((model, reason))
            if (start, end) not in self.affected:
                cpu_performance.add('evidence_affected_clips')
            self.affected.add((start, end))
            self.info['affected_clips'] = len(self.affected)
        return row

    def stop_if_needed(self, units):
        # A failed optional candidate must not overrule an independently verified decision.
        pending = {(u['start'], u['end']) for u in units if u['status'] == 'unresolved'}
        failures = [r for r in self.info['checks'] if r['reason'] and (r['start'], r['end']) in pending]
        if failures:
            raise RequiredCheckFailed(failures)
