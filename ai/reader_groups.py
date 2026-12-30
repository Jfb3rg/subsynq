import os


def reuse(worker, job, models, device, region):
    if os.getenv('SUBSYNQ_READER_GROUPS') != '1' or device not in ('cpu', 'nvidia-cuda'):
        return False
    context = getattr(worker, 'MODEL_JOB', None)
    if (not job.get('_owner') or getattr(context, 'job_id', None) != job.get('id')
            or getattr(context, 'attempt', None) != models.attempt
            or getattr(context, 'device', None) != device or models.remote is not None):
        models.reader_group = None
        return False
    from residual_speech import memory_ready
    reader = region['reader']
    owner = (job['id'], job['_owner'], models.attempt, device, reader['id'], reader['name'],
             reader.get('revision'), job.get('audio_stream'))
    previous, count, model = getattr(models, 'reader_group', None) or (None, 0, None)
    ok = (previous == owner and count < 4 and models.active is not None
          and model == id(models.active) and memory_ready(device, models))
    models.reader_group = (owner, count + 1, id(models.active)) if ok else (owner, 1, id(models.active))
    return ok


def _loads(order, samples):
    pending = None
    starts = 0
    for pos in range(0, len(order), 8):
        batch = [samples[i] for i in order[pos:pos+8]]
        total, longest = sum(batch), max(batch)
        if pending and longest <= pending[1] and pending[0]+total <= 60*16000:
            pending = None
        else:
            starts += 1
            pending = (total, longest) if longest <= 30*16000 else None
    return starts


def labels(missing, items, device, models):
    from residual_speech import memory_ready
    for start in range(0, len(missing), 64):
        group = missing[start:start + 64]
        if (os.getenv('SUBSYNQ_LABEL_GROUPS') == '1' and len(group) > 8
                and memory_ready(device, models)):
            samples = {i: round(items[i]['context_end']*16000)-round(items[i]['context_start']*16000)
                       for i in group}
            short = sorted(group, key=samples.get)
            packed = [i for pos in range(0, len(short), 16)
                      for i in sorted(short[pos:pos+16], key=samples.get, reverse=True)]
            if _loads(packed, samples) < _loads(group, samples):
                import cpu_performance
                cpu_performance.add('trial_labels_reordered', sum(i != j for i, j in zip(group, packed)))
                group = packed
        for pos in range(0, len(group), 8):
            yield group[pos:pos+8]


def loaded(models):
    group = getattr(models, 'reader_group', None)
    if isinstance(group, tuple) and len(group) == 3 and models.active is not None:
        models.reader_group = (group[0], group[1], id(models.active))
