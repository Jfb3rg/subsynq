"""Model load replay for SubSynq."""
#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ai'))
import pipeline_text_replay as replay      # noqa: E402

PROTECTED = ('/config', '/models', '/media', '/movies', '/tv', '/extra', '/data')
MAXIMUM_INPUT = 64 * 1024 * 1024


def read_json(path):
    with open(path, 'rb') as handle:
        data = handle.read(MAXIMUM_INPUT + 1)
    if len(data) > MAXIMUM_INPUT:
        raise ValueError('input too large')
    return json.loads(data)


def read_lines(path):
    with open(path, 'rb') as handle:
        data = handle.read(MAXIMUM_INPUT + 1)
    if len(data) > MAXIMUM_INPUT:
        raise ValueError('input too large')
    return data.decode('utf-8', 'replace').splitlines()


def write_new(path, text):
    target = Path(path)
    resolved = target.parent.resolve() / target.name
    if any(str(resolved) == root or str(resolved).startswith(root + '/') for root in PROTECTED):
        raise ValueError('refusing a protected folder')
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
    descriptor = os.open(resolved, flags, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
        handle.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Replay text model load and release decisions (A-D). Summary only.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('cases', nargs='?', help='replay document (JSON)')
    source.add_argument('--synthetic', action='store_true', help='the synthetic cases kept in Git')
    source.add_argument('--worker-log', help='worker log with log_model_timing and text_speed_block records')
    parser.add_argument('--device', help='device of the jobs in --worker-log (cpu, cuda, amd, cloud_gpu, cloud_cpu)')
    parser.add_argument('--engine', help='de-identified engine prompt values (JSON)')
    parser.add_argument('--batch', default='auto', choices=replay.BATCHES)
    parser.add_argument('--out', help='new file for the summary; default stdout')
    arguments = parser.parse_args(argv)
    try:
        if arguments.synthetic:
            document = replay.synthetic_document()
        elif arguments.worker_log:
            if not arguments.device:
                parser.error('--worker-log needs --device')
            document = replay.cases_from_worker_log(read_lines(arguments.worker_log), device=arguments.device)
        else:
            document = read_json(arguments.cases)
        engine = read_json(arguments.engine) if arguments.engine else None
        summary = replay.replay(document, engine=engine, batch=arguments.batch)
        summary['synthetic'] = bool(arguments.synthetic)
        summary['source'] = 'synthetic' if arguments.synthetic else ('worker_log' if arguments.worker_log else 'document')
        text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
        if arguments.out:
            write_new(arguments.out, text)
        else:
            sys.stdout.write(text)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError, AttributeError) as error:
        # The error type only: an input path or content is never echoed.
        sys.stderr.write(f'model_load_replay: {type(error).__name__}\n')
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
