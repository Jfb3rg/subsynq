"""Exercise 589 recovery against temporary 590 journals on Linux.

Run with PYTHONPATH=app:ai:tests:tools and a trusted 589 source tree as
the only argument. No user database or media path is accepted.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import subtitle_publication as pub
from subtitle_paths import subtitle_candidates
from test_580_files import Base, OLD, NEW
from test_590_files_removal import Races

STAGES = {
    'before_stage': '_stage',
    'before_swap': '_swap',
    'after_swap': '_swap',
    'after_read': '_refresh',
    'after_commit': '_settle_cleanup',
}


def recover(base, case, operation):
    # A second pass must be harmless even if recovery already finished.
    code = """
import sys, scan_state, subtitle_publication
scan_state.LIBRARY_ROOTS['movie'] = sys.argv[2]
for _ in range(2):
    getattr(subtitle_publication, sys.argv[3])(sys.argv[1])
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(base / name) for name in ('app', 'ai')),
               PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, '-c', code, str(case.db), str(case.root), operation],
                   cwd=base, env=env, check=True)


def stop_writer(case, media, language, stage):
    method = STAGES[stage]
    original = getattr(pub, method)

    def interrupted(*args, **kwargs):
        if stage == 'after_swap':
            original(*args, **kwargs)
        os._exit(71)

    child = os.fork()
    if child == 0:
        try:
            job = dict(id=42, target_outcomes={language: dict(grade='approved', phase='computed')})
            with patch.object(pub, method, interrupted):
                pub.publish(case.db, job, media, language, NEW, 1, RuntimeError)
        finally:
            os._exit(72)
    case.assertEqual(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), 71, stage)


def check_write(base, language, replace, stage):
    case = Base()
    try:
        case.setUp()
        media, sv = case.video(text=OLD if replace else None)
        target = subtitle_candidates(media, language)[0]
        if language == 'en' and replace:
            with pub.connection(case.db) as db:
                pub.remember(db, 41, media, 'manual')
            pub.publish(case.db, dict(id=41), media, language, OLD, 1, RuntimeError)
        with pub.connection(case.db) as db:
            pub.remember(db, 42, media, 'restart' if replace else 'manual', sv if replace else None)
        stop_writer(case, media, language, stage)
        recover(base, case, 'reconcile')
        with pub.connection(case.db) as db:
            states = [row[0] for row in db.execute('SELECT state FROM subtitle_outputs WHERE job_id=42')]
        swapped = stage.startswith('after')
        case.assertEqual(target.read_text() if target.exists() else None, NEW if swapped else OLD if replace else None)
        case.assertEqual(states, ['published' if swapped else 'aborted'])
    finally:
        case.doCleanups()


def check_removal(base):
    case = Races('test_a_stop_at_every_step_records_only_a_real_removal')

    def settle(path, *args, **kwargs):
        case.assertEqual(path, case.db)
        recover(base, case, 'settle_removals')

    with patch.object(pub, 'settle_removals', side_effect=settle) as call:
        result = case.run()
    if not result.wasSuccessful() or result.skipped:
        raise AssertionError((result.failures, result.errors, result.skipped))
    case.assertGreaterEqual(call.call_count, 11)
    return call.call_count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    root = parser.parse_args().base.resolve(strict=True)
    if '0.8.589' not in (root / 'app/server.py').read_text():
        parser.error('expected the 0.8.589 source tree')
    for lang in ('sv', 'en'):
        for existing in (False, True):
            for point in STAGES:
                check_write(root, lang, existing, point)
    print('writes', 4 * len(STAGES), 'removal checks', check_removal(root))
