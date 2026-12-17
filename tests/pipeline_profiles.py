"""Explicit settings for compatibility tests that exercise the earlier translation flow."""
from contextlib import ExitStack
from functools import wraps
import os
from unittest.mock import patch


def classic_pipeline(test):
    @wraps(test)
    def run(*args, **kwargs):
        import worker
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {'SUBSYNQ_PIPELINE': 'classic'}))
            stack.enter_context(patch.multiple(
                worker, STANDARD_PIPELINE=False, MODEL_NAME='gemma3:12b',
                SPECIALIST_TRANSLATION_MODEL='translategemma:12b',
                CLOUD_REVIEW_MODEL='', CANDIDATE_ENABLED=True,
                LANGUAGE_UNIT_CACHE_DIR=None, CPU_THREADS=None))
            return test(*args, **kwargs)
    return run


def separate_translator(test):
    @wraps(test)
    def run(*args, **kwargs):
        import worker
        with patch.object(worker, 'SPECIALIST_TRANSLATION_MODEL', 'translategemma:12b'):
            return test(*args, **kwargs)
    return run
