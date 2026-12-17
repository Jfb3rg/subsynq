from contextlib import contextmanager
from dataclasses import fields
import math
import re
from types import SimpleNamespace

DECODER_PROFILE = 'repeated-unalignable-history-v1'
FULL_TRACK_OPTIONS = dict(language=None, multilingual=True, vad_filter=False,
                          condition_on_previous_text=True, word_timestamps=True)


def language_interval(segment, total):
    values=(segment.start,segment.end)
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):
        return None
    start,end=max(0.,float(segment.start)),min(total,float(segment.end))
    if start>=end:return None
    probability=segment.language_probability
    if (isinstance(probability,bool) or not isinstance(probability,(int,float))
            or not math.isfinite(probability) or not 0<=probability<=1):probability=None
    return {'start':start,'end':end,'language':segment.language,
            'language_probability':probability}


def unalignable_words(words):
    groups = []
    for word in words or []:
        if not groups or str(word.word)[:1].isspace():
            groups.append([])
        groups[-1].append(word)
    for group in groups:
        if not any(c.isalnum() for w in group for c in str(w.word)):
            continue
        if any(not math.isfinite(w.start) or not math.isfinite(w.end) or w.end < w.start for w in group):
            return True
        if max(w.end for w in group) <= min(w.start for w in group):
            return True
    return False


@contextmanager
def aligned_prompt_history(model):
    original_prompt, original_generate = model.get_prompt, model.generate_segments
    state = SimpleNamespace(events=[], pending=False, previous=[], offset=0, source=None,
                            window=None, texts=set(), previous_texts=set())

    def prompt(*args, **kwargs):
        previous = list(kwargs['previous_tokens'] if 'previous_tokens' in kwargs else args[1])
        if previous[:len(state.previous)] != state.previous:
            state.offset = 0  # A native temperature reset already cut history.
        if state.pending:
            state.offset = len(previous)
            if previous:
                state.events.append({'reason':'repeated_unalignable_native_word',
                                     'previous_tokens_discarded':len(previous), **state.source})
            state.pending = False
        state.previous = previous
        kept = previous[state.offset:]
        if 'previous_tokens' in kwargs:
            return original_prompt(*args, **{**kwargs, 'previous_tokens':kept})
        return original_prompt(args[0], kept, *args[2:], **kwargs)

    def generate(*args, **kwargs):
        for segment in original_generate(*args, **kwargs):
            window = getattr(segment, 'seek', segment.start)
            if window != state.window:
                state.previous_texts, state.texts = state.texts, set()
                state.window = window
            text = tuple(re.findall(r"\w+(?:['’]\w+)*", segment.text.casefold()))
            if text and text in state.previous_texts and unalignable_words(segment.words):
                state.pending = True
                state.source = {'segment_start':segment.start, 'segment_end':segment.end}
            state.texts.add(text)
            yield segment

    model.get_prompt, model.generate_segments = prompt, generate
    try:
        yield state
    finally:
        model.get_prompt, model.generate_segments = original_prompt, original_generate


class LanguageRecorder:
    def __init__(self, native):
        self.native = native
        self.last = None

    def __getattr__(self, name):
        return getattr(self.native, name)

    def detect_language(self, *args, **kwargs):
        result = self.native.detect_language(*args, **kwargs)
        self.last = [(str(token), float(probability)) for token, probability in result[0]]
        return result


@contextmanager
def capture_segment_languages(model):
    native = model.model
    original = model.generate_segments
    recorder = LanguageRecorder(native)

    def generate(features, tokenizer, options, *args, **kwargs):
        if not options.multilingual:
            raise RuntimeError('Helfilskartläggning kräver native språkidentifiering genom hela ljudet.')
        for segment in original(features, tokenizer, options, *args, **kwargs):
            probabilities = recorder.last or []
            token, probability = probabilities[0] if probabilities else (None, None)
            language = token[2:-2] if token and token.startswith('<|') and token.endswith('|>') else None
            if language != tokenizer.language_code:
                raise RuntimeError('Native språkbesked saknas för det aktuella helfilssegmentet.')
            yield SimpleNamespace(**{field.name: getattr(segment, field.name) for field in fields(segment)}, language=language,
                                  language_probability=probability,
                                  all_language_probs=probabilities)

    model.model = recorder
    model.generate_segments = generate
    try:
        yield
    finally:
        model.generate_segments = original
        model.model = native
