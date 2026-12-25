import unittest

import language_readers
from asr_windows import join_title_rows


def region(language, end=20.0, **extra):
    return {'start': 100., 'end': 100. + end, 'language': language, 'reader': {'id': f'reader-{language}'}, **extra}


def reading(text, items):
    return {'text': text, 'items': [{'text': t, 'start': a, 'end': b} for t, a, b in items]}


class SentenceEnds(unittest.TestCase):
    def test_date_ordinal_and_title_do_not_end_a_row(self):
        items = [('Vi', 1., 1.2), ('ses', 1.2, 1.5), ('den', 1.5, 1.7), ('3.', 1.7, 2.0), ('maj', 2.0, 2.3), ('hos', 2.3, 2.5),
                 ('Dr.', 2.5, 2.8), ('Lind.', 2.8, 3.2), ('Bra.', 3.4, 3.8)]
        rows = language_readers.timed_rows(reading('Vi ses den 3. maj hos Dr. Lind. Bra.', items), region('sv'))
        self.assertEqual([r['source'] for r in rows], ['Vi ses den 3. maj hos Dr. Lind.', 'Bra.'])

    def test_hindi_danda_ends_a_row_also_after_a_space(self):
        items = [('मैं', 1., 1.3), ('घर', 1.3, 1.6), ('।', 1.6, 1.7), ('तुम', 1.9, 2.2), ('आओ।', 2.2, 2.6)]
        rows = language_readers.timed_rows(reading('मैं घर । तुम आओ।', items), region('hi'))
        self.assertEqual([r['source'] for r in rows], ['मैं घर।', 'तुम आओ।'])
        self.assertEqual([w['text'] for r in rows for w in r['asr_words']], ['मैं', 'घर', '।', 'तुम', 'आओ।'])   # the danda keeps its own time

    def test_leading_dots_and_lone_marks_never_make_a_row(self):
        items = [('…', 1., 1.1), ('och', 1.1, 1.4), ('sedan', 1.4, 1.8), ('gick', 1.8, 2.1), ('vi.', 2.1, 2.5)]
        rows = language_readers.timed_rows(reading('… och sedan gick vi.', items), region('sv'))
        self.assertEqual([r['source'] for r in rows], ['… och sedan gick vi.'])
        for language in ('es', 'sv', 'fr'):
            items = [('¿', 1., 1.1), ('Qué', 3., 3.3), ('pasa?', 3.3, 3.7)]
            rows = language_readers.timed_rows(reading('¿ Qué pasa?', items), region(language))
            self.assertTrue(all(any(c.isalnum() for c in r['source']) for r in rows))


class NativeBoundaries(unittest.TestCase):
    def japanese(self):
        text = 'きょうはとてもいいてんきですね。あしたもはれるといいですね。でもあさってはあめがふるらしいです。'
        chars = [c for c in text]
        step = 13.5 / len(chars)
        return text, [(c, round(i * step, 3), round((i + 1) * step, 3)) for i, c in enumerate(chars)]

    def test_japanese_13_5_seconds_without_spaces_is_split_at_native_boundaries(self):
        text, items = self.japanese()
        rows = language_readers.timed_rows(reading(text, items), region('ja'))
        self.assertGreater(len(rows), 1)
        self.assertEqual(''.join(r['source'] for r in rows), text)                 # no inserted spaces, no lost character
        for r in rows:
            self.assertNotIn(' ', r['source'])
            self.assertLessEqual(r['end'] - r['start'], 7.0 + 1e-6)
            self.assertGreater(r['end'], r['start'])
        self.assertTrue(rows[0]['source'].endswith('。'))
        pieces = sum(len(w.get('native_pieces') or [w]) for r in rows for w in r['asr_words'])
        self.assertEqual(pieces, len(items))                                        # every native time kept (。 joins the word before it)

    def test_zero_length_japanese_piece_joins_the_word_before_it(self):
        items = [('こんにちは', 1., 1.6), ('。', 1.6, 1.6), ('げんき', 1.8, 2.2), ('です', 2.2, 2.2), ('か', 2.2, 2.4), ('？', 2.4, 2.4)]
        rows = language_readers.timed_rows(reading('こんにちは。げんきですか？', items), region('ja'))
        self.assertEqual([r['source'] for r in rows], ['こんにちは。', 'げんきですか？'])

    def test_latin_contractions_still_join_as_one_word(self):
        items = [('C', 1., 1.1), ("'est", 1.1, 1.4), ('bon.', 1.4, 1.8)]
        rows = language_readers.timed_rows(reading("C'est bon.", items), region('fr'))
        self.assertEqual(rows[0]['source'], "C'est bon.")
        self.assertEqual(len(rows[0]['asr_words']), 2)


class ZeroLengthWords(unittest.TestCase):
    def test_a_single_zero_length_nej_joins_its_neighbour_instead_of_being_lost(self):
        items = [('Kommer', 1., 1.3), ('du', 1.3, 1.5), ('hem?', 1.5, 1.9), ('Nej.', 2.3, 2.3), ('Jag', 4., 4.2), ('kommer', 4.2, 4.5),
                 ('inte', 4.5, 4.8), ('alls', 4.8, 5.1), ('i', 5.1, 5.2), ('dag.', 5.2, 5.6)]
        rows = language_readers.timed_rows(reading('Kommer du hem? Nej. Jag kommer inte alls i dag.', items), region('sv'))
        self.assertIn('Nej.', ' '.join(r['source'] for r in rows))
        self.assertTrue(all(r['end'] > r['start'] for r in rows))
        nej = next(w for r in rows for w in r['asr_words'] if w['text'] == 'Nej.')
        self.assertEqual((round(nej['start'] - 100, 3), round(nej['end'] - 100, 3)), (2.3, 2.3))   # measured instant unchanged

    def test_lone_zero_length_word_without_neighbour_is_still_refused(self):
        with self.assertRaises(ValueError):
            language_readers.timed_rows(reading('Nej.', [('Nej.', 4., 4.)]), region('sv'))


class TitleRows(unittest.TestCase):
    def test_title_joins_a_quoted_name_but_never_across_a_known_speaker(self):
        rows = [{'start': 1.0, 'end': 1.3, 'text': 'Mr.'}, {'start': 1.4, 'end': 2.5, 'text': '«Gunn», I presume?'}]
        joined, _ = join_title_rows(rows)
        self.assertEqual([r['text'] for r in joined], ['Mr. «Gunn», I presume?'])
        split = [dict(rows[0], speaker='Anna'), dict(rows[1], speaker='Bo')]
        self.assertEqual(len(join_title_rows(split)[0]), 2)
        unknown = [dict(rows[0], speaker='SPEAKER_01'), dict(rows[1], speaker='SPEAKER_02')]
        self.assertEqual(len(join_title_rows(unknown)[0]), 2)


class Generalist(unittest.TestCase):
    def test_whisper_keeps_unspaced_native_times_on_all_routes(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import generalist_reader
        text, items = NativeBoundaries().japanese()
        words = [SimpleNamespace(word=t, start=a, end=b) for t, a, b in items]
        segment = SimpleNamespace(words=words, language='ja')
        job_region = dict(region('en'), start=0., end=14., reader={'name': 'reader', 'id': 'reader'})
        for device in ('cpu', 'nvidia', 'cloud-vast'):
            worker, models = Mock(), Mock()
            worker.native_whisper.DEVICE_ID = 'nvidia'
            models.create_whisper.return_value.transcribe.return_value = ([segment], None)
            with patch.object(generalist_reader, 'cut_window', return_value=0.), patch.object(generalist_reader, 'capture_segment_languages'):
                data = generalist_reader.read(worker, {}, 'video', models, device, job_region, 'clip.wav')
            self.assertEqual(data['text'], text)
            rows = language_readers.timed_rows(data, job_region)
            self.assertEqual([r['source_language'] for r in rows], ['ja', 'ja', 'ja'])
            self.assertEqual(''.join(r['source'] for r in rows), text)
