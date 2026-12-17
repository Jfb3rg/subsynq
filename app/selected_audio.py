import wave

TIMELINE_PROFILE = 'selected-track-pcm-v1'


def pcm_timeline(path):
    with wave.open(str(path), 'rb') as audio:
        frames = audio.getnframes()
        if ((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000)
                or audio.getcomptype() != 'NONE' or frames <= 0):
            raise ValueError('Helfilsavläsningen kräver hela det valda ljudspåret som mono PCM16/16000 Hz.')
        # A header alone cannot establish that the complete PCM is present.
        audio.setpos(frames-1)
        if len(audio.readframes(1)) != 2:
            raise ValueError('Det valda ljudspårets PCM-fil är avbruten.')
    return {'profile': TIMELINE_PROFILE, 'frames': frames, 'sample_rate': 16000,
            'duration_seconds': frames/16000}
