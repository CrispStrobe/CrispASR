"""One actual public Session/C-ABI inference, launched only by hosted acceptance."""
import json
import os
from pathlib import Path
import sys
import wave


def main():
    if os.environ.get('GITHUB_ACTIONS') != 'true':
        raise RuntimeError('Hosted-only model execution')
    library, model, audio, language, output = sys.argv[1:]
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
    from crispasr import Session
    with wave.open(audio) as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 16000):
            raise RuntimeError('Expected canonical16k mono PCM16 fixture')
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32) / 32768
    with Session(model, backend='whisper', lib_path=library, n_threads=2, use_gpu=False) as session:
        session.set_beam_size(1)
        segments = session.transcribe(pcm, language=language)
    text = ' '.join(segment.text for segment in segments)
    if not text.strip():
        raise RuntimeError('Session produced no transcript')
    Path(output).write_text(json.dumps({'text': text, 'language': language,
        'segments': [{'text': s.text, 'start': s.start, 'end': s.end} for s in segments]},
        ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
