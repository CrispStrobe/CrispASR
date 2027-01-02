"""Compare the two TinyASR live traces without loading a provider or model."""
import argparse
import hashlib
import json
from pathlib import Path


def add_words(text, words):
    # Match Live::decode_words when assembling visible text.
    for word in words:
        token = word['text']
        if token:
            if text and not text.endswith('\n') and not word.get('join', False):
                text += ' '
            text += token
    return text


def load_trace(directory, surface):
    paths = sorted(directory.glob(f'{surface}-*.json'))
    if len(paths) != 1:
        raise ValueError(f'Expected one {surface} trace, found {len(paths)}')
    path, = paths
    trace = json.loads(path.read_text(encoding='utf-8'))
    pcm = path.with_suffix('.f32').read_bytes()
    config = trace['config']
    if config['surface'] != surface or config['sample_format'] != 'native-f32':
        raise ValueError(f'Unexpected {surface} trace header')
    calls = trace['calls']
    if not calls or calls[-1]['kind'] != 'finish':
        raise ValueError(f'{surface} trace lacks a final finish call')
    offset = 0
    committed = ''
    partials = []
    timeline = []
    for index, call in enumerate(calls):
        kind, samples = call['kind'], call['samples']
        if (call['offset'] != offset or call['begin_us'] > call['end_us']
                or kind not in ('context', 'push', 'finish')
                or (kind == 'push' and samples <= 0)
                or (kind != 'push' and samples != 0)
                or (kind == 'finish' and index != len(calls) - 1)):
            raise ValueError(f'Invalid {surface} call {index}')
        offset += samples
        events = [] if kind == 'context' else json.loads(call['raw_events'])
        if not isinstance(events, list):
            raise ValueError(f'Invalid {surface} event list at call {index}')
        for event in events:
            if event['type'] == 'commit':
                committed = add_words(committed, event['words'])
            elif event['type'] == 'replace':
                committed = add_words('', event['words'])
            elif event['type'] == 'partial':
                reading = add_words(committed, event.get('open', ()))
                partials.append(add_words(reading, event.get('tail', ())))
        timeline.append((events, committed))
    if offset == 0 or len(pcm) != offset * 4:
        raise ValueError(f'{surface} trace PCM length disagrees with traced calls')
    return trace, pcm, timeline, partials


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def final_word(timeline, character):
    """Identify the surviving event that supplied a final text character."""
    text = ''
    source = None
    for call, (events, _) in enumerate(timeline):
        for index, event in enumerate(events):
            if event['type'] == 'replace':
                text = ''
                source = None
            elif event['type'] != 'commit':
                continue
            for position, word in enumerate(event['words']):
                start = len(text)
                text = add_words(text, (word,))
                # A space inserted by decode_words belongs to the following word.
                if start <= character < len(text):
                    source = {'call': call, 'event': index, 'type': event['type'],
                              'word_index': position, 'word': word}
    return source


def compare(directory):
    session, session_pcm, session_timeline, session_partials = load_trace(directory, 'session')
    http, http_pcm, http_timeline, http_partials = load_trace(directory, 'http')
    def meta(trace):
        return {key: value for key, value in trace['config'].items() if key != 'surface'}

    def calls(trace):
        return [(call['kind'], call['offset'], call['samples'], call['context']) for call in trace['calls']]

    surface = json.loads((directory / 'surfaces.json').read_text(encoding='utf-8'))
    if surface.get('status') == 'incomplete':
        raise ValueError('TinyASR trace lacks completed surface finals')
    sfinal, hfinal = session_timeline[-1][1], http_timeline[-1][1]
    provider_final = {'session': sfinal, 'http': hfinal}
    surface_final = {key: surface[key]['text'] for key in provider_final}
    character = first_difference(sfinal, hfinal)
    first_byte = first_difference(session_pcm, http_pcm)
    return {
        'config': {key: trace['config'] for key, trace in [('session', session), ('http', http)]},
        'config_equal': meta(session) == meta(http),
        'pcm_sha256': {'session': hashlib.sha256(session_pcm).hexdigest(),
                       'http': hashlib.sha256(http_pcm).hexdigest()},
        'first_pcm_difference_sample': None if first_byte is None else first_byte // 4,
        'call_counts': {'session': len(session_timeline), 'http': len(http_timeline)},
        'first_call_shape_difference': first_difference(calls(session), calls(http)),
        'first_provider_events_difference': first_difference([events for events, _ in session_timeline],
                                                             [events for events, _ in http_timeline]),
        'first_provider_committed_text_difference': first_difference([text for _, text in session_timeline],
                                                                     [text for _, text in http_timeline]),
        'first_provider_partial_text_difference': first_difference(session_partials, http_partials),
        'provider_final': provider_final,
        'surface_final': surface_final,
        'surface_matches_provider': {key: surface_final[key] == text for key, text in provider_final.items()},
        'first_surface_provider_difference': {
            key: first_difference(surface_final[key], text) for key, text in provider_final.items()
        },
        'first_surface_final_difference': first_difference(surface_final['session'], surface_final['http']),
        'first_provider_final_difference': None if character is None else {
            'character': character,
            'session': final_word(session_timeline, character),
            'http': final_word(http_timeline, character),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.trace_dir), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
