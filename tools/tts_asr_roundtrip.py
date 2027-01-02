#!/usr/bin/env python3
"""Synthesize fixed sentences, read them back with a speech recognizer, score the text.

Every change that can alter the samples of a TTS backend has to pass this: equal
waveforms are too much to ask (rounding decides timing in quantized models), and a
correct sample rate, length or loudness says nothing about the words.

  tools/tts_asr_roundtrip.py --backend kokoro --backend pocket-tts
  tools/tts_asr_roundtrip.py --backend irodori-tts --lang ja

Compare two builds or settings. The first variant is the baseline, and the recognizer
always runs without the variant's environment:

  tools/tts_asr_roundtrip.py --backend kokoro \\
      --variant old:LD_LIBRARY_PATH=/path/to/old/libs --variant new:LD_LIBRARY_PATH=/path/to/new/libs

Arguments after "--" go to the synthesis command (--voice, --tts-steps, ...).
Exit status: 0 = every variant within --max-error and not worse than the baseline by more
than --max-loss, 1 = otherwise, 2 = a command failed or wrote no speech.
Languages without spaces are scored by character, the others by word.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
from pathlib import Path

SENTENCES = {
    "grc": [
        "Ἐν ἀρχῇ ἦν ὁ λόγος.",
        "χαῖρε",
        "ἄνθρωπος καὶ θεός",
        "Μῆνιν ἄειδε θεὰ Πηληϊάδεω Ἀχιλῆος",
    ],
    "en": [
        "The morning train finally pulled into the old station, and the passengers gathered their bags.",
        "Please close the window before you leave, because the forecast promises heavy rain tonight.",
        "She opened the letter slowly, read it twice, and put it back into the drawer without a word.",
        "My uncle grows tomatoes, beans and pumpkins in a small garden behind the house.",
        "Yes, that is right.",
        "The library stays open until late in the evening during the winter months. Students come here to "
        "read, to write and sometimes just to keep warm, while the snow falls quietly on the empty square "
        "outside and the lamps are lit one after the other.",
    ],
    "de": [
        "Der alte Zug fuhr langsam in den Bahnhof ein, und die Reisenden nahmen ihre Koffer.",
        "Bitte schließen Sie das Fenster, bevor Sie gehen, denn heute Abend soll es stark regnen.",
        "Unser Nachbar pflanzt Tomaten, Bohnen und Kürbisse in einem kleinen Garten hinter dem Haus.",
        "Am Wochenende fahren wir mit dem Fahrrad an den See und nehmen etwas zu essen mit.",
        "Die Kinder spielten den ganzen Nachmittag im Garten, bis es dunkel wurde.",
        "Der Arzt hat gesagt, dass ich mehr schlafen und weniger Kaffee trinken soll.",
        "Können Sie mir bitte sagen, wo hier in der Nähe eine Apotheke ist?",
        "Ja, das ist richtig.",
    ],
    "fr": [
        "Le vieux train est entré lentement dans la gare et les voyageurs ont pris leurs valises.",
        "Fermez la fenêtre avant de partir, car il va pleuvoir très fort ce soir.",
        "Notre voisin cultive des tomates et des haricots dans un petit jardin derrière la maison.",
    ],
    "es": [
        "El viejo tren entró despacio en la estación y los viajeros recogieron sus maletas.",
        "Cierre la ventana antes de salir, porque esta noche va a llover mucho.",
        "Nuestro vecino cultiva tomates y judías en un pequeño jardín detrás de la casa.",
    ],
    "ja": [
        "今日はとても天気がいいので、公園まで散歩に行きましょう。",
        "電車が駅に着くと、旅行者たちは荷物を持って降りました。",
        "今夜は雨が降るので、出かける前に窓を閉めてください。",
    ],
    "zh": [
        "今天天气很好，我们一起去公园散步吧。",
        "火车慢慢地开进了车站，旅客们拿起了行李。",
        "今天晚上会下大雨，出门以前请把窗户关好。",
    ],
}
BY_CHARACTER = {"ja", "zh", "th", "yue"}
PARAKEET = set("bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk".split())


def normalize(text, lang):
    """Units to compare: lower-case words, or characters, without punctuation."""
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]|<[^>]*>", " ", text)
    text = unicodedata.normalize("NFKC", text).lower().replace("'", "").replace("\u2019", "")
    if lang == "grc":
        # Uppercasing expands iota subscript to Ι and can leave detached accents.
        text = unicodedata.normalize("NFC", text.casefold())
    text = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return list(text.replace(" ", "")) if lang in BY_CHARACTER else text.split()


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def disclosures(lang):
    """What CrispASR may say before the text: that the speech is artificial."""
    header = Path(__file__).resolve().parent.parent / "src" / "core" / "ai_disclosure.h"
    source = header.read_text(encoding="utf-8") if header.exists() else ""
    texts = {tags.split()[0]: text for tags, text in re.findall(r'\{" (.+?) ", "(.+?)"\}', source)}
    return re.findall(r'return "([A-Z].+?)";', source)[:1] + [texts[k] for k in [lang[:2]] if k in texts]


def errors(want, got, lang):
    """Edits between the texts. A compound written in one or two words is no error, nor is the AI disclosure."""
    n, b, best = len(normalize(want, lang)), normalize(got, lang), None
    for said in [want] + [f"{d} {want}" for d in disclosures(lang)]:
        a = normalize(said, lang)
        e = 0 if "".join(a) == "".join(b) else distance(a, b)
        best = e if best is None else min(best, e)
    return min(best, n) if not b else best, n


def greek_letters(text):
    """Diagnostic only. Ignore word boundaries, combining marks and final sigma."""
    words = "".join(normalize(text, "grc"))
    return "".join(c for c in unicodedata.normalize("NFD", words) if c.isalpha())


def seconds(path):
    with wave.open(path, "rb") as f:
        return f.getnframes() / f.getframerate()


def notice_seconds(log):
    """Length of the spoken AI notice before the text, as the synthesis reports it, with most of the 0.3 s gap after it."""
    m = re.search(r"disclaimer synthesized \((\d+) samples @ (\d+) Hz", log)
    return int(m[1]) / int(m[2]) + 0.25 if m else 0.0


def with_silence(path, skip=0.0):
    """Copy of the clip for the recognizer, without its first `skip` seconds, with silence around it; returns its path.

    Whisper small at times wrote down the AI notice of `notice_seconds()` and ended there: a whole
    sentence counted as missing that it read without an error from a clip that began with it.

    Parakeet v3 is trained on recordings with some air. On clips that end with the last word it
    added an "and" or "said" that a second recognizer did not hear, in 6 of 24, and on one that
    starts at once it heard nothing at all.
    """
    copy = path[:-4] + ".padded.wav"
    with wave.open(path, "rb") as f, wave.open(copy, "wb") as g:
        g.setparams(f.getparams())
        frame = f.getsampwidth() * f.getnchannels()
        zero = b"\x80" if f.getsampwidth() == 1 else b"\0"
        f.setpos(min(int(skip * f.getframerate()), f.getnframes()))
        g.writeframes(zero * (f.getframerate() // 2 * frame) + f.readframes(f.getnframes())
                      + zero * (f.getframerate() * frame))
    return copy


def run(cmd, env, timeout):
    start = time.monotonic()
    try:
        p = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"timeout after {timeout} s", time.monotonic() - start
    out, err = p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    return (out if p.returncode == 0 else None), err, time.monotonic() - start


def parse_variant(text):
    name, _, rest = text.partition(":")
    env = {}
    for item in filter(None, rest.split(";")):
        key, sep, value = item.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"expected NAME:KEY=VALUE[;KEY=VALUE...], got {text!r}")
        env[key] = value
    return name, env


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crispasr", default="build/bin/crispasr")
    ap.add_argument("--backend", action="append", required=True, help="repeat for several")
    ap.add_argument("--model", default="auto", help="model for --backend")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--text", action="append", help="instead of the built-in sentences; repeat for several")
    ap.add_argument("--seed", type=int, action="append", help="repeat for several (default: 7)")
    ap.add_argument("--variant", type=parse_variant, action="append", metavar="NAME:KEY=VALUE[;...]")
    ap.add_argument("--asr-backend", help="default: parakeet where it knows the language, else qwen3")
    ap.add_argument("--asr-model", default="auto")
    ap.add_argument("--asr-arg", action="append", default=[], help="passed to the recognizer, --asr-arg=--opt")
    ap.add_argument("--cache-dir", help="model cache for both sides")
    ap.add_argument("--auto-download", action="store_true", help="for both sides")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=600, help="seconds per command")
    ap.add_argument("--max-error", type=float, default=0.10, help="error rate over all sentences")
    ap.add_argument("--max-loss", type=float, default=0.03, help="allowed increase over the first variant")
    ap.add_argument("--keep", metavar="DIR", help="keep the audio here")
    ap.add_argument("--json", metavar="FILE", help="write all results here")
    args = ap.parse_args(argv)

    texts = args.text or SENTENCES.get(args.lang)
    if not texts:
        ap.error(f"no built-in sentences for {args.lang!r}, use --text")
    asr = args.asr_backend or ("parakeet" if args.lang in PARAKEET else "qwen3")
    variants = args.variant or [("default", {})]
    seeds = args.seed or [7]
    results, status = [], 0
    base = [args.crispasr, "-t", str(args.threads), "-l", args.lang]
    base += ["--cache-dir", args.cache_dir] if args.cache_dir else []
    base += ["--auto-download"] if args.auto_download else []

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = args.keep or tmp
        os.makedirs(out_dir, exist_ok=True)
        for backend in args.backend:
            baseline = None
            for name, env in variants:
                edits = units = letter_edits = letters = 0
                audio = spent = 0.0
                failed, wrong = 0, []
                for seed in seeds:
                    for i, text in enumerate(texts):
                        if failed >= 2:
                            break  # the others would fail too
                        file = re.sub(r"[^\w.-]", "_", f"{backend}.{name}.{args.lang}.{seed}.{i}.wav")
                        wav = os.path.join(out_dir, file)
                        if os.path.exists(wav):
                            os.remove(wav)
                        cmd = base + ["--backend", backend, "-m", args.model, "--tts", text, "--tts-output", wav]
                        out, log, took = run(cmd + ["--seed", str(seed)] + extra, {**os.environ, **env}, args.timeout)
                        heard, length = "", 0.0
                        if out is None or not os.path.exists(wav):
                            failed += 1
                            print(f"{backend} {name}: synthesis failed\n{log[-1500:]}", file=sys.stderr)
                        else:
                            length = seconds(wav)
                            copy = with_silence(wav, notice_seconds(log))
                            cmd = base + ["--backend", asr, "-m", args.asr_model, "-f", copy, "-np"] + args.asr_arg
                            out, log, _ = run(cmd, dict(os.environ), args.timeout)
                            os.remove(copy)
                            if out is None:
                                failed += 1
                                print(f"{asr}: recognition failed\n{log[-1500:]}", file=sys.stderr)
                            heard = " ".join((out or "").split())
                        e, n = errors(text, heard, args.lang)
                        if args.lang == "grc":
                            target = greek_letters(text)
                            letter_edits += distance(target, greek_letters(heard))
                            letters += len(target)
                        edits, units, audio, spent = edits + e, units + n, audio + length, spent + took
                        if e:
                            wrong.append((e, n, text, heard))
                        results.append(
                            dict(backend=backend, variant=name, lang=args.lang, seed=seed, text=text, heard=heard)
                            | dict(errors=e, units=n, audio_s=round(length, 2), synthesis_s=round(took, 2))
                        )
                rate = edits / max(units, 1)
                loss = 0.0 if baseline is None else rate - baseline
                baseline = rate if baseline is None else baseline
                bad = rate > args.max_error or loss > args.max_loss
                status = max(status, 2 if failed else int(bad))
                print(
                    f"{backend:16} {name:10} {args.lang}  errors {edits:3}/{units} = {100 * rate:5.1f} %  "
                    f"audio {audio:6.1f} s  synthesis {spent:6.1f} s  "
                    + (f"{failed} FAILED" if failed else "FAIL" if bad else "ok"),
                    flush=True,
                )
                if letters:
                    print(f"    Greek letter edits without diacritics or spaces: {letter_edits}/{letters}")
                for e, n, text, heard in wrong:
                    print(f"    {e}/{n}  wanted: {text}\n         heard:  {heard or '(nothing)'}", flush=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
    return status


if __name__ == "__main__":
    sys.exit(main())
