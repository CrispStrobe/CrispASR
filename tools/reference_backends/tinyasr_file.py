"""Build a file-window capture and replay probe from pinned TinyASR source."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from .tinyasr import _HOOKS, copy_pinned_source
from .tinyasr_decoder import replace_once
from .tinyasr_search import insert_trace_hooks


def prepare_file_source(source, work):
    copy_pinned_source(source, work)
    for name, hooks in _HOOKS.items():
        path = work / "src" / name
        code = path.read_text(encoding="utf-8")
        for anchor, hook in hooks:
            if hook.startswith(('capture("mel_spectrogram"', 'capture("encoder_input"', 'capture_layer(')):
                code = replace_once(code, anchor, f"{anchor}\n        crate::{hook}")
        if name == "model.rs":
            code = insert_trace_hooks(code)
            code += "\n" + Path(__file__).with_name("tinyasr_search_trace.rs").read_text(encoding="utf-8")
        path.write_text(code, encoding="utf-8")

    path = work / "src/file.rs"
    code = path.read_text(encoding="utf-8")
    anchor = "                self.vad_done += CHUNK;"
    code = replace_once(code, anchor,
                        '                crate::file_event(format_args!("V\\t{}\\t{p}\\t{}", self.vad_done, u8::from(self.vad_in)));\n'
                        + anchor)
    anchor = "            self.vf.push(self.vad_in);"
    code = replace_once(code, anchor,
                        anchor + '\n            crate::file_event(format_args!("F\\t{f}\\t{}", u8::from(self.vad_in)));')
    code = replace_once(code, '''let e = self.m.asr.encode_audio(&x, self.lang);
                            let p = e.as_ref().and_then(|(enc, te)| self.m.asr.head_on(enc, *te, self.lang).1);
                            if p.is_some_and(|p| p > 0.5) {
                                pre = e.map(|e| (map, e));''',
                        '''let e = crate::file_encode(&self.m.asr, &x, self.lang);
                            let p = e.encoded.as_ref().and_then(|(enc, te)| self.m.asr.head_on(enc, *te, self.lang).1);
                            if p.is_some_and(|p| p > 0.5) {
                                pre = Some((map, x, e));''')
    anchor = "                        };\n                        if p.is_some_and(|p| p > 0.5) {"
    code = replace_once(code, anchor,
                        '''                        };
                        crate::file_event(format_args!("E\\t{b}\\t{p:?}"));
                        if p.is_some_and(|p| p > 0.5) {''')
    code = replace_once(code, '''            let (tk, map) = match pre {
                Some((map, (enc, te))) => (self.m.asr.search(&enc, te, self.lang, self.beam, false, cg), map),
                None => {
                    let (x, map) = compress(self.audio_slice(a, b), self.vf_slice(a, b), a as i64);
                    (self.m.asr.full(&x, self.lang, self.beam, false, cg), map)
                }
            };''', '''            let (x, map, pre) = match pre {
                Some((map, x, trace)) => (x, map, Some(trace)),
                None => {
                    let (x, map) = compress(self.audio_slice(a, b), self.vf_slice(a, b), a as i64);
                    (x, map, None)
                }
            };
            let tk = crate::file_search(&self.m.asr, &x, &map, pre, [a, self.open0, b], self.lang, self.beam, cg);''')
    path.write_text(code, encoding="utf-8")
    entry = work / "src/lib.rs"
    with entry.open("ab") as out:
        out.write(b"\n" + Path(__file__).with_name("tinyasr_file_trace.rs").read_bytes())
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tinyasr-file-", dir=args.output.parent) as tmp:
        entry = prepare_file_source(args.source, Path(tmp))
        subprocess.run(
            [os.environ.get("RUSTC", "rustc"), "--edition=2024", "--cfg", 'feature="std"', "-O",
             *shlex.split(os.environ.get("RUSTFLAGS", "")), str(entry), "-o", str(args.output.resolve())],
            check=True,
        )


if __name__ == "__main__":
    main()
