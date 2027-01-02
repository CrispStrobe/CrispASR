// Appended to the pinned upstream lib.rs by tinyasr_file.py.
use std::cell::RefCell;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

struct FileRun {
    output: PathBuf,
    replay: Option<(PathBuf, PathBuf)>,
    events: BufWriter<File>,
    windows: usize,
}

struct EncoderStage {
    name: String,
    rows: usize,
    values: Vec<f32>,
}

struct FileEncoder {
    encoded: Option<(Vec<f32>, usize)>,
    stages: Vec<EncoderStage>,
}

std::thread_local! {
    static FILE_RUN: RefCell<Option<FileRun>> = const { RefCell::new(None) };
    static FILE_ENCODER: RefCell<Option<(Vec<EncoderStage>, usize)>> = const { RefCell::new(None) };
}

fn file_event(args: std::fmt::Arguments<'_>) {
    FILE_RUN.with_borrow_mut(|run| {
        if let Some(run) = run.as_mut() {
            writeln!(run.events, "{args}").expect("write TinyASR file event");
        }
    });
}

fn capture(name: &str, values: &[f32], rows: usize) {
    FILE_ENCODER.with_borrow_mut(|state| {
        if let Some((stages, _)) = state.as_mut() {
            stages.push(EncoderStage { name: name.into(), rows, values: values.to_vec() });
        }
    });
}

fn capture_layer(values: &[f32], rows: usize) {
    FILE_ENCODER.with_borrow_mut(|state| {
        if let Some((stages, layer)) = state.as_mut() {
            stages.push(EncoderStage { name: format!("encoder_layer_{layer}"), rows, values: values.to_vec() });
            *layer += 1;
        }
    });
}

fn file_encode(model: &model::Model, audio: &[f32], lang: usize) -> FileEncoder {
    let trace = FILE_RUN.with_borrow(|run| run.as_ref().is_some_and(|run| run.replay.is_none()));
    if trace {
        FILE_ENCODER.with_borrow_mut(|state| {
            assert!(state.is_none(), "nested encoder capture");
            *state = Some((Vec::new(), 0));
        });
    }
    let encoded = model.encode_audio(audio, lang);
    let stages = FILE_ENCODER.with_borrow_mut(|state| state.take().map(|(stages, _)| stages).unwrap_or_default());
    FileEncoder { encoded, stages }
}

fn float_bytes(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|sample| sample.to_le_bytes()).collect()
}

fn write_stage(path: &Path, rows: usize, values: &[f32]) -> std::io::Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    out.write_all(&(rows as u64).to_le_bytes())?;
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()
}

fn read_file_tokens(path: &Path, frames: usize, allowed: &[u32]) -> Result<Vec<model::Token>, Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    let mut tokens = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let token = model::Token {
            id: fields.next().ok_or("missing token ID")?.parse()?,
            frame: fields.next().ok_or("missing token frame")?.parse()?,
            logp: fields.next().ok_or("missing token score")?.parse()?,
        };
        if fields.next().is_some() || !token.logp.is_finite() || token.frame as usize >= frames ||
            token.id == 0 || !allowed.contains(&token.id) ||
            tokens.last().is_some_and(|previous: &model::Token| previous.frame > token.frame) {
            return Err("invalid or unordered native token".into());
        }
        tokens.push(token);
    }
    Ok(tokens)
}

fn file_search(
    model: &model::Model, audio: &[f32], map: &[i64], pre: Option<FileEncoder>, bounds: [usize; 3],
    lang: usize, beam: usize, context: Option<&context::ContextGraph>,
) -> Vec<model::Token> {
    let window = FILE_RUN.with_borrow_mut(|state| {
        let run = state.as_mut()?;
        let name = format!("window-{:04}", run.windows);
        run.windows += 1;
        Some((run.output.join(&name), run.replay.as_ref().map(|(a, b)| (a.join(&name), b.join(&name)))))
    });
    let Some((output, replay)) = window else {
        return match pre.and_then(|trace| trace.encoded) {
            Some((encoder, frames)) => model.search(&encoder, frames, lang, beam, false, context),
            None => model.full(audio, lang, beam, false, context),
        };
    };

    let reused = pre.is_some();
    let header = format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
        bounds[0], bounds[1], bounds[2], usize::from(reused), audio.len(), map.len(), lang, beam);
    let map_bytes: Vec<_> = map.iter().flat_map(|frame| frame.to_le_bytes()).collect();
    let audio_bytes = float_bytes(audio);
    if let Some((baseline, replacements)) = replay {
        assert_eq!(fs::read_to_string(baseline.join("window.tsv")).unwrap(), header, "changed file window");
        assert!(fs::read(baseline.join("pcm.f32")).unwrap() == audio_bytes, "changed file window PCM");
        assert!(fs::read(baseline.join("map.i64")).unwrap() == map_bytes, "changed file window map");
        let frames: usize = fs::read_to_string(baseline.join("frames")).unwrap().trim().parse().unwrap();
        file_event(format_args!("R\t{}\t{frames}", output.file_name().unwrap().display()));
        return read_file_tokens(&replacements.with_extension("tsv"), frames, model.trace_vocabulary(lang))
            .expect("read native TinyASR window tokens");
    }

    fs::create_dir(&output).expect("create file window");
    fs::write(output.join("window.tsv"), header).unwrap();
    fs::write(output.join("pcm.f32"), audio_bytes).unwrap();
    fs::write(output.join("map.i64"), map_bytes).unwrap();
    let trace = pre.unwrap_or_else(|| file_encode(model, audio, lang));
    let Some((encoder, frames)) = trace.encoded else {
        fs::write(output.join("frames"), "0\n").unwrap();
        return Vec::new();
    };
    for stage in trace.stages {
        write_stage(&output.join(format!("{}.bin", stage.name)), stage.rows, &stage.values).unwrap();
    }
    write_stage(&output.join("encoder_output.bin"), frames, &encoder).unwrap();
    write_stage(&output.join("language_id.bin"), 1, &[lang as f32]).unwrap();
    fs::write(output.join("frames"), format!("{frames}\n")).unwrap();
    model.traced_search(&output.join("search.tsv"), &encoder, frames, lang, beam, false, context)
        .expect("write file window search trace")
}

fn emit_word(out: &mut BufWriter<File>, piece: usize, word: &Word) -> std::io::Result<()> {
    write!(out, "{piece}\t{}\t{}\t{}\t", word.start.to_bits(), word.end.to_bits(), u8::from(word.join))?;
    for byte in word.text.as_bytes() {
        write!(out, "{byte:02x}")?;
    }
    writeln!(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !matches!(args.len(), 7 | 9) {
        return Err("usage: trace pack.tzf vad.onnx pcm.f32 language threads output capture|plain|replay [capture-dir replacements-dir]".into());
    }
    let capture = match (args[6].as_str(), args.len()) {
        ("capture", 7) => true,
        ("plain", 7) => false,
        ("replay", 9) => true,
        _ => return Err("invalid TinyASR file trace mode".into()),
    };
    let output = PathBuf::from(&args[5]);
    fs::create_dir(&output)?;
    let replay = (args.len() == 9).then(|| (PathBuf::from(&args[7]), PathBuf::from(&args[8])));
    if capture {
        let events = BufWriter::new(File::create_new(output.join("events.tsv"))?);
        FILE_RUN.with_borrow_mut(|run| {
            *run = Some(FileRun { output: output.clone(), replay, windows: 0, events });
        });
    }
    let audio = fs::read(&args[2])?;
    if audio.is_empty() || audio.len() % 4 != 0 {
        return Err("invalid 16 kHz f32 PCM".into());
    }
    let audio: Vec<_> = audio.chunks_exact(4).map(|p| f32::from_le_bytes(p.try_into().unwrap())).collect();
    if audio.iter().any(|sample| !sample.is_finite()) {
        return Err("nonfinite PCM".into());
    }
    let started = std::time::Instant::now();
    let mut models = Models::load_file(&args[0], &args[1])?;
    models.set_threads(args[4].parse()?);
    let mut trans = file::Transcription::new(&models, &args[3], DEFAULT_BEAM)?;
    let load_ms = started.elapsed().as_secs_f64() * 1000.0;
    let started = std::time::Instant::now();
    let mut pieces: Vec<_> = Vec::new();
    for chunk in audio.chunks(16000) {
        trans.push(chunk);
        pieces.extend(trans.by_ref());
    }
    trans.finish();
    pieces.extend(trans);
    let decode_ms = started.elapsed().as_secs_f64() * 1000.0;
    let mut words = BufWriter::new(File::create_new(output.join("words.tsv"))?);
    for (piece, units) in pieces.iter().enumerate() {
        for word in units {
            emit_word(&mut words, piece, word)?;
        }
    }
    words.flush()?;
    let windows = FILE_RUN.with_borrow_mut(|state| {
        if let Some(mut run) = state.take() {
            run.events.flush()?;
            Ok::<_, std::io::Error>(run.windows)
        } else {
            Ok(0)
        }
    })?;
    if args[6] == "replay" {
        let baseline = fs::read_to_string(Path::new(&args[7]).join("summary.tsv"))?;
        if !baseline.lines().any(|line| line == format!("windows\t{windows}")) {
            return Err("native token replay changed the number of file windows".into());
        }
    }
    fs::write(output.join("summary.tsv"),
        format!("samples\t{}\npieces\t{}\nwindows\t{windows}\nload_ms\t{load_ms:.6}\ndecode_ms\t{decode_ms:.6}\n", audio.len(), pieces.len()))?;
    Ok(())
}
