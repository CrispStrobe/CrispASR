// Appended to the pinned TinyASR lib.rs in a scratch directory by tinyasr.py.
// Observe one full-context segment with the unmodified upstream packed kernels.
fn capture(name: &str, x: &[f32], rows: usize) {
    use std::io::Write;
    assert!(rows > 0 && !x.is_empty() && x.len() % rows == 0);
    let mut out =
        std::io::BufWriter::new(std::fs::File::create_new(format!("{name}.bin")).unwrap());
    out.write_all(&(rows as u64).to_le_bytes()).unwrap();
    for value in x {
        out.write_all(&value.to_le_bytes()).unwrap();
    }
    out.flush().unwrap();
}

use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_LAYER: AtomicUsize = AtomicUsize::new(0);

// A single process handles one utterance. Both encoders call capture_layer
// synchronously after each layer and before starting the next one.
#[allow(dead_code)]
fn first(stage: &str, x: &[f32], rows: usize) {
    if NEXT_LAYER.load(Ordering::Relaxed) == 0 {
        capture(&format!("l0_{stage}"), x, rows);
    }
}

fn capture_layer(x: &[f32], rows: usize) {
    let index = NEXT_LAYER.fetch_add(1, Ordering::Relaxed);
    capture(&format!("encoder_layer_{index}"), x, rows);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let m = model::Model::from_file(std::path::Path::new(&args[1]))?;
    let codes: Vec<_> = m.langs.iter().map(|l| l.code.as_str()).collect();
    let lang = one_lang(&codes, &args[2])?;
    capture("language_id", &[lang as f32], 1);

    let pcm = std::fs::read("pcm.f32")?;
    let audio: Vec<_> = pcm
        .chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect();
    let (encoded, frames) = m
        .encode_audio(&audio, lang)
        .ok_or("segment shorter than 16 frames")?;
    capture("encoder_output", &encoded, frames);
    if args.get(3).map(String::as_str) == Some("--encoder-only") {
        return Ok(());
    }
    let tokens = m.search(&encoded, frames, lang, DEFAULT_BEAM, false, None);
    let words = text::words(&m.pieces, &tokens, 0.0);
    let transcript = words.into_iter().map(|w| w.w).collect::<Vec<_>>().join(" ");
    std::fs::write("transcript.txt", transcript)?;
    Ok(())
}
