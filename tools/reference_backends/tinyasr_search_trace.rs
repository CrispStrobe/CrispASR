// Appended to the pinned model.rs scratch copy by tinyasr_search.py.
use std::io::Write as _;

std::thread_local! {
    static TDT_TRACE: std::cell::RefCell<Option<std::io::BufWriter<std::fs::File>>> =
        std::cell::RefCell::new(None);
}

fn tdt_trace_record(args: std::fmt::Arguments<'_>) {
    TDT_TRACE.with_borrow_mut(|writer| {
        writeln!(writer.as_mut().expect("trace writer is open"), "{args}").expect("write TDT trace");
    });
}

fn tdt_trace_scores(frame: usize, history: &[Token], tokens: &[f32], durations: &[f32]) {
    TDT_TRACE.with_borrow_mut(|writer| {
        let output = writer.as_mut().expect("trace writer is open");
        write!(output, "S {frame} {}", history.len()).expect("write score header");
        for token in history {
            write!(output, " {}", token.id).expect("write prefix ID");
        }
        for value in tokens.iter().chain(durations) {
            write!(output, " {value}").expect("write score");
        }
        writeln!(output).expect("finish score row");
    });
}

pub(crate) fn trace_search(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    const WIDTH: usize = 512;
    let model = Model::from_file(path)?;
    if model.joiner.enc.n() != WIDTH || model.dur.as_ref().map(|head| head.n()) != Some(5) {
        return Err("expected a five-class TDT model".into());
    }
    let (_, ids) = &model.joiner.out[0];
    let expected_frames = match model.langs.first().map(|lang| lang.code.as_str()) {
        Some("en") => 273,
        Some("ko") if model.langs.len() == 1
            && model.langs[0].units == Units::Char
            && model.zap.is_some()
            && model.context == 6
            && model.dec_conv2.as_ref().map(|conv| conv.k2) == Some(4)
            && model.lstm.is_none()
            && model.lang_dec.len() == 1
            && model.dec_dim == WIDTH
            && ids.iter().copied().eq(0u32..3104) => 80,
        _ => return Err("unexpected TinyASR decoder preset".into()),
    };
    let bytes = std::fs::read("frozen_encoder.f32")?;
    let frames = bytes.len() / (WIDTH * 4);
    if frames != expected_frames || bytes.len() != frames * WIDTH * 4 {
        return Err("invalid frozen encoder frames".into());
    }
    let encoder: Vec<_> = bytes.chunks_exact(4).map(|value| f32::from_le_bytes(value.try_into().unwrap())).collect();
    for beam in [1, 4] {
        let file = std::fs::File::create_new(format!("beam-{beam}.tsv"))?;
        let mut writer = std::io::BufWriter::new(file);
        writeln!(writer, "TDT1 {frames} {beam} {}", ids.len())?;
        write!(writer, "I")?;
        for id in ids {
            write!(writer, " {id}")?;
        }
        writeln!(writer)?;
        TDT_TRACE.with_borrow_mut(|slot| *slot = Some(writer));
        let tokens = model.search(&encoder, frames, 0, beam, true, None);
        tdt_trace_record(format_args!("W {}", tokens.len()));
        for tok in tokens {
            tdt_trace_record(format_args!("W {} {} {}", tok.id, tok.frame, tok.logp));
        }
        TDT_TRACE.with_borrow_mut(|slot| slot.take().expect("trace writer is open").flush())?;
    }
    Ok(())
}
