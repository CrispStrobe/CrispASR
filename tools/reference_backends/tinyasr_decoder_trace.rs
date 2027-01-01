// Appended only to the pinned model.rs scratch copy by tinyasr_decoder.py.
// Invoke upstream predictor and joiner operations on stored encoder rows.

#[derive(Default)]
struct DecoderTrace {
    conv: Vec<f32>,
    gates: Vec<f32>,
    mixed: Vec<f32>,
}

enum DecoderTraceSlot {
    Conv,
    Gates,
    Mixed,
}

std::thread_local! {
    static DECODER_TRACE: std::cell::RefCell<DecoderTrace> = std::cell::RefCell::default();
}

fn decoder_trace_record(slot: DecoderTraceSlot, value: &[f32]) {
    DECODER_TRACE.with_borrow_mut(|trace| {
        let destination = match slot {
            DecoderTraceSlot::Conv => &mut trace.conv,
            DecoderTraceSlot::Gates => &mut trace.gates,
            DecoderTraceSlot::Mixed => &mut trace.mixed,
        };
        destination.clear();
        destination.extend_from_slice(value);
    });
}

fn decoder_trace_write(name: &str, values: &[f32], rows: usize) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};
    if rows == 0 || values.is_empty() || values.len() % rows != 0 {
        return Err(std::io::Error::other(format!("invalid capture layout: {name}")));
    }
    let mut file = BufWriter::new(std::fs::File::create_new(format!("{name}.bin"))?);
    file.write_all(&(rows as u64).to_le_bytes())?;
    for value in values {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()
}

pub(crate) fn trace_decoder(model_path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    const WIDTH: usize = 512;
    const ROWS: usize = 3;
    const CASES: [&str; 6] = ["start", "blank", "emit1", "emit2", "suffix_a", "suffix_b"];
    let m = Model::from_file(model_path)?;
    let duration = m.dur.as_ref().ok_or("missing TDT duration head")?;
    if m.context != 2
        || m.dec_dim != WIDTH
        || m.lstm.as_ref().map(|l| l.hidden) != Some(WIDTH)
        || m.langs.first().map(|l| l.code.as_str()) != Some("en")
        || m.zap.is_some()
        || m.dec_conv2.is_some()
        || !m.lang_dec.is_empty()
        || m.head.is_none()
        || m.joiner.enc.n() != WIDTH
        || m.joiner.dec.n() != WIDTH
        || duration.n() != 5
    {
        return Err("unexpected English TinyASR decoder structure".into());
    }

    let bytes = std::fs::read("frozen_encoder.f32")?;
    if bytes.len() != ROWS * WIDTH * 4 {
        return Err("expected three 512-channel frozen encoder rows".into());
    }
    let encoded = bytes
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect::<Vec<_>>();
    let ep = m.joiner.enc.apply(&encoded, ROWS);
    let (output, ids) = &m.joiner.out[0];
    let ids = ids.iter().map(|&id| id as f32).collect::<Vec<_>>();
    decoder_trace_write("decoder_encoder_input", &encoded, ROWS)?;
    decoder_trace_write("decoder_encoder_proj", &ep, ROWS)?;
    decoder_trace_write("decoder_allowed_ids", &ids, 1)?;

    let contexts = std::fs::read_to_string("forced_histories.txt")?;
    let plans = contexts.lines().collect::<Vec<_>>();
    if plans.len() != CASES.len() {
        return Err("expected six teacher-forced decoder cases".into());
    }
    for (name, plan) in CASES.into_iter().zip(plans) {
        let events = plan
            .split_ascii_whitespace()
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        if events.len() > 3 || events.iter().any(|&id| id as usize >= m.pieces.len()) {
            return Err("invalid teacher-forced token history".into());
        }
        DECODER_TRACE.set(DecoderTrace::default());
        let mut dec = Decoding::new(&m, 0);
        for id in events {
            if id != 0 {
                m.advance(&mut dec, id);
            }
        }
        let trace = DECODER_TRACE.take();
        let context = dec.ctx[dec.ctx.len() - m.context..]
            .iter()
            .map(|&id| id as f32)
            .collect::<Vec<_>>();
        for (stage, value) in [
            ("context", context.as_slice()),
            ("grouped_conv", &trace.conv),
            ("lstm_gates", &trace.gates),
            ("lstm_h", &dec.h),
            ("lstm_c", &dec.c),
            ("mixed_predictor", &trace.mixed),
            ("decoder_proj", &dec.out),
        ] {
            decoder_trace_write(&format!("decoder_{name}_{stage}"), value, 1)?;
        }
        let mut hidden = Vec::with_capacity(ROWS * WIDTH);
        let mut tokens = Vec::with_capacity(ROWS * ids.len());
        let mut durations = Vec::with_capacity(ROWS * duration.n());
        for row in 0..ROWS {
            let h = m.joint_rows(&ep, row, &[&dec]);
            tokens.extend(output.apply(&h, 1));
            durations.extend(duration.apply(&h, 1));
            hidden.extend(h);
        }
        decoder_trace_write(&format!("decoder_{name}_joiner_hidden"), &hidden, ROWS)?;
        decoder_trace_write(&format!("decoder_{name}_token_logits"), &tokens, ROWS)?;
        decoder_trace_write(&format!("decoder_{name}_duration_logits"), &durations, ROWS)?;
    }
    Ok(())
}
