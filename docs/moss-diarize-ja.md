# Japanese MOSS transcription and diarization

The [v1.1 Japanese adult-dialogue fine-tune](https://huggingface.co/jaykwok/MOSS-Transcribe-Diarize-JA-NSFW/tree/5b2a5a1945f3c2904b47b00bbf055830473b7f06)
by jaykwok derives from [OpenMOSS](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)
and is licensed under Apache-2.0. CrispASR reads one GGUF containing the encoder,
adaptor, tokenizer and decoder. The upstream split decoder/mmproj downloads use
a different layout.

## Registry downloads

The [CrispASR model repository](https://huggingface.co/cstr/MOSS-Transcribe-Diarize-JA-NSFW-GGUF)
uses the alias `moss-diarize-ja-nsfw`. Its default is Q8_0 (1.41 GB). Add
`--model-quant f16` for the larger file (1.82 GB). Both use the existing
`moss-diarize` backend. Its original default model remains unchanged.

```sh
build/bin/crispasr --backend moss-diarize -m moss-diarize-ja-nsfw --auto-download -f speech.wav
```

## Convert and quantize

From the repository root with torch, numpy, safetensors, transformers, huggingface_hub and
gguf installed, use the pinned weights without running upstream Python code.

```sh
hf download jaykwok/MOSS-Transcribe-Diarize-JA-NSFW \
  model.safetensors config.json processor_config.json tokenizer.json \
  --revision 5b2a5a1945f3c2904b47b00bbf055830473b7f06 \
  --local-dir ja-model
base=moss-transcribe-diarize-ja-nsfw-v1.1
python models/convert-moss-transcribe-diarize-to-gguf.py \
  --input ja-model --name MOSS-Transcribe-Diarize-JA-NSFW-v1.1 \
  --output "$base-f16.gguf" --outtype f16
cmake --build build --target crispasr-quantize
build/bin/crispasr-quantize "$base-f16.gguf" "$base-q8_0.gguf" q8_0
```

Q8_0 retains the floating-point encoder, adaptor and tied embedding.
Both files should contain 685 tensors with architecture `moss_transcribe_diarize`.

## Decode with the author's recommended settings

Use a native library with the #767 change. Older Python sessions can silently
ignore a setter unsupported by their native backend.

```python
import crispasr

session = crispasr.Session("moss-transcribe-diarize-ja-nsfw-v1.1-q8_0.gguf")
try:
    session.set_beam_size(1)
    session.set_do_sample(False)
    session.set_repetition_penalty(1.10)
    for segment in session.transcribe(pcm):  # mono 16 kHz float32 samples
        print(segment.text)
finally:
    session.close()
```

The penalty persists on this session until changed. Set it to 1.0 to restore
the default. Each step scales the scores of distinct generated tokens once,
including formatting tokens. The audio and text prompt are excluded. History
starts fresh on each decode and is separate for each beam.

Run the optional CPU regression with `CRISPASR_LIB_PATH` pointing to the built
shared library and `CRISPASR_MOSS_JA_MODEL` pointing to either local GGUF.

```sh
python tests/test_moss_diarize_penalty.py
```
