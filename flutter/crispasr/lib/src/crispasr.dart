import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

/// Helper: copy a NUL-terminated C string's raw bytes losslessly before freeing its result.
Uint8List _copyCStringBytes(Pointer<Utf8> ptr) {
  if (ptr == nullptr) return Uint8List(0);
  final u8 = ptr.cast<Uint8>();
  var len = 0;
  while (u8[len] != 0) {
    len++;
  }
  final out = Uint8List(len);
  for (var i = 0; i < len; i++) {
    out[i] = u8[i];
  }
  return out;
}

String _decodeCString(Pointer<Utf8> ptr, {bool allowMalformed = false}) {
  final bytes = _copyCStringBytes(ptr);
  if (bytes.isEmpty) return '';
  return utf8.decode(bytes, allowMalformed: allowMalformed);
}

bool _hasTs(int t0, int t1) => t0 >= 0 && t1 >= 0 && t1 >= t0;

/// A transcription segment with timing.
class Segment {
  final String text;
  final double start; // seconds
  final double end; // seconds
  final double noSpeechProb;
  final List<Word> words;

  Segment({
    required this.text,
    required this.start,
    required this.end,
    this.noSpeechProb = 0.0,
    this.words = const [],
  });

  @override
  String toString() =>
      '[${start.toStringAsFixed(1)}s - ${end.toStringAsFixed(1)}s] $text';
}

/// Word- / token-level timing, populated when
/// [TranscribeOptions.wordTimestamps] is true.
class Word {
  final String text;
  final double start; // seconds; -1 when timestamp unavailable
  final double end; // seconds; -1 when timestamp unavailable
  final double p; // token probability [0, 1]
  /// Top-N runner-up candidates for this token. Populated only when
  /// the caller asked for alt-token capture (`altN` > 0 on the
  /// session or `crispasr_params_set_alt_n` on the low-level path)
  /// AND the loaded libcrispasr is ≥ 0.5.13. Empty otherwise. Ordered
  /// descending by probability and the chosen token is not present.
  final List<AltToken> alts;

  const Word({
    required this.text,
    required this.start,
    required this.end,
    required this.p,
    this.alts = const [],
  });

  /// Whether this word has valid timestamps (`start`/`end` >= 0).
  /// Missing timestamps are preserved as -1, not -0.01, so callers can
  /// distinguish "no timing" from a genuine early timestamp.
  bool get hasTimestamps => start >= 0 && end >= 0;

  @override
  String toString() =>
      '${start.toStringAsFixed(2)}-${end.toStringAsFixed(2)} $text';
}

/// A single alternative-candidate suggestion. Surfaced for Whisper
/// greedy decode when `altN` > 0; lets transcript-editor UIs offer
/// tap-to-pick over ambiguous proper nouns / technical jargon.
class AltToken {
  /// The candidate's display text (already passed through the
  /// tokenizer's id→string mapping; for Whisper sub-word BPE this
  /// includes the leading-space marker when present).
  final String text;

  /// Softmax probability at the same decode step in `[0, 1]`.
  final double p;

  const AltToken({required this.text, required this.p});

  @override
  String toString() => '$text(${(p * 100).toStringAsFixed(1)}%)';
}

/// Native token metadata from the shared session (issue #549).
///
/// Backends that expose a token stream (whisper, some LLM decoders) populate
/// this; others return an empty list. Times are seconds, or -1 when unavailable
/// (never interpolate). Token text may contain a UTF-8 byte fragment:
/// concatenate [rawBytes] before decoding to reconstruct the transcript losslessly.
/// Returned pointers live until result free, so the wrapper copies before freeing.
class SessionToken {
  /// Display text decoded with replacement; valid text survives, malformed
  /// decoded bytes are replaced with U+FFFD. Join [rawBytes] before decoding
  /// when reconstructing losslessly (e.g. for CJK where a character may span
  /// multiple tokens).
  final String text;

  /// Raw UTF-8 bytes for this token, copied before result free. Lossless even
  /// when [text] needed replacement characters. Empty for backends without token
  /// output and on older libraries.
  final Uint8List rawBytes;

  /// Start time in seconds, or -1 when unavailable (never interpolate).
  final double start;

  /// End time in seconds, or -1 when unavailable.
  final double end;

  /// Token confidence in [0, 1], or -1 when unavailable.
  final double p;

  const SessionToken({
    required this.text,
    required this.rawBytes,
    required this.start,
    required this.end,
    required this.p,
  });

  /// Whether this token has valid timestamps.
  bool get hasTimestamps => start >= 0 && end >= 0;

  @override
  String toString() =>
      '${start.toStringAsFixed(2)}-${end.toStringAsFixed(2)} $text';
}

/// Result of [CrispASR.detectLanguage].
class LanguageDetection {
  /// ISO-639 code (e.g. `en`, `de`). Empty if detection failed.
  final String code;

  /// Posterior probability of the detected language, in [0, 1].
  /// Negative when the underlying call failed.
  final double probability;

  const LanguageDetection({required this.code, required this.probability});

  bool get ok => code.isNotEmpty && probability >= 0.0;
  @override
  String toString() =>
      'LanguageDetection($code, ${(probability * 100).toStringAsFixed(1)}%)';
}

/// PCM returned by [decodeAudioFile] — always 16 kHz mono float32.
class DecodedAudio {
  final Float32List samples;
  final int sampleRate;
  const DecodedAudio({required this.samples, required this.sampleRate});

  double get durationSeconds => samples.length / sampleRate;
}

/// Decode any WAV / MP3 / FLAC file to 16 kHz mono float32 PCM using
/// miniaudio shipped inside libwhisper. Cross-platform, no ffmpeg needed.
///
/// Throws when the loaded dylib is pre-0.4.1 (no `crispasr_audio_load`
/// symbol) or when the decoder can't handle the file (returns an error
/// code from the C helper).
DecodedAudio decodeAudioFile(String path, {String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_audio_load')) {
    throw UnsupportedError(
        'Audio decoder not available in the loaded CrispASR library — '
        'rebuild with 0.4.1+ helpers.');
  }

  final load = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Pointer<Pointer<Float>>, Pointer<Int32>,
          Pointer<Int32>),
      int Function(Pointer<Utf8>, Pointer<Pointer<Float>>, Pointer<Int32>,
          Pointer<Int32>)>(
    'crispasr_audio_load',
  );
  final free = lib.lookupFunction<Void Function(Pointer<Float>),
      void Function(Pointer<Float>)>('crispasr_audio_free');

  final pathPtr = path.toNativeUtf8();
  final pcmOut = calloc<Pointer<Float>>();
  final nOut = calloc<Int32>();
  final srOut = calloc<Int32>();

  try {
    final rc = load(pathPtr, pcmOut, nOut, srOut);
    if (rc != 0) {
      throw Exception('crispasr_audio_load failed (code $rc) for $path');
    }
    final ptr = pcmOut.value;
    final n = nOut.value;
    final sr = srOut.value;
    if (ptr == nullptr || n <= 0) {
      throw Exception('Audio decoded to empty buffer: $path');
    }
    // Copy the native float* into a Dart-owned Float32List so we can
    // free the native buffer now and not worry about lifetime.
    final copy = Float32List(n);
    final srcView = ptr.asTypedList(n);
    copy.setAll(0, srcView);
    return DecodedAudio(samples: copy, sampleRate: sr > 0 ? sr : 16000);
  } finally {
    if (pcmOut.value != nullptr) free(pcmOut.value);
    calloc.free(pathPtr);
    calloc.free(pcmOut);
    calloc.free(nOut);
    calloc.free(srOut);
  }
}

/// Result of [detectTextLanguage]: the model's native language label
/// (ISO 639-1 for CLD3; GlotLID emits `xxx_Script` codes) + a confidence
/// in [0, 1].
class TextLanguage {
  final String code;
  final double confidence;
  const TextLanguage(this.code, this.confidence);
  @override
  String toString() => 'TextLanguage($code, ${confidence.toStringAsFixed(3)})';
}

/// Identify the language of [text] in-process via CrispASR's text-LID
/// C-ABI (`crispasr_text_detect_language`, wrapping the CLD3 / GlotLID
/// `text_lid_dispatch` façade). One-shot: loads [modelPath] (e.g. a
/// `cld3-*.gguf`), predicts, frees — fine for the occasional
/// "what language is this transcript?" call; open a persistent handle
/// on the C side if you ever need high-throughput batch LID.
///
/// Returns null when the loaded library predates the symbol or detection
/// fails (the C side returns a non-zero status). Distinct from
/// [CrispASR.detectLanguage] / [LidService], which run AUDIO LID on PCM.
TextLanguage? detectTextLanguage(
  String text,
  String modelPath, {
  int nThreads = 1,
  String? libPath,
}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_text_detect_language')) return null;
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Pointer<Utf8>, Int32, Pointer<Utf8>, Int32,
          Pointer<Float>),
      int Function(Pointer<Utf8>, Pointer<Utf8>, int, Pointer<Utf8>, int,
          Pointer<Float>)>('crispasr_text_detect_language');

  final textPtr = text.toNativeUtf8();
  final modelPtr = modelPath.toNativeUtf8();
  const cap = 64; // a language label is a handful of bytes; 64 is ample
  final labelBuf = calloc<Uint8>(cap);
  final confOut = calloc<Float>();
  try {
    final rc =
        fn(textPtr, modelPtr, nThreads, labelBuf.cast<Utf8>(), cap, confOut);
    if (rc != 0) return null;
    final label = labelBuf.cast<Utf8>().toDartString();
    if (label.isEmpty) return null;
    return TextLanguage(label, confOut.value);
  } finally {
    calloc.free(textPtr);
    calloc.free(modelPtr);
    calloc.free(labelBuf);
    calloc.free(confOut);
  }
}

/// One ASR segment passed in to [diarizeSegments]. Callers fill [t0] and
/// [t1] (seconds) from the upstream transcribe result; the diarizer
/// writes the zero-based speaker index into [speaker] (`-1` means the
/// method had no info to pick).
class DiarizeSegment {
  final double t0;
  final double t1;
  int speaker;
  DiarizeSegment({required this.t0, required this.t1, this.speaker = -1});
}

/// One audio-derived speaker turn returned by FoxNose.
///
/// Times are seconds on the same absolute timeline as [DiarizeSegment].
class DiarizeTurn {
  final double t0;
  final double t1;
  final int speaker;
  const DiarizeTurn(
      {required this.t0, required this.t1, required this.speaker});
}

// FFI uses the target C ABI's pointer width/alignment, including 32-bit builds.
final class _DiarizeSpanAbi extends Struct {
  @Int64()
  external int t0;
  @Int64()
  external int t1;
  @Int32()
  external int speaker;
  @Int32()
  external int padding;
}

final class _DiarizeOptionsAbi extends Struct {
  @Int32()
  external int method;
  @Int32()
  external int threads;
  @Int64()
  external int sliceOffset;
  external Pointer<Utf8> model;
  external Pointer<Utf8> embedder;
  @Int32()
  external int minSpeakers;
  @Int32()
  external int maxSpeakers;
  @Int32()
  external int numSpeakers;
  @Int32()
  external int padding;
}

enum DiarizeMethod {
  /// Stereo only. |L| vs |R| energy per segment, 1.1× margin.
  energy,

  /// Stereo only. TDOA via cross-correlation, ±5 ms search window.
  xcorr,

  /// Mono-friendly. Alternates 0/1 every time the inter-segment gap
  /// exceeds 600 ms.
  vadTurns,

  /// Mono-friendly, ML-based. Runs the GGUF pyannote segmentation net.
  /// Requires [pyannoteModelPath].
  pyannote,

  /// Mono-friendly, ML-based (#324): WeSpeaker embeddings + spectral
  /// clustering (the FoxNose recipe). Requires [foxnoseEmbedderPath].
  foxNose,

  /// Mono-friendly, ML-based (#466): NVIDIA Nemotron-3-Diarization, a
  /// streaming Sortformer v3 that derives speaker turns from the audio.
  /// Requires [sortformerModelPath]. Index 5 = the C ABI's method number,
  /// which is what this enum's order encodes — append only.
  sortformer,
}

/// Assign a speaker index to each of [segs], based on the selected
/// [method], mutating each [DiarizeSegment.speaker] in place.
///
/// `left` is mono PCM for mono-only methods, otherwise the left channel
/// of a stereo pair. When `isStereo` is true, `right` must point at the
/// right channel. All PCM is 16 kHz float32.
///
/// Returns `true` on success. The only failure cases are the
/// model-backed methods ([DiarizeMethod.pyannote], [DiarizeMethod.foxNose],
/// [DiarizeMethod.sortformer]) when their GGUF model can't be loaded — all other methods always
/// succeed (they may leave individual segments with `speaker = -1` when
/// they had no information to decide).
///
/// `sliceT0` is the absolute start time (seconds) of the PCM buffer
/// within the original audio, so absolute segment times in [DiarizeSegment]
/// can be mapped back to sample indices.
///
/// [foxnoseEmbedderPath] (required for [DiarizeMethod.foxNose]) is the
/// WeSpeaker embedder GGUF; [minSpeakers] / [maxSpeakers] bound the
/// automatic speaker-count estimation (0 keeps the library defaults 1 / 8)
/// and [numSpeakers] > 0 pins the count and skips estimation.
///
/// [sortformerModelPath] (required for [DiarizeMethod.sortformer]) is the
/// Nemotron-3-Diarization GGUF. The C ABI reads it from the same struct
/// field as the pyannote model. The FFI struct follows the target pointer width.
///
/// When [outTurns] is supplied, the function calls the CrispASR 0.8.30+
/// turn-returning ABI and replaces that list with the audio-derived turns
/// of FoxNose or Sortformer. Other methods leave it empty.
bool diarizeSegments({
  required List<DiarizeSegment> segs,
  required Float32List left,
  Float32List? right,
  bool isStereo = false,
  DiarizeMethod method = DiarizeMethod.vadTurns,
  String? pyannoteModelPath,
  int nThreads = 4,
  double sliceT0 = 0.0,
  String? foxnoseEmbedderPath,
  String? sortformerModelPath,
  int minSpeakers = 0,
  int maxSpeakers = 0,
  int numSpeakers = 0,
  List<DiarizeTurn>? outTurns,
  DynamicLibrary? lib,
}) {
  outTurns?.clear();
  if (segs.isEmpty || left.isEmpty) return true;
  if (isStereo && (right == null || right.length != left.length)) {
    throw ArgumentError('Stereo channels must have equal lengths');
  }
  if (!sliceT0.isFinite ||
      nThreads < 1 ||
      minSpeakers < 0 ||
      maxSpeakers < 0 ||
      numSpeakers < 0) {
    throw ArgumentError(
        'Invalid diarization offset, threads or speaker counts');
  }
  for (final seg in segs) {
    if (!seg.t0.isFinite || !seg.t1.isFinite || seg.t1 < seg.t0) {
      throw ArgumentError('Segment times must be finite and ordered');
    }
  }
  lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
  final arena = Arena();
  try {
    final n = left.length;
    final leftPtr = arena<Float>(n)..asTypedList(n).setAll(0, left);
    final rightPtr = isStereo
        ? (arena<Float>(n)..asTypedList(n).setAll(0, right!))
        : leftPtr;
    final segments = arena<_DiarizeSpanAbi>(segs.length);
    for (var i = 0; i < segs.length; i++) {
      segments[i].t0 = (segs[i].t0 * 100).round();
      segments[i].t1 = (segs[i].t1 * 100).round();
      segments[i].speaker = segs[i].speaker;
    }
    final opts = arena<_DiarizeOptionsAbi>();
    opts.ref.method = method.index;
    opts.ref.threads = nThreads;
    opts.ref.sliceOffset = (sliceT0 * 100).round();
    final modelPath = switch (method) {
      DiarizeMethod.pyannote => pyannoteModelPath,
      DiarizeMethod.sortformer => sortformerModelPath,
      _ => null,
    };
    opts.ref.model = modelPath == null || modelPath.isEmpty
        ? nullptr
        : modelPath.toNativeUtf8(allocator: arena);
    opts.ref.embedder = method == DiarizeMethod.foxNose &&
            foxnoseEmbedderPath != null &&
            foxnoseEmbedderPath.isNotEmpty
        ? foxnoseEmbedderPath.toNativeUtf8(allocator: arena)
        : nullptr;
    opts.ref.minSpeakers = minSpeakers;
    opts.ref.maxSpeakers = maxSpeakers;
    opts.ref.numSpeakers = numSpeakers;
    var rc = 0;
    if (outTurns == null) {
      final fn = lib.lookupFunction<
          Int32 Function(Pointer<Float>, Pointer<Float>, Int32, Int32,
              Pointer<_DiarizeSpanAbi>, Int32, Pointer<_DiarizeOptionsAbi>),
          int Function(
              Pointer<Float>,
              Pointer<Float>,
              int,
              int,
              Pointer<_DiarizeSpanAbi>,
              int,
              Pointer<_DiarizeOptionsAbi>)>('crispasr_diarize_segments_abi');
      rc = fn(
          leftPtr, rightPtr, n, isStereo ? 1 : 0, segments, segs.length, opts);
    } else {
      final fn = lib.lookupFunction<
          Int32 Function(
              Pointer<Float>,
              Pointer<Float>,
              Int32,
              Int32,
              Pointer<_DiarizeSpanAbi>,
              Int32,
              Pointer<_DiarizeOptionsAbi>,
              Pointer<_DiarizeSpanAbi>,
              Int32,
              Pointer<Int32>),
          int Function(
              Pointer<Float>,
              Pointer<Float>,
              int,
              int,
              Pointer<_DiarizeSpanAbi>,
              int,
              Pointer<_DiarizeOptionsAbi>,
              Pointer<_DiarizeSpanAbi>,
              int,
              Pointer<Int32>)>('crispasr_diarize_segments_turns_abi');
      var cap = ((n + 7999) ~/ 8000) + segs.length + 16;
      for (var attempt = 0; attempt < 2; attempt++) {
        final turns = arena<_DiarizeSpanAbi>(cap);
        final count = arena<Int32>();
        rc = fn(leftPtr, rightPtr, n, isStereo ? 1 : 0, segments, segs.length,
            opts, turns, cap, count);
        if (rc == 2 && attempt == 0 && count.value > cap) {
          cap = count.value;
          continue;
        }
        if (rc == 0) {
          if (count.value < 0 || count.value > cap) {
            throw StateError('Invalid native diarization turn count');
          }
          for (var i = 0; i < count.value; i++) {
            outTurns.add(DiarizeTurn(
                t0: turns[i].t0 / 100.0,
                t1: turns[i].t1 / 100.0,
                speaker: turns[i].speaker));
          }
        }
        break;
      }
    }
    if (rc == 0) {
      for (var i = 0; i < segs.length; i++) {
        segs[i].speaker = segments[i].speaker;
      }
    }
    return rc == 0;
  } finally {
    arena.releaseAll();
  }
}

/// A registry entry returned by [registryLookup] / [registryLookupByFilename].
class RegistryEntry {
  final String filename;
  final String url;
  final String approxSize;
  const RegistryEntry({
    required this.filename,
    required this.url,
    required this.approxSize,
  });
}

/// Role of one artifact in a canonical model download bundle.
enum RegistryArtifactKind { primary, companion, extra }

/// One file in a backend's canonical default download bundle.
class RegistryArtifact {
  final RegistryArtifactKind kind;
  final String filename;
  final String url;
  final String approxSize;
  const RegistryArtifact({
    required this.kind,
    required this.filename,
    required this.url,
    required this.approxSize,
  });
}

/// The exact artifact bundle downloaded by `-m auto`.
class RegistryBundle {
  final String backend;
  final String license;
  final bool requiresAcceptance;
  final List<RegistryArtifact> artifacts;
  const RegistryBundle({
    required this.backend,
    required this.license,
    required this.requiresAcceptance,
    required this.artifacts,
  });
}

/// Look up the canonical GGUF for a backend (whisper, parakeet, canary,
/// voxtral, voxtral4b, granite, qwen3, cohere, nemotron, gigaam, wav2vec2).
/// Returns null on miss.
RegistryEntry? registryLookup(String backend, {DynamicLibrary? lib}) =>
    _registryCall('crispasr_registry_lookup_abi', backend, lib);

/// Look up the canonical GGUF by filename (exact match or substring).
/// Useful when a user-supplied filename isn't cached yet and we want to
/// suggest a download URL.
RegistryEntry? registryLookupByFilename(String filename,
        {DynamicLibrary? lib}) =>
    _registryCall('crispasr_registry_lookup_by_filename_abi', filename, lib);

/// Return the backend's exact canonical `-m auto` artifact bundle.
/// No preferred quant is applied. Returns null for an unknown backend.
RegistryBundle? registryDefaultBundle(String backend, {DynamicLibrary? lib}) {
  if (backend.isEmpty) return null;
  lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
  const infoSymbol = 'crispasr_registry_default_bundle_info_abi';
  const artifactSymbol = 'crispasr_registry_default_bundle_artifact_abi';
  if (!lib.providesSymbol(infoSymbol) || !lib.providesSymbol(artifactSymbol)) {
    return null;
  }

  final backendPtr = backend.toNativeUtf8();
  final canonicalBuf = calloc<Uint8>(256);
  final licenseBuf = calloc<Uint8>(1024);
  final requiresAcceptancePtr = calloc<Int32>();
  final info = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Pointer<Uint8>, Int32, Pointer<Uint8>,
          Int32, Pointer<Int32>),
      int Function(Pointer<Utf8>, Pointer<Uint8>, int, Pointer<Uint8>, int,
          Pointer<Int32>)>(infoSymbol);
  try {
    final count = info(
        backendPtr, canonicalBuf, 256, licenseBuf, 1024, requiresAcceptancePtr);
    if (count == 0) return null;
    if (count < 0) {
      throw StateError('Default registry bundle lookup failed (rc=$count).');
    }

    final artifactFn = lib.lookupFunction<
        Int32 Function(Pointer<Utf8>, Int32, Pointer<Int32>, Pointer<Uint8>,
            Int32, Pointer<Uint8>, Int32, Pointer<Uint8>, Int32),
        int Function(Pointer<Utf8>, int, Pointer<Int32>, Pointer<Uint8>, int,
            Pointer<Uint8>, int, Pointer<Uint8>, int)>(artifactSymbol);
    final artifacts = <RegistryArtifact>[];
    for (var index = 0; index < count; index++) {
      final kindPtr = calloc<Int32>();
      final filenameBuf = calloc<Uint8>(256);
      final urlBuf = calloc<Uint8>(2048);
      final sizeBuf = calloc<Uint8>(64);
      try {
        final rc = artifactFn(backendPtr, index, kindPtr, filenameBuf, 256,
            urlBuf, 2048, sizeBuf, 64);
        if (rc != 0 || kindPtr.value < 0 || kindPtr.value > 2) {
          throw StateError('Default registry bundle artifact $index failed '
              '(rc=$rc, kind=${kindPtr.value}).');
        }
        artifacts.add(RegistryArtifact(
          kind: RegistryArtifactKind.values[kindPtr.value],
          filename: filenameBuf.cast<Utf8>().toDartString(),
          url: urlBuf.cast<Utf8>().toDartString(),
          approxSize: sizeBuf.cast<Utf8>().toDartString(),
        ));
      } finally {
        calloc.free(kindPtr);
        calloc.free(filenameBuf);
        calloc.free(urlBuf);
        calloc.free(sizeBuf);
      }
    }
    return RegistryBundle(
      backend: canonicalBuf.cast<Utf8>().toDartString(),
      license: licenseBuf.cast<Utf8>().toDartString(),
      requiresAcceptance: requiresAcceptancePtr.value != 0,
      artifacts: List.unmodifiable(artifacts),
    );
  } finally {
    calloc.free(backendPtr);
    calloc.free(canonicalBuf);
    calloc.free(licenseBuf);
    calloc.free(requiresAcceptancePtr);
  }
}

/// Every backend name in the registry, in declaration order. Each name
/// can be passed back to [registryLookup] for full details.
List<String> listKnownModels({DynamicLibrary? lib}) {
  lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_registry_list_backends_abi')) {
    return const [];
  }
  final fn = lib.lookupFunction<Int32 Function(Pointer<Uint8>, Int32),
      int Function(Pointer<Uint8>, int)>('crispasr_registry_list_backends_abi');
  final buf = calloc<Uint8>(8192);
  try {
    final n = fn(buf, 8192);
    if (n < 0) return const [];
    return buf
        .cast<Utf8>()
        .toDartString()
        .split(',')
        .where((s) => s.isNotEmpty)
        .toList(growable: false);
  } finally {
    calloc.free(buf);
  }
}

RegistryEntry? _registryCall(String sym, String key, DynamicLibrary? lib) {
  if (key.isEmpty) return null;
  lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
  final keyPtr = key.toNativeUtf8();
  final fnBuf = calloc<Uint8>(256);
  final urlBuf = calloc<Uint8>(512);
  final sizeBuf = calloc<Uint8>(32);
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Pointer<Uint8>, Int32, Pointer<Uint8>,
          Int32, Pointer<Uint8>, Int32),
      int Function(Pointer<Utf8>, Pointer<Uint8>, int, Pointer<Uint8>, int,
          Pointer<Uint8>, int)>(sym);
  final rc = fn(keyPtr, fnBuf, 256, urlBuf, 512, sizeBuf, 32);
  RegistryEntry? out;
  if (rc == 0) {
    out = RegistryEntry(
      filename: fnBuf.cast<Utf8>().toDartString(),
      url: urlBuf.cast<Utf8>().toDartString(),
      approxSize: sizeBuf.cast<Utf8>().toDartString(),
    );
  }
  calloc.free(keyPtr);
  calloc.free(fnBuf);
  calloc.free(urlBuf);
  calloc.free(sizeBuf);
  return out;
}

// ===========================================================================
// Microphone capture (PLAN #62d) — cross-platform live PCM via miniaudio.
// ===========================================================================

typedef _MicCallbackNative = Void Function(
    Pointer<Float> pcm, Int32 nSamples, Pointer<Void> userdata);

/// Library-level microphone handle. The user-supplied callback is
/// invoked from miniaudio's audio thread with mono float32 PCM in
/// [-1, 1]. Keep the callback short and non-blocking.
class Mic {
  final DynamicLibrary _lib;
  Pointer<Void> _handle;
  // Hold the ctypes-style native callback alive for the lifetime of
  // the Mic; if it's GC'd, miniaudio will crash.
  late final NativeCallable<_MicCallbackNative> _trampoline;
  bool _started = false;

  Mic._(this._lib, this._handle, this._trampoline);

  /// Open the default capture device. `sampleRate=16000` matches every
  /// ASR backend. `channels=1` for mono (recommended).
  static Mic open({
    required void Function(Float32List pcm) callback,
    int sampleRate = 16000,
    int channels = 1,
    DynamicLibrary? lib,
  }) {
    lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
    if (!lib.providesSymbol('crispasr_mic_open')) {
      throw UnsupportedError('mic API not present in this libcrispasr build');
    }
    final trampoline = NativeCallable<_MicCallbackNative>.listener(
        (Pointer<Float> pcm, int n, Pointer<Void> _) {
      // Audio thread → main isolate via NativeCallable.listener.
      final view = pcm.asTypedList(n);
      final copy = Float32List.fromList(view); // detach from miniaudio's buffer
      try {
        callback(copy);
      } catch (e) {
        // ignore — audio thread mustn't propagate exceptions
      }
    });
    final fn = lib.lookupFunction<
        Pointer<Void> Function(Int32, Int32,
            Pointer<NativeFunction<_MicCallbackNative>>, Pointer<Void>),
        Pointer<Void> Function(
            int,
            int,
            Pointer<NativeFunction<_MicCallbackNative>>,
            Pointer<Void>)>('crispasr_mic_open');
    final h = fn(sampleRate, channels, trampoline.nativeFunction, nullptr);
    if (h == nullptr) {
      trampoline.close();
      throw Exception('crispasr_mic_open failed');
    }
    return Mic._(lib, h, trampoline);
  }

  void start() {
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_mic_start');
    final rc = fn(_handle);
    if (rc != 0) throw Exception('mic_start failed (rc=$rc)');
    _started = true;
  }

  void stop() {
    if (!_started) return;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_mic_stop');
    fn(_handle);
    _started = false;
  }

  void close() {
    if (_handle == nullptr) return;
    stop();
    final fn = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>('crispasr_mic_close');
    fn(_handle);
    _handle = nullptr;
    _trampoline.close();
  }
}

/// Human-readable name of the default capture device, or empty string
/// if no input device is available.
String micDefaultDeviceName({DynamicLibrary? lib}) {
  lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_mic_default_device_name')) return '';
  final fn =
      lib.lookupFunction<Pointer<Utf8> Function(), Pointer<Utf8> Function()>(
          'crispasr_mic_default_device_name');
  final p = fn();
  if (p == nullptr) return '';
  return p.toDartString();
}

/// Download [filename] from [url] into the CrispASR cache (or return
/// the cached path if it's already present). Returns the absolute path
/// or null on failure.
///
/// [cacheDirOverride] defaults to the platform cache dir
/// (`~/.cache/crispasr` on POSIX). Flutter / mobile callers that want
/// a sandbox-friendly directory should pass their own.
String? cacheEnsureFile(
  String filename,
  String url, {
  bool quiet = false,
  String? cacheDirOverride,
  DynamicLibrary? lib,
}) {
  if (filename.isEmpty || url.isEmpty) return null;
  lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
  final fnPtr = filename.toNativeUtf8();
  final urlPtr = url.toNativeUtf8();
  final ovPtr = (cacheDirOverride ?? '').toNativeUtf8();
  final outBuf = calloc<Uint8>(2048);
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Pointer<Utf8>, Int32, Pointer<Utf8>,
          Pointer<Uint8>, Int32),
      int Function(Pointer<Utf8>, Pointer<Utf8>, int, Pointer<Utf8>,
          Pointer<Uint8>, int)>('crispasr_cache_ensure_file_abi');
  final rc = fn(fnPtr, urlPtr, quiet ? 1 : 0, ovPtr, outBuf, 2048);
  final path = rc == 0 ? outBuf.cast<Utf8>().toDartString() : null;
  calloc.free(fnPtr);
  calloc.free(urlPtr);
  calloc.free(ovPtr);
  calloc.free(outBuf);
  return path;
}

/// Return the CrispASR cache directory (creating it if missing).
String? cacheDir({String? override, DynamicLibrary? lib}) {
  lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
  final ovPtr = (override ?? '').toNativeUtf8();
  final outBuf = calloc<Uint8>(2048);
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Pointer<Uint8>, Int32),
      int Function(
          Pointer<Utf8>, Pointer<Uint8>, int)>('crispasr_cache_dir_abi');
  final rc = fn(ovPtr, outBuf, 2048);
  final dir = rc == 0 ? outBuf.cast<Utf8>().toDartString() : null;
  calloc.free(ovPtr);
  calloc.free(outBuf);
  return dir;
}

/// Measured original codepoint; start/end are seconds.
class AlignedCharacter {
  final String text;
  final double start;
  final double end;
  const AlignedCharacter(
      {required this.text, required this.start, required this.end});
}

/// One word and optional measured character spans returned by [alignWords].
class AlignedWord {
  final List<AlignedCharacter> characters;
  final String text;
  final double start; // seconds
  final double end;
  const AlignedWord(
      {required this.text,
      required this.start,
      required this.end,
      this.characters = const []});
}

/// CTC / forced-alignment word timings for a transcript + audio pair.
///
/// `alignerModel` picks the backend by filename convention: any path
/// containing "forced-aligner" / "qwen3-fa" / "qwen3-forced" routes to
/// the Qwen3-ForcedAligner path. Wav2vec2/HuBERT/data2vec models use
/// their own CTC vocabulary; remaining models use canary-ctc. Supported
/// original codepoints have measured character spans. Romanized words
/// and other aligner families return an empty character list.
///
/// `tOffset` (seconds) is added to every word's start/end so the
/// returned timings are absolute against the original audio.
List<AlignedWord> alignWords({
  required String alignerModel,
  required String transcript,
  required Float32List pcm,
  double tOffset = 0.0,
  int nThreads = 4,
  DynamicLibrary? lib,
}) {
  if (alignerModel.isEmpty || transcript.isEmpty || pcm.isEmpty) {
    return const [];
  }
  lib ??= DynamicLibrary.open(CrispASR.defaultLibName());

  final samples = calloc<Float>(pcm.length);
  for (var i = 0; i < pcm.length; i++) {
    samples[i] = pcm[i];
  }
  final modelPtr = alignerModel.toNativeUtf8();
  final txtPtr = transcript.toNativeUtf8();

  final fn = lib.lookupFunction<
      Pointer<Void> Function(
          Pointer<Utf8>, Pointer<Utf8>, Pointer<Float>, Int32, Int64, Int32),
      Pointer<Void> Function(Pointer<Utf8>, Pointer<Utf8>, Pointer<Float>, int,
          int, int)>('crispasr_align_words_abi');
  final res = fn(
      modelPtr, txtPtr, samples, pcm.length, (tOffset * 100).round(), nThreads);

  calloc.free(samples);
  calloc.free(modelPtr);
  calloc.free(txtPtr);

  if (res == nullptr) return const [];

  final nFn = lib.lookupFunction<Int32 Function(Pointer<Void>),
      int Function(Pointer<Void>)>('crispasr_align_result_n_words');
  final textFn = lib.lookupFunction<
      Pointer<Utf8> Function(Pointer<Void>, Int32),
      Pointer<Utf8> Function(
          Pointer<Void>, int)>('crispasr_align_result_word_text');
  final t0Fn = lib.lookupFunction<Int64 Function(Pointer<Void>, Int32),
      int Function(Pointer<Void>, int)>('crispasr_align_result_word_t0');
  final t1Fn = lib.lookupFunction<Int64 Function(Pointer<Void>, Int32),
      int Function(Pointer<Void>, int)>('crispasr_align_result_word_t1');
  final freeFn = lib.lookupFunction<Void Function(Pointer<Void>),
      void Function(Pointer<Void>)>('crispasr_align_result_free');

  final ncFn = lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
      int Function(Pointer<Void>, int)>('crispasr_align_result_n_characters');
  final cpFn = lib.lookupFunction<
      Pointer<Utf8> Function(Pointer<Void>, Int32, Int32),
      Pointer<Utf8> Function(
          Pointer<Void>, int, int)>('crispasr_align_result_character_text');
  final c0Fn = lib.lookupFunction<
      Int64 Function(Pointer<Void>, Int32, Int32),
      int Function(
          Pointer<Void>, int, int)>('crispasr_align_result_character_t0');
  final c1Fn = lib.lookupFunction<
      Int64 Function(Pointer<Void>, Int32, Int32),
      int Function(
          Pointer<Void>, int, int)>('crispasr_align_result_character_t1');
  final n = nFn(res);
  final out = <AlignedWord>[];
  for (var i = 0; i < n; i++) {
    final tp = textFn(res, i);
    final t = tp == nullptr ? '' : tp.toDartString();
    final characters = <AlignedCharacter>[];
    for (var j = 0; j < ncFn(res, i); j++) {
      final cp = cpFn(res, i, j);
      characters.add(AlignedCharacter(
          text: cp == nullptr ? '' : cp.toDartString(),
          start: c0Fn(res, i, j) / 100.0,
          end: c1Fn(res, i, j) / 100.0));
    }
    out.add(AlignedWord(
      characters: characters,
      text: t,
      start: t0Fn(res, i) / 100.0,
      end: t1Fn(res, i) / 100.0,
    ));
  }
  freeFn(res);
  return out;
}

/// Experimental Qwen Ultra local-head word alignment on CPU.
///
/// Both converted base [alignerModel] and local [headModel] GGUFs are required.
/// [pcm] must contain 1 to 1,920,000 mono 16 kHz samples (at most 120 seconds).
/// Returned words own their UTF-8 text and retain double-precision seconds;
/// character spans are empty. This does not qualify other languages or GPUs.
///
/// Throws [ArgumentError] for invalid input or missing native ABI symbols,
/// [StateError] for native failure or an invalid result count, and
/// [FormatException] for malformed native UTF-8. A successful empty result
/// returns an empty list. All native buffers are released on these paths.
List<AlignedWord> alignWordsUltra({
  required String alignerModel,
  required String headModel,
  required String transcript,
  required Float32List pcm,
  int nThreads = 4,
  DynamicLibrary? lib,
}) {
  for (final text in [alignerModel, headModel, transcript]) {
    if (text.isEmpty || text.contains('\u0000')) {
      throw ArgumentError(
          'Alignment paths and transcript must be nonempty and contain no NUL');
    }
  }
  if (pcm.isEmpty || pcm.length > 120 * 16000) {
    throw ArgumentError(
        'Ultra alignment requires 1 to 1920000 mono 16 kHz samples');
  }
  if (nThreads < -2147483648 || nThreads > 2147483647) {
    throw ArgumentError.value(nThreads, 'nThreads', 'must fit int32');
  }
  lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
  // Resolve the complete interface before allocating or invoking native code.
  final align = lib.lookupFunction<
      Pointer<Void> Function(Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>,
          Pointer<Float>, Int32, Int32),
      Pointer<Void> Function(Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>,
          Pointer<Float>, int, int)>('crispasr_align_words_ultra_abi');
  final count = lib.lookupFunction<Int32 Function(Pointer<Void>),
      int Function(Pointer<Void>)>('crispasr_ultra_align_result_n_words');
  final text = lib.lookupFunction<
      Pointer<Utf8> Function(Pointer<Void>, Int32),
      Pointer<Utf8> Function(
          Pointer<Void>, int)>('crispasr_ultra_align_result_word_text');
  final start = lib.lookupFunction<
      Double Function(Pointer<Void>, Int32),
      double Function(
          Pointer<Void>, int)>('crispasr_ultra_align_result_word_start_ms');
  final end = lib.lookupFunction<
      Double Function(Pointer<Void>, Int32),
      double Function(
          Pointer<Void>, int)>('crispasr_ultra_align_result_word_end_ms');
  final free = lib.lookupFunction<Void Function(Pointer<Void>),
      void Function(Pointer<Void>)>('crispasr_ultra_align_result_free');
  final arena = Arena();
  try {
    final samples = arena<Float>(pcm.length);
    samples.asTypedList(pcm.length).setAll(0, pcm);
    final result = align(
        alignerModel.toNativeUtf8(allocator: arena),
        headModel.toNativeUtf8(allocator: arena),
        transcript.toNativeUtf8(allocator: arena),
        samples,
        pcm.length,
        nThreads);
    if (result == nullptr) throw StateError('Ultra alignment failed');
    try {
      final n = count(result);
      if (n < 0) throw StateError('Invalid native alignment word count');
      return List<AlignedWord>.generate(
          n,
          (i) => AlignedWord(
              text: _decodeCString(text(result, i)),
              start: start(result, i) / 1000.0,
              end: end(result, i) / 1000.0));
    } finally {
      free(result);
    }
  } finally {
    arena.releaseAll();
  }
}

/// Language identification result from [detectLanguagePcm]. `langCode`
/// is an ISO 639-1 code ("en", "de", …) or empty on failure.
class LidResult {
  final String langCode;
  final double confidence;
  const LidResult({required this.langCode, required this.confidence});
  bool get isEmpty => langCode.isEmpty;
}

enum LidMethod {
  /// Whisper encoder + language head on a multilingual ggml-*.bin model.
  /// Reuses any multilingual ggml-tiny / base / small / medium / large
  /// file already on disk — no separate LID model to download.
  whisper,

  /// GGUF-packed Silero 95-language classifier (~16 MB). Fast, no GPU
  /// required. Recommended default when the user has the
  /// `silero-lid-lang95-f32.gguf` (or legacy `silero-lang95-v1-f16.gguf`)
  /// on disk.
  silero,

  /// FireRed-LID 120-language Transformer (~300 MB). Higher coverage
  /// than Silero, especially on low-resource languages. Routes through
  /// the same `crispasr_detect_language_pcm` C ABI; needs
  /// `firered-lid-f16.gguf` on disk.
  firered,

  /// ECAPA-TDNN 107-language LID (~42 MB, speechbrain/lang-id-voxlingua107).
  /// Strong on noisy / accented speech; faster than FireRed.
  /// Needs `ecapa-lid-107-f16.gguf` on disk.
  ecapa,
}

/// Run LID on a 16 kHz mono [pcm] buffer using the method in
/// [method]. [modelPath] must point to a concrete file on disk (the
/// whisper ggml-*.bin or the Silero GGUF); auto-download is the
/// caller's responsibility.
///
/// Returns an empty [LidResult] on failure.
LidResult detectLanguagePcm({
  required Float32List pcm,
  required LidMethod method,
  required String modelPath,
  int nThreads = 4,
  bool useGpu = false,
  int gpuDevice = 0,
  bool flashAttn = true,
  DynamicLibrary? lib,
}) {
  if (pcm.isEmpty || modelPath.isEmpty) {
    return const LidResult(langCode: '', confidence: -1);
  }
  lib ??= DynamicLibrary.open(CrispASR.defaultLibName());

  final samples = calloc<Float>(pcm.length);
  for (var i = 0; i < pcm.length; i++) {
    samples[i] = pcm[i];
  }
  final pathPtr = modelPath.toNativeUtf8();
  final outBuf = calloc<Uint8>(16);
  final outConf = calloc<Float>();

  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Float>, Int32, Int32, Pointer<Utf8>, Int32, Int32,
          Int32, Int32, Pointer<Uint8>, Int32, Pointer<Float>),
      int Function(Pointer<Float>, int, int, Pointer<Utf8>, int, int, int, int,
          Pointer<Uint8>, int, Pointer<Float>)>('crispasr_detect_language_pcm');
  final rc = fn(samples, pcm.length, method.index, pathPtr, nThreads,
      useGpu ? 1 : 0, gpuDevice, flashAttn ? 1 : 0, outBuf, 16, outConf);

  String code = '';
  double conf = -1;
  if (rc == 0) {
    code = outBuf.cast<Utf8>().toDartString();
    conf = outConf.value;
  }

  calloc.free(samples);
  calloc.free(pathPtr);
  calloc.free(outBuf);
  calloc.free(outConf);

  return LidResult(langCode: code, confidence: conf);
}

/// RNNoise-based audio enhancement (transcribe pre-step).
///
/// Returns a fresh [Float32List] of the same length as [pcm] with the
/// denoiser applied. [pcm] must be 16 kHz mono float32 in `[-1, 1]`;
/// the wrapper upsamples to 48 kHz internally to run RNNoise's
/// 480-sample frame loop and downsamples back. State is allocated
/// per call inside libcrispasr, so this is safe to invoke from
/// concurrent worker isolates.
///
/// Throws [UnsupportedError] when the loaded dylib predates 0.5.12
/// (i.e. doesn't expose `crispasr_enhance_audio_rnnoise`), letting
/// callers graceful-degrade to the un-enhanced PCM.
Float32List enhanceAudioRnnoise(
  Float32List pcm, {
  DynamicLibrary? lib,
}) {
  if (pcm.isEmpty) return Float32List(0);

  lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_enhance_audio_rnnoise')) {
    throw UnsupportedError(
        'crispasr_enhance_audio_rnnoise not present in this libcrispasr build — '
        'rebuild against CrispASR 0.5.12+');
  }

  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Float>, Int32, Pointer<Float>, Int32),
      int Function(Pointer<Float>, int, Pointer<Float>,
          int)>('crispasr_enhance_audio_rnnoise');

  final inBuf = calloc<Float>(pcm.length);
  final outBuf = calloc<Float>(pcm.length);
  try {
    for (var i = 0; i < pcm.length; i++) {
      inBuf[i] = pcm[i];
    }
    final rc = fn(inBuf, pcm.length, outBuf, pcm.length);
    if (rc != 0) {
      throw StateError('crispasr_enhance_audio_rnnoise failed (rc=$rc)');
    }
    final out = Float32List(pcm.length);
    for (var i = 0; i < pcm.length; i++) {
      out[i] = outBuf[i];
    }
    return out;
  } finally {
    calloc.free(inBuf);
    calloc.free(outBuf);
  }
}

/// Lightweight wrappers for missing utility entry points (header census).
///
/// These are intentionally minimal - they probe symbol presence and fall back
/// gracefully so an older library never throws at import time. The heavy
/// native work stays in the existing validated surfaces.

/// Version string reported by the loaded libcrispasr (CRISPASR_SHARED build).
/// Returns empty string when the symbol is absent (pre-0.7.0 builds).
String cApiVersion({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_c_api_version')) return '';
  final fn =
      lib.lookupFunction<Pointer<Utf8> Function(), Pointer<Utf8> Function()>(
          'crispasr_c_api_version');
  final p = fn();
  return p == nullptr ? '' : p.toDartString();
}

/// Dart helpers version (deprecated alias for [cApiVersion]); kept for parity.
String dartHelpersVersion({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_dart_helpers_version')) {
    return cApiVersion(libPath: libPath);
  }
  final fn =
      lib.lookupFunction<Pointer<Utf8> Function(), Pointer<Utf8> Function()>(
          'crispasr_dart_helpers_version');
  final p = fn();
  return p == nullptr ? '' : p.toDartString();
}

/// Set the preferred GPU backend name ("cuda", "vulkan", "metal").
/// Call before any session open. Null or "" = auto.
void setGpuBackend(String? name, {String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_set_gpu_backend')) return;
  final fn = lib.lookupFunction<Void Function(Pointer<Utf8>),
      void Function(Pointer<Utf8>)>('crispasr_set_gpu_backend');
  final p = name == null ? nullptr : name.toNativeUtf8().cast<Utf8>();
  try {
    fn(p);
  } finally {
    if (p != nullptr) calloc.free(p);
  }
}

/// Detect every backend that can open this GGUF, newline-separated, primary
/// first. Returns null on failure, or a list of backend names.
List<String>? detectBackendsFromGguf(String path, {String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_detect_backends_from_gguf')) {
    final single = detectBackendFromGguf(path, libPath: libPath);
    return single == null ? null : [single];
  }
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Pointer<Utf8>, Int32),
      int Function(Pointer<Utf8>, Pointer<Utf8>,
          int)>('crispasr_detect_backends_from_gguf');
  final pathPtr = path.toNativeUtf8();
  const cap = 1024;
  final outBuf = calloc<Uint8>(cap);
  try {
    final n = fn(pathPtr, outBuf.cast<Utf8>(), cap);
    if (n <= 0) return null;
    final s = outBuf.cast<Utf8>().toDartString();
    if (s.isEmpty) return const [];
    return s.split('\n').where((e) => e.isNotEmpty).toList();
  } finally {
    calloc.free(pathPtr);
    calloc.free(outBuf);
  }
}

/// Query what verbs a backend can perform (e.g. "tts,voice-cloning,auto-download").
/// Returns null when the backend is unknown or the symbol is absent.
String? backendCaps(String backend, {String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_backend_caps_abi')) return null;
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Pointer<Utf8>, Int32),
      int Function(
          Pointer<Utf8>, Pointer<Utf8>, int)>('crispasr_backend_caps_abi');
  final bPtr = backend.toNativeUtf8();
  const cap = 512;
  final out = calloc<Uint8>(cap);
  try {
    final n = fn(bPtr, out.cast<Utf8>(), cap);
    if (n < 0) return null;
    return out.cast<Utf8>().toDartString();
  } finally {
    calloc.free(bPtr);
    calloc.free(out);
  }
}

/// List all backend capabilities as "name\tcaps" lines. Returns null when absent.
String? backendCapsList({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_backend_caps_list_abi')) return null;
  final fn = lib.lookupFunction<Int32 Function(Pointer<Uint8>, Int32),
      int Function(Pointer<Uint8>, int)>('crispasr_backend_caps_list_abi');
  // Two-call protocol: negative required byte count = size needed
  var cap = 4096;
  var buf = calloc<Uint8>(cap);
  try {
    var n = fn(buf, cap);
    if (n < 0) {
      calloc.free(buf);
      cap = (-n) + 64;
      buf = calloc<Uint8>(cap);
      n = fn(buf, cap);
      if (n < 0) return null;
    }
    if (n <= 0) return '';
    return buf.cast<Utf8>().toDartString();
  } finally {
    calloc.free(buf);
  }
}

/// Release the process-wide forced-aligner cache. Safe to repeat; waits for an
/// active alignment to finish. The next alignment reloads its model.
void freeAlignerCache({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_free_aligner_cache')) return;
  final fn = lib.lookupFunction<Void Function(), void Function()>(
      'crispasr_free_aligner_cache');
  fn();
}

/// Tunables for [CrispasrSession.transcribeVad]. Field names and defaults
/// mirror crispasr's `whisper_vad_params` plus the max-chunk fallback
/// the shared library uses to bound encoder cost on long audio.
class SessionVadOptions {
  /// Silero VAD decision threshold (0..1). Higher = fewer / shorter
  /// speech regions. crispasr ships 0.5.
  final double threshold;

  /// Shortest run of voiced frames (ms) kept as a speech segment.
  final int minSpeechDurationMs;

  /// Shortest silence (ms) needed to split one segment from the next.
  final int minSilenceDurationMs;

  /// Extra context padding (ms) added on each side of every segment.
  final int speechPadMs;

  /// Maximum merged-segment length (seconds). Any speech slice longer
  /// than this is split into roughly equal sub-slices so O(T²) backends
  /// don't blow up on a 10-minute continuous lecture. 0 disables the
  /// split.
  final int chunkSeconds;

  /// Threads used for Silero VAD inference. The ASR backend uses its
  /// own thread count configured at session open time.
  final int nThreads;

  const SessionVadOptions({
    this.threshold = 0.5,
    this.minSpeechDurationMs = 250,
    this.minSilenceDurationMs = 100,
    this.speechPadMs = 30,
    this.chunkSeconds = 30,
    this.nThreads = 4,
  });
}

/// One decoded segment from [CrispasrSession.transcribe]. Similar to the
/// Whisper-specific [Segment] but produced by a backend-agnostic code path.
class SessionSegment {
  final String text;
  final double start; // seconds (centiseconds / 100 on the C side)
  final double end;
  final List<Word> words;

  /// Whisper's per-segment no-speech probability (the `<|nospeech|>` posterior)
  /// in [0, 1]. Whisper-only; other backends (and older dylibs without the
  /// accessor) leave the -1.0 "no data" sentinel.
  final double noSpeechProb;

  /// Native per-segment speaker label from a backend that diarizes on its own,
  /// in the `"(Speaker N) "` form the CLI prefixes into text/srt/vtt output, or
  /// the empty string when the backend produced none (and on older dylibs
  /// without the accessor). Populated today by `vibevoice`, whose model answers
  /// with a Start/End/Speaker/Content array. The ordinals are CHUNK-LOCAL:
  /// `Speaker 1` in one transcribe call is not necessarily the same voice as
  /// `Speaker 1` in the next.
  final String speaker;

  /// Native token stream for this segment (issue #549). Empty for backends/routes
  /// without token output and on older libraries without the accessor. Token text
  /// may contain UTF-8 fragments - use [SessionToken.rawBytes] for lossless
  /// reconstruction.
  final List<SessionToken> tokens;
  const SessionSegment({
    required this.text,
    required this.start,
    required this.end,
    this.words = const [],
    this.noSpeechProb = -1.0,
    this.speaker = '',
    this.tokens = const [],
  });
  bool get hasTimestamps => start >= 0 && end >= start;
  @override
  String toString() =>
      '[${start.toStringAsFixed(1)}-${end.toStringAsFixed(1)}s] $text';
}

/// Per-frame CTC logits captured from a CTC backend (Omni CTC, wav2vec2/hubert/
/// data2vec, or canary-ctc) by [CrispasrSession.transcribeWithLogits].
///
/// [data] is frame-major: `data[t * nVocab + v]` is the score for vocabulary
/// entry `v` at encoder frame `t`, so its length is `nFrames * nVocab`. The
/// Omni and wav2vec2 grids are raw logits (pre-softmax); the canary-ctc grid is
/// log-probabilities. Backends without a dense CTC grid yield none.
class CtcLogits {
  /// Vocabulary size — the number of CTC output classes scored per frame.
  final int nVocab;

  /// Number of encoder frames (the time axis).
  final int nFrames;

  /// Frame-major CTC grid of length `nFrames * nVocab` (raw logits for Omni &
  /// wav2vec2, log-probabilities for canary-ctc);
  /// `data[t * nVocab + v]` is the score for class `v` at frame `t`.
  final Float32List data;

  const CtcLogits({
    required this.nVocab,
    required this.nFrames,
    required this.data,
  });
}

/// One chord span from [CrispasrSession.chords].
///
/// Times are seconds from the start of the audio. [label] is the vocabulary
/// index; resolve via [name] for the human-readable chord (e.g. "C", "Am",
/// "G:7", or "N" for no-chord). Confidence in [0, 1].
class ChordSpan {
  final double start;
  final double end;
  final int label;
  final double confidence;
  final String name;
  const ChordSpan({
    required this.start,
    required this.end,
    required this.label,
    required this.confidence,
    required this.name,
  });
}

/// Guitar tablature emission scores from [CrispasrSession.tab].
///
/// [emissions] is a flat frame-major grid of log-probabilities shaped
/// `[nFrames, nStrings, nClasses]`. Index as
/// `emissions[(frame * nStrings + string) * nClasses + cls]`.
/// The constrained Viterbi/DP that turns those into a playable fingering is
/// yours - argmaxing this grid ignores every playability constraint.
class TabResult {
  final int nFrames;
  final int nStrings;
  final int nClasses;
  final Float32List emissions;

  /// Class index meaning "string not played" - read it, never assume it.
  final int silentClass;
  final double framePeriod;

  /// Open-string MIDI pitch per string (0 = lowest), or -1 if unknown.
  final List<int> openMidi;
  const TabResult({
    required this.nFrames,
    required this.nStrings,
    required this.nClasses,
    required this.emissions,
    required this.silentClass,
    required this.framePeriod,
    required this.openMidi,
  });
}

/// One "commit" from a streaming session — the latest concatenated text
/// that whisper produced for the current rolling window, plus its absolute
/// start/end time in the live audio stream.
class StreamingUpdate {
  /// Concatenated text of the last decode. Overwritten on every new
  /// [StreamingSession.feed] / [StreamingSession.flush] cycle that produces
  /// output, so caller diffs against previous text if they want an
  /// append-only stream.
  final String text;

  /// Start of the decoded window, in seconds from the beginning of the
  /// live stream.
  final double start;

  /// End of the decoded window, in seconds from the beginning of the
  /// live stream.
  final double end;

  /// Monotonic decode counter — useful to distinguish "new decode, same
  /// text" from "stale text replayed".
  final int counter;

  /// Utterance streams (`streamingKind == 4`): length of the prefix of
  /// [text] (in Dart string units) that is committed and will not change;
  /// the rest is the current partial, whose last words may still be revised.
  /// -1 when the stream does not distinguish committed from partial text.
  final int committedLength;

  const StreamingUpdate({
    required this.text,
    required this.start,
    required this.end,
    required this.counter,
    this.committedLength = -1,
  });

  @override
  String toString() =>
      '[${start.toStringAsFixed(1)}-${end.toStringAsFixed(1)}s] $text';
}

/// A speech span returned by [CrispASR.vad].
class VadSpan {
  final double start; // seconds
  final double end; // seconds

  const VadSpan({required this.start, required this.end});

  double get duration => end - start;

  @override
  String toString() =>
      'VadSpan(${start.toStringAsFixed(2)}s → ${end.toStringAsFixed(2)}s)';
}

/// Options controlling a call to [CrispASR.transcribePcm].
///
/// Maps to the most commonly-set fields of `whisper_full_params`. Anything
/// not listed here keeps whisper's default.
class TranscribeOptions {
  /// Sampling strategy: 0 = GREEDY, 1 = BEAM_SEARCH.
  final int strategy;

  /// ISO-639 code, or null to keep the default (usually "auto").
  final String? language;

  /// If true, whisper translates the audio into English.
  final bool translate;

  /// Let whisper auto-detect the language before decoding. Ignored when
  /// [language] is set and not "auto".
  final bool detectLanguage;

  /// Populate [Segment.words] with per-token timing.
  final bool wordTimestamps;

  /// Maximum tokens per segment. 0 = whisper default.
  final int maxLen;

  /// Split segments on word boundaries when [maxLen] is set.
  final bool splitOnWord;

  /// Best-of-N greedy sampling for whisper. 0 or 1 = disabled (single pass).
  /// Whisper runs N internal greedy decodes and picks the highest-scoring
  /// one — quality goes up at ~Nx CPU cost. Maps to
  /// `whisper_full_params.greedy.best_of`.
  final int bestOf;

  /// Thread count. 0 = whisper default (usually 4).
  final int nThreads;

  /// An initial text prompt to condition the decoder on.
  final String? initialPrompt;

  /// Silence the library's own stdout output.
  final bool silent;

  // --- VAD (Silero, built into crispasr). Set [vad] + [vadModelPath]
  // to have whisper skip silent regions automatically; the rest are
  // fine-tuning knobs. ---
  final bool vad;
  final String? vadModelPath;
  final double vadThreshold;
  final int vadMinSpeechMs;
  final int vadMinSilenceMs;

  /// tinydiarize speaker-turn markers. Requires a whisper .en.tdrz
  /// finetune; output will contain `[SPEAKER_TURN]` tokens the host can
  /// split segments on.
  final bool tdrz;

  /// Capture top-N alternative-candidate tokens per greedy-sampled
  /// step. 0 (default) = off. Whisper-only and meaningful only for
  /// greedy decoding (beam search candidates aren't comparable). UI
  /// layers should cap at 5 — beyond that the memory cost grows
  /// linearly with no real benefit.
  final int altN;

  /// Max tokens per segment. 0 = whisper default. Maps to
  /// `whisper_full_params.max_tokens`.
  final int maxTokens;

  /// Do not use past transcription as initial prompt for the decoder.
  final bool noContext;

  /// Force single-segment output (useful for streaming).
  final bool singleSegment;

  /// Suppress blank tokens at the beginning of each segment.
  final bool suppressBlank;

  /// Initial decoding temperature. 0.0 = whisper default.
  final double temperature;

  const TranscribeOptions({
    this.strategy = 0,
    this.language,
    this.translate = false,
    this.detectLanguage = false,
    this.wordTimestamps = false,
    this.maxLen = 0,
    this.splitOnWord = false,
    this.bestOf = 0,
    this.nThreads = 0,
    this.initialPrompt,
    this.silent = true,
    this.vad = false,
    this.vadModelPath,
    this.vadThreshold = 0.5,
    this.vadMinSpeechMs = 250,
    this.vadMinSilenceMs = 100,
    this.tdrz = false,
    this.altN = 0,
    this.maxTokens = 0,
    this.noContext = false,
    this.singleSegment = false,
    this.suppressBlank = true,
    this.temperature = 0.0,
  });
}

// =====================================================================
// FFI typedefs — originals from 0.1.0 ...
// =====================================================================
typedef _WhisperInitNative = Pointer<Void> Function(
    Pointer<Utf8>, Pointer<Void>);
typedef _WhisperInit = Pointer<Void> Function(Pointer<Utf8>, Pointer<Void>);

typedef _VoidPtrC = Void Function(Pointer<Void>);
typedef _VoidPtr = void Function(Pointer<Void>);

typedef _WhisperFullNative = Int32 Function(
    Pointer<Void>, Pointer<Void>, Pointer<Float>, Int32);
typedef _WhisperFull = int Function(
    Pointer<Void>, Pointer<Void>, Pointer<Float>, int);

typedef _DefaultParamsNative = Pointer<Void> Function(Int32);
typedef _DefaultParams = Pointer<Void> Function(int);

typedef _DefaultCtxParamsNative = Pointer<Void> Function();
typedef _DefaultCtxParams = Pointer<Void> Function();

typedef _IntPtrC = Int32 Function(Pointer<Void>);
typedef _IntPtr = int Function(Pointer<Void>);

typedef _GetTextNative = Pointer<Utf8> Function(Pointer<Void>, Int32);
typedef _GetText = Pointer<Utf8> Function(Pointer<Void>, int);

typedef _GetT0Native = Int64 Function(Pointer<Void>, Int32);
typedef _GetT0 = int Function(Pointer<Void>, int);

typedef _GetNSPNative = Float Function(Pointer<Void>, Int32);
typedef _GetNSP = double Function(Pointer<Void>, int);

// =====================================================================
// ... new in 0.2.0: token / lang-detect / VAD / param setters
// =====================================================================
typedef _ParamsSetBoolNative = Void Function(Pointer<Void>, Int32);
typedef _ParamsSetBool = void Function(Pointer<Void>, int);

typedef _ParamsSetStringNative = Void Function(Pointer<Void>, Pointer<Utf8>);
typedef _ParamsSetString = void Function(Pointer<Void>, Pointer<Utf8>);

typedef _ParamsSetIntNative = Void Function(Pointer<Void>, Int32);
typedef _ParamsSetInt = void Function(Pointer<Void>, int);

typedef _ParamsSetFloatNative = Void Function(Pointer<Void>, Float);
typedef _ParamsSetFloat = void Function(Pointer<Void>, double);

typedef _FullNTokensNative = Int32 Function(Pointer<Void>, Int32);
typedef _FullNTokens = int Function(Pointer<Void>, int);

typedef _TokenTextNative = Pointer<Utf8> Function(Pointer<Void>, Int32, Int32);
typedef _TokenText = Pointer<Utf8> Function(Pointer<Void>, int, int);

typedef _TokenT0Native = Int64 Function(Pointer<Void>, Int32, Int32);
typedef _TokenT0 = int Function(Pointer<Void>, int, int);

typedef _TokenPNative = Float Function(Pointer<Void>, Int32, Int32);
typedef _TokenP = double Function(Pointer<Void>, int, int);

// Alt-token accessors (0.5.13). All take (ctx, i_seg, i_tok) +
// optionally (i_alt) and return small POD values, so Dart FFI binds
// directly.
typedef _TokenNAltsNative = Int32 Function(Pointer<Void>, Int32, Int32);
typedef _TokenNAlts = int Function(Pointer<Void>, int, int);

typedef _TokenAltIdNative = Int32 Function(Pointer<Void>, Int32, Int32, Int32);
typedef _TokenAltId = int Function(Pointer<Void>, int, int, int);

typedef _TokenAltPNative = Float Function(Pointer<Void>, Int32, Int32, Int32);
typedef _TokenAltP = double Function(Pointer<Void>, int, int, int);

typedef _WhisperTokenToStrNative = Pointer<Utf8> Function(Pointer<Void>, Int32);
typedef _WhisperTokenToStr = Pointer<Utf8> Function(Pointer<Void>, int);

typedef _DetectLangNative = Float Function(
    Pointer<Void>, Pointer<Float>, Int32, Int32, Pointer<Utf8>, Int32);
typedef _DetectLang = double Function(
    Pointer<Void>, Pointer<Float>, int, int, Pointer<Utf8>, int);

typedef _VadSegmentsNative = Int32 Function(Pointer<Utf8>, Pointer<Float>,
    Int32, Int32, Float, Int32, Int32, Int32, Uint8, Pointer<Pointer<Float>>);
typedef _VadSegments = int Function(Pointer<Utf8>, Pointer<Float>, int, int,
    double, int, int, int, int, Pointer<Pointer<Float>>);

typedef _VadFreeNative = Void Function(Pointer<Float>);
typedef _VadFree = void Function(Pointer<Float>);

typedef _LangStrNative = Pointer<Utf8> Function(Int32);
typedef _LangStr = Pointer<Utf8> Function(int);

typedef _IntNative = Int32 Function();
typedef _IntFn = int Function();

// Streaming helpers (0.3.0).
typedef _StreamOpenNative = Pointer<Void> Function(
    Pointer<Void>, Int32, Int32, Int32, Int32, Pointer<Utf8>, Int32);
typedef _StreamOpen = Pointer<Void> Function(
    Pointer<Void>, int, int, int, int, Pointer<Utf8>, int);

typedef _StreamFeedNative = Int32 Function(
    Pointer<Void>, Pointer<Float>, Int32);
typedef _StreamFeed = int Function(Pointer<Void>, Pointer<Float>, int);

typedef _StreamFlushNative = Int32 Function(Pointer<Void>);
typedef _StreamFlush = int Function(Pointer<Void>);

typedef _StreamGetTextNative = Int32 Function(Pointer<Void>, Pointer<Utf8>,
    Int32, Pointer<Double>, Pointer<Double>, Pointer<Int64>);
typedef _StreamGetText = int Function(Pointer<Void>, Pointer<Utf8>, int,
    Pointer<Double>, Pointer<Double>, Pointer<Int64>);

typedef _StreamCloseNative = Void Function(Pointer<Void>);
typedef _StreamClose = void Function(Pointer<Void>);

typedef _StreamSetLiveDecodeNative = Void Function(Pointer<Void>, Int32);
typedef _StreamSetLiveDecode = void Function(Pointer<Void>, int);

// VAD slices (0.6.0+): unified VAD dispatcher returning seconds.
typedef _VadSlicesNative = Int32 Function(Pointer<Utf8>, Pointer<Float>, Int32,
    Int32, Float, Int32, Int32, Int32, Float, Int32, Pointer<Pointer<Float>>);
typedef _VadSlices = int Function(Pointer<Utf8>, Pointer<Float>, int, int,
    double, int, int, int, double, int, Pointer<Pointer<Float>>);

// Session callback native signatures
typedef _ProgressCbNative = Void Function(Int32, Int32, Pointer<Void>);
typedef _SegmentCbNative = Void Function(
    Pointer<Utf8>, Int64, Int64, Int32, Pointer<Void>);
typedef _TokenCbNative = Void Function(Pointer<Utf8>, Int32, Pointer<Void>);
typedef _PcmStreamCbNative = Void Function(
    Pointer<Float>, Int32, Int32, Pointer<Void>);

/// On-device speech recognition model.
///
/// ```dart
/// final model = CrispASR('ggml-base.en.bin');
/// final segments = model.transcribePcm(pcmFloat32);
/// for (final seg in segments) {
///   print(seg);
/// }
/// model.dispose();
/// ```
class CrispASR {
  late final DynamicLibrary _lib;
  late final Pointer<Void> _ctx;
  bool _disposed = false;
  final Set<StreamingSession> _streams = {};

  // 0.1.0 FFI handles
  late final _WhisperInit _initByRef;
  late final _WhisperFull _full;
  late final _VoidPtr _free;
  late final _DefaultParams _defaultParams;
  late final _IntPtr _nSegments;
  late final _GetText _getText;
  late final _GetT0 _getT0;
  late final _GetT0 _getT1;
  late final _GetNSP _getNSP;
  late final _VoidPtr _freeParams;

  // 0.2.0 additions — looked up lazily / tolerantly so a v0.1.0 dylib
  // loaded at runtime still works (minus the new features).
  _ParamsSetString? _paramsSetLanguage;
  _ParamsSetString? _paramsSetInitialPrompt;
  _ParamsSetBool? _paramsSetTranslate;
  _ParamsSetBool? _paramsSetDetectLanguage;
  _ParamsSetBool? _paramsSetTokenTimestamps;
  _ParamsSetInt? _paramsSetNThreads;
  _ParamsSetInt? _paramsSetMaxLen;
  _ParamsSetInt? _paramsSetBestOf;
  _ParamsSetBool? _paramsSetSplitOnWord;
  _ParamsSetBool? _paramsSetPrintRealtime;
  _ParamsSetBool? _paramsSetPrintProgress;
  _ParamsSetBool? _paramsSetPrintTimestamps;
  _ParamsSetBool? _paramsSetPrintSpecial;

  // 0.4.2 additions — VAD + tinydiarize setters on whisper_full_params.
  _ParamsSetBool? _paramsSetVad;
  _ParamsSetString? _paramsSetVadModelPath;
  _ParamsSetFloat? _paramsSetVadThreshold;
  _ParamsSetInt? _paramsSetVadMinSpeechMs;
  _ParamsSetInt? _paramsSetVadMinSilenceMs;
  _ParamsSetBool? _paramsSetTdrz;

  _FullNTokens? _fullNTokens;
  _TokenText? _tokenText;
  _TokenT0? _tokenT0;
  _TokenT0? _tokenT1;
  _TokenP? _tokenP;

  // 0.5.13 alt-token accessors. Null when loaded dylib is pre-0.5.13
  // — callers fall back to empty alt lists and the UI hides the
  // tap-to-pick affordance.
  _TokenNAlts? _tokenNAlts;
  _TokenAltId? _tokenAltId;
  _TokenAltP? _tokenAltP;
  _WhisperTokenToStr? _whisperTokenToStr;
  _ParamsSetInt? _paramsSetAltN;

  _DetectLang? _detectLang;
  _VadSegments? _vadSegments;
  _VadFree? _vadFree;

  _LangStr? _langStr;
  _IntFn? _langMaxId;

  _StreamOpen? _streamOpen;
  _StreamFeed? _streamFeed;
  _StreamFlush? _streamFlush;
  _StreamGetText? _streamGetText;
  _StreamClose? _streamClose;

  // params_set additions for full parity.
  _ParamsSetInt? _paramsSetMaxTokens;
  _ParamsSetBool? _paramsSetNoContext;
  _ParamsSetBool? _paramsSetSingleSegment;
  _ParamsSetBool? _paramsSetSuppressBlank;
  _ParamsSetFloat? _paramsSetTemperature;

  // VAD slices (unified dispatcher, returns seconds).
  _VadSlices? _vadSlices;

  // Stream live-decode toggle.
  _StreamSetLiveDecode? _streamSetLiveDecode;

  bool get supportsExtended => _detectLang != null;
  bool get supportsStreaming => _streamOpen != null;

  CrispASR(String modelPath,
      {String? libPath, bool dtw = false, int dtwPreset = 1, int dtwTop = 2}) {
    if (dtw &&
        !((dtwPreset == 1 && dtwTop > 0) ||
            (dtwPreset >= 3 && dtwPreset <= 14))) {
      throw ArgumentError(
          'DTW requires positive top-head count or a model preset (3..14)');
    }
    _lib = DynamicLibrary.open(libPath ?? _findLib());

    _free = _lib.lookupFunction<_VoidPtrC, _VoidPtr>('whisper_free');
    _defaultParams = _lib.lookupFunction<_DefaultParamsNative, _DefaultParams>(
        'whisper_full_default_params_by_ref');
    _nSegments =
        _lib.lookupFunction<_IntPtrC, _IntPtr>('whisper_full_n_segments');
    _getText = _lib.lookupFunction<_GetTextNative, _GetText>(
        'whisper_full_get_segment_text');
    _getT0 = _lib
        .lookupFunction<_GetT0Native, _GetT0>('whisper_full_get_segment_t0');
    _getT1 = _lib
        .lookupFunction<_GetT0Native, _GetT0>('whisper_full_get_segment_t1');
    _getNSP = _lib.lookupFunction<_GetNSPNative, _GetNSP>(
        'whisper_full_get_segment_no_speech_prob');
    _freeParams =
        _lib.lookupFunction<_VoidPtrC, _VoidPtr>('whisper_free_params');

    // Prefer the *_by_ref wrappers (CrispASR ≥0.6.11) that take struct
    // pointers — calling the canonical `whisper_init_from_file_with_params` /
    // `whisper_full` directly fails on platforms where the C ABI passes
    // large structs differently from how Dart marshals a `Pointer<Void>`.
    // The historical (x86_64 Linux) symptom was a corrupt
    // `whisper_full_params` reaching `whisper_full`, e.g. VAD enabled
    // with a garbage `vad_model_path`, producing
    //   `whisper_vad_init_from_file_with_params: failed to open VAD model '…'`
    // even though the caller passed `vad: false`. Older libraries without
    // pointer adapters are rejected before model initialization.
    final hasInitByRef =
        _lib.providesSymbol('whisper_init_from_file_with_params_by_ref');
    final hasFullByRef = _lib.providesSymbol('whisper_full_by_ref');
    if (!hasInitByRef || !hasFullByRef) {
      throw UnsupportedError(
          'Legacy Whisper requires pointer-safe init/full exports; use a current library');
    }
    _initByRef = _lib.lookupFunction<_WhisperInitNative, _WhisperInit>(
        'whisper_init_from_file_with_params_by_ref');
    _full = _lib.lookupFunction<_WhisperFullNative, _WhisperFull>(
        'whisper_full_by_ref');
    final freeContextParams = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>('whisper_free_context_params');
    final ctxDefault =
        _lib.lookupFunction<_DefaultCtxParamsNative, _DefaultCtxParams>(
            'whisper_context_default_params_by_ref')();
    if (ctxDefault == nullptr) {
      throw StateError('Whisper context parameter allocation failed');
    }
    final pathPtr = modelPath.toNativeUtf8();
    try {
      if (dtw) {
        final configure = _lib.lookupFunction<
            Void Function(Pointer<Void>, Bool, Int32, Int32),
            void Function(
                Pointer<Void>, bool, int, int)>('crispasr_ctx_params_set_dtw');
        configure(ctxDefault, true, dtwPreset, dtwTop);
      }
      _ctx = _initByRef(pathPtr, ctxDefault);
    } finally {
      calloc.free(pathPtr);
      freeContextParams(ctxDefault);
    }
    if (_ctx == nullptr) throw Exception('Failed to load model: $modelPath');

    _tryBindExtended();
  }

  /// Lookup the 0.2.0 additions. Any missing symbol leaves the matching
  /// feature off, so a susurrus-flutter build using a v0.1.0 dylib keeps
  /// transcribing.
  ///
  /// Note: `lookupFunction<T, R>` needs its type arguments at the call site
  /// to verify `NativeFunction<T>` — routing them through a generic
  /// helper blows Dart FFI's type check. We use `providesSymbol` instead
  /// so a missing symbol silently skips the feature.
  void _tryBindExtended() {
    if (_lib.providesSymbol('crispasr_params_set_language')) {
      _paramsSetLanguage =
          _lib.lookupFunction<_ParamsSetStringNative, _ParamsSetString>(
              'crispasr_params_set_language');
    }
    if (_lib.providesSymbol('crispasr_params_set_initial_prompt')) {
      _paramsSetInitialPrompt =
          _lib.lookupFunction<_ParamsSetStringNative, _ParamsSetString>(
              'crispasr_params_set_initial_prompt');
    }
    if (_lib.providesSymbol('crispasr_params_set_translate')) {
      _paramsSetTranslate =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_translate');
    }
    if (_lib.providesSymbol('crispasr_params_set_detect_language')) {
      _paramsSetDetectLanguage =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_detect_language');
    }
    if (_lib.providesSymbol('crispasr_params_set_token_timestamps')) {
      _paramsSetTokenTimestamps =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_token_timestamps');
    }
    if (_lib.providesSymbol('crispasr_params_set_n_threads')) {
      _paramsSetNThreads =
          _lib.lookupFunction<_ParamsSetIntNative, _ParamsSetInt>(
              'crispasr_params_set_n_threads');
    }
    if (_lib.providesSymbol('crispasr_params_set_max_len')) {
      _paramsSetMaxLen =
          _lib.lookupFunction<_ParamsSetIntNative, _ParamsSetInt>(
              'crispasr_params_set_max_len');
    }
    if (_lib.providesSymbol('crispasr_params_set_best_of')) {
      _paramsSetBestOf =
          _lib.lookupFunction<_ParamsSetIntNative, _ParamsSetInt>(
              'crispasr_params_set_best_of');
    }
    if (_lib.providesSymbol('crispasr_params_set_split_on_word')) {
      _paramsSetSplitOnWord =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_split_on_word');
    }
    if (_lib.providesSymbol('crispasr_params_set_print_realtime')) {
      _paramsSetPrintRealtime =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_print_realtime');
    }
    if (_lib.providesSymbol('crispasr_params_set_print_progress')) {
      _paramsSetPrintProgress =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_print_progress');
    }
    if (_lib.providesSymbol('crispasr_params_set_print_timestamps')) {
      _paramsSetPrintTimestamps =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_print_timestamps');
    }
    if (_lib.providesSymbol('crispasr_params_set_print_special')) {
      _paramsSetPrintSpecial =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_print_special');
    }

    // 0.4.2 — VAD + tdrz.
    if (_lib.providesSymbol('crispasr_params_set_vad')) {
      _paramsSetVad = _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
          'crispasr_params_set_vad');
    }
    if (_lib.providesSymbol('crispasr_params_set_vad_model_path')) {
      _paramsSetVadModelPath =
          _lib.lookupFunction<_ParamsSetStringNative, _ParamsSetString>(
              'crispasr_params_set_vad_model_path');
    }
    if (_lib.providesSymbol('crispasr_params_set_vad_threshold')) {
      _paramsSetVadThreshold =
          _lib.lookupFunction<_ParamsSetFloatNative, _ParamsSetFloat>(
              'crispasr_params_set_vad_threshold');
    }
    if (_lib.providesSymbol('crispasr_params_set_vad_min_speech_ms')) {
      _paramsSetVadMinSpeechMs =
          _lib.lookupFunction<_ParamsSetIntNative, _ParamsSetInt>(
              'crispasr_params_set_vad_min_speech_ms');
    }
    if (_lib.providesSymbol('crispasr_params_set_vad_min_silence_ms')) {
      _paramsSetVadMinSilenceMs =
          _lib.lookupFunction<_ParamsSetIntNative, _ParamsSetInt>(
              'crispasr_params_set_vad_min_silence_ms');
    }
    if (_lib.providesSymbol('crispasr_params_set_tdrz')) {
      _paramsSetTdrz =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_tdrz');
    }

    if (_lib.providesSymbol('whisper_full_n_tokens')) {
      _fullNTokens = _lib.lookupFunction<_FullNTokensNative, _FullNTokens>(
          'whisper_full_n_tokens');
    }
    if (_lib.providesSymbol('whisper_full_get_token_text')) {
      _tokenText = _lib.lookupFunction<_TokenTextNative, _TokenText>(
          'whisper_full_get_token_text');
    }
    if (_lib.providesSymbol('crispasr_token_t0')) {
      _tokenT0 =
          _lib.lookupFunction<_TokenT0Native, _TokenT0>('crispasr_token_t0');
    }
    if (_lib.providesSymbol('crispasr_token_t1')) {
      _tokenT1 =
          _lib.lookupFunction<_TokenT0Native, _TokenT0>('crispasr_token_t1');
    }
    if (_lib.providesSymbol('crispasr_token_p')) {
      _tokenP = _lib.lookupFunction<_TokenPNative, _TokenP>('crispasr_token_p');
    }
    if (_lib.providesSymbol('crispasr_token_n_alts')) {
      _tokenNAlts = _lib.lookupFunction<_TokenNAltsNative, _TokenNAlts>(
          'crispasr_token_n_alts');
    }
    if (_lib.providesSymbol('crispasr_token_alt_id')) {
      _tokenAltId = _lib.lookupFunction<_TokenAltIdNative, _TokenAltId>(
          'crispasr_token_alt_id');
    }
    if (_lib.providesSymbol('crispasr_token_alt_p')) {
      _tokenAltP = _lib
          .lookupFunction<_TokenAltPNative, _TokenAltP>('crispasr_token_alt_p');
    }
    if (_lib.providesSymbol('whisper_token_to_str')) {
      _whisperTokenToStr =
          _lib.lookupFunction<_WhisperTokenToStrNative, _WhisperTokenToStr>(
              'whisper_token_to_str');
    }
    if (_lib.providesSymbol('crispasr_params_set_alt_n')) {
      _paramsSetAltN = _lib.lookupFunction<_ParamsSetIntNative, _ParamsSetInt>(
          'crispasr_params_set_alt_n');
    }

    if (_lib.providesSymbol('crispasr_detect_language')) {
      _detectLang = _lib.lookupFunction<_DetectLangNative, _DetectLang>(
          'crispasr_detect_language');
    }
    if (_lib.providesSymbol('crispasr_vad_segments')) {
      _vadSegments = _lib.lookupFunction<_VadSegmentsNative, _VadSegments>(
          'crispasr_vad_segments');
    }
    if (_lib.providesSymbol('crispasr_vad_free')) {
      _vadFree =
          _lib.lookupFunction<_VadFreeNative, _VadFree>('crispasr_vad_free');
    }

    if (_lib.providesSymbol('whisper_lang_str')) {
      _langStr =
          _lib.lookupFunction<_LangStrNative, _LangStr>('whisper_lang_str');
    }
    if (_lib.providesSymbol('whisper_lang_max_id')) {
      _langMaxId =
          _lib.lookupFunction<_IntNative, _IntFn>('whisper_lang_max_id');
    }

    if (_lib.providesSymbol('crispasr_stream_open')) {
      _streamOpen = _lib.lookupFunction<_StreamOpenNative, _StreamOpen>(
          'crispasr_stream_open');
    }
    if (_lib.providesSymbol('crispasr_stream_feed')) {
      _streamFeed = _lib.lookupFunction<_StreamFeedNative, _StreamFeed>(
          'crispasr_stream_feed');
    }
    if (_lib.providesSymbol('crispasr_stream_flush')) {
      _streamFlush = _lib.lookupFunction<_StreamFlushNative, _StreamFlush>(
          'crispasr_stream_flush');
    }
    if (_lib.providesSymbol('crispasr_stream_get_text')) {
      _streamGetText =
          _lib.lookupFunction<_StreamGetTextNative, _StreamGetText>(
              'crispasr_stream_get_text');
    }
    if (_lib.providesSymbol('crispasr_stream_close')) {
      _streamClose = _lib.lookupFunction<_StreamCloseNative, _StreamClose>(
          'crispasr_stream_close');
    }
    if (_lib.providesSymbol('crispasr_stream_set_live_decode')) {
      _streamSetLiveDecode =
          _lib.lookupFunction<_StreamSetLiveDecodeNative, _StreamSetLiveDecode>(
              'crispasr_stream_set_live_decode');
    }

    // params_set additions for full C-ABI parity.
    if (_lib.providesSymbol('crispasr_params_set_max_tokens')) {
      _paramsSetMaxTokens =
          _lib.lookupFunction<_ParamsSetIntNative, _ParamsSetInt>(
              'crispasr_params_set_max_tokens');
    }
    if (_lib.providesSymbol('crispasr_params_set_no_context')) {
      _paramsSetNoContext =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_no_context');
    }
    if (_lib.providesSymbol('crispasr_params_set_single_segment')) {
      _paramsSetSingleSegment =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_single_segment');
    }
    if (_lib.providesSymbol('crispasr_params_set_suppress_blank')) {
      _paramsSetSuppressBlank =
          _lib.lookupFunction<_ParamsSetBoolNative, _ParamsSetBool>(
              'crispasr_params_set_suppress_blank');
    }
    if (_lib.providesSymbol('crispasr_params_set_temperature')) {
      _paramsSetTemperature =
          _lib.lookupFunction<_ParamsSetFloatNative, _ParamsSetFloat>(
              'crispasr_params_set_temperature');
    }

    // VAD slices (unified dispatcher).
    if (_lib.providesSymbol('crispasr_vad_slices')) {
      _vadSlices = _lib
          .lookupFunction<_VadSlicesNative, _VadSlices>('crispasr_vad_slices');
    }
  }

  /// Transcribe raw PCM audio (float32, mono, 16 kHz).
  ///
  /// Accepts either the legacy [strategy] int (backward compatible with
  /// 0.1.0) or a full [TranscribeOptions] object.
  List<Segment> transcribePcm(
    Float32List pcm, {
    int strategy = 0,
    TranscribeOptions? options,
    int nProcessors = 1,
  }) {
    _checkDisposed();
    if (nProcessors < 1) {
      throw ArgumentError.value(nProcessors, "nProcessors", "must be positive");
    }

    final opts = options ?? TranscribeOptions(strategy: strategy);

    // Copy the PCM into a C-visible buffer.
    final samples = calloc<Float>(pcm.length);
    for (var i = 0; i < pcm.length; i++) {
      samples[i] = pcm[i];
    }

    final params = _defaultParams(opts.strategy);
    if (params == nullptr) {
      calloc.free(samples);
      throw StateError("Whisper decode parameter allocation failed");
    }
    Pointer<Utf8>? langPtr;
    Pointer<Utf8>? promptPtr;
    Pointer<Utf8>? vadPathPtr;

    try {
      // Apply every option we have a setter for. Older dylibs skip these.
      if (opts.silent) {
        _paramsSetPrintRealtime?.call(params, 0);
        _paramsSetPrintProgress?.call(params, 0);
        _paramsSetPrintTimestamps?.call(params, 0);
        _paramsSetPrintSpecial?.call(params, 0);
      }
      if (opts.nThreads > 0) _paramsSetNThreads?.call(params, opts.nThreads);
      if (opts.language != null) {
        langPtr = opts.language!.toNativeUtf8();
        _paramsSetLanguage?.call(params, langPtr);
      }
      if (opts.translate) _paramsSetTranslate?.call(params, 1);
      if (opts.detectLanguage) _paramsSetDetectLanguage?.call(params, 1);
      if (opts.wordTimestamps) _paramsSetTokenTimestamps?.call(params, 1);
      if (opts.maxLen > 0) _paramsSetMaxLen?.call(params, opts.maxLen);
      if (opts.bestOf > 1) _paramsSetBestOf?.call(params, opts.bestOf);
      if (opts.splitOnWord) _paramsSetSplitOnWord?.call(params, 1);
      if (opts.initialPrompt != null) {
        promptPtr = opts.initialPrompt!.toNativeUtf8();
        _paramsSetInitialPrompt?.call(params, promptPtr);
      }
      if (opts.vad) {
        _paramsSetVad?.call(params, 1);
        _paramsSetVadThreshold?.call(params, opts.vadThreshold);
        _paramsSetVadMinSpeechMs?.call(params, opts.vadMinSpeechMs);
        _paramsSetVadMinSilenceMs?.call(params, opts.vadMinSilenceMs);
        if (opts.vadModelPath != null && opts.vadModelPath!.isNotEmpty) {
          vadPathPtr = opts.vadModelPath!.toNativeUtf8();
          _paramsSetVadModelPath?.call(params, vadPathPtr);
        }
      }
      if (opts.tdrz) _paramsSetTdrz?.call(params, 1);
      if (opts.maxTokens > 0) _paramsSetMaxTokens?.call(params, opts.maxTokens);
      if (opts.noContext) _paramsSetNoContext?.call(params, 1);
      if (opts.singleSegment) _paramsSetSingleSegment?.call(params, 1);
      if (!opts.suppressBlank) _paramsSetSuppressBlank?.call(params, 0);
      if (opts.temperature > 0.0) {
        _paramsSetTemperature?.call(params, opts.temperature);
      }
      // Alt-token capture (0 = off, default). Pre-0.5.13 dylibs lack
      // the setter — silently skip so callers stay forward-compatible.
      if (opts.altN > 0) _paramsSetAltN?.call(params, opts.altN);

      final int ret;
      if (nProcessors == 1) {
        ret = _full(_ctx, params, samples, pcm.length);
      } else {
        final parallel = _lib.lookupFunction<
            Int32 Function(
                Pointer<Void>, Pointer<Void>, Pointer<Float>, Int32, Int32),
            int Function(Pointer<Void>, Pointer<Void>, Pointer<Float>, int,
                int)>('crispasr_transcribe_parallel_by_ref');
        ret = parallel(_ctx, params, samples, pcm.length, nProcessors);
      }
      if (ret != 0) throw Exception('Transcription failed (error $ret)');

      return _collectSegments(wantWords: opts.wordTimestamps);
    } finally {
      _freeParams(params);
      calloc.free(samples);
      if (langPtr != null) calloc.free(langPtr);
      if (promptPtr != null) calloc.free(promptPtr);
      if (vadPathPtr != null) calloc.free(vadPathPtr);
    }
  }

  /// Native DTW timestamp in seconds, or -1 when unavailable.
  double tokenDtwTime(int segment, int token) {
    _checkDisposed();
    if (segment < 0 || segment >= _nSegments(_ctx)) {
      throw RangeError('Segment index out of range');
    }
    final nTokens = _fullNTokens;
    if (nTokens == null) {
      throw UnsupportedError('Native token counts unavailable');
    }
    if (token < 0 || token >= nTokens(_ctx, segment)) {
      throw RangeError('Token index out of range');
    }
    if (!_lib.providesSymbol('crispasr_token_dtw_t')) return -1;
    final fn = _lib.lookupFunction<Int64 Function(Pointer<Void>, Int32, Int32),
        int Function(Pointer<Void>, int, int)>('crispasr_token_dtw_t');
    final time = fn(_ctx, segment, token);
    return time < 0 ? -1 : time / 100.0;
  }

  List<Segment> _collectSegments({required bool wantWords}) {
    final n = _nSegments(_ctx);
    final segments = <Segment>[];
    for (var i = 0; i < n; i++) {
      final textPtr = _getText(_ctx, i);
      final text = textPtr == nullptr ? '' : textPtr.toDartString();
      final rawT0 = _getT0(_ctx, i), rawT1 = _getT1(_ctx, i);
      final t0 = _hasTs(rawT0, rawT1) ? rawT0 / 100.0 : -1.0;
      final t1 = _hasTs(rawT0, rawT1) ? rawT1 / 100.0 : -1.0;
      final nsp = _getNSP(_ctx, i);

      final words = <Word>[];
      if (wantWords &&
          _fullNTokens != null &&
          _tokenText != null &&
          _tokenT0 != null &&
          _tokenT1 != null &&
          _tokenP != null) {
        final nTokens = _fullNTokens!(_ctx, i);
        for (var k = 0; k < nTokens; k++) {
          final tp = _tokenText!(_ctx, i, k);
          final tok =
              tp == nullptr ? '' : _decodeCString(tp, allowMalformed: true);
          if (tok.isEmpty) continue;
          // Skip the special-token brackets whisper emits inline.
          if (tok.startsWith('[_') || tok.startsWith('<|')) continue;
          // Pull alt-token candidates when the loaded dylib supports
          // them AND alt_n was actually set; n_alts returns 0 in both
          // unsupported and "not captured" cases so a single guard
          // covers both branches.
          var alts = const <AltToken>[];
          if (_tokenNAlts != null &&
              _tokenAltId != null &&
              _tokenAltP != null &&
              _whisperTokenToStr != null) {
            final nA = _tokenNAlts!(_ctx, i, k);
            if (nA > 0) {
              final list = <AltToken>[];
              for (var a = 0; a < nA; a++) {
                final aid = _tokenAltId!(_ctx, i, k, a);
                final ap = _tokenAltP!(_ctx, i, k, a);
                final ts = _whisperTokenToStr!(_ctx, aid);
                final atext = ts == nullptr ? '' : ts.toDartString();
                if (atext.isEmpty) continue;
                list.add(AltToken(text: atext, p: ap));
              }
              alts = list;
            }
          }
          words.add(Word(
            text: tok,
            start: _tokenT0!(_ctx, i, k) < 0
                ? -1.0
                : _tokenT0!(_ctx, i, k) / 100.0,
            end: _tokenT1!(_ctx, i, k) < 0
                ? -1.0
                : _tokenT1!(_ctx, i, k) / 100.0,
            p: _tokenP!(_ctx, i, k),
            alts: alts,
          ));
        }
      }

      segments.add(Segment(
        text: text,
        start: t0,
        end: t1,
        noSpeechProb: nsp,
        words: words,
      ));
    }
    return segments;
  }

  /// Auto-detect the spoken language of [pcm] without running a full
  /// decode. Returns an empty [LanguageDetection.code] when the extended
  /// helpers aren't available (i.e. the loaded dylib is < 0.2.0).
  LanguageDetection detectLanguage(
    Float32List pcm, {
    int nThreads = 4,
  }) {
    _checkDisposed();
    if (_detectLang == null) {
      return const LanguageDetection(code: '', probability: -1.0);
    }

    final samples = calloc<Float>(pcm.length);
    for (var i = 0; i < pcm.length; i++) {
      samples[i] = pcm[i];
    }
    // `Utf8` isn't a SizedNativeType in newer Dart FFI — allocate the raw
    // byte buffer and cast when we hand it to the C helper.
    final outBuf = calloc<Uint8>(16);
    final outCode = outBuf.cast<Utf8>();

    try {
      final p = _detectLang!(_ctx, samples, pcm.length, nThreads, outCode, 16);
      final code = p >= 0 ? outCode.toDartString() : '';
      return LanguageDetection(code: code, probability: p);
    } finally {
      calloc.free(samples);
      calloc.free(outBuf);
    }
  }

  /// Run Silero VAD (or whichever VAD model lives at [modelPath]) on [pcm]
  /// and return the detected speech spans.
  ///
  /// Requires a separate VAD GGML model — the usual Silero model bundled
  /// with CrispASR is ~885 KB.
  List<VadSpan> vad(
    Float32List pcm, {
    required String modelPath,
    int sampleRate = 16000,
    double threshold = 0.5,
    int minSpeechMs = 250,
    int minSilenceMs = 100,
    int nThreads = 4,
    bool useGpu = false,
  }) {
    if (_vadSegments == null || _vadFree == null) {
      throw UnsupportedError(
          'VAD helpers not available — rebuild CrispASR with 0.2.0+ helpers.');
    }

    final samples = calloc<Float>(pcm.length);
    for (var i = 0; i < pcm.length; i++) {
      samples[i] = pcm[i];
    }
    final modelPtr = modelPath.toNativeUtf8();
    final outPtr = calloc<Pointer<Float>>();

    try {
      final n = _vadSegments!(
        modelPtr,
        samples,
        pcm.length,
        sampleRate,
        threshold,
        minSpeechMs,
        minSilenceMs,
        nThreads,
        useGpu ? 1 : 0,
        outPtr,
      );
      if (n < 0) {
        throw Exception('VAD failed (error $n)');
      }
      final spans = <VadSpan>[];
      if (n > 0) {
        final data = outPtr.value;
        for (var i = 0; i < n; i++) {
          spans.add(VadSpan(start: data[2 * i], end: data[2 * i + 1]));
        }
        _vadFree!(data);
      }
      return spans;
    } finally {
      calloc.free(samples);
      calloc.free(modelPtr);
      calloc.free(outPtr);
    }
  }

  /// Run CrispASR's unified VAD dispatcher on [pcm]. Returns speech spans
  /// in seconds. Uses Silero, FireRedVAD, MarbleNet, Euphon VAD-R, or Whisper-VAD-EncDec
  /// depending on the concrete model at [modelPath].
  ///
  /// Compared to [vad], this routes through the shared VAD dispatcher and
  /// returns float pairs in seconds (not centiseconds).
  List<VadSpan> vadSlices(
    Float32List pcm, {
    required String modelPath,
    int sampleRate = 16000,
    double threshold = 0.0,
    int minSpeechMs = 250,
    int minSilenceMs = 100,
    int speechPadMs = 30,
    double maxChunkDurationS = 30.0,
    int nThreads = 4,
  }) {
    if (_vadSlices == null || _vadFree == null) {
      throw UnsupportedError(
          'VAD slices helper not available — rebuild CrispASR with 0.6.0+ helpers.');
    }
    final samples = calloc<Float>(pcm.length);
    for (var i = 0; i < pcm.length; i++) {
      samples[i] = pcm[i];
    }
    final modelPtr = modelPath.toNativeUtf8();
    final outPtr = calloc<Pointer<Float>>();
    try {
      final n = _vadSlices!(
        modelPtr,
        samples,
        pcm.length,
        sampleRate,
        threshold,
        minSpeechMs,
        minSilenceMs,
        speechPadMs,
        maxChunkDurationS,
        nThreads,
        outPtr,
      );
      if (n < 0) throw Exception('VAD slices failed (error $n)');
      final spans = <VadSpan>[];
      if (n > 0) {
        final data = outPtr.value;
        for (var i = 0; i < n; i++) {
          spans.add(VadSpan(start: data[2 * i], end: data[2 * i + 1]));
        }
        _vadFree!(data);
      }
      return spans;
    } finally {
      calloc.free(samples);
      calloc.free(modelPtr);
      calloc.free(outPtr);
    }
  }

  /// Supported language codes, e.g. `['en', 'de', ...]`. Returns `[]` when
  /// the loaded dylib doesn't export language-iteration helpers.
  List<String> supportedLanguageCodes() {
    if (_langStr == null || _langMaxId == null) return const [];
    final out = <String>[];
    final max = _langMaxId!();
    for (var i = 0; i <= max; i++) {
      final p = _langStr!(i);
      if (p == nullptr) continue;
      final s = p.toDartString();
      if (s.isNotEmpty) out.add(s);
    }
    return out;
  }

  /// Open a streaming session over this model. Feed PCM chunks as they
  /// arrive and poll each [StreamingSession.feed] return value for new
  /// text.
  ///
  /// Uses crispasr's sliding-window trick: every [stepMs] of fresh
  /// audio triggers a decode over the last [lengthMs], carrying
  /// [keepMs] of context from the previous window. Good first defaults
  /// are the CLI's own (3000 / 10000 / 200 ms). No threads are spawned —
  /// every decode happens synchronously inside `feed`.
  ///
  /// Throws [UnsupportedError] if the loaded dylib is pre-0.3.0.
  StreamingSession openStream({
    int stepMs = 3000,
    int lengthMs = 10000,
    int keepMs = 200,
    int nThreads = 4,
    String? language,
    bool translate = false,
  }) {
    _checkDisposed();
    if (_streamOpen == null ||
        _streamFeed == null ||
        _streamGetText == null ||
        _streamClose == null) {
      throw UnsupportedError(
          'Streaming helpers not available — rebuild CrispASR with 0.3.0+.');
    }

    final langPtr = (language == null || language.isEmpty || language == 'auto')
        ? nullptr
        : language.toNativeUtf8();
    final handle = _streamOpen!(
      _ctx,
      nThreads,
      stepMs,
      lengthMs,
      keepMs,
      langPtr.cast<Utf8>(),
      translate ? 1 : 0,
    );
    if (langPtr != nullptr) calloc.free(langPtr);
    if (handle == nullptr) {
      throw Exception('crispasr_stream_open returned null');
    }

    final stream = StreamingSession._(
      handle: handle,
      ownerCheck: _checkDisposed,
      onClosed: _streams.remove,
      feed: _streamFeed!,
      flush: _streamFlush,
      getText: _streamGetText!,
      close: _streamClose!,
      setLiveDecode: _streamSetLiveDecode,
      committedBytes: _lib.providesSymbol('crispasr_stream_get_committed_bytes')
          ? _lib.lookupFunction<
              Int64 Function(Pointer<Void>),
              int Function(
                  Pointer<Void>)>('crispasr_stream_get_committed_bytes')
          : null,
    );
    _streams.add(stream);
    return stream;
  }

  void dispose() {
    if (!_disposed) {
      for (final stream in _streams.toList()) {
        stream.close();
      }
      _free(_ctx);
      _disposed = true;
    }
  }

  void _checkDisposed() {
    if (_disposed) throw StateError('CrispASR has been disposed');
  }

  static String _findLib() => defaultLibName();

  /// Platform-default filename for the CrispASR shared library.
  ///
  /// As of CrispASR 0.4.0 the build produces both `libcrispasr.*`
  /// (preferred) and the historical `libwhisper.*` (alias). We open the
  /// new name first, fall back to the old one if the user's bundle
  /// predates the rename.
  static String defaultLibName() {
    for (final name in _libCandidates()) {
      try {
        DynamicLibrary.open(name); // probe
        return name;
      } catch (_) {/* try next */}
    }
    // Give the caller a sensible default to produce an error message
    // against; opening it will throw and the exception text points at
    // the name they can bundle.
    return _libCandidates().first;
  }

  static List<String> _libCandidates() {
    if (Platform.isAndroid || Platform.isLinux) {
      return ['libcrispasr.so', 'libwhisper.so'];
    }
    if (Platform.isIOS || Platform.isMacOS) {
      return [
        'libcrispasr.dylib',
        'crispasr.framework/crispasr',
        'libwhisper.dylib',
        'whisper.framework/whisper',
      ];
    }
    if (Platform.isWindows) {
      return ['crispasr.dll', 'whisper.dll'];
    }
    return ['libcrispasr.so', 'libwhisper.so'];
  }
}

/// A live streaming decode session, created via [CrispASR.openStream].
///
/// Feed new PCM chunks as they arrive. Persistent streams retain backend
/// state; window-based streams decode at the configured `stepMs` threshold.
/// Updates contain cumulative utterance text; null means no new output.
///
/// Close the session explicitly with [close] to free the native state —
/// there is no Dart finalizer hooking the native library.
class StreamingSession {
  StreamingSession._({
    required Pointer<Void> handle,
    required void Function() ownerCheck,
    required void Function(StreamingSession) onClosed,
    required _StreamFeed feed,
    required _StreamFlush? flush,
    required _StreamGetText getText,
    required _StreamClose close,
    _StreamSetLiveDecode? setLiveDecode,
    int Function(Pointer<Void>)? committedBytes,
  })  : _handle = handle,
        _committedBytesFn = committedBytes,
        _ownerCheck = ownerCheck,
        _onClosed = onClosed,
        _feedFn = feed,
        _flushFn = flush,
        _getTextFn = getText,
        _closeFn = close,
        _setLiveDecodeFn = setLiveDecode;

  final Pointer<Void> _handle;
  final void Function() _ownerCheck;
  final void Function(StreamingSession) _onClosed;
  final _StreamFeed _feedFn;
  final _StreamFlush? _flushFn;
  final _StreamGetText _getTextFn;
  final _StreamClose _closeFn;
  final _StreamSetLiveDecode? _setLiveDecodeFn;
  final int Function(Pointer<Void>)? _committedBytesFn;

  bool _closed = false;
  int _lastCounter = -1;

  bool get isClosed => _closed;

  /// Feed a chunk of 16 kHz mono float32 PCM. Returns a [StreamingUpdate]
  /// when this chunk's arrival triggered a new decode, otherwise `null`.
  StreamingUpdate? feed(Float32List pcm) {
    if (_closed) throw StateError('StreamingSession is closed');
    _ownerCheck();
    if (pcm.isEmpty) return null;

    final buf = calloc<Float>(pcm.length);
    for (var i = 0; i < pcm.length; i++) {
      buf[i] = pcm[i];
    }
    try {
      final r = _feedFn(_handle, buf, pcm.length);
      if (r < 0) throw Exception('crispasr_stream_feed error $r');
      return _readOutput(); // also polls asynchronous decoders
    } finally {
      calloc.free(buf);
    }
  }

  /// Force a final decode on whatever audio is currently buffered.
  ///
  /// Useful when the caller's audio source has ended (e.g. user stopped
  /// recording) and they want the last partial flushed out. Returns the
  /// resulting update, or `null` if nothing was buffered.
  StreamingUpdate? flush() {
    if (_closed) throw StateError('StreamingSession is closed');
    _ownerCheck();
    if (_flushFn == null) return _readOutput();
    final r = _flushFn!(_handle);
    if (r < 0) throw Exception('crispasr_stream_flush error $r');
    return _readOutput();
  }

  StreamingUpdate? _readOutput() {
    var outCap = 4096;
    var outBuf = calloc<Uint8>(outCap);
    var out = outBuf.cast<Utf8>();
    final t0Ptr = calloc<Double>();
    final t1Ptr = calloc<Double>();
    final cntPtr = calloc<Int64>();

    try {
      var n = _getTextFn(_handle, out, outCap, t0Ptr, t1Ptr, cntPtr);
      if (n < 0) throw Exception('crispasr_stream_get_text error $n');
      // Common streams return the full byte length, even when truncated.
      // Retry before decoding UTF-8: truncation may split a codepoint.
      while (n >= outCap) {
        outCap = n + 1;
        calloc.free(outBuf);
        outBuf = calloc<Uint8>(outCap);
        out = outBuf.cast<Utf8>();
        n = _getTextFn(_handle, out, outCap, t0Ptr, t1Ptr, cntPtr);
        if (n < 0) throw Exception('crispasr_stream_get_text error $n');
      }
      if (n == 0) return null;
      final counter = cntPtr.value;
      if (counter == _lastCounter) return null; // same decode we already saw
      _lastCounter = counter;
      final text = out.toDartString();
      var committedLength = -1;
      final cb = _committedBytesFn?.call(_handle) ?? -1;
      if (cb >= 0 && cb <= n) {
        committedLength =
            utf8.decode(outBuf.asTypedList(cb), allowMalformed: true).length;
      }
      return StreamingUpdate(
        text: text,
        start: t0Ptr.value,
        end: t1Ptr.value,
        counter: counter,
        committedLength: committedLength,
      );
    } finally {
      calloc.free(outBuf);
      calloc.free(t0Ptr);
      calloc.free(t1Ptr);
      calloc.free(cntPtr);
    }
  }

  /// Toggle live-decode mode. When enabled (1), the streaming session
  /// decodes every feed() call immediately instead of waiting for the
  /// step threshold. Useful for ultra-low-latency UIs at higher CPU cost.
  void setLiveDecode(bool enabled) {
    if (_closed) throw StateError('StreamingSession is closed');
    _ownerCheck();
    if (_setLiveDecodeFn == null) {
      throw UnsupportedError(
        'crispasr_stream_set_live_decode not available in this libcrispasr build',
      );
    }
    _setLiveDecodeFn!(_handle, enabled ? 1 : 0);
  }

  /// Release the native session. Safe to call more than once.
  void close() {
    if (_closed) return;
    _ownerCheck();
    _closeFn(_handle);
    _closed = true;
    _onClosed(this);
  }
}

// =====================================================================
// Unified backend-agnostic session (0.4.0+)
//
// The [CrispASR] class is Whisper-only — it exists for backward
// compatibility and low-overhead direct access to whisper.h. For any new
// client, prefer [CrispasrSession]: one constructor, one `transcribe`
// method, auto-dispatched to whichever backend (Whisper, Parakeet, …)
// the GGUF metadata identifies. A backend the loaded libwhisper wasn't
// linked with will cause the open call to throw — [availableBackends]
// lists what's supported at runtime.
// =====================================================================

/// Unified session over any CrispASR-supported GGUF model.
/// One frame of a pitch (F0) track, as returned by [CrispasrSession.pitch].
///
/// - `timeMs` — frame centre, in milliseconds from the start of the input.
/// - `f0Hz` — estimated fundamental frequency, in Hz.
/// - `voicedProb` — model activation at the decoded bin, in `[0, 1]`. Low
///   values mean the frame is probably unvoiced; gate on this rather than
///   trusting `f0Hz` on every frame.
///
/// Deliberately a record rather than a class: the shape is chosen to match
/// the `PitchFrame` contract used by downstream music-transcription apps,
/// so the value crosses the seam without a marshalling step.
///
/// On the C side this is `crepe_frame` — three **32-bit** floats. [pitch]
/// reads them through a [Float32List] view. Dart's `double` is 64-bit, so
/// declaring these as FFI `Double` fields over the same buffer would be a
/// silent 32/64-bit mismatch that reads garbage.
typedef PitchFrame = ({double timeMs, double f0Hz, double voicedProb});

/// One detected beat, as returned by [CrispasrSession.beats].
///
/// [timeS] is seconds from the start of the audio. [isDownbeat] marks a beat
/// that also starts a bar.
///
/// **Every downbeat is also a beat.** The model's postprocessor snaps each
/// downbeat onto its nearest detected beat, so downbeats are a strict subset
/// of this list — filter on [isDownbeat] to get the bar grid, and never merge
/// two separate lists to reconstruct the full grid.
///
/// On the C side this is a flat pair of **32-bit** floats; [beats] widens them
/// to Dart doubles on read and turns the second into a bool.
typedef Beat = ({double timeS, bool isDownbeat});

/// One transcribed note, as returned by [CrispasrSession.pianoNotes].
///
/// - `midi` — MIDI note number, 21–108 (A0–C8).
/// - `onMs` / `offMs` — onset and offset, in milliseconds from the start of
///   the input.
/// - `velocity` — MIDI velocity, 0–127.
///
/// Shaped to drop into the `NoteEvent` contract used by downstream music
/// notation apps. Note that `velocity` is **not** a confidence: it is the
/// model's loudness estimate. If a consumer's contract wants a confidence
/// field, decide the mapping explicitly rather than reusing this value.
typedef PianoNote = ({int midi, double onMs, double offMs, int velocity});

/// One transcribed note with the instrument that played it, as returned by
/// [CrispasrSession.pianoNotesWithPrograms].
///
/// - `program` — General MIDI program 0-127; **128** for percussion (GM
///   channel 10, which carries no meaningful program); **-1** when the model
///   does not identify an instrument.
///
/// Only MT3 fills this in. piano-transcription and basic-pitch report -1
/// throughout — deliberately -1 and not 0, because 0 is "Acoustic Grand
/// Piano" and would be indistinguishable from a real answer.
typedef PianoNoteWithProgram = ({
  int midi,
  double onMs,
  double offMs,
  int velocity,
  int program,
});

/// One separated source stem, as returned by [CrispasrSession.separate].
///
/// - `name` — the model's own label for the stem (`drums`, `bass`, `other`,
///   `vocals` for htdemucs). Match on this rather than on index; stem order
///   is the model's, not a contract.
/// - `pcm` — **interleaved stereo** float32, `L,R,L,R,…`, at
///   [CrispasrSession.separateSampleRate] (44100 Hz for htdemucs). Length is
///   `2 * framesPerChannel`, the same length as the input passed to
///   [CrispasrSession.separate].
///
/// The PCM is Dart-owned: [CrispasrSession.separate] copies it out of the
/// session-owned native buffer, which is invalidated by the next separate
/// call or by closing the session.
typedef Stem = ({String name, Float32List pcm});

/// Unified model session. Phonon-2 auto-detects as Parakeet from GGUF metadata,
/// including renamed files; its trained language is English.
/// Index-Echo opens the tower GGUF with a matching decoder beside it. Set the
/// target language to en/ja/es for bilingual transcript/translation segments.
/// A sibling Silero v6.2 model enables the released speech-window recipe.
class CrispasrSession {
  CrispasrSession._(
    this._lib,
    this._nativeHandle,
    this._backend,
  );

  final DynamicLibrary _lib;
  Pointer<Void> _nativeHandle;
  Pointer<Void> get _handle {
    if (_closed) throw StateError('CrispasrSession is closed');
    _ensureNotInCallback();
    return _nativeHandle;
  }

  final String _backend;
  bool _closed = false;
  final Set<StreamingSession> _streams = {};

  /// Open a model file. Backend is auto-detected from the GGUF
  /// `general.architecture` metadata key.
  ///
  /// Throws when the loaded dylib is pre-0.4.0 (no `crispasr_session_*`
  /// symbols) or when the backend identified in the file wasn't compiled
  /// into that dylib (`availableBackends` to introspect).
  factory CrispasrSession.open(
    String modelPath, {
    int nThreads = 4,
    String? libPath,
    String? backend,
  }) {
    final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
    if (!lib.providesSymbol('crispasr_session_open')) {
      throw UnsupportedError(
          'Unified session API not available — rebuild CrispASR with 0.4.0+ helpers.');
    }

    final pathPtr = modelPath.toNativeUtf8();
    Pointer<Utf8> bePtr = nullptr;
    try {
      Pointer<Void> handle;
      if (backend != null && backend.isNotEmpty) {
        bePtr = backend.toNativeUtf8();
        final openExpl = lib.lookupFunction<
            Pointer<Void> Function(Pointer<Utf8>, Pointer<Utf8>, Int32),
            Pointer<Void> Function(Pointer<Utf8>, Pointer<Utf8>, int)>(
          'crispasr_session_open_explicit',
        );
        handle = openExpl(pathPtr, bePtr, nThreads);
      } else {
        final open = lib.lookupFunction<
            Pointer<Void> Function(Pointer<Utf8>, Int32),
            Pointer<Void> Function(Pointer<Utf8>, int)>(
          'crispasr_session_open',
        );
        handle = open(pathPtr, nThreads);
      }
      if (handle == nullptr) {
        throw Exception(
            'crispasr_session_open returned null — either the GGUF backend '
            'isn\'t one of ${_availableBackends(lib).join(", ")} or the '
            'file is unreadable.');
      }
      final backendFn = lib.lookupFunction<
          Pointer<Utf8> Function(Pointer<Void>),
          Pointer<Utf8> Function(Pointer<Void>)>('crispasr_session_backend');
      final bp = backendFn(handle);
      final be = bp == nullptr ? '' : bp.toDartString();
      return CrispasrSession._(lib, handle, be);
    } finally {
      calloc.free(pathPtr);
      if (bePtr != nullptr) calloc.free(bePtr);
    }
  }

  /// Open a session with explicit runtime knobs (CrispASR 0.6.1+).
  ///
  /// Wraps `crispasr_session_open_with_params`. Use this when the host
  /// app wants to toggle GPU offload or verbosity per session — the
  /// historical [open] factory always defaulted to GPU-on / silent.
  ///
  /// `useGpu = false` forces every backend that has a `use_gpu` field
  /// in its context_params to take the CPU path. Backends without that
  /// field (whisper-via-context, kyutai-stt, firered-asr, glm-asr,
  /// moonshine-streaming, gemma4-e2b, m2m100, mimo-asr, omniasr,
  /// canary-ctc, voxtral4b, wav2vec2) ignore the toggle silently —
  /// their GPU path is decided at compile time.
  ///
  /// Throws [UnsupportedError] when the loaded dylib predates 0.6.1
  /// (no `crispasr_session_open_with_params` symbol). Falls back to
  /// the regular [open] in that case via the binding's caller, not
  /// here.
  factory CrispasrSession.openWithParams(
    String modelPath, {
    int nThreads = 4,
    bool useGpu = true,
    int verbosity = 0,

    /// CrispASR 0.6.2+: enable flash-attention on backends that have
    /// a flash-attn path (whisper today; LLM backends incrementally).
    /// Defaults true to match the ggml convention.
    bool flashAttn = true,

    /// CrispASR 0.6.2+: cap on GPU-offloaded transformer layers for
    /// LLM-based backends. -1 = "as many as possible" (the C-side
    /// sentinel); 0 = CPU-only LLM inference; >0 = bounded.
    int nGpuLayers = -1,
    String? backend,
    String? libPath,
  }) {
    final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
    if (!lib.providesSymbol('crispasr_session_open_with_params')) {
      throw UnsupportedError(
          'crispasr_session_open_with_params missing — needs CrispASR 0.6.1+. '
          'Use CrispasrSession.open() for older builds.');
    }
    // ABI struct layout (see crispasr_open_params_v1 in
    // src/crispasr_c_api.cpp): int32 abi_version, n_threads, use_gpu,
    // verbosity, flash_attn, n_gpu_layers + 6 reserved int32. Total
    // 48 bytes — same size as the v1 layout (we used 2 of the 8
    // reserved slots).
    final paramsPtr = calloc<Uint8>(48);
    final ints = paramsPtr.cast<Int32>();
    ints[0] = 2; // abi_version (v2 — opt into flash_attn / n_gpu_layers)
    ints[1] = nThreads; // n_threads
    ints[2] = useGpu ? 1 : 0;
    ints[3] = verbosity;
    ints[4] = flashAttn ? 1 : 0;
    ints[5] = nGpuLayers;
    final pathPtr = modelPath.toNativeUtf8();
    final bePtr = backend != null && backend.isNotEmpty
        ? backend.toNativeUtf8()
        : nullptr;
    try {
      final fn = lib.lookupFunction<
          Pointer<Void> Function(Pointer<Utf8>, Pointer<Utf8>, Pointer<Uint8>),
          Pointer<Void> Function(Pointer<Utf8>, Pointer<Utf8>,
              Pointer<Uint8>)>('crispasr_session_open_with_params');
      final handle = fn(pathPtr, bePtr.cast<Utf8>(), paramsPtr);
      if (handle == nullptr) {
        throw Exception(
            'crispasr_session_open_with_params returned null — either the '
            'GGUF backend isn\'t one of ${_availableBackends(lib).join(", ")} '
            'or the file is unreadable.');
      }
      final backendFn = lib.lookupFunction<
          Pointer<Utf8> Function(Pointer<Void>),
          Pointer<Utf8> Function(Pointer<Void>)>('crispasr_session_backend');
      final bp = backendFn(handle);
      final be = bp == nullptr ? '' : bp.toDartString();
      return CrispasrSession._(lib, handle, be);
    } finally {
      calloc.free(pathPtr);
      if (bePtr != nullptr) calloc.free(bePtr);
      calloc.free(paramsPtr);
    }
  }

  /// List of backend names compiled into the loaded libwhisper.
  /// Always includes 'whisper'. Non-Whisper backends are added as they
  /// get linked in (parakeet, canary, qwen3, …).
  static List<String> availableBackends({String? libPath}) {
    try {
      final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
      return _availableBackends(lib);
    } catch (_) {
      return const [];
    }
  }

  static List<String> _availableBackends(DynamicLibrary lib) {
    if (!lib.providesSymbol('crispasr_session_available_backends')) {
      return const [];
    }
    final fn = lib.lookupFunction<
        Int32 Function(Pointer<Utf8>, Int32),
        int Function(
            Pointer<Utf8>, int)>('crispasr_session_available_backends');
    // Two-call protocol: first call with a probe buffer reads the
    // full list length from the return value, then re-allocate at
    // (length+1) bytes so trailing entries don't get cut off. The
    // hard-coded 256-byte buffer that used to live here truncated
    // the list at "omn" once CrispASR crossed ~30 backends — every
    // entry past that point silently disappeared, and CrisperWeaver's
    // front-door check rejected models whose backend happened to fall
    // off the cliff (#7 second wave: moonshine / mimo-asr /
    // omniasr-llm-unlimited all reported as missing).
    const probeCap = 256;
    final probe = calloc<Uint8>(probeCap);
    int needed;
    try {
      needed = fn(probe.cast<Utf8>(), probeCap);
    } finally {
      calloc.free(probe);
    }
    if (needed <= 0) return const <String>[];
    // Round up generously — `needed` is the list size at the moment
    // of the probe; another thread might extend the list before the
    // second call (unlikely in practice but cheap to guard).
    final cap = needed + 64;
    final buf = calloc<Uint8>(cap);
    try {
      final ptr = buf.cast<Utf8>();
      fn(ptr, cap);
      final csv = ptr.toDartString();
      return csv.isEmpty
          ? const <String>[]
          : csv.split(',').map((s) => s.trim()).toList();
    } finally {
      calloc.free(buf);
    }
  }

  /// Name of the backend this session ended up using.
  String get backend => _backend;
  bool get isClosed => _closed;

  /// The acoustic language Whisper detected on the last transcribe, as an
  /// ISO-639-1 code ("en"). Whisper-only; other backends return the session's
  /// source-language hint, or "unknown" (also on dylibs predating the accessor).
  String detectedLanguage() {
    if (!_lib.providesSymbol('crispasr_session_detected_language')) {
      return 'unknown';
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>, Int32),
        int Function(Pointer<Void>, Pointer<Utf8>,
            int)>('crispasr_session_detected_language');
    final buf = calloc<Uint8>(32);
    try {
      fn(_handle, buf.cast<Utf8>(), 32);
      final s = buf.cast<Utf8>().toDartString();
      return s.isEmpty ? 'unknown' : s;
    } finally {
      calloc.free(buf);
    }
  }

  /// Transcribe 16 kHz mono float32 PCM. Returns a list of segments
  /// with word-level timings when the backend supports them.
  ///
  /// Pass [language] as an ISO 639-1 code ("en", "de", "ja", …) to steer
  /// backends that accept a source-language hint (whisper / canary /
  /// cohere / voxtral / voxtral4b / lfm3-audio). Backends that auto-detect
  /// (parakeet) or that don't expose a language input
  /// (granite / wav2vec2 / fastconformer-ctc) ignore the hint silently.
  /// `null` or empty preserves each backend's historical default.
  List<SessionSegment> transcribe(Float32List pcm, {String? language}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    _ensureNotInCallback();
    if (pcm.isEmpty) return const [];

    final samples = calloc<Float>(pcm.length);
    for (var i = 0; i < pcm.length; i++) {
      samples[i] = pcm[i];
    }

    Pointer<Void> res;
    Pointer<Utf8>? langPtr;
    if (language != null && language.isNotEmpty) {
      langPtr = language.toNativeUtf8();
      final fn = _lib.lookupFunction<
          Pointer<Void> Function(
              Pointer<Void>, Pointer<Float>, Int32, Pointer<Utf8>),
          Pointer<Void> Function(
              Pointer<Void>, Pointer<Float>, int, Pointer<Utf8>)>(
        'crispasr_session_transcribe_lang',
      );
      res = fn(_handle, samples, pcm.length, langPtr);
    } else {
      final fn = _lib.lookupFunction<
          Pointer<Void> Function(Pointer<Void>, Pointer<Float>, Int32),
          Pointer<Void> Function(Pointer<Void>, Pointer<Float>, int)>(
        'crispasr_session_transcribe',
      );
      res = fn(_handle, samples, pcm.length);
    }
    calloc.free(samples);
    if (langPtr != null) calloc.free(langPtr);
    if (res == nullptr) {
      setReturnLogits(false);
      throw Exception('crispasr_session_transcribe returned null');
    }

    try {
      return _readSegments(_lib, res);
    } finally {
      setReturnLogits(false);
      final freeFn = _lib.lookupFunction<Void Function(Pointer<Void>),
          void Function(Pointer<Void>)>(
        'crispasr_session_result_free',
      );
      freeFn(res);
      _rethrowCallbackError();
    }
  }

  /// Transcribe and also return the per-frame CTC logits captured for
  /// this call (backends with a dense CTC grid: Omni CTC, wav2vec2/hubert/
  /// data2vec, canary-ctc).
  ///
  /// Enables logit capture for the duration of the call — the caller need
  /// not call [setReturnLogits] first — then returns `(segments, logits)`.
  /// The [CtcLogits] grid is frame-major (`data[t * nVocab + v]`); see
  /// [CtcLogits]. It is `null` for backends that don't produce a dense CTC
  /// grid, when the transcript is empty, or on a dylib predating the accessor
  /// (which falls back to a plain [transcribe]).
  ///
  /// [language] behaves exactly as in [transcribe].
  (List<SessionSegment>, CtcLogits?) transcribeWithLogits(
    Float32List pcm, {
    String? language,
  }) {
    if (_closed) throw StateError('CrispasrSession is closed');
    _ensureNotInCallback();
    if (pcm.isEmpty) return (const <SessionSegment>[], null);
    if (!_lib.providesSymbol('crispasr_session_result_logits')) {
      return (transcribe(pcm, language: language), null); // old dylib
    }

    setReturnLogits(true);

    final samples = calloc<Float>(pcm.length);
    for (var i = 0; i < pcm.length; i++) {
      samples[i] = pcm[i];
    }

    Pointer<Void> res;
    Pointer<Utf8>? langPtr;
    if (language != null && language.isNotEmpty) {
      langPtr = language.toNativeUtf8();
      final fn = _lib.lookupFunction<
          Pointer<Void> Function(
              Pointer<Void>, Pointer<Float>, Int32, Pointer<Utf8>),
          Pointer<Void> Function(
              Pointer<Void>, Pointer<Float>, int, Pointer<Utf8>)>(
        'crispasr_session_transcribe_lang',
      );
      res = fn(_handle, samples, pcm.length, langPtr);
    } else {
      final fn = _lib.lookupFunction<
          Pointer<Void> Function(Pointer<Void>, Pointer<Float>, Int32),
          Pointer<Void> Function(Pointer<Void>, Pointer<Float>, int)>(
        'crispasr_session_transcribe',
      );
      res = fn(_handle, samples, pcm.length);
    }
    calloc.free(samples);
    if (langPtr != null) calloc.free(langPtr);
    if (res == nullptr) {
      throw Exception('crispasr_session_transcribe returned null');
    }

    try {
      // Read both segments and logits before the result handle is freed.
      final segs = _readSegments(_lib, res);
      final logits = _readLogits(res);
      return (segs, logits);
    } finally {
      final freeFn = _lib.lookupFunction<Void Function(Pointer<Void>),
          void Function(Pointer<Void>)>(
        'crispasr_session_result_free',
      );
      freeFn(res);
      _rethrowCallbackError();
    }
  }

  /// Chunked-encode transcribe (issue #208).
  ///
  /// Forces the Parakeet backend through its bounded overlapping-window
  /// long-form path regardless of length, so long files transcribe in bounded
  /// time and don't drop sections. Inert (== [transcribe]) on non-Parakeet
  /// backends. [chunkSeconds] <= 0 keeps the per-model default window;
  /// [overlapSeconds] < 0 keeps the default overlap.
  ///
  /// Poll [getTranscriptionProgress] (0..100) from a UI isolate/timer to render
  /// a progress bar — it now tracks the chunked windows. Falls back to
  /// [transcribe] if the loaded libcrispasr predates the chunked entry point.
  List<SessionSegment> transcribeChunked(
    Float32List pcm, {
    int chunkSeconds = 0,
    int overlapSeconds = -1,
    String? language,
  }) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (pcm.isEmpty) return const [];
    if (!_lib.providesSymbol('crispasr_session_transcribe_chunked_lang')) {
      return transcribe(pcm, language: language); // old dylib
    }

    final samples = calloc<Float>(pcm.length);
    for (var i = 0; i < pcm.length; i++) {
      samples[i] = pcm[i];
    }
    final langPtr = (language != null && language.isNotEmpty)
        ? language.toNativeUtf8()
        : nullptr;

    final fn = _lib.lookupFunction<
        Pointer<Void> Function(
            Pointer<Void>, Pointer<Float>, Int32, Int32, Int32, Pointer<Utf8>),
        Pointer<Void> Function(
            Pointer<Void>, Pointer<Float>, int, int, int, Pointer<Utf8>)>(
      'crispasr_session_transcribe_chunked_lang',
    );
    final res =
        fn(_handle, samples, pcm.length, chunkSeconds, overlapSeconds, langPtr);
    calloc.free(samples);
    if (langPtr != nullptr) calloc.free(langPtr);
    if (res == nullptr) {
      throw Exception('crispasr_session_transcribe_chunked returned null');
    }

    try {
      return _readSegments(_lib, res);
    } finally {
      final freeFn = _lib.lookupFunction<Void Function(Pointer<Void>),
          void Function(Pointer<Void>)>(
        'crispasr_session_result_free',
      );
      freeFn(res);
      _rethrowCallbackError();
    }
  }

  /// Transcribe with Silero VAD segmentation + crispasr-style stitching.
  ///
  /// Runs VAD on [pcm], merges short / overlong speech slices into usable
  /// chunks, stitches them into a single buffer with 0.1s silence gaps,
  /// calls the backend once on the stitched buffer, then remaps segment
  /// and word timestamps back to original-audio positions.
  ///
  /// [vadModelPath] must point to a Silero GGUF on disk (e.g. the one
  /// bundled as a Flutter asset). If it's empty or the model fails to
  /// load, this falls back to a plain [transcribe] call so callers always
  /// get a result when audio exists.
  ///
  /// Compared to calling [transcribe] on the raw buffer, this:
  /// * skips silence, cutting encoder cost substantially for sparse audio;
  /// * preserves cross-segment decoder context (one call, not N), which
  ///   matters for O(T²) backends such as parakeet / cohere / canary.
  List<SessionSegment> transcribeVad(
    Float32List pcm,
    String vadModelPath, {
    int sampleRate = 16000,
    SessionVadOptions options = const SessionVadOptions(),
    String? language,
  }) {
    if (_closed) throw StateError('CrispasrSession is closed');
    _ensureNotInCallback();
    if (pcm.isEmpty) return const [];

    final samples = calloc<Float>(pcm.length);
    for (var i = 0; i < pcm.length; i++) {
      samples[i] = pcm[i];
    }
    final vadPathPtr = vadModelPath.toNativeUtf8();

    // ABI struct layout must match crispasr_vad_abi_opts in crispasr_c_api.cpp.
    // float threshold + 5 x int32 = 24 bytes.
    final optsPtr = calloc<Uint8>(24);
    optsPtr.cast<Float>().value = options.threshold;
    final intView = (optsPtr + 4).cast<Int32>();
    intView[0] = options.minSpeechDurationMs;
    intView[1] = options.minSilenceDurationMs;
    intView[2] = options.speechPadMs;
    intView[3] = options.chunkSeconds;
    intView[4] = options.nThreads;

    Pointer<Void> res;
    Pointer<Utf8>? langPtr;
    if (language != null && language.isNotEmpty) {
      langPtr = language.toNativeUtf8();
      final fn = _lib.lookupFunction<
          Pointer<Void> Function(Pointer<Void>, Pointer<Float>, Int32, Int32,
              Pointer<Utf8>, Pointer<Uint8>, Pointer<Utf8>),
          Pointer<Void> Function(Pointer<Void>, Pointer<Float>, int, int,
              Pointer<Utf8>, Pointer<Uint8>, Pointer<Utf8>)>(
        'crispasr_session_transcribe_vad_lang',
      );
      res = fn(_handle, samples, pcm.length, sampleRate, vadPathPtr, optsPtr,
          langPtr);
    } else {
      final fn = _lib.lookupFunction<
          Pointer<Void> Function(Pointer<Void>, Pointer<Float>, Int32, Int32,
              Pointer<Utf8>, Pointer<Uint8>),
          Pointer<Void> Function(Pointer<Void>, Pointer<Float>, int, int,
              Pointer<Utf8>, Pointer<Uint8>)>(
        'crispasr_session_transcribe_vad',
      );
      res = fn(_handle, samples, pcm.length, sampleRate, vadPathPtr, optsPtr);
    }
    calloc.free(samples);
    calloc.free(vadPathPtr);
    calloc.free(optsPtr);
    if (langPtr != null) calloc.free(langPtr);
    if (res == nullptr) {
      throw Exception('crispasr_session_transcribe_vad returned null');
    }

    try {
      return _readSegments(_lib, res);
    } finally {
      final freeFn = _lib.lookupFunction<Void Function(Pointer<Void>),
          void Function(Pointer<Void>)>('crispasr_session_result_free');
      freeFn(res);
      _rethrowCallbackError();
    }
  }

  static List<SessionSegment> _readSegments(
      DynamicLibrary lib, Pointer<Void> res) {
    final nSegs = lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_result_n_segments')(res);
    final segText = lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Int32),
        Pointer<Utf8> Function(Pointer<Void>, int)>(
      'crispasr_session_result_segment_text',
    );
    final segT0 = lib.lookupFunction<Int64 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_result_segment_t0');
    final segT1 = lib.lookupFunction<Int64 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_result_segment_t1');
    // Per-segment no_speech_prob (Whisper). Probe like word_p — older dylibs
    // lack the symbol; fall back to the -1.0 "no data" sentinel.
    final segNSPFn =
        lib.providesSymbol('crispasr_session_result_segment_no_speech_prob')
            ? lib.lookupFunction<
                Float Function(Pointer<Void>, Int32),
                double Function(Pointer<Void>,
                    int)>('crispasr_session_result_segment_no_speech_prob')
            : null;
    // #300: native per-segment speaker label; probe like the others so a
    // newer package keeps working against an older dylib.
    final segSpkFn = lib
            .providesSymbol('crispasr_session_result_segment_speaker')
        ? lib.lookupFunction<
            Pointer<Utf8> Function(Pointer<Void>, Int32),
            Pointer<Utf8> Function(
                Pointer<Void>, int)>('crispasr_session_result_segment_speaker')
        : null;
    final nWords = lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_result_n_words');
    final wordText = lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Int32, Int32),
        Pointer<Utf8> Function(Pointer<Void>, int, int)>(
      'crispasr_session_result_word_text',
    );
    final wordT0 = lib.lookupFunction<
        Int64 Function(Pointer<Void>, Int32, Int32),
        int Function(
            Pointer<Void>, int, int)>('crispasr_session_result_word_t0');
    final wordT1 = lib.lookupFunction<
        Int64 Function(Pointer<Void>, Int32, Int32),
        int Function(
            Pointer<Void>, int, int)>('crispasr_session_result_word_t1');
    // crispasr_session_result_word_p was added 2026-05-02 to surface
    // per-word probabilities for backends that emit them. Older
    // libwhisper builds don't have the symbol — probe and fall back to
    // 1.0 (the documented "uniform confidence" default) so this
    // binding stays loadable against pre-2026-05 dylibs.
    final wordPFn = lib.providesSymbol('crispasr_session_result_word_p')
        ? lib.lookupFunction<
            Float Function(Pointer<Void>, Int32, Int32),
            double Function(
                Pointer<Void>, int, int)>('crispasr_session_result_word_p')
        : null;
    // 0.5.13: per-word top-N alternative candidates. All three symbols
    // landed together so a single guard covers presence; pre-0.5.13
    // dylibs report no alts and the UI hides the affordance.
    final wordNAltsFn = lib
            .providesSymbol('crispasr_session_result_word_n_alts')
        ? lib.lookupFunction<
            Int32 Function(Pointer<Void>, Int32, Int32),
            int Function(
                Pointer<Void>, int, int)>('crispasr_session_result_word_n_alts')
        : null;
    final wordAltTextFn =
        lib.providesSymbol('crispasr_session_result_word_alt_text')
            ? lib.lookupFunction<
                Pointer<Utf8> Function(Pointer<Void>, Int32, Int32, Int32),
                Pointer<Utf8> Function(Pointer<Void>, int, int,
                    int)>('crispasr_session_result_word_alt_text')
            : null;
    final wordAltPFn = lib.providesSymbol('crispasr_session_result_word_alt_p')
        ? lib.lookupFunction<
            Float Function(Pointer<Void>, Int32, Int32, Int32),
            double Function(Pointer<Void>, int, int,
                int)>('crispasr_session_result_word_alt_p')
        : null;

    // Shared-session tokens (issue #549): probe all five symbols together so an
    // older dylib without token support falls back to empty lists.
    final hasTokens = lib.providesSymbol('crispasr_session_result_n_tokens') &&
        lib.providesSymbol('crispasr_session_result_token_text') &&
        lib.providesSymbol('crispasr_session_result_token_t0') &&
        lib.providesSymbol('crispasr_session_result_token_t1') &&
        lib.providesSymbol('crispasr_session_result_token_p');
    final nTokensFn = hasTokens
        ? lib.lookupFunction<
            Int32 Function(Pointer<Void>, Int32),
            int Function(
                Pointer<Void>, int)>('crispasr_session_result_n_tokens')
        : null;
    final tokenTextFn = hasTokens
        ? lib.lookupFunction<
            Pointer<Utf8> Function(Pointer<Void>, Int32, Int32),
            Pointer<Utf8> Function(Pointer<Void>, int, int)>(
            'crispasr_session_result_token_text',
          )
        : null;
    final tokenT0Fn = hasTokens
        ? lib.lookupFunction<Int64 Function(Pointer<Void>, Int32, Int32),
            int Function(Pointer<Void>, int, int)>(
            'crispasr_session_result_token_t0',
          )
        : null;
    final tokenT1Fn = hasTokens
        ? lib.lookupFunction<Int64 Function(Pointer<Void>, Int32, Int32),
            int Function(Pointer<Void>, int, int)>(
            'crispasr_session_result_token_t1',
          )
        : null;
    final tokenPFn = hasTokens
        ? lib.lookupFunction<Float Function(Pointer<Void>, Int32, Int32),
            double Function(Pointer<Void>, int, int)>(
            'crispasr_session_result_token_p',
          )
        : null;

    final out = <SessionSegment>[];
    for (var i = 0; i < nSegs; i++) {
      final tp = segText(res, i);
      // Byte-level BPE models (Qwen3-ASR) can stop inside a multibyte
      // character when generation is capped, and a word is a run of token
      // pieces, so segment, word and alt text are not always valid UTF-8.
      // Strict decoding threw FormatException and lost the whole result;
      // the bad bytes become U+FFFD, as for whisper token text.
      final text =
          tp == nullptr ? '' : _decodeCString(tp, allowMalformed: true);
      final t0raw = segT0(res, i);
      final t1raw = segT1(res, i);
      // Segments always have timestamps, but preserve -1 sentinel if ever missing
      final t0 = t0raw < 0 ? -1.0 : t0raw / 100.0;
      final t1 = t1raw < 0 ? -1.0 : t1raw / 100.0;
      final nsp = segNSPFn == null ? -1.0 : segNSPFn(res, i);
      final spkP = segSpkFn == null ? nullptr : segSpkFn(res, i);
      final spk = spkP == nullptr ? '' : _decodeCString(spkP);
      final wc = nWords(res, i);
      final words = <Word>[];
      for (var k = 0; k < wc; k++) {
        final wp = wordText(res, i, k);
        final wt =
            wp == nullptr ? '' : _decodeCString(wp, allowMalformed: true);
        // Preserve -1 absent timing instead of -0.01: native returns -1 cs for
        // missing token/word timing; dividing would give -0.01 sec. Return -1.0 sec sentinel.
        final wt0raw = wordT0(res, i, k);
        final wt1raw = wordT1(res, i, k);
        final wt0 = _hasTs(wt0raw, wt1raw) ? wt0raw / 100.0 : -1.0;
        final wt1 = _hasTs(wt0raw, wt1raw) ? wt1raw / 100.0 : -1.0;
        // -1.0 from the C side means "no per-word probability for this
        // backend" — clamp to 1.0 so the UI renders neutrally rather
        // than treating it as zero confidence.
        var p = wordPFn == null ? 1.0 : wordPFn(res, i, k);
        if (p < 0) p = 1.0;
        var alts = const <AltToken>[];
        if (wordNAltsFn != null &&
            wordAltTextFn != null &&
            wordAltPFn != null) {
          final nA = wordNAltsFn(res, i, k);
          if (nA > 0) {
            final list = <AltToken>[];
            for (var a = 0; a < nA; a++) {
              final tp2 = wordAltTextFn(res, i, k, a);
              final atext = tp2 == nullptr
                  ? ''
                  : _decodeCString(tp2, allowMalformed: true);
              if (atext.isEmpty) continue;
              list.add(AltToken(text: atext, p: wordAltPFn(res, i, k, a)));
            }
            alts = list;
          }
        }
        words.add(Word(
          text: wt,
          start: wt0,
          end: wt1,
          p: p,
          alts: alts,
        ));
      }
      // Tokens: copy raw bytes losslessly before result free, with empty
      // fallback on older libraries. Preserve -1 sentinel and expose via
      // SessionToken.hasTimestamps without breaking old constructors.
      final tokens = <SessionToken>[];
      if (hasTokens &&
          nTokensFn != null &&
          tokenTextFn != null &&
          tokenT0Fn != null &&
          tokenT1Fn != null &&
          tokenPFn != null) {
        final tc = nTokensFn(res, i);
        for (var k = 0; k < tc; k++) {
          final tptr = tokenTextFn(res, i, k);
          final raw = _copyCStringBytes(tptr);
          final ttext =
              raw.isEmpty ? '' : utf8.decode(raw, allowMalformed: true);
          final tt0raw = tokenT0Fn(res, i, k);
          final tt1raw = tokenT1Fn(res, i, k);
          final tt0 = _hasTs(tt0raw, tt1raw) ? tt0raw / 100.0 : -1.0;
          final tt1 = _hasTs(tt0raw, tt1raw) ? tt1raw / 100.0 : -1.0;
          var tp = tokenPFn(res, i, k);
          if (tp < -0.5) tp = -1.0; // preserve sentinel
          tokens.add(SessionToken(
              text: ttext, rawBytes: raw, start: tt0, end: tt1, p: tp));
        }
      }
      out.add(SessionSegment(
          text: text.trim(),
          start: t0,
          end: t1,
          words: words,
          noSpeechProb: nsp,
          speaker: spk,
          tokens: tokens));
    }
    return out;
  }

  /// Lift out the per-frame CTC logits attached to [res], if any, into a
  /// Dart-owned [CtcLogits] before the result handle is freed. Returns `null`
  /// unless the session opted in via [setReturnLogits] and the backend
  /// produced a dense CTC grid (Omni CTC, wav2vec2/hubert/data2vec, canary-ctc).
  CtcLogits? _readLogits(Pointer<Void> res) {
    final nFramesFn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_result_n_logit_frames');
    final nVocabFn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_result_n_logit_vocab');
    final logitsFn = _lib.lookupFunction<
        Pointer<Float> Function(Pointer<Void>),
        Pointer<Float> Function(
            Pointer<Void>)>('crispasr_session_result_logits');
    final nFrames = nFramesFn(res);
    final nVocab = nVocabFn(res);
    final ptr = logitsFn(res);
    if (nFrames <= 0 || nVocab <= 0 || ptr == nullptr) return null;
    // The buffer is owned by the result — `asTypedList` views the native
    // float* without copying, then `Float32List.fromList(...)` copies it into
    // Dart-owned memory before the caller frees the result (same view-then-copy
    // pattern as [synthesize] / [decodeAudioFile]).
    final view = ptr.asTypedList(nFrames * nVocab);
    return CtcLogits(
      nVocab: nVocab,
      nFrames: nFrames,
      data: Float32List.fromList(view),
    );
  }

  /// The Omni CTC vocabulary as raw pieces, indexed by token id
  /// (`vocab[id]`). Pieces keep their word-boundary marker intact (the v2
  /// Omni vocab uses a literal space, v1 uses U+2581), so a consumer can
  /// detokenize a greedy CTC decode over the grid from [transcribeWithLogits].
  /// Returns `null` for backends that don't expose a CTC vocab or on a dylib
  /// predating the accessor.
  List<String>? ctcVocab() {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_token_text')) return null;
    final nVocabFn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_n_vocab');
    final tokenTextFn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Int32),
        Pointer<Utf8> Function(
            Pointer<Void>, int)>('crispasr_session_token_text');
    final n = nVocabFn(_handle);
    if (n <= 0) return null;
    final vocab = List<String>.filled(n, '');
    for (var i = 0; i < n; i++) {
      final p = tokenTextFn(_handle, i);
      vocab[i] = p == nullptr ? '' : p.toDartString();
    }
    return vocab;
  }

  // ---------------------------------------------------------------------------
  // TTS synthesis (vibevoice, qwen3-tts, miotts, moss-tts, kokoro, orpheus, chatterbox, zonos-tts, zonos3, lfm2-audio, dots-tts, fireredtts3, and others)
  // ---------------------------------------------------------------------------

  /// Load a separate codec GGUF (qwen3-tts, moss-tts, moss-tts-local; no-op for other backends).
  void setCodecPath(String path) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_codec_path')) {
      throw UnsupportedError(
          'TTS codec API not available in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(
            Pointer<Void>, Pointer<Utf8>)>('crispasr_session_set_codec_path');
    final p = path.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc != 0) {
        throw Exception('setCodecPath failed (rc=$rc) for backend $_backend');
      }
    } finally {
      calloc.free(p);
    }
  }

  /// Drop the kokoro per-session phoneme cache. No-op for non-kokoro backends.
  /// Useful for long-running daemons that resynthesize across many speakers
  /// and want bounded memory. (PLAN #56 #5)
  void clearPhonemeCache() {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_kokoro_clear_phoneme_cache')) {
      return; // older libcrispasr build — no-op
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>),
        int Function(
            Pointer<Void>)>('crispasr_session_kokoro_clear_phoneme_cache');
    final rc = fn(_handle);
    if (rc != 0) throw Exception('clearPhonemeCache failed (rc=$rc)');
  }

  // ---------------------------------------------------------------------------
  // Sticky session-state setters (PLAN #59 partial unblock).
  // ---------------------------------------------------------------------------

  /// Word timestamps on (default) or off. Cohere Transcribe 2 skips its
  /// timestamp heads and forced alignment when off, which saves time when only
  /// the text is needed; segments then carry no words. Other backends ignore it.
  void setWordTimestamps(bool enabled) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_word_timestamps')) {
      throw UnsupportedError(
          'setWordTimestamps is not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32),
        int Function(
            Pointer<Void>, int)>('crispasr_session_set_word_timestamps');
    final rc = fn(_handle, enabled ? 1 : 0);
    if (rc != 0) throw Exception('setWordTimestamps failed (rc=$rc)');
  }

  /// Sticky transcript mode. Cohere Transcribe 2: 'verbatim' (default, keeps
  /// fillers and repetitions) or 'clean'. Empty string restores the default.
  /// Other backends ignore it.
  void setTranscriptMode(String mode) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_transcript_mode')) {
      throw UnsupportedError(
          'setTranscriptMode is not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(Pointer<Void>,
            Pointer<Utf8>)>('crispasr_session_set_transcript_mode');
    final p = mode.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc == -2) {
        throw ArgumentError.value(
            mode, 'mode', "expected 'verbatim' or 'clean'");
      }
      if (rc != 0) throw Exception('setTranscriptMode failed (rc=$rc)');
    } finally {
      calloc.free(p);
    }
  }

  /// Sticky source-language hint (canary, cohere, voxtral, whisper).
  /// Empty string clears. Per-call language arg passed to transcribe
  /// methods still wins.
  void setSourceLanguage(String lang) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_source_language')) {
      throw UnsupportedError(
          'session-state API not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(Pointer<Void>,
            Pointer<Utf8>)>('crispasr_session_set_source_language');
    final p = lang.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc != 0) throw Exception('setSourceLanguage failed (rc=$rc)');
    } finally {
      calloc.free(p);
    }
  }

  /// Sticky target-language. When set ≠ source on canary/cohere, the backend
  /// emits a translation. For whisper, pair with [setTranslate]`(true)`.
  void setTargetLanguage(String lang) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_target_language')) {
      throw UnsupportedError(
          'session-state API not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(Pointer<Void>,
            Pointer<Utf8>)>('crispasr_session_set_target_language');
    final p = lang.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc != 0) throw Exception('setTargetLanguage failed (rc=$rc)');
    } finally {
      calloc.free(p);
    }
  }

  /// Language a voice-cloning REFERENCE clip is spoken in (issue #329).
  ///
  /// Cross-lingual TTS backends (cosyvoice3) compare it to the requested output
  /// language — [setTargetLanguage], falling back to [setSourceLanguage] — and
  /// drop the reference transcript when they differ, so the clone speaks the
  /// target language instead of carrying the reference's accent.
  ///
  /// Optional: the backend otherwise infers it from the voice bank or the
  /// reference transcript, and that inference declines rather than guesses on a
  /// short transcript. When it declines the requested target language has no
  /// effect — set this to make it explicit. Empty string clears.
  void setTtsReferenceLanguage(String lang) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_tts_reference_language')) {
      throw UnsupportedError(
          'session-state API not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(Pointer<Void>,
            Pointer<Utf8>)>('crispasr_session_set_tts_reference_language');
    final p = lang.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc != 0) throw Exception('setTtsReferenceLanguage failed (rc=$rc)');
    } finally {
      calloc.free(p);
    }
  }

  /// Toggle punctuation + capitalisation in the output (canary/cohere
  /// natively; LLM backends via post-process strip). Default true.
  void setPunctuation(bool enable) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_punctuation')) {
      throw UnsupportedError(
          'session-state API not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_set_punctuation');
    final rc = fn(_handle, enable ? 1 : 0);
    if (rc != 0) throw Exception('setPunctuation failed (rc=$rc)');
  }

  /// Select + load a punctuation-restoration model on the session.
  ///
  /// [model] is an alias (`auto` / `firered` / `fullstop` / `punctuate-all` /
  /// `pcs`) or a path to a `.gguf`; `'none'` or `''` unloads. Auto-downloads on
  /// first use. Restores punctuation on backends that emit none (parakeet
  /// RNNT/CTC, etc.) — the same post-processor the CLI `--punc-model` applies.
  void setPuncModel(String model) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_punc_model')) {
      throw UnsupportedError(
          'punc-model API not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(
            Pointer<Void>, Pointer<Utf8>)>('crispasr_session_set_punc_model');
    final p = model.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc != 0) throw Exception('setPuncModel failed (rc=$rc)');
    } finally {
      calloc.free(p);
    }
  }

  /// Select the G2P pronunciation dictionary for TTS phonemization
  /// (`olaph` / `open-dict` or a path). Empty string keeps the default.
  void setG2pDict(String source) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_g2p_dict')) {
      throw UnsupportedError(
          'crispasr_session_set_g2p_dict not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(
            Pointer<Void>, Pointer<Utf8>)>('crispasr_session_set_g2p_dict');
    final p = source.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc != 0) throw Exception('setG2pDict failed (rc=$rc)');
    } finally {
      calloc.free(p);
    }
  }

  /// Whisper sticky `--translate`. For canary/cohere/voxtral the equivalent
  /// is [setTargetLanguage] ≠ source.
  void setTranslate(bool enable) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_translate')) {
      throw UnsupportedError(
          'session-state API not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_set_translate');
    final rc = fn(_handle, enable ? 1 : 0);
    if (rc != 0) throw Exception('setTranslate failed (rc=$rc)');
  }

  /// Sticky audio Q&A prompt for instruct-tuned audio-LLM backends
  /// (voxtral / voxtral4b / qwen3-asr / lfm3-audio, where it replaces the
  /// `Perform ASR in <language>.` system prompt). When set, the backend answers
  /// the question instead of producing a verbatim transcript:
  ///
  ///     session.setAsk("What is the speaker's tone?");
  ///     final segs = session.transcribe(pcm);
  ///     // segs[0].text == "The speaker sounds calm and measured..."
  ///
  /// Pass an empty string to clear and resume verbatim transcription.
  /// Backends without an instruct-tuned LLM head ignore the call —
  /// it's a no-op rather than an error so callers can set it
  /// unconditionally.
  void setAsk(String prompt) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_ask')) {
      throw UnsupportedError(
          'setAsk API not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(Pointer<Void>, Pointer<Utf8>)>('crispasr_session_set_ask');
    final p = prompt.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc != 0) throw Exception('setAsk failed (rc=$rc)');
    } finally {
      calloc.free(p);
    }
  }

  /// Set best-of-N decoding on the session. For Whisper this maps to
  /// `wparams.greedy.best_of` (Whisper picks the highest-scoring of N
  /// internal decodes). For every other backend the C-side runs N
  /// independent transcribes per call and returns the one with the
  /// highest average per-token confidence — so this slider works
  /// across the full backend set, not just sampling-capable ones.
  /// `n <= 1` is a no-op (single decode, the historical default).
  void setBestOf(int n) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_best_of')) {
      throw UnsupportedError(
          'crispasr_session_set_best_of not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_set_best_of');
    final rc = fn(_handle, n);
    if (rc != 0) throw Exception('setBestOf failed (rc=$rc)');
  }

  /// §90 Set beam-search width for the next transcription.
  ///
  /// `n` >= 2 activates beam search for backends that support it:
  ///   whisper        — native BEAM_SEARCH strategy
  ///   qwen3-asr      — via core_beam_decode::run_with_probs (replay)
  ///   granite*        — via core_beam_decode::run_with_probs
  ///   voxtral         — via core_beam_decode::run_with_probs
  ///   glm-asr         — glm_asr_set_beam_size (per-backend setter)
  ///   kyutai-stt      — kyutai_stt_set_beam_size
  ///   firered         — firered_asr_set_beam_size
  ///   moonshine       — moonshine_set_beam_size
  ///   omniasr-llm     — omniasr_set_beam_size
  ///   canary          — canary_set_beam_size (branched-KV AED beam)
  ///   cohere          — cohere_set_beam_size (branched-KV AED beam)
  /// Silent no-op for voxtral4b, CTC/NAR backends.
  /// `n` <= 0 or 1 reverts to greedy (default).
  ///
  /// Only available when built with beam-search support (symbol presence
  /// is checked at runtime; throws on older native builds).
  void setBeamSize(int n) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_beam_size')) {
      throw UnsupportedError(
          'crispasr_session_set_beam_size not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_set_beam_size');
    final rc = fn(_handle, n);
    if (rc != 0) throw Exception('setBeamSize failed (rc=$rc)');
  }

  /// Opt in to capturing the per-frame CTC logits (backends with a dense CTC
  /// grid: Omni CTC, wav2vec2/hubert/data2vec, canary-ctc) so a following
  /// transcribe attaches the dense
  /// `[nVocab × nFrames]` grid read back via [transcribeWithLogits].
  /// Off by default so the normal path pays no `[vocab × frames]` copy.
  ///
  /// Only available when built with the logits accessor (symbol presence
  /// is checked at runtime; throws on older native builds).
  void setReturnLogits(bool enable) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_return_logits')) {
      throw UnsupportedError(
          'crispasr_session_set_return_logits not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_set_return_logits');
    final rc = fn(_handle, enable ? 1 : 0);
    if (rc != 0) throw Exception('setReturnLogits failed (rc=$rc)');
  }

  /// GBNF grammar-constrained sampling (whisper only — other backends
  /// silently ignore; the whisper transcribe path auto-switches to
  /// beam search when grammar is active because the constrained sampler
  /// requires beam ≥ 2).
  ///
  /// Pass an empty `text` to disable the grammar and resume verbatim
  /// decoding. `rootRule` is the symbol name to start parsing from
  /// (the GBNF convention is "root"). `penalty` is whisper's
  /// `grammar_penalty` scalar — the upstream default is 100.0.
  ///
  /// Throws [ArgumentError] when the GBNF source is invalid or the
  /// root rule isn't present, and [UnsupportedError] when the loaded
  /// dylib predates 0.5.9 (no `crispasr_session_set_grammar_text`
  /// symbol). Catch the latter for graceful fallback to unconstrained
  /// decoding on older builds.
  ///
  /// Example — force a JSON-shaped output:
  /// ```dart
  /// session.setGrammar(
  ///   'root ::= "{" key ":" value "}"\n'
  ///   'key   ::= "\\"" [a-zA-Z]+ "\\""\n'
  ///   'value ::= [0-9]+\n',
  ///   rootRule: 'root',
  /// );
  /// ```
  void setGrammar(String text,
      {String rootRule = 'root', double penalty = 100.0}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_grammar_text')) {
      throw UnsupportedError(
          'crispasr_session_set_grammar_text not present in this libcrispasr build — '
          'rebuild against CrispASR 0.5.9+');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>, Float),
        int Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>,
            double)>('crispasr_session_set_grammar_text');
    final textPtr =
        text.isEmpty ? Pointer<Utf8>.fromAddress(0) : text.toNativeUtf8();
    final rulePtr = rootRule.isEmpty
        ? Pointer<Utf8>.fromAddress(0)
        : rootRule.toNativeUtf8();
    try {
      final rc = fn(_handle, textPtr, rulePtr, penalty);
      if (rc == -1) throw StateError('session is null');
      if (rc == -2) {
        throw ArgumentError(
            'invalid GBNF source or root rule "$rootRule" not found in grammar');
      }
      if (rc != 0) throw Exception('setGrammar failed (rc=$rc)');
    } finally {
      if (textPtr != Pointer<Utf8>.fromAddress(0)) calloc.free(textPtr);
      if (rulePtr != Pointer<Utf8>.fromAddress(0)) calloc.free(rulePtr);
    }
  }

  /// Convenience: clear any previously-set grammar so the next
  /// transcribe call decodes unconstrained again.
  void clearGrammar() => setGrammar('');

  /// Strict grammar decoding (whisper only): no end-of-text until the
  /// grammar can be complete. Without it a constrained decode may stop
  /// mid-phrase ("knight to f" for "knight to f3"). Off by default; sticky.
  void setGrammarStrict(bool strict) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_grammar_strict')) {
      throw UnsupportedError(
          'crispasr_session_set_grammar_strict not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32),
        int Function(
            Pointer<Void>, int)>('crispasr_session_set_grammar_strict');
    final rc = fn(_handle, strict ? 1 : 0);
    if (rc != 0) throw Exception('setGrammarStrict failed (rc=$rc)');
  }

  /// log P(text | audio) for each of [texts] (whisper only), with the number
  /// of tokens it covers (text tokens plus end-of-text). The decoder is
  /// teacher-forced over each candidate; the audio is encoded and the prompt
  /// decoded once. To choose among a known set of phrases — the legal moves of
  /// a chess position, say — compare `logprob / tokens`: a plain sum favours
  /// shorter texts. [pcm] is 16 kHz mono. A text that does not fit the decoder
  /// context scores negative infinity.
  ///
  /// [prompt] is optional previous text that primes Whisper's vocabulary —
  /// a few example phrases in the expected style.
  List<({double logprob, int tokens})> scoreTexts(
      Float32List pcm, List<String> texts,
      {String? language, String? prompt}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (texts.isEmpty) return const [];
    if (!_lib.providesSymbol('crispasr_session_score_texts')) {
      throw UnsupportedError(
          'crispasr_session_score_texts not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(
            Pointer<Void>,
            Pointer<Float>,
            Int32,
            Pointer<Utf8>,
            Pointer<Utf8>,
            Pointer<Pointer<Utf8>>,
            Int32,
            Pointer<Float>,
            Pointer<Int32>),
        int Function(
            Pointer<Void>,
            Pointer<Float>,
            int,
            Pointer<Utf8>,
            Pointer<Utf8>,
            Pointer<Pointer<Utf8>>,
            int,
            Pointer<Float>,
            Pointer<Int32>)>('crispasr_session_score_texts');
    final pcmPtr = calloc<Float>(pcm.length);
    pcmPtr.asTypedList(pcm.length).setAll(0, pcm);
    final langPtr = (language == null || language.isEmpty)
        ? Pointer<Utf8>.fromAddress(0)
        : language.toNativeUtf8();
    final promptPtr = (prompt == null || prompt.isEmpty)
        ? Pointer<Utf8>.fromAddress(0)
        : prompt.toNativeUtf8();
    final textPtrs = calloc<Pointer<Utf8>>(texts.length);
    for (var i = 0; i < texts.length; i++) {
      textPtrs[i] = texts[i].toNativeUtf8();
    }
    final out = calloc<Float>(texts.length);
    final counts = calloc<Int32>(texts.length);
    try {
      final rc = fn(_handle, pcmPtr, pcm.length, langPtr, promptPtr, textPtrs,
          texts.length, out, counts);
      if (rc == -10) {
        throw UnsupportedError(
            'scoreTexts needs the whisper backend (this session is $_backend)');
      }
      if (rc != 0) throw Exception('scoreTexts failed (rc=$rc)');
      return [
        for (var i = 0; i < texts.length; i++)
          (logprob: out[i], tokens: counts[i])
      ];
    } finally {
      calloc.free(pcmPtr);
      if (langPtr != Pointer<Utf8>.fromAddress(0)) calloc.free(langPtr);
      if (promptPtr != Pointer<Utf8>.fromAddress(0)) calloc.free(promptPtr);
      for (var i = 0; i < texts.length; i++) {
        calloc.free(textPtrs[i]);
      }
      calloc.free(textPtrs);
      calloc.free(out);
      calloc.free(counts);
    }
  }

  /// Whisper text-suppression + prompt-carry extras (whisper-only;
  /// other backends silently ignore). Effective on CrispASR
  /// 0.5.11+.
  ///
  /// All three map directly onto `whisper_full_params` fields:
  ///
  /// * [suppressNonSpeechTokens] — when true, whisper drops
  ///   `[LAUGHTER]` / `[MUSIC]` / `[NOISE]` markers from the
  ///   output. Maps to `wparams.suppress_nst`. Default false
  ///   (= keep the markers, matches stock whisper.cpp).
  /// * [suppressRegex] — Posix regex; tokens whose text matches
  ///   are dropped during decoding. Empty string disables.
  ///   Useful for purging frequent hallucinated tokens or
  ///   speaker-tag patterns the model leaks. Maps to
  ///   `wparams.suppress_regex`.
  /// * [carryInitialPrompt] — when true, whisper prepends the
  ///   initial prompt to every decode window (not just the
  ///   first). Useful for vocabulary biasing on long audio at
  ///   the cost of weakening context conditioning. Maps to
  ///   `wparams.carry_initial_prompt`. Default false.
  ///
  /// Throws [UnsupportedError] when the loaded dylib predates
  /// 0.5.11 (no `crispasr_session_set_whisper_decode_extras`
  /// symbol). Callers should catch + graceful-degrade.
  void setWhisperDecodeExtras({
    bool suppressNonSpeechTokens = false,
    String suppressRegex = '',
    bool carryInitialPrompt = false,
  }) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_whisper_decode_extras')) {
      throw UnsupportedError(
          'crispasr_session_set_whisper_decode_extras not present in this libcrispasr build — '
          'rebuild against CrispASR 0.5.11+');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32, Pointer<Utf8>, Int32),
        int Function(Pointer<Void>, int, Pointer<Utf8>,
            int)>('crispasr_session_set_whisper_decode_extras');
    final regexPtr = suppressRegex.isEmpty
        ? Pointer<Utf8>.fromAddress(0)
        : suppressRegex.toNativeUtf8();
    try {
      final rc = fn(_handle, suppressNonSpeechTokens ? 1 : 0, regexPtr,
          carryInitialPrompt ? 1 : 0);
      if (rc != 0) {
        throw Exception('setWhisperDecodeExtras failed (rc=$rc)');
      }
    } finally {
      if (regexPtr != Pointer<Utf8>.fromAddress(0)) {
        calloc.free(regexPtr);
      }
    }
  }

  /// Whisper decoder-fallback thresholds (whisper-only). Each
  /// value is written into `whisper_full_params` on every
  /// transcribe dispatch; non-whisper backends silently ignore
  /// because their wparams have no analog. Effective on
  /// CrispASR 0.5.10+.
  ///
  /// Parameters (all optional — omit to keep the session's
  /// current value):
  ///
  /// * [entropyThold] — per-token entropy that triggers a
  ///   fallback pass. Default 2.4. Lower = stricter
  ///   (fallback fires more often); raise for hard audio to
  ///   suppress repeated fallbacks.
  /// * [logprobThold] — avg log-probability cutoff that
  ///   triggers a fallback pass. Default -1.0 (= "any
  ///   decoding worse than -1 logprob retries"). Set more
  ///   negative to be tolerant of noisy decoding.
  /// * [noSpeechThold] — silence detector cutoff. Default
  ///   0.6. Higher = more conservative (less likely to drop
  ///   real speech as silence); lower = aggressive silence
  ///   gating.
  /// * [temperatureInc] — temperature step per fallback
  ///   pass. Default 0.2. Set to 0.0 to disable the
  ///   fallback loop entirely (= the CLI's `--no-fallback`).
  ///
  /// Throws [UnsupportedError] when the loaded dylib
  /// predates 0.5.10 (no `crispasr_session_set_fallback_thresholds`
  /// symbol). Callers should catch and downgrade gracefully —
  /// the C side wouldn't have honoured the values anyway.
  void setFallbackThresholds({
    double entropyThold = 2.4,
    double logprobThold = -1.0,
    double noSpeechThold = 0.6,
    double temperatureInc = 0.2,
  }) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_fallback_thresholds')) {
      throw UnsupportedError(
          'crispasr_session_set_fallback_thresholds not present in this libcrispasr build — '
          'rebuild against CrispASR 0.5.10+');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Float, Float, Float, Float),
        int Function(Pointer<Void>, double, double, double,
            double)>('crispasr_session_set_fallback_thresholds');
    final rc =
        fn(_handle, entropyThold, logprobThold, noSpeechThold, temperatureInc);
    if (rc != 0) {
      throw Exception('setFallbackThresholds failed (rc=$rc)');
    }
  }

  /// Sticky setter for per-token top-N alternative-candidate capture
  /// (whisper greedy decode only). 0 (default) = off.
  ///
  /// When `n > 0`, every greedy-sampled token also retains its top-N
  /// runner-up candidates, which the session-result accessors surface
  /// via [Word.alts]. Useful for "tap an ambiguous word in the
  /// transcript editor and pick a competing token" UIs. The model
  /// emits these only when it was genuinely uncertain — for confident
  /// tokens the alternates will all be tiny-probability filler.
  ///
  /// Beam search is intentionally excluded: its siblings are
  /// beam-conditional rather than greedy alternatives, so the
  /// semantics are different and conflating them would mislead users.
  ///
  /// Throws [UnsupportedError] when the loaded dylib predates 0.5.13
  /// (no `crispasr_session_set_alt_n` symbol). Callers should catch
  /// and downgrade gracefully — the C side wouldn't have honoured
  /// the value anyway.
  void setAltN(int n) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_alt_n')) {
      throw UnsupportedError(
          'crispasr_session_set_alt_n not present in this libcrispasr build — '
          'rebuild against CrispASR 0.5.13+');
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_set_alt_n');
    final rc = fn(_handle, n);
    if (rc != 0) {
      throw Exception('setAltN failed (rc=$rc)');
    }
  }

  /// Set decoder temperature on backends that support runtime control
  /// (canary, cohere, parakeet, moonshine). Other backends silently no-op.
  /// `seed` is the RNG seed; pass 0 for time-based.
  void setTemperature(double temperature, {int seed = 0}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_temperature')) {
      throw UnsupportedError(
          'session-state API not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Float, Uint64),
        int Function(
            Pointer<Void>, double, int)>('crispasr_session_set_temperature');
    final rc = fn(_handle, temperature, seed);
    // rc == -2 means no backend in this session supports temperature — soft no-op.
    if (rc != 0 && rc != -2) {
      throw Exception('setTemperature failed (rc=$rc)');
    }
  }

  /// Set the diffusion / CFM / masked-iterative step count for step-based TTS
  /// backends (chatterbox, vibevoice, kugelaudio, tada, irodori, omnivoice).
  /// Higher = better fidelity, slower. Returns silently when the active backend
  /// has no step-based stage (rc=-2 from the C side maps to a soft no-op here).
  void setTtsSteps(int steps) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_tts_steps')) {
      // Older libcrispasr without the symbol — silent no-op so the
      // UI slider still works when bound against pre-0.6.1 dylibs.
      return;
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_set_tts_steps');
    final rc = fn(_handle, steps);
    if (rc != 0 && rc != -2) {
      throw Exception('setTtsSteps failed (rc=$rc)');
    }
  }

  /// Number of flow-matching timing candidates ranked per token (TADA).
  /// Higher = more reliable multilingual timing, slower. Returns silently
  /// on backends that don't rank timing candidates (rc=-2 soft no-op).
  void setTtsNumCandidates(int n) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_tts_num_candidates')) {
      // Older libcrispasr without the symbol — silent no-op.
      return;
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32),
        int Function(
            Pointer<Void>, int)>('crispasr_session_set_tts_num_candidates');
    final rc = fn(_handle, n);
    if (rc != 0 && rc != -2) {
      throw Exception('setTtsNumCandidates failed (rc=$rc)');
    }
  }

  /// Top-p nucleus sampling threshold (0.0..1.0). Honoured by
  /// chatterbox; other backends no-op.
  void setTopP(double topP) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_top_p')) return;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Float),
        int Function(Pointer<Void>, double)>('crispasr_session_set_top_p');
    final rc = fn(_handle, topP);
    if (rc != 0 && rc != -2) throw Exception('setTopP failed (rc=$rc)');
  }

  /// Top-k sampling cutoff (0 = disabled). Honoured by TADA; other
  /// backends no-op.
  void setTopK(int topK) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_top_k')) return;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_set_top_k');
    final rc = fn(_handle, topK);
    if (rc != 0 && rc != -2) throw Exception('setTopK failed (rc=$rc)');
  }

  /// Enable/disable sampling (false = greedy). Honoured by TADA; other
  /// backends no-op.
  void setDoSample(bool enable) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_do_sample')) return;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_set_do_sample');
    final rc = fn(_handle, enable ? 1 : 0);
    if (rc != 0 && rc != -2) throw Exception('setDoSample failed (rc=$rc)');
  }

  /// Min-p sampling threshold (0.0..1.0). Honoured by chatterbox.
  void setMinP(double minP) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_min_p')) return;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Float),
        int Function(Pointer<Void>, double)>('crispasr_session_set_min_p');
    final rc = fn(_handle, minP);
    if (rc != 0 && rc != -2) throw Exception('setMinP failed (rc=$rc)');
  }

  /// Repetition penalty (1.0 = no penalty; >1 discourages repeats).
  void setRepetitionPenalty(double r) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_repetition_penalty')) return;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Float),
        int Function(
            Pointer<Void>, double)>('crispasr_session_set_repetition_penalty');
    final rc = fn(_handle, r);
    if (rc != 0 && rc != -2) {
      throw Exception('setRepetitionPenalty failed (rc=$rc)');
    }
  }

  /// Classifier-free-guidance weight (chatterbox). 0 disables CFG;
  /// 0.5 is the upstream default.
  void setCfgWeight(double cfg) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_cfg_weight')) return;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Float),
        int Function(Pointer<Void>, double)>('crispasr_session_set_cfg_weight');
    final rc = fn(_handle, cfg);
    if (rc != 0 && rc != -2) throw Exception('setCfgWeight failed (rc=$rc)');
  }

  /// TADA flow-matching noise temperature (Python noise_temp, default 0.9).
  void setTtsNoiseTemp(double noiseTemp) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_tts_noise_temp')) return;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Float),
        int Function(
            Pointer<Void>, double)>('crispasr_session_set_tts_noise_temp');
    final rc = fn(_handle, noiseTemp);
    if (rc != 0 && rc != -2) throw Exception('setTtsNoiseTemp failed (rc=$rc)');
  }

  /// Emotion-exaggeration scalar (chatterbox). 0.5 default.
  void setExaggeration(double exaggeration) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_exaggeration')) return;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Float),
        int Function(
            Pointer<Void>, double)>('crispasr_session_set_exaggeration');
    final rc = fn(_handle, exaggeration);
    if (rc != 0 && rc != -2) {
      throw Exception('setExaggeration failed (rc=$rc)');
    }
  }

  /// Upper bound on speech tokens generated per synthesize call
  /// (chatterbox). Default 1000 ≈ 20 s.
  void setMaxSpeechTokens(int n) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_max_speech_tokens')) return;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32),
        int Function(
            Pointer<Void>, int)>('crispasr_session_set_max_speech_tokens');
    final rc = fn(_handle, n);
    if (rc != 0 && rc != -2) {
      throw Exception('setMaxSpeechTokens failed (rc=$rc)');
    }
  }

  /// Floor on generated audio length (MOSS TTS). Units are codec frames at 12.5 Hz (80 ms each), so n=25 floors at ~2 s. Other backends no-op (rc=-2).
  void setMinSpeechTokens(int n) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_min_speech_tokens')) return;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32),
        int Function(
            Pointer<Void>, int)>('crispasr_session_set_min_speech_tokens');
    final rc = fn(_handle, n);
    if (rc != 0 && rc != -2) {
      throw Exception('setMinSpeechTokens failed (rc=$rc)');
    }
  }

  /// Per-phoneme length-scale / speaking-rate scalar for TTS
  /// backends with a duration model. Honoured by kokoro today
  /// (PLAN #88); other backends silently no-op. 1.0 = upstream
  /// default; >1.0 = slower / longer; <1.0 = faster / shorter.
  /// Clamped to [0.25, 4.0] on the C side.
  void setLengthScale(double scale) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_length_scale')) return;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Float),
        int Function(
            Pointer<Void>, double)>('crispasr_session_set_length_scale');
    final rc = fn(_handle, scale);
    if (rc != 0 && rc != -2) {
      throw Exception('setLengthScale failed (rc=$rc)');
    }
  }

  /// Reseed TTS backends that support runtime seed control (chatterbox,
  /// vibevoice, qwen3-tts, orpheus). Other backends silently no-op.
  void setTtsSeed(int seed) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_tts_seed')) return;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Uint64),
        int Function(Pointer<Void>, int)>('crispasr_session_set_tts_seed');
    final rc = fn(_handle, seed);
    if (rc != 0 && rc != -2) throw Exception('setTtsSeed failed (rc=$rc)');
  }

  /// Set a generated-token cap for autoregressive session backends.
  /// Pass <= 0 to clear the override and use the backend default.
  void setMaxNewTokens(int n) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_max_new_tokens')) return;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32),
        int Function(
            Pointer<Void>, int)>('crispasr_session_set_max_new_tokens');
    final rc = fn(_handle, n);
    if (rc != 0) throw Exception('setMaxNewTokens failed (rc=$rc)');
  }

  /// Control session-level auto-chunking for long audio (> 30 s).
  void setAutochunk(bool enabled, [int chunkSeconds = 0]) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_autochunk')) return;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32, Int32),
        int Function(
            Pointer<Void>, int, int)>('crispasr_session_set_autochunk');
    final rc = fn(_handle, enabled ? 1 : 0, chunkSeconds);
    if (rc != 0) throw Exception('setAutochunk failed (rc=$rc)');
  }

  /// Set a dynamic token budget proportional to piece audio length.
  void setMaxNewTokensPerSecond(double rate, [int minimum = 16]) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib
        .providesSymbol('crispasr_session_set_max_new_tokens_per_second')) {
      return;
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Float, Int32),
        int Function(Pointer<Void>, double,
            int)>('crispasr_session_set_max_new_tokens_per_second');
    final rc = fn(_handle, rate, minimum);
    if (rc != 0) throw Exception('setMaxNewTokensPerSecond failed (rc=$rc)');
  }

  /// Opt-in repeated-token penalty for autoregressive session backends.
  /// Pass <= 0 to disable.
  void setFrequencyPenalty(double penalty) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_frequency_penalty')) return;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Float),
        int Function(
            Pointer<Void>, double)>('crispasr_session_set_frequency_penalty');
    final rc = fn(_handle, penalty);
    if (rc != 0) throw Exception('setFrequencyPenalty failed (rc=$rc)');
  }

  /// Text-to-text translation via this session's backend.
  ///
  /// Routes through the C-side `crispasr_session_translate_text`, which
  /// dispatches to whichever translation-capable backend the session
  /// loaded — `m2m100` (and `m2m-100` / `translate` aliases) today, plus
  /// `gemma4-e2b` for backends that include a translation head. The
  /// session must have been opened against a model that supports
  /// translation; calling this on an ASR-only session returns `null`
  /// (or an empty string on the C side).
  ///
  /// [srcLang] and [tgtLang] are ISO 639-1 codes (`en`, `de`, `fr`, …).
  /// [maxTokens] caps the output length; pass 0 to use the C-side
  /// default of 200.
  ///
  /// Throws [UnsupportedError] when the loaded dylib is pre-0.6.0 and
  /// doesn't ship the symbol. Returns `null` when the C side rejects
  /// the request (no translation-capable backend in this session).
  String? translateText(String text, String srcLang, String tgtLang,
      {int maxTokens = 0}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_translate_text')) {
      throw UnsupportedError(
          'translateText not in this libcrispasr — needs CrispASR 0.6.0+');
    }
    final fn = _lib.lookupFunction<
        Pointer<Utf8> Function(
            Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>, Int32),
        Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>,
            Pointer<Utf8>, int)>('crispasr_session_translate_text');
    final freeFn = _lib.providesSymbol('crispasr_session_translate_text_free')
        ? _lib.lookupFunction<
            Void Function(Pointer<Utf8>),
            void Function(
                Pointer<Utf8>)>('crispasr_session_translate_text_free')
        : null;
    final textPtr = text.toNativeUtf8();
    final srcPtr = srcLang.toNativeUtf8();
    final tgtPtr = tgtLang.toNativeUtf8();
    try {
      final res = fn(_handle, textPtr, srcPtr, tgtPtr, maxTokens);
      if (res == nullptr) return null;
      final out = res.toDartString();
      // Older builds free with the same allocator that allocated; on
      // builds that don't expose the symbol we fall back to `free` via
      // calloc.free, which on glibc/macOS libc is byte-compatible with
      // strdup-style malloc'd output.
      if (freeFn != null) {
        freeFn(res);
      } else {
        calloc.free(res);
      }
      return out;
    } finally {
      calloc.free(textPtr);
      calloc.free(srcPtr);
      calloc.free(tgtPtr);
    }
  }

  /// Auto-detect spoken language on raw 16 kHz mono PCM.
  ///
  /// `method`: 0=Whisper, 1=Silero (default), 2=Firered, 3=Ecapa.
  /// Returns a record `(lang, confidence)`.
  ({String lang, double confidence}) detectLanguage(
    Float32List pcm,
    String lidModelPath, {
    int method = 1,
  }) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_detect_language')) {
      throw UnsupportedError(
          'session-state API not present in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Float>, Int32, Pointer<Utf8>,
            Int32, Pointer<Utf8>, Int32, Pointer<Float>),
        int Function(
            Pointer<Void>,
            Pointer<Float>,
            int,
            Pointer<Utf8>,
            int,
            Pointer<Utf8>,
            int,
            Pointer<Float>)>('crispasr_session_detect_language');
    final pcmPtr = calloc<Float>(pcm.length);
    final pathPtr = lidModelPath.toNativeUtf8();
    final outBuf = calloc<Uint8>(16);
    final probPtr = calloc<Float>(1);
    try {
      for (var i = 0; i < pcm.length; i++) {
        pcmPtr[i] = pcm[i];
      }
      final rc = fn(_handle, pcmPtr, pcm.length, pathPtr, method,
          outBuf.cast<Utf8>(), 16, probPtr);
      if (rc != 0) throw Exception('detectLanguage failed (rc=$rc)');
      return (lang: outBuf.cast<Utf8>().toDartString(), confidence: probPtr[0]);
    } finally {
      calloc.free(pcmPtr);
      calloc.free(pathPtr);
      calloc.free(outBuf);
      calloc.free(probPtr);
    }
  }

  /// Load a voice prompt: a baked GGUF voice pack OR a *.wav reference audio.
  ///
  /// For qwen3-tts a WAV reference requires [refText] (the transcription of
  /// the reference audio). For vibevoice only GGUF voice packs are supported.
  /// For MioTTS pass a preset embedding GGUF; save PCM at [outputSampleRate].
  /// For orpheus voice selection is BY NAME — use [setSpeakerName] instead.
  void setVoice(String path, {String? refText}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_voice')) {
      throw UnsupportedError(
          'TTS voice API not available in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>),
        int Function(Pointer<Void>, Pointer<Utf8>,
            Pointer<Utf8>)>('crispasr_session_set_voice');
    final pathPtr = path.toNativeUtf8();
    final refPtr = refText != null ? refText.toNativeUtf8() : nullptr;
    try {
      final rc = fn(_handle, pathPtr, refPtr.cast());
      if (rc != 0) {
        throw Exception('setVoice failed (rc=$rc) for backend $_backend');
      }
    } finally {
      calloc.free(pathPtr);
      if (refPtr != nullptr) calloc.free(refPtr);
    }
  }

  /// Select a fixed/preset speaker by NAME (orpheus).
  ///
  /// Names are e.g. `"tara"`, `"leo"`, `"leah"` for the canopylabs English
  /// finetune; `"Anton"`, `"Sophie"`, etc. for the Kartoffel_Orpheus DE
  /// finetunes. Use [speakers] to enumerate names baked into the GGUF.
  void setSpeakerName(String name) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_speaker_name')) {
      throw UnsupportedError(
          'setSpeakerName API not available in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(
            Pointer<Void>, Pointer<Utf8>)>('crispasr_session_set_speaker_name');
    final namePtr = name.toNativeUtf8();
    try {
      final rc = fn(_handle, namePtr);
      if (rc == -2) {
        throw ArgumentError(
            'unknown speaker: $name (call speakers() to enumerate)');
      }
      if (rc == -3) {
        throw StateError(
            'backend $_backend has no preset speakers; use setVoice() instead');
      }
      if (rc != 0) {
        throw Exception('setSpeakerName failed (rc=$rc) for backend $_backend');
      }
    } finally {
      calloc.free(namePtr);
    }
  }

  /// Return the list of preset speaker names for the active backend.
  /// Empty if the backend has no preset-speaker contract.
  List<String> speakers() {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_n_speakers')) return const [];
    final nFn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_n_speakers');
    final getFn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Int32),
        Pointer<Utf8> Function(
            Pointer<Void>, int)>('crispasr_session_get_speaker_name');
    final n = nFn(_handle);
    final out = <String>[];
    for (var i = 0; i < n; i++) {
      final ptr = getFn(_handle, i);
      if (ptr != nullptr) out.add(ptr.toDartString());
    }
    return out;
  }

  /// Select a speaker by integer index for multi-speaker TTS backends
  /// (melotts, piper, fastpitch). Index is 0-based; valid range is
  /// `[0, nSpeakers - 1]`.
  ///
  /// For melotts: 0=EN-US, 1=EN-BR, etc. For name-based backends like
  /// orpheus, use [setSpeakerName] instead.
  void setSpeakerID(int id) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_speaker_id')) {
      throw UnsupportedError(
          'setSpeakerID API not available in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_set_speaker_id');
    final rc = fn(_handle, id);
    if (rc == -2) {
      throw RangeError('speaker id $id out of range for backend $_backend');
    }
    if (rc == -3) {
      throw StateError(
          'backend $_backend has no integer-speaker contract; use setSpeakerName() instead');
    }
    if (rc != 0) {
      throw Exception('setSpeakerID failed (rc=$rc) for backend $_backend');
    }
  }

  /// Number of preset speakers for the active backend.
  /// Works for both name-based (orpheus, qwen3-tts) and index-based
  /// (melotts, piper, fastpitch) backends.
  int get nSpeakers {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_n_speakers')) return 0;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_n_speakers');
    return fn(_handle);
  }

  /// Set the natural-language voice description for instruct-tuned TTS
  /// backends (qwen3-tts VoiceDesign today).
  ///
  /// VoiceDesign generates speech in a voice **described by a
  /// natural-language instruction** — no reference WAV, no preset
  /// speaker. The instruct text is wrapped as
  /// `<|im_start|>user\n{instruct}<|im_end|>\n` and prepended to the
  /// talker prefill; the codec bridge omits the speaker frame.
  ///
  /// Required for qwen3-tts VoiceDesign before [synthesize]. Detect
  /// VoiceDesign via [isVoiceDesign].
  void setInstruct(String instruct) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_instruct')) {
      throw UnsupportedError(
          'setInstruct API not available in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(
            Pointer<Void>, Pointer<Utf8>)>('crispasr_session_set_instruct');
    final p = instruct.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc == -3) {
        throw StateError(
            'backend $_backend is not a VoiceDesign variant; setInstruct only applies to qwen3-tts VoiceDesign');
      }
      if (rc != 0) {
        throw Exception('setInstruct failed (rc=$rc) for backend $_backend');
      }
    } finally {
      calloc.free(p);
    }
  }

  /// Synthesize [phonemes] verbatim instead of phonemizing the text — the seam
  /// between text processing and the acoustic model. Use it to reproduce another
  /// implementation's pronunciation exactly, or to tell a G2P bug from a model
  /// bug (#316). An empty string clears it.
  ///
  /// Honoured by `kokoro` and `piper`; other backends soft no-op (rc = -2).
  void setTtsPhonemes(String phonemes) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_tts_phonemes')) {
      throw UnsupportedError(
          'setTtsPhonemes API not available in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(
            Pointer<Void>, Pointer<Utf8>)>('crispasr_session_set_tts_phonemes');
    final p = phonemes.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc == -2) {
        throw StateError(
            'backend $_backend has no phonemes-in entry point; setTtsPhonemes applies to kokoro and piper');
      }
      if (rc != 0) {
        throw Exception('setTtsPhonemes failed (rc=$rc) for backend $_backend');
      }
    } finally {
      calloc.free(p);
    }
  }

  /// Whether the loaded model is a qwen3-tts CustomVoice variant
  /// (use [setSpeakerName] for it).
  bool isCustomVoice() {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_is_custom_voice')) return false;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_is_custom_voice');
    return fn(_handle) != 0;
  }

  /// Whether the loaded model is a qwen3-tts VoiceDesign variant
  /// (use [setInstruct] for it).
  bool isVoiceDesign() {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_is_voice_design')) return false;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_is_voice_design');
    return fn(_handle) != 0;
  }

  /// Synthesise [text] to 24 kHz mono float32 PCM.
  ///
  /// Requires a TTS-capable backend (vibevoice, qwen3-tts, kokoro, orpheus,
  /// bananamind-tts, chatterbox, fastpitch, melotts, piper, and others).
  /// For qwen3-tts call [setCodecPath] and one of: [setVoice] (Base),
  /// [setSpeakerName] (CustomVoice), [setInstruct] (VoiceDesign). Branch
  /// via [isVoiceDesign] / [isCustomVoice]. For orpheus call
  /// [setCodecPath] (SNAC GGUF) and [setSpeakerName].
  Float32List synthesize(String text) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_synthesize')) {
      throw UnsupportedError(
          'TTS synthesize API not available in this libcrispasr build');
    }
    final synFn = _lib.lookupFunction<
        Pointer<Float> Function(Pointer<Void>, Pointer<Utf8>, Pointer<Int32>),
        Pointer<Float> Function(Pointer<Void>, Pointer<Utf8>, Pointer<Int32>)>(
      'crispasr_session_synthesize',
    );
    final freeFn = _lib.lookupFunction<Void Function(Pointer<Float>),
        void Function(Pointer<Float>)>('crispasr_pcm_free');
    final textPtr = text.toNativeUtf8();
    final nPtr = calloc<Int32>();
    try {
      final pcmPtr = synFn(_handle, textPtr, nPtr);
      final n = nPtr.value;
      if (pcmPtr == nullptr || n <= 0) {
        // Query the C-side last_synth_error for a specific reason.
        String reason = '';
        if (_lib.providesSymbol('crispasr_session_last_synth_error')) {
          final errFn = _lib.lookupFunction<
              Pointer<Utf8> Function(Pointer<Void>),
              Pointer<Utf8> Function(Pointer<Void>)>(
            'crispasr_session_last_synth_error',
          );
          final errPtr = errFn(_handle);
          if (errPtr != nullptr) {
            final msg = errPtr.toDartString();
            if (msg.isNotEmpty) reason = msg;
          }
        }
        throw Exception(reason.isNotEmpty
            ? reason
            : 'synthesize returned no audio for backend $_backend');
      }
      try {
        // `asTypedList(n)` views the native buffer as a Float32List
        // without copying — then `Float32List.fromList(...)` copies
        // into Dart-owned memory before the native buffer is freed.
        //
        // The previous `List.generate(n, (i) => pcmPtr[i])` pattern
        // tripped on kokoro (and possibly other TTS backends): the
        // resulting buffer was 100% NaN despite the same C-side
        // `kokoro_synthesize` producing valid audio when invoked
        // through the CLI. Most likely an FFI optimisation interacting
        // badly with element-by-element reads on the malloc'd buffer;
        // the bulk view-then-copy path doesn't hit it.
        final view = pcmPtr.asTypedList(n);
        return Float32List.fromList(view);
      } finally {
        freeFn(pcmPtr);
      }
    } finally {
      calloc.free(textPtr);
      calloc.free(nPtr);
    }
  }

  /// Attest acceptance of AI-content marking/disclosure responsibility (EU AI
  /// Act Art. 50). REQUIRED before [synthesizeRaw] will return unmarked audio;
  /// the default [synthesize] is watermarked and needs no attestation.
  /// [attestation] is a human-readable affirmation recorded for audit.
  /// Declare whose voice a PRESET voice is: `real_person`, `synthetic` or
  /// `unknown`.
  ///
  /// Cloning is not the only way to produce a deep fake: a preset voice
  /// shipped inside a model can be an identifiable individual (a named donor,
  /// a corpus speaker), and EU AI Act Art. 3(60) attaches to the audio
  /// resembling that person rather than to which pipeline made it. Setting
  /// `real_person` makes the Art. 50(4) reminder fire for a non-cloned voice.
  ///
  /// It does NOT require a consent attestation — whether the donor agreed to
  /// the model being trained is a licensing matter settled upstream that you
  /// cannot attest to.
  ///
  /// Throws [ArgumentError] on an unrecognised value rather than silently
  /// treating it as `unknown`.
  void setSpeakerIdentity(String identity) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_speaker_identity')) {
      throw UnsupportedError(
          'speaker-identity API not available in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(Pointer<Void>, Pointer<Utf8>)>(
      'crispasr_session_set_speaker_identity',
    );
    final p = identity.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc == -2) {
        throw ArgumentError(
            "unrecognised speaker_identity '$identity'; expected "
            "'real_person', 'synthetic' or 'unknown'");
      }
      if (rc != 0) throw StateError('setSpeakerIdentity failed (rc=$rc)');
    } finally {
      calloc.free(p);
    }
  }

  void acceptMarkingResponsibility([String attestation = '']) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib
        .providesSymbol('crispasr_session_accept_marking_responsibility')) {
      throw UnsupportedError(
          'marking-attestation API not available in this libcrispasr build');
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(Pointer<Void>, Pointer<Utf8>)>(
      'crispasr_session_accept_marking_responsibility',
    );
    final aPtr = attestation.toNativeUtf8();
    try {
      fn(_handle, aPtr);
    } finally {
      calloc.free(aPtr);
    }
  }

  /// UNMARKED synthesis (no watermark), for callers that must post-process
  /// before embedding the mark themselves. Hard-refused (throws) unless
  /// [acceptMarkingResponsibility] was called first. Prefer [synthesize] for
  /// the default watermarked output.
  Float32List synthesizeRaw(String text) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_synthesize_raw')) {
      throw UnsupportedError(
          'TTS raw synthesize API not available in this libcrispasr build');
    }
    final synFn = _lib.lookupFunction<
        Pointer<Float> Function(Pointer<Void>, Pointer<Utf8>, Pointer<Int32>),
        Pointer<Float> Function(Pointer<Void>, Pointer<Utf8>, Pointer<Int32>)>(
      'crispasr_session_synthesize_raw',
    );
    final freeFn = _lib.lookupFunction<Void Function(Pointer<Float>),
        void Function(Pointer<Float>)>('crispasr_pcm_free');
    final textPtr = text.toNativeUtf8();
    final nPtr = calloc<Int32>();
    try {
      final pcmPtr = synFn(_handle, textPtr, nPtr);
      final n = nPtr.value;
      if (pcmPtr == nullptr || n <= 0) {
        String reason = '';
        if (_lib.providesSymbol('crispasr_session_last_synth_error')) {
          final errFn = _lib.lookupFunction<
              Pointer<Utf8> Function(Pointer<Void>),
              Pointer<Utf8> Function(Pointer<Void>)>(
            'crispasr_session_last_synth_error',
          );
          final errPtr = errFn(_handle);
          if (errPtr != nullptr) {
            final msg = errPtr.toDartString();
            if (msg.isNotEmpty) reason = msg;
          }
        }
        throw Exception(reason.isNotEmpty
            ? reason
            : 'synthesizeRaw returned no audio (attestation required? '
                'call acceptMarkingResponsibility first)');
      }
      try {
        final view = pcmPtr.asTypedList(n);
        return Float32List.fromList(view);
      } finally {
        freeFn(pcmPtr);
      }
    } finally {
      calloc.free(textPtr);
      calloc.free(nPtr);
    }
  }

  /// Speech-to-Speech: audio in → audio out via a single model pass.
  ///
  /// Supported on backends with S2S capability (lfm2-audio, mini-omni2).
  /// Returns a record of (pcm, transcript) where `pcm` is the output
  /// audio and `transcript` is the intermediate text (may be empty if
  /// the backend doesn't produce one).
  ///
  /// Throws [UnsupportedError] when the loaded dylib predates the S2S
  /// API, [StateError] when the session is closed, and [Exception]
  /// when the backend doesn't support S2S.
  ({Float32List pcm, String transcript}) speechToSpeech(Float32List inputPcm) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_speech_to_speech')) {
      throw UnsupportedError(
          'speechToSpeech API not available in this libcrispasr build');
    }
    final s2sFn = _lib.lookupFunction<
        Pointer<Float> Function(Pointer<Void>, Pointer<Float>, Int32,
            Pointer<Pointer<Utf8>>, Pointer<Int32>),
        Pointer<Float> Function(Pointer<Void>, Pointer<Float>, int,
            Pointer<Pointer<Utf8>>, Pointer<Int32>)>(
      'crispasr_session_speech_to_speech',
    );
    final freeFn = _lib.lookupFunction<Void Function(Pointer<Float>),
        void Function(Pointer<Float>)>('crispasr_pcm_free');
    // Allocate native buffers for input PCM and output pointers.
    final inPtr = calloc<Float>(inputPcm.length);
    final nOutPtr = calloc<Int32>();
    final textOutPtr = calloc<Pointer<Utf8>>();
    try {
      // Copy input PCM to native memory.
      for (var i = 0; i < inputPcm.length; i++) {
        inPtr[i] = inputPcm[i];
      }
      final pcmOut =
          s2sFn(_handle, inPtr, inputPcm.length, textOutPtr, nOutPtr);
      final n = nOutPtr.value;
      if (pcmOut == nullptr || n <= 0) {
        String reason = '';
        if (_lib.providesSymbol('crispasr_session_last_synth_error')) {
          final errFn = _lib.lookupFunction<
              Pointer<Utf8> Function(Pointer<Void>),
              Pointer<Utf8> Function(Pointer<Void>)>(
            'crispasr_session_last_synth_error',
          );
          final errPtr = errFn(_handle);
          if (errPtr != nullptr) {
            final msg = errPtr.toDartString();
            if (msg.isNotEmpty) reason = msg;
          }
        }
        throw Exception(reason.isNotEmpty
            ? reason
            : 'speechToSpeech returned no audio for backend $_backend');
      }
      String transcript = '';
      final txtPtr = textOutPtr.value;
      if (txtPtr != nullptr) {
        transcript = txtPtr.toDartString();
        calloc.free(txtPtr);
      }
      try {
        final view = pcmOut.asTypedList(n);
        return (pcm: Float32List.fromList(view), transcript: transcript);
      } finally {
        freeFn(pcmOut);
      }
    } finally {
      calloc.free(inPtr);
      calloc.free(nOutPtr);
      calloc.free(textOutPtr);
    }
  }

  /// Estimate a monophonic pitch (F0) track from mono float32 PCM.
  ///
  /// Requires a pitch-capable backend (`crepe`). [pcm16k] must be mono
  /// float32 at the model's native rate — 16000 Hz for CREPE; query
  /// [pitchSampleRate] to confirm rather than hard-coding it. [hopMs] is
  /// the analysis hop in milliseconds; a value `<= 0` uses the model
  /// default (10 ms).
  ///
  /// Returns one [PitchFrame] per hop, in time order. The frames are
  /// copied into Dart-owned memory before returning, so the result stays
  /// valid after the next [pitch] call or [close].
  ///
  /// Note that CREPE is monophonic — it estimates a single F0 per frame.
  /// For polyphonic material, separate the source first (see the
  /// `--separate` CLI route) and run [pitch] per stem.
  ///
  /// Open the session with an explicit `backend: 'crepe'`:
  ///
  /// ```dart
  /// final s = CrispasrSession.open(path, backend: 'crepe');
  /// final track = s.pitch(pcm);
  /// ```
  ///
  /// Passing `backend: 'crepe'` explicitly is the safest form and always
  /// works. Plain [CrispasrSession.open] also works from CrispASR 0.8.15
  /// onward, where the C ABI's GGUF architecture auto-detection gained a
  /// `crepe` case; against an older dylib it returns null for a CREPE
  /// model even though the backend is compiled in.
  ///
  /// Throws [UnsupportedError] when the loaded dylib predates the pitch
  /// API, [StateError] when the session is closed, and [Exception] when
  /// the backend has no pitch arm (the C side returns -1).
  List<PitchFrame> pitch(Float32List pcm16k, {double hopMs = 10.0}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_pitch')) {
      throw UnsupportedError(
          'Pitch API not available in this libcrispasr build');
    }
    if (pcm16k.isEmpty) return const <PitchFrame>[];
    // `hop_ms` is a C `float`; the native signature must say Float while
    // the Dart signature says double — the FFI trampoline narrows it.
    final pitchFn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Float>, Int32, Float),
        int Function(Pointer<Void>, Pointer<Float>, int, double)>(
      'crispasr_session_pitch',
    );
    final framesFn = _lib.lookupFunction<
        Pointer<Float> Function(Pointer<Void>, Pointer<Int32>),
        Pointer<Float> Function(Pointer<Void>, Pointer<Int32>)>(
      'crispasr_session_pitch_frames',
    );
    final inPtr = calloc<Float>(pcm16k.length);
    final nPtr = calloc<Int32>();
    try {
      // Bulk view-then-copy, not an element-by-element loop — same
      // reasoning as [synthesize].
      inPtr.asTypedList(pcm16k.length).setAll(0, pcm16k);
      final n = pitchFn(_handle, inPtr, pcm16k.length, hopMs);
      if (n <= 0) {
        throw Exception('pitch failed for backend $_backend — the model '
            'is probably not pitch-capable (expected `crepe`)');
      }
      final framesPtr = framesFn(_handle, nPtr);
      final nFrames = nPtr.value;
      if (framesPtr == nullptr || nFrames <= 0) {
        throw Exception('pitch returned no frames');
      }
      // The C side hands back a flat, session-owned view of
      // `crepe_frame[]`: three 32-bit floats per frame, frame-major, as
      // {time_ms, f0_hz, voiced_prob}. `asTypedList` on a Pointer<Float>
      // yields a Float32List whose elements widen to Dart `double` on
      // read, which is the only correct way across the 32/64 boundary.
      final flat = framesPtr.asTypedList(nFrames * 3);
      return List<PitchFrame>.generate(
        nFrames,
        (i) => (
          timeMs: flat[i * 3],
          f0Hz: flat[i * 3 + 1],
          voicedProb: flat[i * 3 + 2],
        ),
        growable: false,
      );
    } finally {
      calloc.free(inPtr);
      calloc.free(nPtr);
    }
  }

  /// Native input sample rate the loaded pitch model expects, in Hz
  /// (16000 for CREPE).
  ///
  /// Returns 0 when the session's backend has no pitch arm, or when the
  /// loaded dylib predates the pitch API — so this doubles as a
  /// capability probe that never throws.
  int get pitchSampleRate {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_pitch_sample_rate')) return 0;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_pitch_sample_rate');
    return fn(_handle);
  }

  /// Track beats and downbeats in mono float32 PCM.
  ///
  /// Requires a beat-capable backend (`beat-this`). [pcm22k] must be mono
  /// float32 at the model's native rate — 22050 Hz for Beat This!; query
  /// [beatsSampleRate] to confirm rather than hard-coding it. The native
  /// side REJECTS a rate mismatch rather than resampling, because silently
  /// resampling would move every beat time.
  ///
  /// Returns one [Beat] per detected beat, in time order, copied into
  /// Dart-owned memory so the result stays valid after the next [beats]
  /// call or [close]. Long inputs are chunked internally, so there is no
  /// length limit and no seam handling for the caller to get right.
  ///
  /// Postprocessing is peak-picking only — there is deliberately **no DBN**.
  /// madmom's Dynamic Bayesian Network is patent-encumbered and licensed
  /// non-commercially; Beat This! is MIT for both code and weights and
  /// reaches state-of-the-art without one, which is why this arm can ship in
  /// a commercial app where most beat trackers cannot.
  ///
  /// Open the session with an explicit `backend: 'beat-this'`:
  ///
  /// ```dart
  /// final s = CrispasrSession.open(path, backend: 'beat-this');
  /// final grid = s.beats(pcm);
  /// final bars = grid.where((b) => b.isDownbeat);
  /// print('${s.beatsTempoBpm.toStringAsFixed(1)} BPM');
  /// ```
  ///
  /// Throws [UnsupportedError] when the loaded dylib predates the beat API,
  /// [StateError] when the session is closed, and [Exception] when the
  /// backend has no beat arm or the sample rate does not match (the C side
  /// returns -1 for both).
  List<Beat> beats(Float32List pcm22k) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_beats')) {
      throw UnsupportedError(
          'Beat API not available in this libcrispasr build');
    }
    if (pcm22k.isEmpty) return const <Beat>[];
    final rate = beatsSampleRate;
    final beatsFn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Float>, Int32, Int32),
        int Function(Pointer<Void>, Pointer<Float>, int, int)>(
      'crispasr_session_beats',
    );
    final eventsFn = _lib.lookupFunction<
        Pointer<Float> Function(Pointer<Void>, Pointer<Int32>),
        Pointer<Float> Function(Pointer<Void>, Pointer<Int32>)>(
      'crispasr_session_beats_events',
    );
    final inPtr = calloc<Float>(pcm22k.length);
    final nPtr = calloc<Int32>();
    try {
      // Bulk view-then-copy, not an element-by-element loop — same
      // reasoning as [synthesize].
      inPtr.asTypedList(pcm22k.length).setAll(0, pcm22k);
      final n = beatsFn(_handle, inPtr, pcm22k.length, rate > 0 ? rate : 22050);
      if (n < 0) {
        throw Exception('beats failed for backend $_backend — the model is '
            'probably not beat-capable (expected `beat-this`), or the PCM is '
            'not at ${rate > 0 ? rate : 22050} Hz');
      }
      if (n == 0) return const <Beat>[];
      final evPtr = eventsFn(_handle, nPtr);
      final nEv = nPtr.value;
      if (evPtr == nullptr || nEv <= 0) return const <Beat>[];
      // Flat, session-owned view: two 32-bit floats per beat, beat-major, as
      // {time_s, is_downbeat}. It is a float pair rather than a struct
      // because a mixed int/float struct misreads through a flat float view.
      final flat = evPtr.asTypedList(nEv * 2);
      return List<Beat>.generate(
        nEv,
        (i) => (timeS: flat[i * 2], isDownbeat: flat[i * 2 + 1] != 0.0),
        growable: false,
      );
    } finally {
      calloc.free(inPtr);
      calloc.free(nPtr);
    }
  }

  /// Native input sample rate the loaded beat model expects, in Hz
  /// (22050 for Beat This!).
  ///
  /// Returns 0 when the session's backend has no beat arm, or when the
  /// loaded dylib predates the beat API — so this doubles as a capability
  /// probe that never throws.
  int get beatsSampleRate {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_beats_sample_rate')) return 0;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_beats_sample_rate');
    return fn(_handle);
  }

  /// Median inter-beat tempo estimate in BPM from the last [beats] call, or
  /// 0 with fewer than two beats.
  ///
  /// Median rather than mean: a single missed or doubled beat skews a mean
  /// badly, and beat sequences routinely have both.
  double get beatsTempoBpm {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_beats_tempo_bpm')) return 0.0;
    final fn = _lib.lookupFunction<Float Function(Pointer<Void>),
        double Function(Pointer<Void>)>('crispasr_session_beats_tempo_bpm');
    return fn(_handle);
  }

  /// Split audio into source stems (e.g. drums / bass / other / vocals).
  ///
  /// Requires `htdemucs`, `mel-band-roformer`, `mini-bs-roformer` or `scnet`.
  ///
  /// [pcmStereo] is **interleaved stereo** float32 — `L,R,L,R,…` — at the
  /// model's native rate (44100 Hz for htdemucs; query
  /// [separateSampleRate] rather than hard-coding it). Its length must
  /// therefore be `2 * framesPerChannel`; an odd length is rejected.
  ///
  /// Each returned [Stem] carries interleaved stereo PCM of the same
  /// length as the input. Stems are copied into Dart-owned memory before
  /// returning, so they stay valid after the next [separate] or [close]
  /// — the C side hands back session-owned buffers that do not.
  ///
  /// To feed a stem to [pitch] (the "transcribe the melody of a song"
  /// path), downmix to mono at the pitch model's rate first — [pitch]
  /// wants mono at 16 kHz, not stereo at 44.1 kHz:
  ///
  /// ```dart
  /// final stems = sep.separate(songStereo);
  /// final vocals = stems.firstWhere((s) => s.name == 'vocals').pcm;
  /// final mono = Float32List(vocals.length ~/ 2);
  /// for (var i = 0; i < mono.length; i++) {
  ///   mono[i] = (vocals[i * 2] + vocals[i * 2 + 1]) / 2;
  /// }
  /// // then resample mono 44100 -> 16000 and call pitch() on it
  /// ```
  ///
  /// Separation is heavy and offline-grade; run it off the UI isolate.
  ///
  /// Throws [UnsupportedError] when the loaded dylib predates the
  /// separation API, [StateError] when the session is closed,
  /// [ArgumentError] on a non-interleaved (odd-length) buffer, and
  /// [Exception] when the backend has no separation arm (C returns -1).
  List<Stem> separate(Float32List pcmStereo) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_separate')) {
      throw UnsupportedError(
          'Separation API not available in this libcrispasr build');
    }
    if (pcmStereo.isEmpty) return const <Stem>[];
    if (pcmStereo.length.isOdd) {
      throw ArgumentError.value(pcmStereo.length, 'pcmStereo.length',
          'must be even — interleaved stereo is 2 samples per frame');
    }
    // The C side counts samples PER CHANNEL, not total interleaved floats.
    // Passing the interleaved length here would ask htdemucs to read twice
    // the buffer.
    final framesPerChannel = pcmStereo.length ~/ 2;

    final sepFn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Float>, Int32),
        int Function(Pointer<Void>, Pointer<Float>, int)>(
      'crispasr_session_separate',
    );
    final nameFn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Int32),
        Pointer<Utf8> Function(Pointer<Void>, int)>(
      'crispasr_session_separate_stem_name',
    );
    final stemFn = _lib.lookupFunction<
        Pointer<Float> Function(Pointer<Void>, Int32, Pointer<Int32>),
        Pointer<Float> Function(Pointer<Void>, int, Pointer<Int32>)>(
      'crispasr_session_separate_stem',
    );

    final inPtr = calloc<Float>(pcmStereo.length);
    final nPtr = calloc<Int32>();
    try {
      inPtr.asTypedList(pcmStereo.length).setAll(0, pcmStereo);
      final nStems = sepFn(_handle, inPtr, framesPerChannel);
      if (nStems <= 0) {
        throw Exception(
            'separate failed for backend $_backend: no stems produced');
      }
      final out = <Stem>[];
      for (var i = 0; i < nStems; i++) {
        final ptr = stemFn(_handle, i, nPtr);
        final perChannel = nPtr.value;
        if (ptr == nullptr || perChannel <= 0) continue;
        final namePtr = nameFn(_handle, i);
        final name = namePtr == nullptr ? 'stem$i' : namePtr.toDartString();
        // Session-owned view -> copy, since it dies on the next separate().
        // Length is interleaved (2x per-channel), matching the input.
        final view = ptr.asTypedList(perChannel * 2);
        out.add((name: name, pcm: Float32List.fromList(view)));
      }
      return out;
    } finally {
      calloc.free(inPtr);
      calloc.free(nPtr);
    }
  }

  /// Transcribe polyphonic piano audio into note events.
  ///
  /// Requires a piano-capable backend (`piano-transcription`). [pcm16k] must
  /// be mono float32 at the model's native rate — 16000 Hz; query
  /// [pianoSampleRate] rather than hard-coding it.
  ///
  /// Returns notes in the model's order (not guaranteed sorted), copied into
  /// Dart-owned memory, so they stay valid after the next call or [close].
  ///
  /// This is the structured seam. The `--backend piano-transcription`
  /// transcribe path also works, but it renders each note into segment text
  /// like `"C4 v=80"`, and parsing that back is lossy — prefer this.
  ///
  /// ```dart
  /// final s = CrispasrSession.open(path, backend: 'piano-transcription');
  /// final notes = s.pianoNotes(pcm16k);
  /// ```
  ///
  /// Throws [UnsupportedError] when the loaded dylib predates the piano API,
  /// [StateError] when the session is closed, and [Exception] when the
  /// backend has no piano arm (the C side returns -1). An empty result is
  /// returned as an empty list, not an error — "ran, found no notes" is a
  /// legitimate outcome on silence.
  List<PianoNote> pianoNotes(Float32List pcm16k) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_piano')) {
      throw UnsupportedError(
          'Piano transcription API not available in this libcrispasr build');
    }
    if (pcm16k.isEmpty) return const <PianoNote>[];
    final pianoFn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Float>, Int32),
        int Function(Pointer<Void>, Pointer<Float>, int)>(
      'crispasr_session_piano',
    );
    final notesFn = _lib.lookupFunction<
        Pointer<Float> Function(Pointer<Void>, Pointer<Int32>),
        Pointer<Float> Function(Pointer<Void>, Pointer<Int32>)>(
      'crispasr_session_piano_notes',
    );
    final inPtr = calloc<Float>(pcm16k.length);
    final nPtr = calloc<Int32>();
    try {
      inPtr.asTypedList(pcm16k.length).setAll(0, pcm16k);
      final n = pianoFn(_handle, inPtr, pcm16k.length);
      if (n < 0) {
        throw Exception('piano transcription failed for backend $_backend — '
            'the model is probably not piano-capable '
            '(expected `piano-transcription`)');
      }
      if (n == 0) return const <PianoNote>[];
      final ptr = notesFn(_handle, nPtr);
      final nNotes = nPtr.value;
      if (ptr == nullptr || nNotes <= 0) return const <PianoNote>[];
      // Flat, session-owned: 4 floats per note, note-major, as
      // {onset_ms, offset_ms, midi, velocity}. All four lanes are float even
      // though midi/velocity are logically ints — a mixed struct read through
      // a float view would misread the int lanes, so the C side flattens.
      final flat = ptr.asTypedList(nNotes * 4);
      return List<PianoNote>.generate(
        nNotes,
        (i) => (
          onMs: flat[i * 4],
          offMs: flat[i * 4 + 1],
          midi: flat[i * 4 + 2].round(),
          velocity: flat[i * 4 + 3].round(),
        ),
        growable: false,
      );
    } finally {
      calloc.free(inPtr);
      calloc.free(nPtr);
    }
  }

  /// [pianoNotes], plus the General MIDI program of each note.
  ///
  /// MT3's reason for existing is that it is multi-instrument, and the flat
  /// note record this ABI hands out has nowhere to put that — so the programs
  /// travel in a parallel array and this is the call that reads both.
  ///
  /// Returns -1 for every program against a dylib that predates
  /// `crispasr_session_piano_note_programs`, or against a model that does not
  /// identify instruments, so a caller can use this unconditionally and read
  /// the sentinel rather than probing for the symbol.
  List<PianoNoteWithProgram> pianoNotesWithPrograms(Float32List pcm16k) {
    final notes = pianoNotes(pcm16k);
    if (notes.isEmpty) return const <PianoNoteWithProgram>[];

    var programs = List<int>.filled(notes.length, -1);
    if (_lib.providesSymbol('crispasr_session_piano_note_programs')) {
      final fn = _lib.lookupFunction<
          Pointer<Int32> Function(Pointer<Void>, Pointer<Int32>),
          Pointer<Int32> Function(Pointer<Void>, Pointer<Int32>)>(
        'crispasr_session_piano_note_programs',
      );
      final nPtr = calloc<Int32>();
      try {
        final ptr = fn(_handle, nPtr);
        final n = nPtr.value;
        if (ptr != nullptr && n >= notes.length) {
          programs = List<int>.of(ptr.asTypedList(notes.length));
        }
      } finally {
        calloc.free(nPtr);
      }
    }

    return List<PianoNoteWithProgram>.generate(
      notes.length,
      (i) => (
        onMs: notes[i].onMs,
        offMs: notes[i].offMs,
        midi: notes[i].midi,
        velocity: notes[i].velocity,
        program: programs[i],
      ),
      growable: false,
    );
  }

  /// Native input sample rate the loaded piano model expects, in Hz (16000).
  ///
  /// Returns 0 when the session's backend has no piano arm, or when the
  /// loaded dylib predates the piano API — so this doubles as a capability
  /// probe that never throws.
  int get pianoSampleRate {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_piano_sample_rate')) return 0;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_piano_sample_rate');
    return fn(_handle);
  }

  /// Native sample rate the loaded separation model expects, in Hz
  /// (44100 for htdemucs).
  ///
  /// Returns 0 when the session's backend has no separation arm, or when
  /// the loaded dylib predates the separation API — so this doubles as a
  /// capability probe that never throws.
  int get separateSampleRate {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_separate_sample_rate')) {
      return 0;
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_separate_sample_rate');
    return fn(_handle);
  }

  /// Sample rate (Hz) this backend expects for input PCM.
  ///
  /// [speechToSpeech] and the other PCM entry points want audio at the
  /// backend's native rate, and it varies by backend — so telling callers to
  /// resample without giving them a way to ask the rate is not actionable
  /// (issue #321).
  ///
  /// Returns 0 on a dylib that predates the symbol, matching
  /// [separateSampleRate]: a capability probe that never throws.
  int get inputSampleRate {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_input_sample_rate')) {
      return 0;
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_input_sample_rate');
    return fn(_handle);
  }

  /// Sample rate (Hz) of PCM this backend returns — what [speechToSpeech]
  /// and [synthesize] hand back. 24 kHz for conversational S2S, 48 kHz for
  /// Sidon and VoxCPM2 AudioVAE.
  ///
  /// Returns 0 on a dylib that predates the symbol.
  int get outputSampleRate {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_output_sample_rate')) {
      return 0;
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_output_sample_rate');
    return fn(_handle);
  }

  /// Set hotwords for contextual biasing.
  ///
  /// [hotwords] is a comma-separated list of words/phrases. For CTC/TDT
  /// backends (parakeet), this configures the Aho-Corasick trie with the
  /// given [boost] factor. For LLM backends, the hotwords are prepended
  /// to the ask prompt on the next transcribe call.
  ///
  /// Pass an empty string to clear. Gracefully degrades on older dylibs
  /// that don't have the symbol.
  void setHotwords(String hotwords, {double boost = 1.5}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_hotwords')) {
      // Graceful degradation: older dylibs don't have the symbol.
      // Hotwords are still delivered via the ask-prompt merge path
      // in the Dart layer for LLM backends.
      return;
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>, Float),
        int Function(Pointer<Void>, Pointer<Utf8>,
            double)>('crispasr_session_set_hotwords');
    final p = hotwords.toNativeUtf8();
    try {
      final rc = fn(_handle, p, boost);
      if (rc != 0) throw Exception('setHotwords failed (rc=$rc)');
    } finally {
      calloc.free(p);
    }
  }

  /// Apply a named bundle of the four decoder fallback thresholds:
  /// `"conservative"`, `"balanced"` (the shipped defaults, a no-op) or
  /// `"aggressive"`. `"strict"`/`"default"`/`"loose"` are aliases. Mirrors the
  /// CLI's `--sensitivity`.
  ///
  /// The four thresholds interact — a decode is only retried when the logprob
  /// *and* no-speech bars are both crossed — so they move as a set. A later
  /// [setFallbackThresholds] overrides this.
  ///
  /// Throws [ArgumentError] for an unrecognised preset: a typo must not be
  /// silently treated as `"balanced"`. Gracefully degrades on older dylibs
  /// that don't have the symbol.
  void setSensitivity(String preset) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_sensitivity')) {
      return;
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>),
        int Function(
            Pointer<Void>, Pointer<Utf8>)>('crispasr_session_set_sensitivity');
    final p = preset.toNativeUtf8();
    try {
      final rc = fn(_handle, p);
      if (rc == -2) {
        throw ArgumentError('unknown sensitivity preset "$preset" '
            '(expected: conservative, balanced, aggressive)');
      }
      if (rc != 0) throw Exception('setSensitivity failed (rc=$rc)');
    } finally {
      calloc.free(p);
    }
  }

  /// 0: unavailable, 1: rolling windows, 2: persistent model caches,
  /// 3: text-prefix streaming (accumulated audio is re-encoded),
  /// 4: utterance stream for offline recognizers (VAD utterances, partials
  /// re-decoded every step, committed on pauses; see docs/streaming.md).
  /// Older libraries report 0 rather than claiming unsupported streaming.
  int get streamingKind {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_stream_kind')) return 0;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_stream_kind');
    return fn(_handle);
  }

  /// Open a streaming decode session against this session's backend.
  ///
  /// Backed by `crispasr_session_stream_open` on the C side, which
  /// dispatches the rolling-window protocol to whichever backend the
  /// session loaded (whisper, kyutai-stt, moonshine-streaming, …).
  /// Same shape as [CrispASR.openStream] (Whisper-only) but works for
  /// every backend that publishes a streaming entry point.
  ///
  /// Throws [UnsupportedError] when the loaded dylib predates
  /// `crispasr_session_stream_open`, [StateError] when the session
  /// is already closed, and [Exception] when the backend has no
  /// streaming arm (the C side returns null in that case).
  StreamingSession openStream({
    int stepMs = 3000,
    int lengthMs = 10000,
    int keepMs = 200,
    int nThreads = 4,
    String? language,
    bool translate = false,
  }) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_stream_open')) {
      throw UnsupportedError(
          'Session-level streaming not in this libcrispasr — needs CrispASR 0.6+.');
    }
    final fn = _lib.lookupFunction<
        Pointer<Void> Function(
            Pointer<Void>, Int32, Int32, Int32, Int32, Pointer<Utf8>, Int32),
        Pointer<Void> Function(Pointer<Void>, int, int, int, int, Pointer<Utf8>,
            int)>('crispasr_session_stream_open');
    final langPtr = (language == null || language.isEmpty)
        ? nullptr
        : language.toNativeUtf8();
    final handle = fn(_handle, nThreads, stepMs, lengthMs, keepMs,
        langPtr.cast<Utf8>(), translate ? 1 : 0);
    if (langPtr != nullptr) calloc.free(langPtr);
    if (handle == nullptr) {
      throw Exception(
          'crispasr_session_stream_open returned null — backend "$_backend" '
          'has no streaming entry point.');
    }
    final feedFn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Float>, Int32),
        int Function(
            Pointer<Void>, Pointer<Float>, int)>('crispasr_stream_feed');
    final flushFn = _lib.providesSymbol('crispasr_stream_flush')
        ? _lib.lookupFunction<Int32 Function(Pointer<Void>),
            int Function(Pointer<Void>)>('crispasr_stream_flush')
        : null;
    final getTextFn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>, Int32, Pointer<Double>,
            Pointer<Double>, Pointer<Int64>),
        int Function(Pointer<Void>, Pointer<Utf8>, int, Pointer<Double>,
            Pointer<Double>, Pointer<Int64>)>('crispasr_stream_get_text');
    final closeFn = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>('crispasr_stream_close');
    final setLiveDecodeFn = _lib
            .providesSymbol('crispasr_stream_set_live_decode')
        ? _lib.lookupFunction<_StreamSetLiveDecodeNative, _StreamSetLiveDecode>(
            'crispasr_stream_set_live_decode')
        : null;

    final stream = StreamingSession._(
      handle: handle,
      ownerCheck: () => _handle,
      onClosed: _streams.remove,
      feed: feedFn,
      flush: flushFn,
      getText: getTextFn,
      close: closeFn,
      setLiveDecode: setLiveDecodeFn,
      committedBytes: _lib.providesSymbol('crispasr_stream_get_committed_bytes')
          ? _lib.lookupFunction<
              Int64 Function(Pointer<Void>),
              int Function(
                  Pointer<Void>)>('crispasr_stream_get_committed_bytes')
          : null,
    );
    _streams.add(stream);
    return stream;
  }

  // -- Additional session bindings for header census completeness --

  /// Native input sample rate the loaded model expects (Hz) - alias for legacy.
  int get inputChannels {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_input_channels')) return 1;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_input_channels');
    final v = fn(_handle);
    return v <= 0 ? 1 : v;
  }

  /// Native output channel count (1 = mono, 0 when no audio output).
  int get outputChannels {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_output_channels')) return 0;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_output_channels');
    return fn(_handle);
  }

  /// Tell the session what sample rate the next PCM input is at. Skips resampling
  /// when already at native rate. Defaults to 16000.
  void setPcmSampleRate(int rate) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_pcm_sample_rate')) return;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32),
        int Function(
            Pointer<Void>, int)>('crispasr_session_set_pcm_sample_rate');
    final rc = fn(_handle, rate);
    if (rc != 0) throw Exception('setPcmSampleRate failed (rc=$rc)');
  }

  /// Set the Parakeet local-attention window (encoder frames, ~80ms each).
  /// Bounds long-audio encoder memory to O(T·window) instead of O(T2).
  /// Negative values = full attention; INT_MIN,INT_MIN = clear.
  void setParakeetAttContext(int left, int right) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_parakeet_att_context')) {
      return;
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32, Int32),
        int Function(Pointer<Void>, int,
            int)>('crispasr_session_set_parakeet_att_context');
    final rc = fn(_handle, left, right);
    if (rc != 0) throw Exception('setParakeetAttContext failed (rc=$rc)');
  }

  /// Whisper encoder audio context size (0 = all/1500, >0 = explicit frames).
  void setAudioCtx(int audioCtx) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_audio_ctx')) {
      return;
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_session_set_audio_ctx');
    final rc = fn(_handle, audioCtx);
    if (rc != 0) throw Exception('setAudioCtx failed (rc=$rc)');
  }

  /// Hikari streaming strided window refresh interval (0 = exact, K > 0 = strided).
  void setHikariRefreshStride(int stride) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_hikari_refresh_stride')) {
      return;
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32),
        int Function(
            Pointer<Void>, int)>('crispasr_session_set_hikari_refresh_stride');
    final rc = fn(_handle, stride);
    if (rc != 0) throw Exception('setHikariRefreshStride failed (rc=$rc)');
  }

  /// Pad N ms of silence at the beginning of TTS output.
  void setTtsPadSilenceMs(int ms) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_tts_pad_silence_ms')) return;
    final fn = _lib.lookupFunction<
        Void Function(Pointer<Void>, Int32),
        void Function(
            Pointer<Void>, int)>('crispasr_session_set_tts_pad_silence_ms');
    fn(_handle, ms);
  }

  /// Distinct TTS CFG scale setter (separate from generic cfg_weight).
  /// Used by cosyvoice, indextts etc. Returns silently on backends that don't support it.
  void setTtsCfgScale(double scale) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_tts_cfg_scale')) return;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Float),
        int Function(
            Pointer<Void>, double)>('crispasr_session_set_tts_cfg_scale');
    final rc = fn(_handle, scale);
    if (rc != 0 && rc != -2) throw Exception('setTtsCfgScale failed (rc=$rc)');
  }

  /// Install mono reference PCM for voice cloning (no temp file).
  /// [pcm] is mono float32 at [sampleRate]; [refText] is the transcript of
  /// the reference audio when required by the backend (e.g. qwen3-tts WAV cloning).
  void setVoiceSamples(Float32List pcm, int sampleRate, {String? refText}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (pcm.isEmpty) throw ArgumentError('pcm must not be empty');
    if (sampleRate <= 0) throw ArgumentError('sampleRate must be positive');
    if (!_lib.providesSymbol('crispasr_session_set_voice_samples')) {
      throw UnsupportedError(
          'setVoiceSamples not in this libcrispasr - needs CrispASR 0.7.0+');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(
            Pointer<Void>, Pointer<Float>, Int32, Int32, Pointer<Utf8>),
        int Function(Pointer<Void>, Pointer<Float>, int, int, Pointer<Utf8>)>(
      'crispasr_session_set_voice_samples',
    );
    final pcmPtr = calloc<Float>(pcm.length);
    pcmPtr.asTypedList(pcm.length).setAll(0, pcm);
    final refPtr = refText == null ? nullptr : refText.toNativeUtf8();
    try {
      final rc =
          fn(_handle, pcmPtr, pcm.length, sampleRate, refPtr.cast<Utf8>());
      if (rc != 0) {
        throw Exception(
            'setVoiceSamples failed (rc=$rc) for backend $_backend');
      }
    } finally {
      calloc.free(pcmPtr);
      if (refPtr != nullptr) calloc.free(refPtr);
    }
  }

  /// Configure TADA encoder + aligner GGUFs for on-the-fly voice cloning.
  /// Either path may be null to clear and fall back to auto-resolution.
  /// No-op (returns -1) for non-TADA sessions.
  void tadaSetMakerefModels({String? encoderGguf, String? alignerGguf}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_tada_set_makeref_models')) {
      return;
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>),
        int Function(Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>)>(
      'crispasr_session_tada_set_makeref_models',
    );
    final encPtr = encoderGguf == null ? nullptr : encoderGguf.toNativeUtf8();
    final aliPtr = alignerGguf == null ? nullptr : alignerGguf.toNativeUtf8();
    try {
      final rc = fn(_handle, encPtr.cast<Utf8>(), aliPtr.cast<Utf8>());
      if (rc != 0) throw Exception('tadaSetMakerefModels failed (rc=$rc)');
    } finally {
      if (encPtr != nullptr) calloc.free(encPtr);
      if (aliPtr != nullptr) calloc.free(aliPtr);
    }
  }

  /// Human-readable error from the last failed synthesize call. Empty when success.
  String get lastSynthError {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_last_synth_error')) return '';
    final fn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>),
        Pointer<Utf8> Function(
            Pointer<Void>)>('crispasr_session_last_synth_error');
    final p = fn(_handle);
    return p == nullptr ? '' : p.toDartString();
  }

  /// Canonical AI disclosure string for voice clones (EU AI Act Art. 50(4)).
  /// Static; never null. Use for a visible label.
  static String disclaimerText({String? libPath}) {
    final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
    if (!lib.providesSymbol('crispasr_session_disclaimer_text')) {
      return 'AI generated';
    }
    final fn =
        lib.lookupFunction<Pointer<Utf8> Function(), Pointer<Utf8> Function()>(
            'crispasr_session_disclaimer_text');
    final p = fn();
    return p == nullptr ? '' : p.toDartString();
  }

  /// Disclosure PCM synthesized in this session's NEUTRAL voice, for you to
  /// prepend to cloned output. Must be called BEFORE setVoice installs a
  /// cloning voice - returns empty afterwards. Caller owns buffer via copy.
  Float32List getDisclaimerPcm() {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_get_disclaimer_pcm')) {
      throw UnsupportedError(
          'getDisclaimerPcm not in this libcrispasr - needs CrispASR 0.7.0+');
    }
    final fn = _lib.lookupFunction<
        Pointer<Float> Function(Pointer<Void>, Pointer<Int32>),
        Pointer<Float> Function(Pointer<Void>, Pointer<Int32>)>(
      'crispasr_session_get_disclaimer_pcm',
    );
    final freeFn = _lib.lookupFunction<Void Function(Pointer<Float>),
        void Function(Pointer<Float>)>('crispasr_pcm_free');
    final nPtr = calloc<Int32>();
    try {
      final p = fn(_handle, nPtr);
      final n = nPtr.value;
      if (p == nullptr || n <= 0) {
        throw Exception(lastSynthError.isNotEmpty
            ? lastSynthError
            : 'getDisclaimerPcm returned no audio (already have a clone voice?)');
      }
      final view = p.asTypedList(n);
      final copy = Float32List.fromList(view);
      freeFn(p);
      return copy;
    } finally {
      calloc.free(nPtr);
    }
  }

  // -- Music / task backends: chords, tab, convert --

  /// Chord recognition: mono PCM at any sample rate (resampled internally to 22050 Hz)
  /// -> chord timeline. Returns empty list for "ran, found nothing".
  /// The shipped BTC weights are CC-BY-NC-SA - not licensed for commercial use.
  List<ChordSpan> chords(Float32List pcm, {int sampleRate = 22050}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (pcm.isEmpty) return const [];
    if (!_lib.providesSymbol('crispasr_session_chords')) {
      throw UnsupportedError('chords API not in this libcrispasr');
    }
    if (sampleRate <= 0) throw ArgumentError('sampleRate must be positive');
    final runFn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Float>, Int32, Int32),
        int Function(Pointer<Void>, Pointer<Float>, int,
            int)>('crispasr_session_chords');
    final spansFn = _lib.lookupFunction<
        Pointer<Float> Function(Pointer<Void>, Pointer<Int32>),
        Pointer<Float> Function(
            Pointer<Void>, Pointer<Int32>)>('crispasr_session_chords_spans');
    final nameFn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Int32),
        Pointer<Utf8> Function(
            Pointer<Void>, int)>('crispasr_session_chords_span_name');
    final pcmPtr = calloc<Float>(pcm.length);
    pcmPtr.asTypedList(pcm.length).setAll(0, pcm);
    try {
      final rc = runFn(_handle, pcmPtr, pcm.length, sampleRate);
      if (rc < 0) {
        throw Exception(
            'chords failed (rc=$rc) - backend $_backend has no chord arm?');
      }
      if (rc == 0) return const [];
      final nPtr = calloc<Int32>();
      try {
        final flatPtr = spansFn(_handle, nPtr);
        final n = nPtr.value;
        if (flatPtr == nullptr || n <= 0) return const [];
        final flat = flatPtr.asTypedList(n * 4);
        final out = <ChordSpan>[];
        for (var i = 0; i < n; i++) {
          final sMs = flat[i * 4];
          final eMs = flat[i * 4 + 1];
          final label = flat[i * 4 + 2].round();
          final conf = flat[i * 4 + 3];
          final namePtr = nameFn(_handle, i);
          final name = namePtr == nullptr ? '' : namePtr.toDartString();
          out.add(ChordSpan(
              start: sMs / 1000.0,
              end: eMs / 1000.0,
              label: label,
              confidence: conf,
              name: name));
        }
        return out;
      } finally {
        calloc.free(nPtr);
      }
    } finally {
      calloc.free(pcmPtr);
    }
  }

  /// Vocabulary size for the loaded chord model: 25 (maj/min+N) or 170 (full).
  int get chordsVocabSize {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_chords_vocab_size')) return 0;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_chords_vocab_size');
    return fn(_handle);
  }

  /// Guitar tablature emission scores, not a decided fingering.
  /// Returns per-frame log-probabilities; caller supplies Viterbi/DP for playability.
  TabResult tab(Float32List pcm, {int sampleRate = 22050}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (pcm.isEmpty) throw ArgumentError('pcm must not be empty');
    if (!_lib.providesSymbol('crispasr_session_tab')) {
      throw UnsupportedError('tab API not in this libcrispasr');
    }
    if (sampleRate <= 0) throw ArgumentError('sampleRate must be positive');
    final runFn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Float>, Int32, Int32),
        int Function(
            Pointer<Void>, Pointer<Float>, int, int)>('crispasr_session_tab');
    final emFn = _lib.lookupFunction<
        Pointer<Float> Function(
            Pointer<Void>, Pointer<Int32>, Pointer<Int32>, Pointer<Int32>),
        Pointer<Float> Function(Pointer<Void>, Pointer<Int32>, Pointer<Int32>,
            Pointer<Int32>)>('crispasr_session_tab_emissions');
    final silentFn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_tab_silent_class');
    final periodFn = _lib.lookupFunction<Float Function(Pointer<Void>),
        double Function(Pointer<Void>)>('crispasr_session_tab_frame_period');
    final midiFn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Int32),
        int Function(
            Pointer<Void>, int)>('crispasr_session_tab_string_open_midi');
    final pcmPtr = calloc<Float>(pcm.length);
    pcmPtr.asTypedList(pcm.length).setAll(0, pcm);
    try {
      final rc = runFn(_handle, pcmPtr, pcm.length, sampleRate);
      if (rc < 0) {
        throw Exception(
            'tab failed (rc=$rc) - backend $_backend has no tab arm?');
      }
      if (rc == 0) {
        return TabResult(
            nFrames: 0,
            nStrings: 0,
            nClasses: 0,
            emissions: Float32List(0),
            silentClass: 0,
            framePeriod: 0,
            openMidi: []);
      }
      final nPtr = calloc<Int32>();
      final sPtr = calloc<Int32>();
      final cPtr = calloc<Int32>();
      try {
        final flatPtr = emFn(_handle, nPtr, sPtr, cPtr);
        final n = nPtr.value, nStr = sPtr.value, nCls = cPtr.value;
        if (flatPtr == nullptr || n <= 0 || nStr <= 0 || nCls <= 0) {
          return TabResult(
              nFrames: 0,
              nStrings: 0,
              nClasses: 0,
              emissions: Float32List(0),
              silentClass: 0,
              framePeriod: 0,
              openMidi: []);
        }
        final flat = flatPtr.asTypedList(n * nStr * nCls);
        final emissions = Float32List.fromList(flat);
        final silent = silentFn(_handle);
        final period = periodFn(_handle);
        final open = <int>[];
        for (var i = 0; i < nStr; i++) {
          open.add(midiFn(_handle, i));
        }
        return TabResult(
            nFrames: n,
            nStrings: nStr,
            nClasses: nCls,
            emissions: emissions,
            silentClass: silent,
            framePeriod: period,
            openMidi: open);
      } finally {
        calloc.free(nPtr);
        calloc.free(sPtr);
        calloc.free(cPtr);
      }
    } finally {
      calloc.free(pcmPtr);
    }
  }

  // -- ContentVec voice conversion --

  int get convertContentDim {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_convert_content_dim')) return 0;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_convert_content_dim');
    return fn(_handle);
  }

  int get convertNSpeakers {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_convert_n_speakers')) return 0;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_convert_n_speakers');
    return fn(_handle);
  }

  int get convertSampleRate {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_convert_sample_rate')) return 0;
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_convert_sample_rate');
    return fn(_handle);
  }

  int get convertInterChannels {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_convert_inter_channels')) {
      return 0;
    }
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_session_convert_inter_channels');
    return fn(_handle);
  }

  int get convertUpsampleProduct {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_convert_upsample_product')) {
      return 0;
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>),
        int Function(
            Pointer<Void>)>('crispasr_session_convert_upsample_product');
    return fn(_handle);
  }

  /// Voice conversion from ContentVec features + F0 to audio.
  /// [content] is frame-major flattened [nFrames * contentDim].
  /// [f0Hz] is per-frame F0 in Hz, 0.0 = unvoiced.
  /// Stochastic by design; pass explicit [noiseZp]/[noiseSine] to replay.
  /// Returns mono PCM at [convertSampleRate] (32k/40k/48k).
  Float32List convert(Float32List content, Float32List f0Hz, int speakerId,
      {Float32List? noiseZp, Float32List? noiseSine}) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_convert')) {
      throw UnsupportedError('convert API not in this libcrispasr');
    }
    final nFrames = f0Hz.length;
    if (nFrames == 0) throw ArgumentError('f0Hz must not be empty');
    final dim = convertContentDim;
    final nSpk = convertNSpeakers;
    if (dim <= 0 || nSpk <= 0) {
      throw StateError(
          'convert dimensions not available - is this a convert-capable backend?');
    }
    if (content.length != nFrames * dim) {
      throw ArgumentError(
          'content must have shape (nFrames=$nFrames, dim=$dim) = ${nFrames * dim} floats, got ${content.length}');
    }
    if (speakerId < 0 || speakerId >= nSpk) {
      throw RangeError('speakerId $speakerId out of range [0, $nSpk)');
    }
    final ic = convertInterChannels;
    final up = convertUpsampleProduct;
    if (noiseZp != null && noiseZp.length != ic * nFrames) {
      throw ArgumentError(
          'noiseZp must have shape (interChannels=$ic, nFrames=$nFrames) = ${ic * nFrames}, got ${noiseZp.length}');
    }
    if (noiseSine != null && noiseSine.length != nFrames * up) {
      throw ArgumentError(
          'noiseSine must have shape (nFrames=$nFrames, upsampleProduct=$up) = ${nFrames * up}, got ${noiseSine.length}');
    }
    final convertFn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Float>, Int32, Pointer<Float>,
            Int32, Pointer<Float>, Pointer<Float>),
        int Function(Pointer<Void>, Pointer<Float>, int, Pointer<Float>, int,
            Pointer<Float>, Pointer<Float>)>('crispasr_session_convert');
    final audioFn = _lib.lookupFunction<
        Pointer<Float> Function(Pointer<Void>, Pointer<Int32>),
        Pointer<Float> Function(
            Pointer<Void>, Pointer<Int32>)>('crispasr_session_convert_audio');
    final cPtr = calloc<Float>(content.length);
    cPtr.asTypedList(content.length).setAll(0, content);
    final f0Ptr = calloc<Float>(f0Hz.length);
    f0Ptr.asTypedList(f0Hz.length).setAll(0, f0Hz);
    final zpPtr = noiseZp == null ? nullptr : calloc<Float>(noiseZp.length);
    if (zpPtr != nullptr && noiseZp != null) {
      zpPtr.asTypedList(noiseZp.length).setAll(0, noiseZp);
    }
    final sinePtr =
        noiseSine == null ? nullptr : calloc<Float>(noiseSine.length);
    if (sinePtr != nullptr && noiseSine != null) {
      sinePtr.asTypedList(noiseSine.length).setAll(0, noiseSine);
    }
    try {
      final rc = convertFn(_handle, cPtr, nFrames, f0Ptr, speakerId,
          zpPtr.cast<Float>(), sinePtr.cast<Float>());
      if (rc <= 0) throw Exception('convert failed (rc=$rc)');
      final nPtr = calloc<Int32>();
      try {
        final p = audioFn(_handle, nPtr);
        final n = nPtr.value;
        if (p == nullptr || n <= 0) {
          throw Exception('convert returned no audio');
        }
        return Float32List.fromList(p.asTypedList(n));
      } finally {
        calloc.free(nPtr);
      }
    } finally {
      calloc.free(cPtr);
      calloc.free(f0Ptr);
      if (zpPtr != nullptr) calloc.free(zpPtr);
      if (sinePtr != nullptr) calloc.free(sinePtr);
    }
  }

  // -- Sentence streaming synthesis (isolate-safe) --

  bool _insideCallback = false;
  Object? _callbackError;
  StackTrace? _callbackStack;
  // Hold NativeCallables to prevent GC
  final Map<String, NativeCallable> _callbackHolders = {};

  void _rethrowCallbackError() {
    final e = _callbackError;
    final s = _callbackStack;
    _callbackError = null;
    _callbackStack = null;
    if (e != null) Error.throwWithStackTrace(e, s ?? StackTrace.current);
  }

  void _ensureNotInCallback() {
    if (_insideCallback) {
      throw StateError('do not re-enter CrispasrSession from its callback');
    }
  }

  /// Streaming synthesis: fires [onChunk] once per sentence chunk with that
  /// chunk's watermarked PCM (backend-native sample rate, same as [synthesize]).
  /// The PCM is owned by the call and copied before [onChunk] returns.
  /// [isFinal] is true on the last chunk. Synchronous - native callbacks are
  /// invoked on the calling thread; never invoke callbacks into an incorrect
  /// Dart thread. Sentence TTS is not token/vocoder streaming.
  ///
  /// This is isolate-safe via NativeCallable.isolateLocal: the callback runs
  /// synchronously on the calling isolate, not via SendPort. A failed native
  /// chunk (null/empty) surfaces via [lastSynthError].
  void synthesizeStreaming(
      String text, void Function(Float32List pcm, bool isFinal) onChunk) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_synthesize_streaming')) {
      throw UnsupportedError(
          'synthesizeStreaming not in this libcrispasr - needs CrispASR 0.7.0+');
    }
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Utf8>,
            Pointer<NativeFunction<_PcmStreamCbNative>>, Pointer<Void>),
        int Function(Pointer<Void>, Pointer<Utf8>,
            Pointer<NativeFunction<_PcmStreamCbNative>>, Pointer<Void>)>(
      'crispasr_session_synthesize_streaming',
    );
    final textPtr = text.toNativeUtf8();
    // Use isolateLocal so the callback runs synchronously on this thread.
    // listener would post async and the C pointer would dangle.
    late NativeCallable<_PcmStreamCbNative> callable;
    callable = NativeCallable<_PcmStreamCbNative>.isolateLocal(
      (Pointer<Float> pcmPtr, int n, int isFinal, Pointer<Void> _) {
        if (_callbackError != null) return;
        if (pcmPtr == nullptr || n <= 0) {
          _callbackError = Exception(lastSynthError.isNotEmpty
              ? lastSynthError
              : 'streaming synthesis returned empty chunk');
          _callbackStack = StackTrace.current;
          return;
        }
        if (_insideCallback) {
          _callbackError =
              StateError('do not re-enter the session from its callback');
          _callbackStack = StackTrace.current;
          return;
        }
        _insideCallback = true;
        try {
          final view = pcmPtr.asTypedList(n);
          final copy = Float32List.fromList(view);
          onChunk(copy, isFinal != 0);
        } catch (e, st) {
          _callbackError = e;
          _callbackStack = st;
        } finally {
          _insideCallback = false;
        }
      },
    );
    _callbackHolders['streaming'] = callable;
    try {
      final rc = fn(_handle, textPtr, callable.nativeFunction, nullptr);
      _rethrowCallbackError();
      if (rc != 0) {
        throw Exception(
            'synthesizeStreaming failed (rc=$rc): ${lastSynthError}');
      }
    } finally {
      callable.close();
      _callbackHolders.remove('streaming');
      calloc.free(textPtr);
    }
  }

  // -- Progress / segment / token callbacks (isolate-safe) --

  /// Register a per-window progress callback for chunked transcription.
  /// [callback] receives (processedSamples, totalSamples) synchronously on the
  /// transcribing thread. Pass null to clear. Keep it fast and non-blocking.
  void setProgressCallback(void Function(int processed, int total)? callback) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_progress_callback')) return;
    final fn = _lib.lookupFunction<
        Void Function(Pointer<Void>, Pointer<NativeFunction<_ProgressCbNative>>,
            Pointer<Void>),
        void Function(Pointer<Void>, Pointer<NativeFunction<_ProgressCbNative>>,
            Pointer<Void>)>(
      'crispasr_session_set_progress_callback',
    );
    // Clear previous
    if (callback == null) {
      fn(_handle, nullptr, nullptr);
      final prev = _callbackHolders.remove('progress');
      prev?.close();
      return;
    }
    late NativeCallable<_ProgressCbNative> callable;
    callable = NativeCallable<_ProgressCbNative>.isolateLocal(
      (int processed, int total, Pointer<Void> _) {
        if (_callbackError != null) return;
        if (_insideCallback) {
          _callbackError =
              StateError('do not re-enter the session from its callback');
          _callbackStack = StackTrace.current;
          return;
        }
        _insideCallback = true;
        try {
          callback(processed, total);
        } catch (e, st) {
          _callbackError = e;
          _callbackStack = st;
        } finally {
          _insideCallback = false;
        }
      },
    );
    _callbackHolders['progress']?.close();
    _callbackHolders['progress'] = callable;
    fn(_handle, callable.nativeFunction, nullptr);
  }

  /// Register a per-segment streaming callback. Fired each time a new segment is
  /// committed during transcription. Text and timing are passed directly - copy if needed.
  void setSegmentCallback(
      void Function(String text, double start, double end, int index)?
          callback) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_segment_callback')) return;
    final fn = _lib.lookupFunction<
        Void Function(Pointer<Void>, Pointer<NativeFunction<_SegmentCbNative>>,
            Pointer<Void>),
        void Function(Pointer<Void>, Pointer<NativeFunction<_SegmentCbNative>>,
            Pointer<Void>)>(
      'crispasr_session_set_segment_callback',
    );
    if (callback == null) {
      fn(_handle, nullptr, nullptr);
      _callbackHolders.remove('segment')?.close();
      return;
    }
    late NativeCallable<_SegmentCbNative> callable;
    callable = NativeCallable<_SegmentCbNative>.isolateLocal(
      (Pointer<Utf8> txt, int t0cs, int t1cs, int idx, Pointer<Void> _) {
        if (_callbackError != null) return;
        if (_insideCallback) {
          _callbackError =
              StateError('do not re-enter the session from its callback');
          _callbackStack = StackTrace.current;
          return;
        }
        _insideCallback = true;
        try {
          final text = txt == nullptr ? '' : txt.toDartString();
          callback(text, t0cs / 100.0, t1cs / 100.0, idx);
        } catch (e, st) {
          _callbackError = e;
          _callbackStack = st;
        } finally {
          _insideCallback = false;
        }
      },
    );
    _callbackHolders['segment']?.close();
    _callbackHolders['segment'] = callable;
    fn(_handle, callable.nativeFunction, nullptr);
  }

  /// Register a per-token streaming callback. Fired per decoded BPE piece. Lossless raw bytes.
  void setTokenCallback(
      void Function(Uint8List rawBytes, String text, int index)? callback) {
    if (_closed) throw StateError('CrispasrSession is closed');
    if (!_lib.providesSymbol('crispasr_session_set_token_callback')) return;
    final fn = _lib.lookupFunction<
        Void Function(Pointer<Void>, Pointer<NativeFunction<_TokenCbNative>>,
            Pointer<Void>),
        void Function(Pointer<Void>, Pointer<NativeFunction<_TokenCbNative>>,
            Pointer<Void>)>(
      'crispasr_session_set_token_callback',
    );
    if (callback == null) {
      fn(_handle, nullptr, nullptr);
      _callbackHolders.remove('token')?.close();
      return;
    }
    late NativeCallable<_TokenCbNative> callable;
    callable = NativeCallable<_TokenCbNative>.isolateLocal(
      (Pointer<Utf8> txt, int idx, Pointer<Void> _) {
        if (_callbackError != null) return;
        if (_insideCallback) {
          _callbackError =
              StateError('do not re-enter the session from its callback');
          _callbackStack = StackTrace.current;
          return;
        }
        _insideCallback = true;
        try {
          final raw = _copyCStringBytes(txt);
          final text =
              raw.isEmpty ? '' : utf8.decode(raw, allowMalformed: true);
          callback(raw, text, idx);
        } catch (e, st) {
          _callbackError = e;
          _callbackStack = st;
        } finally {
          _insideCallback = false;
        }
      },
    );
    _callbackHolders['token']?.close();
    _callbackHolders['token'] = callable;
    fn(_handle, callable.nativeFunction, nullptr);
  }

  /// Raise any exception saved from a synchronous callback after native returns.
  void raiseCallbackError() => _rethrowCallbackError();

  void close() {
    if (_insideCallback) {
      throw StateError('do not close CrispasrSession from its callback');
    }
    if (_closed) return;
    for (final stream in _streams.toList()) {
      stream.close();
    }
    _closed = true;
    // Clear callbacks and close their NativeCallables before freeing session
    for (final h in _callbackHolders.values) {
      try {
        h.close();
      } catch (_) {}
    }
    _callbackHolders.clear();
    final closeFn = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>(
      'crispasr_session_close',
    );
    closeFn(_nativeHandle);
    _nativeHandle = nullptr;
  }
}

// =========================================================================
// FireRedPunc — punctuation restoration post-processor
// =========================================================================

/// BERT-based punctuation restoration model (FireRedPunc).
///
/// Adds punctuation and capitalization to unpunctuated ASR output.
/// Particularly useful for CTC-based backends (wav2vec2, omniasr,
/// fastconformer-ctc, firered-asr) that output lowercase text.
///
/// ```dart
/// final punc = PuncModel.open('fireredpunc-q8_0.gguf');
/// final text = punc.process('and so my fellow americans ask not');
/// print(text); // "And so my fellow americans, ask not..."
/// punc.close();
/// ```
class PuncModel {
  final DynamicLibrary _lib;
  Pointer<Void> _handle;
  bool _closed = false;

  PuncModel._(this._lib, this._handle);

  /// Load a FireRedPunc GGUF model.
  static PuncModel open(String modelPath, {String? libPath}) {
    final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
    final initFn = lib.lookupFunction<Pointer<Void> Function(Pointer<Utf8>),
        Pointer<Void> Function(Pointer<Utf8>)>('crispasr_punc_init');
    final pathPtr = modelPath.toNativeUtf8();
    final handle = initFn(pathPtr);
    calloc.free(pathPtr);
    if (handle == nullptr) {
      throw Exception('Failed to load punc model: $modelPath');
    }
    return PuncModel._(lib, handle);
  }

  /// Add punctuation to unpunctuated text.
  String process(String text) {
    if (_closed) throw StateError('PuncModel is closed');
    final processFn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>),
        Pointer<Utf8> Function(
            Pointer<Void>, Pointer<Utf8>)>('crispasr_punc_process');
    final freeFn = _lib.lookupFunction<Void Function(Pointer<Utf8>),
        void Function(Pointer<Utf8>)>('crispasr_punc_free_text');
    final textPtr = text.toNativeUtf8();
    final resultPtr = processFn(_handle, textPtr);
    calloc.free(textPtr);
    if (resultPtr == nullptr) return text;
    final result = resultPtr.toDartString();
    freeFn(resultPtr);
    return result;
  }

  void close() {
    if (_closed) return;
    _closed = true;
    final freeFn = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>('crispasr_punc_free');
    freeFn(_handle);
    _handle = nullptr;
  }
}

// =========================================================================
// Truecasing — standalone text post-processing (C-ABI 0.5.3+)
// =========================================================================

/// Standalone truecaser model. Restores letter casing on lowercased text.
/// Particularly useful for German (truecaser-de-lstm achieves 97.9% F1).
///
/// ```dart
/// final tc = TruecaseModel.open('truecaser-de-lstm.gguf');
/// final text = tc.process('hallo mein name ist max');
/// print(text); // "Hallo mein Name ist Max"
/// tc.close();
/// ```
class TruecaseModel {
  final DynamicLibrary _lib;
  Pointer<Void> _handle;
  bool _closed = false;

  TruecaseModel._(this._lib, this._handle);

  /// Load a truecaser GGUF model (statistical, BiLSTM, or CRF).
  static TruecaseModel open(String modelPath, {String? libPath}) {
    final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
    final initFn = lib.lookupFunction<Pointer<Void> Function(Pointer<Utf8>),
        Pointer<Void> Function(Pointer<Utf8>)>('crispasr_truecase_init');
    final pathPtr = modelPath.toNativeUtf8();
    final handle = initFn(pathPtr);
    calloc.free(pathPtr);
    if (handle == nullptr) {
      throw Exception('Failed to load truecase model: $modelPath');
    }
    return TruecaseModel._(lib, handle);
  }

  /// Apply truecasing to text.
  String process(String text) {
    if (_closed) throw StateError('TruecaseModel is closed');
    final processFn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>),
        Pointer<Utf8> Function(
            Pointer<Void>, Pointer<Utf8>)>('crispasr_truecase_process');
    final freeFn = _lib.lookupFunction<Void Function(Pointer<Utf8>),
        void Function(Pointer<Utf8>)>('crispasr_truecase_free_text');
    final textPtr = text.toNativeUtf8();
    final resultPtr = processFn(_handle, textPtr);
    calloc.free(textPtr);
    if (resultPtr == nullptr) return text;
    final result = resultPtr.toDartString();
    freeFn(resultPtr);
    return result;
  }

  void close() {
    if (_closed) return;
    _closed = true;
    final freeFn = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>('crispasr_truecase_free');
    freeFn(_handle);
    _handle = nullptr;
  }
}

// =========================================================================
// PCS — Punctuation + Capitalization + Sentence-boundary (C-ABI 0.5.3+)
// =========================================================================

/// Standalone PCS model. Applies punctuation, truecasing, and sentence
/// boundary detection in a single pass. Supports 47 languages.
///
/// ```dart
/// final pcs = PcsModel.open('pcs-47-q8_0.gguf');
/// final text = pcs.process('hello how are you doing today');
/// print(text); // "Hello, how are you doing today?"
/// pcs.close();
/// ```
class PcsModel {
  final DynamicLibrary _lib;
  Pointer<Void> _handle;
  bool _closed = false;

  PcsModel._(this._lib, this._handle);

  /// Load a PCS GGUF model.
  static PcsModel open(String modelPath, {String? libPath}) {
    final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
    final initFn = lib.lookupFunction<Pointer<Void> Function(Pointer<Utf8>),
        Pointer<Void> Function(Pointer<Utf8>)>('crispasr_pcs_init');
    final pathPtr = modelPath.toNativeUtf8();
    final handle = initFn(pathPtr);
    calloc.free(pathPtr);
    if (handle == nullptr) {
      throw Exception('Failed to load PCS model: $modelPath');
    }
    return PcsModel._(lib, handle);
  }

  /// Apply punctuation, truecasing, and sentence boundaries to text.
  String process(String text) {
    if (_closed) throw StateError('PcsModel is closed');
    final processFn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>),
        Pointer<Utf8> Function(
            Pointer<Void>, Pointer<Utf8>)>('crispasr_pcs_process');
    final freeFn = _lib.lookupFunction<Void Function(Pointer<Utf8>),
        void Function(Pointer<Utf8>)>('crispasr_pcs_free_text');
    final textPtr = text.toNativeUtf8();
    final resultPtr = processFn(_handle, textPtr);
    calloc.free(textPtr);
    if (resultPtr == nullptr) return text;
    final result = resultPtr.toDartString();
    freeFn(resultPtr);
    return result;
  }

  void close() {
    if (_closed) return;
    _closed = true;
    final freeFn = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>('crispasr_pcs_free');
    freeFn(_handle);
    _handle = nullptr;
  }
}

// =========================================================================
// TitaNet speaker verification
// =========================================================================

/// TitaNet-Large speaker embedding extractor (192-d, L2-normalized).
class CrispasrTitaNet {
  late final DynamicLibrary _lib;
  Pointer<Void> _handle = nullptr;

  CrispasrTitaNet(DynamicLibrary lib, String modelPath, {int nThreads = 4})
      : _lib = lib {
    final initFn = lib.lookupFunction<
        Pointer<Void> Function(Pointer<Utf8>, Int32),
        Pointer<Void> Function(Pointer<Utf8>, int)>('crispasr_titanet_init');
    final mp = modelPath.toNativeUtf8();
    _handle = initFn(mp, nThreads);
    malloc.free(mp);
    if (_handle == nullptr) {
      throw Exception('Failed to load TitaNet model: $modelPath');
    }
  }

  /// Extract 192-d speaker embedding from 16 kHz mono float32 PCM.
  Float32List embed(Float32List pcm16k) {
    if (_handle == nullptr) throw StateError('TitaNet context is closed');
    if (pcm16k.isEmpty) throw ArgumentError('Nonempty PCM required');
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Float>, Int32, Pointer<Float>),
        int Function(Pointer<Void>, Pointer<Float>, int,
            Pointer<Float>)>('crispasr_titanet_embed');
    final pcmPtr = malloc<Float>(pcm16k.length);
    try {
      pcmPtr.asTypedList(pcm16k.length).setAll(0, pcm16k);
      final output = malloc<Float>(192);
      try {
        final dim = fn(_handle, pcmPtr, pcm16k.length, output);
        if (dim != 192) {
          throw StateError('TitaNet must return 192 floats (got $dim)');
        }
        return Float32List.fromList(output.asTypedList(192));
      } finally {
        malloc.free(output);
      }
    } finally {
      malloc.free(pcmPtr);
    }
  }

  /// Dot product for embeddings normalized to unit L2 length by TitaNet.
  static double cosineSim(DynamicLibrary lib, Float32List a, Float32List b) {
    if (a.length != b.length) {
      throw ArgumentError('Embedding dimensions must match');
    }
    if (a.isEmpty) return 0;
    final fn = lib.lookupFunction<
        Float Function(Pointer<Float>, Pointer<Float>, Int32),
        double Function(Pointer<Float>, Pointer<Float>,
            int)>('crispasr_titanet_cosine_sim');
    final ap = malloc<Float>(a.length);
    try {
      ap.asTypedList(a.length).setAll(0, a);
      final bp = malloc<Float>(b.length);
      try {
        bp.asTypedList(b.length).setAll(0, b);
        return fn(ap, bp, a.length);
      } finally {
        malloc.free(bp);
      }
    } finally {
      malloc.free(ap);
    }
  }

  void close() {
    if (_handle == nullptr) return;
    final freeFn = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>('crispasr_titanet_free');
    freeFn(_handle);
    _handle = nullptr;
  }
}

/// File-based speaker profile database (closed-roster, consent-gated —
/// issue #266). Matching is a claimed-participant confirmation, never an
/// open 1:N search: [expectedNames] is the comma-separated list of
/// enrolled participants you assert are present (e.g. "Alice,Bob"), and
/// [consentAttested] affirms a lawful basis + explicit consent from every
/// enrolled person (GDPR Art. 9). Construction throws without consent.
class CrispasrSpeakerDB {
  late final DynamicLibrary _lib;
  Pointer<Void> _handle = nullptr;
  final String dirPath;

  CrispasrSpeakerDB(DynamicLibrary lib, this.dirPath,
      {required String expectedNames, required bool consentAttested})
      : _lib = lib {
    if (!consentAttested) {
      throw StateError('Speaker DB requires an explicit consent attestation');
    }
    if (expectedNames.trim().isEmpty) {
      throw ArgumentError('Participant roster required');
    }
    final arena = Arena();
    try {
      final fn = _lib.lookupFunction<
          Pointer<Void> Function(Pointer<Utf8>, Pointer<Utf8>, Int32),
          Pointer<Void> Function(
              Pointer<Utf8>, Pointer<Utf8>, int)>('crispasr_speaker_db_open');
      _handle = fn(dirPath.toNativeUtf8(allocator: arena),
          expectedNames.toNativeUtf8(allocator: arena), 1);
      if (_handle == nullptr) throw StateError('speaker_db_open failed');
    } finally {
      arena.releaseAll();
    }
  }
  void _checkOpen() {
    if (_handle == nullptr) throw StateError('Speaker DB is closed');
  }

  int get count {
    _checkOpen();
    return _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_speaker_db_count')(_handle);
  }

  /// A negative native score always means no match.
  (String?, double) match(Float32List embedding, {double threshold = 0.7}) {
    _checkOpen();
    if (embedding.isEmpty || !threshold.isFinite) {
      throw ArgumentError('Nonempty embedding and finite threshold required');
    }
    final arena = Arena();
    try {
      final pcm = arena<Float>(embedding.length)
        ..asTypedList(embedding.length).setAll(0, embedding);
      final name = arena<Uint8>(256).cast<Utf8>();
      final fn = _lib.lookupFunction<
          Float Function(Pointer<Void>, Pointer<Float>, Int32, Float,
              Pointer<Utf8>, Int32),
          double Function(Pointer<Void>, Pointer<Float>, int, double,
              Pointer<Utf8>, int)>('crispasr_speaker_db_match');
      final score = fn(_handle, pcm, embedding.length, threshold, name, 256);
      return (
        score >= 0 && score >= threshold ? name.toDartString() : null,
        score
      );
    } finally {
      arena.releaseAll();
    }
  }

  /// Writes a consent-attested profile. Older libraries need a reopen to refresh the roster.
  bool enroll(String name, Float32List embedding) {
    _checkOpen();
    if (embedding.isEmpty) throw ArgumentError('Nonempty embedding required');
    final arena = Arena();
    try {
      final pcm = arena<Float>(embedding.length)
        ..asTypedList(embedding.length).setAll(0, embedding);
      final np = name.toNativeUtf8(allocator: arena);
      if (_lib.providesSymbol('crispasr_speaker_db_enroll_into')) {
        final fn = _lib.lookupFunction<
            Int32 Function(
                Pointer<Void>, Pointer<Utf8>, Pointer<Float>, Int32, Int32),
            int Function(Pointer<Void>, Pointer<Utf8>, Pointer<Float>, int,
                int)>('crispasr_speaker_db_enroll_into');
        final rc = fn(_handle, np, pcm, embedding.length, 1);
        return rc == 0 || rc == 3;
      }
      final fn = _lib.lookupFunction<
          Int32 Function(
              Pointer<Utf8>, Pointer<Utf8>, Pointer<Float>, Int32, Int32),
          int Function(Pointer<Utf8>, Pointer<Utf8>, Pointer<Float>, int,
              int)>('crispasr_speaker_db_enroll2');
      return fn(dirPath.toNativeUtf8(allocator: arena), np, pcm,
              embedding.length, 1) ==
          0;
    } finally {
      arena.releaseAll();
    }
  }

  void close() {
    if (_handle != nullptr) {
      _lib.lookupFunction<Void Function(Pointer<Void>),
          void Function(Pointer<Void>)>('crispasr_speaker_db_free')(_handle);
      _handle = nullptr;
    }
  }
}

// =====================================================================
// Diarization pipeline primitives (issue #107 P6).
// Pluggable speaker embedder + agglomerative cosine clustering +
// pyannote-seg cache — the same building blocks the CLI's
// --diarize-embedder path uses.
// =====================================================================

int _speakerInt32(int value, String name) {
  if (value < -0x80000000 || value > 0x7fffffff) {
    throw ArgumentError.value(value, name, 'Must fit a signed 32-bit integer');
  }
  return value;
}

String _speakerText(String value, String name) {
  if (value.contains('\u0000')) {
    throw ArgumentError.value(value, name, 'Must not contain NUL');
  }
  return value;
}

int _speakerCs(double value, String name) {
  final scaled = value * 100;
  if (!scaled.isFinite ||
      scaled < -9223372036854775808.0 ||
      scaled >= 9223372036854775808.0) {
    throw ArgumentError.value(
        value, name, 'Must be finite centiseconds within int64');
  }
  return scaled.round();
}

/// Pluggable speaker-embedding model. Dispatch:
///   - `auto` / `titanet`           -> TitaNet-Large (192-d)
///   - `indextts` / `indextts-bigvgan` / `ecapa`
///                                  -> IndexTTS-BigVGAN ECAPA-TDNN (512-d)
///   - any `.gguf` path             -> TitaNet (default; IndexTTS if the
///                                     path contains "indextts")
class CrispasrSpeakerEmbedder {
  final DynamicLibrary _lib;
  Pointer<Void> _handle = nullptr;

  CrispasrSpeakerEmbedder(DynamicLibrary lib, String modelSpec,
      {int nThreads = 4, String cacheDir = ''})
      : _lib = lib {
    _speakerText(modelSpec, 'modelSpec');
    _speakerText(cacheDir, 'cacheDir');
    _speakerInt32(nThreads, 'nThreads');
    final makeFn = lib.lookupFunction<
        Pointer<Void> Function(Pointer<Utf8>, Int32, Pointer<Utf8>),
        Pointer<Void> Function(Pointer<Utf8>, int,
            Pointer<Utf8>)>('crispasr_speaker_embedder_make_abi');
    _handle = using((arena) => makeFn(modelSpec.toNativeUtf8(allocator: arena),
        nThreads, cacheDir.toNativeUtf8(allocator: arena)));
    if (_handle == nullptr) {
      throw Exception('Failed to build speaker embedder: $modelSpec');
    }
  }

  Pointer<Void> get _checked {
    if (_handle == nullptr) {
      throw StateError('Speaker embedder is closed');
    }
    return _handle;
  }

  int get dim {
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_speaker_embedder_dim_abi');
    return fn(_checked);
  }

  String get name {
    final fn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>),
        Pointer<Utf8> Function(
            Pointer<Void>)>('crispasr_speaker_embedder_name_abi');
    final p = fn(_checked);
    return p == nullptr ? '' : p.toDartString();
  }

  /// Extract an owned embedding from mono 16 kHz float32 PCM.
  Float32List? embed(Float32List pcm16k) {
    final handle = _checked;
    _speakerInt32(pcm16k.length, 'PCM length');
    final d = dim;
    if (d <= 0 || pcm16k.isEmpty) return null;
    final fn = _lib.lookupFunction<
        Int32 Function(Pointer<Void>, Pointer<Float>, Int32, Pointer<Float>),
        int Function(Pointer<Void>, Pointer<Float>, int,
            Pointer<Float>)>('crispasr_speaker_embedder_embed_abi');
    return using((arena) {
      final pcm = arena<Float>(pcm16k.length);
      pcm.asTypedList(pcm16k.length).setAll(0, pcm16k);
      final out = arena<Float>(d);
      final rc = fn(handle, pcm, pcm16k.length, out);
      return rc == 1 ? Float32List.fromList(out.asTypedList(d)) : null;
    });
  }

  void close() {
    if (_handle == nullptr) return;
    final fn = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>('crispasr_speaker_embedder_free_abi');
    fn(_handle);
    _handle = nullptr;
  }
}

/// Agglomerative cosine clustering. Returns owned labels; zero clusters means
/// every input is unassigned (-1). Invalid shapes/results raise an exception.
List<int> crispasrAgglomerativeCluster(
    DynamicLibrary lib, Float32List embeddings,
    {required int n,
    required int dim,
    double mergeThreshold = 0.5,
    int maxSpeakers = 32}) {
  _speakerInt32(n, 'n');
  _speakerInt32(dim, 'dim');
  _speakerInt32(maxSpeakers, 'maxSpeakers');
  if (n < 0 ||
      dim <= 0 ||
      n > 0x7fffffff ~/ dim ||
      embeddings.length ~/ dim < n ||
      !mergeThreshold.isFinite ||
      mergeThreshold.abs() > 3.4028234663852886e38) {
    throw ArgumentError('Invalid clustering shape or threshold');
  }
  if (n == 0) return [];
  final fn = lib.lookupFunction<
      Int32 Function(
          Pointer<Float>, Int32, Int32, Float, Int32, Pointer<Int32>),
      int Function(Pointer<Float>, int, int, double, int,
          Pointer<Int32>)>('crispasr_speaker_cluster_abi');
  return using((arena) {
    final values = n * dim;
    final input = arena<Float>(values);
    input.asTypedList(values).setRange(0, values, embeddings);
    final output = arena<Int32>(n);
    final count = fn(input, n, dim, mergeThreshold, maxSpeakers, output);
    if (count < 0 || count > n) {
      throw Exception('Invalid native speaker cluster count: $count');
    }
    final labels = List<int>.from(output.asTypedList(n));
    if (labels.any(
        (label) => count == 0 ? label != -1 : label < 0 || label >= count)) {
      throw Exception('Invalid native speaker cluster labels');
    }
    return labels;
  });
}

/// Pre-computed pyannote-seg posteriors over a mono 16 kHz audio buffer.
class CrispasrPyannoteCache {
  final DynamicLibrary _lib;
  Pointer<Void> _handle = nullptr;

  CrispasrPyannoteCache(
      DynamicLibrary lib, Float32List pcm16k, String modelPath,
      {int nThreads = 4})
      : _lib = lib {
    _speakerText(modelPath, 'modelPath');
    _speakerInt32(nThreads, 'nThreads');
    _speakerInt32(pcm16k.length, 'PCM length');
    if (pcm16k.isEmpty) throw ArgumentError('PCM must not be empty');
    final fn = lib.lookupFunction<
        Pointer<Void> Function(Pointer<Float>, Int32, Pointer<Utf8>, Int32),
        Pointer<Void> Function(Pointer<Float>, int, Pointer<Utf8>,
            int)>('crispasr_pyannote_cache_compute_abi');
    _handle = using((arena) {
      final pcm = arena<Float>(pcm16k.length);
      pcm.asTypedList(pcm16k.length).setAll(0, pcm16k);
      return fn(pcm, pcm16k.length, modelPath.toNativeUtf8(allocator: arena),
          nThreads);
    });
    if (_handle == nullptr) {
      throw Exception('Failed to compute pyannote cache from $modelPath');
    }
  }

  Pointer<Void> get _checked {
    if (_handle == nullptr) throw StateError('Pyannote cache is closed');
    return _handle;
  }

  /// Score segments; native failure leaves the caller's segments unchanged.
  void apply(List<DiarizeSegment> segs, {double sliceT0 = 0.0}) {
    _checked;
    final offset = _speakerCs(sliceT0, 'sliceT0');
    _speakerInt32(segs.length, 'Segment count');
    if (segs.isEmpty) return;
    final input = List<DiarizeSegment>.of(segs);
    using((arena) {
      final ptr = arena<Uint8>(input.length * 24);
      final bytes = ptr.asTypedList(input.length * 24).buffer.asByteData();
      for (var i = 0; i < input.length; i++) {
        final start = _speakerCs(input[i].t0, 't0');
        final end = _speakerCs(input[i].t1, 't1');
        if (start < 0 || end < start) {
          throw ArgumentError('Invalid segment bounds');
        }
        bytes.setInt64(i * 24, start, Endian.host);
        bytes.setInt64(i * 24 + 8, end, Endian.host);
        bytes.setInt32(i * 24 + 16, _speakerInt32(input[i].speaker, 'speaker'),
            Endian.host);
        bytes.setInt32(i * 24 + 20, 0, Endian.host);
      }
      final fn = _lib.lookupFunction<
          Int32 Function(Pointer<Void>, Int64, Pointer<Uint8>, Int32),
          int Function(Pointer<Void>, int, Pointer<Uint8>,
              int)>('crispasr_pyannote_cache_apply_abi');
      final rc = fn(_checked, offset, ptr, input.length);
      if (rc != 0) {
        throw Exception('crispasr_pyannote_cache_apply_abi returned $rc');
      }
      final updated = List<DiarizeSegment>.generate(
          input.length,
          (i) => DiarizeSegment(
              t0: input[i].t0,
              t1: input[i].t1,
              speaker: bytes.getInt32(i * 24 + 16, Endian.host)));
      for (var i = 0; i < updated.length; i++) {
        segs[i] = updated[i];
      }
    });
  }

  void close() {
    if (_handle == nullptr) return;
    final fn = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>('crispasr_pyannote_cache_free_abi');
    fn(_handle);
    _handle = nullptr;
  }
}

// =====================================================================
// Direct Parakeet API (bypasses unified session)
// =====================================================================

/// Parakeet ASR result with word- and token-level timestamps.
class ParakeetResult {
  final DynamicLibrary _lib;
  Pointer<Void> _handle;

  ParakeetResult._(this._lib, this._handle);

  Pointer<Void> get _checked {
    if (_handle == nullptr) throw StateError("Parakeet result freed");
    return _handle;
  }

  String get text {
    final fn = _lib.lookupFunction<Pointer<Utf8> Function(Pointer<Void>),
        Pointer<Utf8> Function(Pointer<Void>)>('crispasr_parakeet_result_text');
    final p = fn(_checked);
    return p == nullptr ? '' : _decodeCString(p, allowMalformed: true);
  }

  int get nWords {
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_parakeet_result_n_words');
    return fn(_checked);
  }

  String wordText(int i) {
    final fn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Int32),
        Pointer<Utf8> Function(
            Pointer<Void>, int)>('crispasr_parakeet_result_word_text');
    final p = fn(_checked, i);
    return p == nullptr ? '' : _decodeCString(p, allowMalformed: true);
  }

  int wordT0(int i) {
    final fn = _lib.lookupFunction<Int64 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_parakeet_result_word_t0');
    return fn(_checked, i);
  }

  int wordT1(int i) {
    final fn = _lib.lookupFunction<Int64 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_parakeet_result_word_t1');
    return fn(_checked, i);
  }

  int get nTokens {
    final fn = _lib.lookupFunction<Int32 Function(Pointer<Void>),
        int Function(Pointer<Void>)>('crispasr_parakeet_result_n_tokens');
    return fn(_checked);
  }

  String tokenText(int i) {
    final fn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Int32),
        Pointer<Utf8> Function(
            Pointer<Void>, int)>('crispasr_parakeet_result_token_text');
    final p = fn(_checked, i);
    return p == nullptr ? '' : _decodeCString(p, allowMalformed: true);
  }

  Uint8List tokenBytes(int i) {
    final fn = _lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Void>, Int32),
        Pointer<Utf8> Function(
            Pointer<Void>, int)>('crispasr_parakeet_result_token_text');
    return _copyCStringBytes(fn(_checked, i));
  }

  int tokenT0(int i) {
    final fn = _lib.lookupFunction<Int64 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_parakeet_result_token_t0');
    return fn(_checked, i);
  }

  int tokenT1(int i) {
    final fn = _lib.lookupFunction<Int64 Function(Pointer<Void>, Int32),
        int Function(Pointer<Void>, int)>('crispasr_parakeet_result_token_t1');
    return fn(_checked, i);
  }

  double tokenP(int i) {
    final fn = _lib.lookupFunction<
        Float Function(Pointer<Void>, Int32),
        double Function(
            Pointer<Void>, int)>('crispasr_parakeet_result_token_p');
    return fn(_checked, i);
  }

  void free() {
    if (_handle == nullptr) return;
    final fn = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>('crispasr_parakeet_result_free');
    fn(_checked);
    _handle = nullptr;
  }
}

/// Direct Parakeet ASR context. For most use cases prefer [CrispasrSession]
/// which auto-dispatches to Parakeet when the GGUF metadata indicates it.
class CrispasrParakeet {
  late final DynamicLibrary _lib;
  Pointer<Void> _handle = nullptr;

  CrispasrParakeet(DynamicLibrary lib, String modelPath,
      {int nThreads = 4, bool useFlash = true})
      : _lib = lib {
    final initFn = lib.lookupFunction<
        Pointer<Void> Function(Pointer<Utf8>, Int32, Int32),
        Pointer<Void> Function(
            Pointer<Utf8>, int, int)>('crispasr_parakeet_init');
    final mp = modelPath.toNativeUtf8();
    _handle = initFn(mp, nThreads, useFlash ? 1 : 0);
    malloc.free(mp);
    if (_handle == nullptr) {
      throw Exception('Failed to load Parakeet model: $modelPath');
    }
  }

  /// Transcribe mono 16 kHz float32 PCM. The returned [ParakeetResult]
  /// must be freed by the caller via [ParakeetResult.free].
  ParakeetResult transcribe(Float32List pcm16k,
      {String? language, int offsetCs = 0}) {
    if (_handle == nullptr) throw StateError('Parakeet context is closed');
    if (pcm16k.isEmpty) throw ArgumentError('Nonempty PCM required');
    if (language != null && language.isNotEmpty && language != 'en') {
      throw ArgumentError(
          'Legacy Parakeet has no language parameter; use a unified Session');
    }
    final pcmPtr = malloc<Float>(pcm16k.length);
    try {
      pcmPtr.asTypedList(pcm16k.length).setAll(0, pcm16k);
      final fn = _lib.lookupFunction<
          Pointer<Void> Function(Pointer<Void>, Pointer<Float>, Int32, Int64),
          Pointer<Void> Function(Pointer<Void>, Pointer<Float>, int,
              int)>('crispasr_parakeet_transcribe');
      final result = fn(_handle, pcmPtr, pcm16k.length, offsetCs);
      if (result == nullptr) throw StateError('Parakeet transcription failed');
      return ParakeetResult._(_lib, result);
    } finally {
      malloc.free(pcmPtr);
    }
  }

  void close() {
    if (_handle == nullptr) return;
    final fn = _lib.lookupFunction<Void Function(Pointer<Void>),
        void Function(Pointer<Void>)>('crispasr_parakeet_free');
    fn(_handle);
    _handle = nullptr;
  }
}

// =====================================================================
// Standalone helpers — full C-ABI parity
// =====================================================================

/// Detect the backend name from a GGUF file's metadata.
/// Returns the backend name (e.g. 'whisper', 'parakeet', 'canary') or
/// null if detection failed.
String? detectBackendFromGguf(String path, {String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_detect_backend_from_gguf')) return null;
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Pointer<Utf8>, Int32),
      int Function(Pointer<Utf8>, Pointer<Utf8>,
          int)>('crispasr_detect_backend_from_gguf');
  final pathPtr = path.toNativeUtf8();
  const cap = 128;
  final outBuf = calloc<Uint8>(cap);
  try {
    final rc = fn(pathPtr, outBuf.cast<Utf8>(), cap);
    // rc > 0 = detected (strlen of name); rc == 0 = valid GGUF but no backend
    // mapping; rc < 0 = error. The prior `rc != 0` returned null on every
    // successful detection. Treat both error and unmapped-arch as "no backend".
    if (rc <= 0) return null;
    final name = outBuf.cast<Utf8>().toDartString();
    return name.isEmpty ? null : name;
  } finally {
    calloc.free(pathPtr);
    calloc.free(outBuf);
  }
}

/// Chunk-boundary LCS dedup: returns the number of leading tokens
/// of [currTokens] to drop to remove overlap with [prevTailTokens].
int lcsDedup(DynamicLibrary lib, List<int> prevTailTokens, List<int> currTokens,
    {int minLcsLength = 1}) {
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Int32>, Int32, Pointer<Int32>, Int32, Int32),
      int Function(Pointer<Int32>, int, Pointer<Int32>, int,
          int)>('crispasr_lcs_dedup_prefix_count');
  final prevPtr = malloc<Int32>(prevTailTokens.length);
  for (var i = 0; i < prevTailTokens.length; i++) {
    prevPtr[i] = prevTailTokens[i];
  }
  final currPtr = malloc<Int32>(currTokens.length);
  for (var i = 0; i < currTokens.length; i++) {
    currPtr[i] = currTokens[i];
  }
  final result = fn(
      prevPtr, prevTailTokens.length, currPtr, currTokens.length, minLcsLength);
  malloc.free(prevPtr);
  malloc.free(currPtr);
  return result;
}

/// Whether [lang] is German (Kokoro phoneme selection).
bool kokoroLangIsGerman(String lang, {String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_kokoro_lang_is_german_abi')) return false;
  final fn = lib.lookupFunction<Bool Function(Pointer<Utf8>),
      bool Function(Pointer<Utf8>)>('crispasr_kokoro_lang_is_german_abi');
  final p = lang.toNativeUtf8();
  try {
    return fn(p);
  } finally {
    calloc.free(p);
  }
}

/// Whether [lang] has a native Kokoro voice (vs. cross-lingual fallback).
bool kokoroLangHasNativeVoice(String lang, {String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_kokoro_lang_has_native_voice_abi')) {
    return false;
  }
  final fn = lib.lookupFunction<
      Bool Function(Pointer<Utf8>),
      bool Function(
          Pointer<Utf8>)>('crispasr_kokoro_lang_has_native_voice_abi');
  final p = lang.toNativeUtf8();
  try {
    return fn(p);
  } finally {
    calloc.free(p);
  }
}

/// Resolve the appropriate Kokoro model path for [lang].
/// Returns the resolved path or null on failure.
String? kokoroResolveModelForLang(String modelPath, String lang,
    {String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_kokoro_resolve_model_for_lang_abi')) {
    return null;
  }
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>, Int32),
      int Function(Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>,
          int)>('crispasr_kokoro_resolve_model_for_lang_abi');
  final mp = modelPath.toNativeUtf8();
  final lp = lang.toNativeUtf8();
  const cap = 512;
  final outBuf = calloc<Uint8>(cap);
  try {
    final rc = fn(mp, lp, outBuf.cast<Utf8>(), cap);
    if (rc != 0) return null;
    return outBuf.cast<Utf8>().toDartString();
  } finally {
    calloc.free(mp);
    calloc.free(lp);
    calloc.free(outBuf);
  }
}

/// Resolve the Kokoro fallback voice for [lang].
/// Returns `(voicePath, voiceName)` or null on failure.
({String voicePath, String voiceName})? kokoroResolveFallbackVoice(
    String modelPath, String lang,
    {String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_kokoro_resolve_fallback_voice_abi')) {
    return null;
  }
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>, Int32,
          Pointer<Utf8>, Int32),
      int Function(Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>, int,
          Pointer<Utf8>, int)>('crispasr_kokoro_resolve_fallback_voice_abi');
  final mp = modelPath.toNativeUtf8();
  final lp = lang.toNativeUtf8();
  const cap = 512;
  final pathBuf = calloc<Uint8>(cap);
  final nameBuf = calloc<Uint8>(cap);
  try {
    final rc = fn(mp, lp, pathBuf.cast<Utf8>(), cap, nameBuf.cast<Utf8>(), cap);
    if (rc != 0) return null;
    return (
      voicePath: pathBuf.cast<Utf8>().toDartString(),
      voiceName: nameBuf.cast<Utf8>().toDartString(),
    );
  } finally {
    calloc.free(mp);
    calloc.free(lp);
    calloc.free(pathBuf);
    calloc.free(nameBuf);
  }
}

// =========================================================================
// Audio watermark — CrispASR native spread-spectrum + optional AudioSeal
// =========================================================================

/// Native audio watermarking via CrispASR's `crispasr_watermark_*` C API.
///
/// Provides two tiers:
///   1. **Built-in spread-spectrum** (always available when the symbols are
///      exported): frequency-domain pattern that survives re-encoding and
///      moderate compression.
///   2. **AudioSeal neural** (optional): Meta's SEANet-based watermark,
///      activated by calling [loadModel] with an AudioSeal GGUF.
///
/// When an AudioSeal model is loaded, [embed] and [detect] dispatch to it
/// automatically; otherwise they use the spread-spectrum fallback.
///
/// All operations work on float32 mono PCM. AudioSeal expects 16 kHz;
/// spread-spectrum works at any sample rate.
class CrispasrWatermark {
  CrispasrWatermark._();

  /// Check whether the loaded dylib exports the watermark symbols.
  /// Returns false on older CrispASR builds that predate the watermark API.
  static bool isAvailable({DynamicLibrary? lib}) {
    lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
    return lib.providesSymbol('crispasr_watermark_embed') &&
        lib.providesSymbol('crispasr_watermark_detect');
  }

  /// Load an AudioSeal GGUF model for neural watermarking. Call once at
  /// startup. Returns true on success. On failure the API falls back to
  /// the built-in spread-spectrum watermark.
  static bool loadModel(String ggufPath, {DynamicLibrary? lib}) {
    lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
    if (!lib.providesSymbol('crispasr_watermark_load_model')) return false;
    final fn = lib.lookupFunction<Int32 Function(Pointer<Utf8>),
        int Function(Pointer<Utf8>)>('crispasr_watermark_load_model');
    final p = ggufPath.toNativeUtf8();
    final rc = fn(p);
    malloc.free(p);
    return rc == 0;
  }

  /// Embed a watermark into float32 mono PCM (in-place).
  ///
  /// [alpha] controls spread-spectrum strength; ignored when AudioSeal is
  /// loaded. The default (`<= 0`) selects the band-limited strength that makes
  /// the mark reliably *detectable* — the property EU AI Act Art. 50(2)
  /// requires, and the reason this is the call `synthesizeRaw` callers use to
  /// discharge marking themselves.
  ///
  /// This defaulted to `0.005`, which the C ABI documents as too faint to
  /// reliably detect on real speech. An explicit positive alpha is used
  /// verbatim and bypasses the robust default; only pass one to A/B strength.
  ///
  /// Returns a new [Float32List] with the watermark applied.
  static Float32List embed(Float32List pcm,
      {double alpha = -1.0, DynamicLibrary? lib}) {
    lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
    final fn = lib.lookupFunction<Void Function(Pointer<Float>, Int32, Float),
        void Function(Pointer<Float>, int, double)>('crispasr_watermark_embed');
    final ptr = malloc<Float>(pcm.length);
    ptr.asTypedList(pcm.length).setAll(0, pcm);
    fn(ptr, pcm.length, alpha);
    final result = Float32List.fromList(ptr.asTypedList(pcm.length));
    malloc.free(ptr);
    return result;
  }

  /// Detect watermark presence in float32 mono PCM.
  ///
  /// Returns a confidence score in [0, 1]:
  ///   - > 0.65 — watermark present (AI-generated)
  ///   - < 0.40 — no watermark detected
  static double detect(Float32List pcm, {DynamicLibrary? lib}) {
    lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
    final fn = lib.lookupFunction<Float Function(Pointer<Float>, Int32),
        double Function(Pointer<Float>, int)>('crispasr_watermark_detect');
    final ptr = malloc<Float>(pcm.length);
    ptr.asTypedList(pcm.length).setAll(0, pcm);
    final score = fn(ptr, pcm.length);
    malloc.free(ptr);
    return score;
  }
}

// ---------------------------------------------------------------------------
// C2PA (Content Credentials) signing — EU AI Act Art. 50
// ---------------------------------------------------------------------------

/// Cryptographic C2PA signing for AI-generated audio.
///
/// Wraps the native `crispasr_c2pa_sign()` / `crispasr_pcm_to_wav()` C-ABI.
/// The native layer uses ES256 (P-256 ECDSA) via the vendored c2pa-audio
/// submodule — no external dependencies. When [certPath] and [keyPath] are
/// omitted, a bundled self-signed certificate is used (CN = "CrispASR
/// (AI-generated, self-signed)"). The self-signed cert is sufficient for
/// machine-readable AI marking per EU AI Act Art. 50.
class CrispasrC2pa {
  CrispasrC2pa._();

  /// Check whether the loaded dylib exports the C2PA signing symbols.
  static bool isAvailable({DynamicLibrary? lib}) {
    lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
    return lib.providesSymbol('crispasr_c2pa_sign') &&
        lib.providesSymbol('crispasr_c2pa_free');
  }

  /// Sign an in-memory audio container (WAV, MP3, or M4A bytes) with a
  /// C2PA manifest. Returns signed bytes, or `null` if signing fails or
  /// the format is unsupported.
  ///
  /// [format] is a MIME type: `"audio/wav"`, `"audio/mpeg"`, `"audio/mp4"`.
  /// [certPath] / [keyPath] are optional PEM file paths; when null the
  /// bundled self-signed default cert is used.
  static Uint8List? sign(
    Uint8List data, {
    required String format,
    String? certPath,
    String? keyPath,
    DynamicLibrary? lib,
  }) {
    if ((certPath == null) != (keyPath == null)) {
      throw ArgumentError('certificate and key must be paired');
    }
    lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
    if (!lib.providesSymbol('crispasr_c2pa_sign')) return null;

    final signFn = lib.lookupFunction<
        Pointer<Uint8> Function(Pointer<Uint8>, UintPtr, Pointer<Utf8>,
            Pointer<Utf8>, Pointer<Utf8>, Pointer<UintPtr>),
        Pointer<Uint8> Function(
            Pointer<Uint8>,
            int,
            Pointer<Utf8>,
            Pointer<Utf8>,
            Pointer<Utf8>,
            Pointer<UintPtr>)>('crispasr_c2pa_sign');

    final freeFn = lib.lookupFunction<Void Function(Pointer<Uint8>),
        void Function(Pointer<Uint8>)>('crispasr_c2pa_free');

    final dataPtr = malloc<Uint8>(data.length);
    dataPtr.asTypedList(data.length).setAll(0, data);

    final fmtPtr = format.toNativeUtf8();
    final certPtr = certPath != null ? certPath.toNativeUtf8() : nullptr;
    final keyPtr = keyPath != null ? keyPath.toNativeUtf8() : nullptr;
    final outLenPtr = malloc<UintPtr>();

    final result = signFn(
      dataPtr,
      data.length,
      fmtPtr.cast(),
      certPtr.cast(),
      keyPtr.cast(),
      outLenPtr,
    );

    malloc.free(dataPtr);
    malloc.free(fmtPtr);
    if (certPtr != nullptr) malloc.free(certPtr);
    if (keyPtr != nullptr) malloc.free(keyPtr);

    if (result == nullptr) {
      malloc.free(outLenPtr);
      return null;
    }

    final outLen = outLenPtr.value;
    malloc.free(outLenPtr);

    try {
      return Uint8List.fromList(result.asTypedList(outLen));
    } finally {
      freeFn(result);
    }
  }

  /// Convert float32 mono PCM to a WAV file with AI-provenance LIST/INFO
  /// metadata. The returned WAV can be fed to [sign] for full C2PA signing.
  static Uint8List? pcmToWav(
    Float32List pcm, {
    int sampleRate = 24000,
    DynamicLibrary? lib,
  }) {
    lib ??= DynamicLibrary.open(CrispASR.defaultLibName());
    if (!lib.providesSymbol('crispasr_pcm_to_wav')) return null;

    final fn = lib.lookupFunction<
        Pointer<Uint8> Function(Pointer<Float>, Int32, Int32, Pointer<UintPtr>),
        Pointer<Uint8> Function(
            Pointer<Float>, int, int, Pointer<UintPtr>)>('crispasr_pcm_to_wav');

    final freeFn = lib.lookupFunction<Void Function(Pointer<Uint8>),
        void Function(Pointer<Uint8>)>('crispasr_c2pa_free');

    final pcmPtr = malloc<Float>(pcm.length);
    pcmPtr.asTypedList(pcm.length).setAll(0, pcm);
    final outLenPtr = malloc<UintPtr>();

    final result = fn(pcmPtr, pcm.length, sampleRate, outLenPtr);

    malloc.free(pcmPtr);

    if (result == nullptr) {
      malloc.free(outLenPtr);
      return null;
    }

    final outLen = outLenPtr.value;
    malloc.free(outLenPtr);

    try {
      return Uint8List.fromList(result.asTypedList(outLen));
    } finally {
      freeFn(result);
    }
  }
}

// ---------------------------------------------------------------------------
// C1: Transcription progress polling
// ---------------------------------------------------------------------------

/// Poll the global transcription progress (0–100). Returns -1 when no
/// transcription is active. The C layer updates this via an atomic int —
/// fed by the whisper progress callback and, since issue #208, by the
/// Parakeet chunked long-form windows ([CrispasrSession.transcribeChunked]) —
/// so no function pointers are needed on the Dart side.
int getTranscriptionProgress({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_get_progress')) return -1;
  final fn = lib.lookupFunction<Int32 Function(), int Function()>(
      'crispasr_get_progress');
  return fn();
}

/// Reset the progress counter to -1 (idle). Call before starting a new
/// transcription to clear stale values from the previous run.
void resetTranscriptionProgress({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_reset_progress')) return;
  final fn = lib.lookupFunction<Void Function(), void Function()>(
      'crispasr_reset_progress');
  fn();
}

// ---------------------------------------------------------------------------
// Streamed-segment polling (per-segment streaming callback, Dart side)
// ---------------------------------------------------------------------------

/// Number of new segments available for polling. Returns 0 when the C
/// symbol is absent (pre-streaming builds) or the buffer is empty.
int getStreamedSegmentCount({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_get_streamed_segment_count')) return 0;
  final fn = lib.lookupFunction<Int32 Function(), int Function()>(
      'crispasr_get_streamed_segment_count');
  return fn();
}

/// Drain all buffered streamed segments. Returns an empty list when the C
/// symbol is absent or no segments have been committed since the last drain.
/// The returned result is freed automatically after reading.
List<SessionSegment> drainStreamedSegments({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_drain_streamed_segments')) return const [];
  final drain =
      lib.lookupFunction<Pointer<Void> Function(), Pointer<Void> Function()>(
          'crispasr_drain_streamed_segments');
  final res = drain();
  if (res == nullptr) return const [];

  final free = lib.lookupFunction<Void Function(Pointer<Void>),
      void Function(Pointer<Void>)>('crispasr_session_result_free');
  try {
    return CrispasrSession._readSegments(lib, res);
  } finally {
    free(res);
  }
}

/// Reset the streamed-segment buffer. Call before starting a new
/// transcription to discard stale segments from the previous run.
void resetStreamedSegments({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_reset_streamed_segments')) return;
  final fn = lib.lookupFunction<Void Function(), void Function()>(
      'crispasr_reset_streamed_segments');
  fn();
}

// ---------------------------------------------------------------------------
// Streamed-token polling (per-token streaming callback, Dart side)
// ---------------------------------------------------------------------------

/// Number of new tokens available for polling.
int getStreamedTokenCount({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_get_streamed_token_count')) return 0;
  final fn = lib.lookupFunction<Int32 Function(), int Function()>(
      'crispasr_get_streamed_token_count');
  return fn();
}

/// Drain all buffered streamed tokens. Returns a list of token strings.
List<String> drainStreamedTokens({String? libPath}) =>
    drainStreamedTokenBytes(libPath: libPath)
        .map((bytes) => utf8.decode(bytes, allowMalformed: true))
        .toList();

/// Drain lossless UTF-8 token pieces. Concatenate before decoding split characters.
List<Uint8List> drainStreamedTokenBytes({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_drain_streamed_tokens')) return const [];
  final countPtr = calloc<Int32>();
  try {
    final fn = lib.lookupFunction<
        Pointer<Utf8> Function(Pointer<Int32>),
        Pointer<Utf8> Function(
            Pointer<Int32>)>('crispasr_drain_streamed_tokens');
    final ptr = fn(countPtr);
    if (ptr == nullptr || countPtr.value <= 0) return const [];
    final out = <Uint8List>[];
    var offset = 0;
    for (var i = 0; i < countPtr.value; ++i) {
      final bytes =
          _copyCStringBytes((ptr.cast<Uint8>() + offset).cast<Utf8>());
      out.add(bytes);
      offset += bytes.length + 1;
    }
    return out;
  } finally {
    calloc.free(countPtr);
  }
}

/// Reset the streamed token buffer.
void resetStreamedTokens({String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_reset_streamed_tokens')) return;
  final fn = lib.lookupFunction<Void Function(), void Function()>(
      'crispasr_reset_streamed_tokens');
  fn();
}

// ---------------------------------------------------------------------------
// C2: Stereo audio decode
// ---------------------------------------------------------------------------

/// Result of [decodeAudioFileStereo].
class DecodedAudioStereo {
  /// Left channel (or the only channel for mono files).
  final Float32List left;

  /// Right channel. Identical to [left] for mono source files.
  final Float32List right;

  /// Sample rate (always 16000 for CrispASR).
  final int sampleRate;

  /// Actual channel count in the source file (1 or 2).
  final int sourceChannels;

  const DecodedAudioStereo({
    required this.left,
    required this.right,
    required this.sampleRate,
    required this.sourceChannels,
  });

  /// True when the source file was stereo.
  bool get isStereo => sourceChannels >= 2;
}

/// Decode an audio file preserving stereo channels. Falls back to
/// [decodeAudioFile] (mono) when the C symbol isn't available.
DecodedAudioStereo decodeAudioFileStereo(String path, {String? libPath}) {
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_audio_load_stereo')) {
    // Fallback: decode mono and duplicate to both channels.
    final mono = decodeAudioFile(path, libPath: libPath);
    return DecodedAudioStereo(
      left: mono.samples,
      right: mono.samples,
      sampleRate: mono.sampleRate,
      sourceChannels: 1,
    );
  }

  final load = lib.lookupFunction<
      Int32 Function(
          Pointer<Utf8>,
          Pointer<Pointer<Float>>,
          Pointer<Pointer<Float>>,
          Pointer<Int32>,
          Pointer<Int32>,
          Pointer<Int32>),
      int Function(
          Pointer<Utf8>,
          Pointer<Pointer<Float>>,
          Pointer<Pointer<Float>>,
          Pointer<Int32>,
          Pointer<Int32>,
          Pointer<Int32>)>('crispasr_audio_load_stereo');
  final free = lib.lookupFunction<Void Function(Pointer<Float>),
      void Function(Pointer<Float>)>('crispasr_audio_free');

  final pathPtr = path.toNativeUtf8();
  final leftOut = calloc<Pointer<Float>>();
  final rightOut = calloc<Pointer<Float>>();
  final nOut = calloc<Int32>();
  final srOut = calloc<Int32>();
  final chOut = calloc<Int32>();

  try {
    final rc = load(pathPtr, leftOut, rightOut, nOut, srOut, chOut);
    if (rc != 0) {
      throw Exception('crispasr_audio_load_stereo failed (code $rc) for $path');
    }
    final n = nOut.value;
    final sr = srOut.value;
    final ch = chOut.value;
    if (n <= 0 || leftOut.value == nullptr || rightOut.value == nullptr) {
      throw Exception('Stereo audio decoded to empty buffer: $path');
    }

    final leftPtr = leftOut.value;
    final leftCopy = Float32List(n);
    leftCopy.setAll(0, leftPtr.asTypedList(n));

    final rightPtr = rightOut.value;
    final rightCopy = Float32List(n);
    rightCopy.setAll(0, rightPtr.asTypedList(n));

    return DecodedAudioStereo(
      left: leftCopy,
      right: rightCopy,
      sampleRate: sr > 0 ? sr : 16000,
      sourceChannels: ch,
    );
  } finally {
    final left = leftOut.value, right = rightOut.value;
    if (left != nullptr) free(left);
    if (right != nullptr && right != left) free(right);
    calloc.free(pathPtr);
    calloc.free(leftOut);
    calloc.free(rightOut);
    calloc.free(nOut);
    calloc.free(srOut);
    calloc.free(chOut);
  }
}

/// Decode any audio file to [targetRate] mono float32 PCM (no down-then-up resample).
/// Throws when the symbol is absent or decoding fails.
DecodedAudio decodeAudioFileAtRate(String path, int targetRate,
    {String? libPath}) {
  if (targetRate <= 0 || targetRate > 384000) {
    throw ArgumentError('targetRate must be in (0, 384000]');
  }
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_audio_load_at_rate')) {
    throw UnsupportedError(
        'crispasr_audio_load_at_rate not in this libcrispasr');
  }
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Utf8>, Int32, Pointer<Pointer<Float>>,
          Pointer<Int32>, Pointer<Int32>),
      int Function(Pointer<Utf8>, int, Pointer<Pointer<Float>>, Pointer<Int32>,
          Pointer<Int32>)>(
    'crispasr_audio_load_at_rate',
  );
  final free = lib.lookupFunction<Void Function(Pointer<Float>),
      void Function(Pointer<Float>)>('crispasr_audio_free');
  final pathPtr = path.toNativeUtf8();
  final pcmOut = calloc<Pointer<Float>>();
  final nOut = calloc<Int32>();
  final srOut = calloc<Int32>();
  try {
    final rc = fn(pathPtr, targetRate, pcmOut, nOut, srOut);
    if (rc != 0) {
      throw Exception(
          'crispasr_audio_load_at_rate failed (code $rc) for $path');
    }
    final ptr = pcmOut.value;
    final n = nOut.value;
    final sr = srOut.value;
    if (ptr == nullptr || n <= 0) {
      throw Exception('Audio decoded to empty buffer: $path');
    }
    final copy = Float32List(n);
    copy.setAll(0, ptr.asTypedList(n));
    return DecodedAudio(samples: copy, sampleRate: sr > 0 ? sr : targetRate);
  } finally {
    if (pcmOut.value != nullptr) free(pcmOut.value);
    calloc.free(pathPtr);
    calloc.free(pcmOut);
    calloc.free(nOut);
    calloc.free(srOut);
  }
}

/// Resample mono float PCM in memory with the CLI's Kaiser polyphase filter.
/// Returns ceil(n * targetRate / sourceRate) samples. Throws on bad args.
Float32List audioResample(Float32List pcm, int sourceRate, int targetRate,
    {String? libPath}) {
  if (sourceRate <= 0 || targetRate <= 0) {
    throw ArgumentError('rates must be positive');
  }
  if (pcm.isEmpty) return Float32List(0);
  final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
  if (!lib.providesSymbol('crispasr_audio_resample')) {
    throw UnsupportedError('crispasr_audio_resample not in this libcrispasr');
  }
  final fn = lib.lookupFunction<
      Int32 Function(Pointer<Float>, Int32, Int32, Int32,
          Pointer<Pointer<Float>>, Pointer<Int32>),
      int Function(Pointer<Float>, int, int, int, Pointer<Pointer<Float>>,
          Pointer<Int32>)>(
    'crispasr_audio_resample',
  );
  final free = lib.lookupFunction<Void Function(Pointer<Float>),
      void Function(Pointer<Float>)>('crispasr_audio_free');
  final inPtr = calloc<Float>(pcm.length);
  inPtr.asTypedList(pcm.length).setAll(0, pcm);
  final outPtr = calloc<Pointer<Float>>();
  final nOut = calloc<Int32>();
  try {
    final rc = fn(inPtr, pcm.length, sourceRate, targetRate, outPtr, nOut);
    if (rc != 0) throw Exception('crispasr_audio_resample failed (rc=$rc)');
    final p = outPtr.value;
    final n = nOut.value;
    if (n == 0) return Float32List(0);
    if (p == nullptr) throw Exception('resample returned null with n=$n');
    final copy = Float32List(n);
    copy.setAll(0, p.asTypedList(n));
    return copy;
  } finally {
    if (outPtr.value != nullptr) free(outPtr.value);
    calloc.free(inPtr);
    calloc.free(outPtr);
    calloc.free(nOut);
  }
}
