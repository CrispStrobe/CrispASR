import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'crispasr.dart';

/// What a [TurnEvent] reports, in the order of `crispasr_turn_event_type`.
enum TurnEventType {
  speechStart,
  speechEnd,

  /// The agent should answer.
  endOfTurn,

  /// The user interrupts: the agent should stop.
  bargeIn,

  /// A short response while the agent speaks: go on.
  userBackchannel,

  /// A short reaction of the agent would fit now.
  backchannel,

  /// The turn ended a while ago, the agent is still silent.
  filler,
  userLaugh,
  raisedVoice,
  whisper,
  filledPause,
}

/// One event of a [TurnDetector]. Times are stream seconds.
class TurnEvent {
  final TurnEventType type;

  /// When it was decided.
  final double time;

  /// When the speech, silence or sound began.
  final double at;

  /// Of the output that decided it; 0 for [TurnEventType.filler].
  final double probability;

  /// [TurnEventType.endOfTurn] only: decided by the length of the silence.
  final bool byTimeout;

  const TurnEvent(
      this.type, this.time, this.at, this.probability, this.byTimeout);
}

/// Model outputs for one 20 ms frame.
class TurnProbabilities {
  final double vad, endOfTurn, backchannel, bargeIn;
  final double userLaugh, raisedVoice, whisper, filledPause;

  TurnProbabilities._(_TurnProbs p)
      : vad = p.vad,
        endOfTurn = p.eot,
        backchannel = p.backchannel,
        bargeIn = p.bargeIn,
        userLaugh = p.userLaugh,
        raisedVoice = p.raisedVoice,
        whisper = p.whisper,
        filledPause = p.filledPause;
}

final class _TurnEvent extends Struct {
  @Int32()
  external int type;
  @Int32()
  external int byTimeout;
  @Double()
  external double time;
  @Double()
  external double at;
  @Float()
  external double probability;
}

final class _TurnProbs extends Struct {
  @Float()
  external double vad;
  @Float()
  external double eot;
  @Float()
  external double backchannel;
  @Float()
  external double bargeIn;
  @Float()
  external double userLaugh;
  @Float()
  external double raisedVoice;
  @Float()
  external double whisper;
  @Float()
  external double filledPause;
}

typedef _Handle = Pointer<Void>;

/// Tells a voice agent when the user has finished, interrupts or only responds
/// shortly, from both audio channels (16 kHz mono).
///
/// Needs an Euphon VAD-R model (huggingface.co/tetiai/euphon-vad-r-GGUF).
///
/// ```dart
/// final turns = TurnDetector.open('euphon-vad-r-q8_0.gguf');
/// for (final e in turns.push(user, agent)) { // no agent while it is silent
///   if (e.type == TurnEventType.endOfTurn) answer();
///   if (e.type == TurnEventType.bargeIn) stopSpeaking();
/// }
/// turns.close();
/// ```
class TurnDetector {
  final DynamicLibrary _lib;
  _Handle _handle;
  final Pointer<_TurnEvent> _event = calloc<_TurnEvent>();

  late final _push = _lib.lookupFunction<
      Int32 Function(_Handle, Pointer<Float>, Pointer<Float>, Int32),
      int Function(
          _Handle, Pointer<Float>, Pointer<Float>, int)>('crispasr_turns_push');
  late final _next = _lib.lookupFunction<
      Int32 Function(_Handle, Pointer<_TurnEvent>),
      int Function(_Handle, Pointer<_TurnEvent>)>('crispasr_turns_next');

  TurnDetector._(this._lib, this._handle);

  static TurnDetector open(String modelPath,
      {int nThreads = 1, String? libPath}) {
    final lib = DynamicLibrary.open(libPath ?? CrispASR.defaultLibName());
    if (!lib.providesSymbol('crispasr_turns_open')) {
      throw UnsupportedError(
          'turn-taking API not present in this libcrispasr build');
    }
    final openFn = lib.lookupFunction<_Handle Function(Pointer<Utf8>, Int32),
        _Handle Function(Pointer<Utf8>, int)>('crispasr_turns_open');
    final path = modelPath.toNativeUtf8();
    final handle = openFn(path, nThreads);
    calloc.free(path);
    if (handle == nullptr) {
      throw Exception('Failed to load turn-taking model: $modelPath');
    }
    return TurnDetector._(lib, handle);
  }

  _Handle get _open =>
      _handle == nullptr ? throw StateError('TurnDetector is closed') : _handle;

  void _call(String name) =>
      _lib.lookupFunction<Void Function(_Handle), void Function(_Handle)>(name)(
          _open);

  /// Overrides a threshold of the model, for example `eot_threshold`;
  /// include/crispasr.h lists them at `crispasr_turns_set_option`.
  void setOption(String name, double value) {
    final handle = _open;
    final fn = _lib.lookupFunction<
        Int32 Function(_Handle, Pointer<Utf8>, Double),
        int Function(
            _Handle, Pointer<Utf8>, double)>('crispasr_turns_set_option');
    final cName = name.toNativeUtf8();
    final rc = fn(handle, cName, value);
    calloc.free(cName);
    if (rc != 0) throw ArgumentError.value(name, 'name', 'no such option');
  }

  /// Processes the next samples and returns the events they led to. [agent] is
  /// what the agent is playing, as long as [user]; leave it out while the agent
  /// is silent.
  List<TurnEvent> push(Float32List user, [Float32List? agent]) {
    final handle = _open;
    final n = user.length;
    if (agent != null && agent.length != n) {
      throw ArgumentError('user and agent need the same number of samples');
    }
    if (n == 0) return [];
    final samples = calloc<Float>(agent == null ? n : 2 * n);
    try {
      samples.asTypedList(n).setAll(0, user);
      if (agent != null) (samples + n).asTypedList(n).setAll(0, agent);
      final rc =
          _push(handle, samples, agent == null ? nullptr : samples + n, n);
      if (rc < 0) throw Exception('crispasr_turns_push failed (rc=$rc)');
    } finally {
      calloc.free(samples);
    }
    final events = <TurnEvent>[];
    while (_next(handle, _event) == 1) {
      final e = _event.ref;
      events.add(TurnEvent(TurnEventType.values[e.type - 1], e.time, e.at,
          e.probability, e.byTimeout != 0));
    }
    return events;
  }

  /// Model outputs for the last complete frame.
  TurnProbabilities get probabilities {
    final handle = _open;
    final p = calloc<_TurnProbs>();
    try {
      _lib.lookupFunction<
          Int32 Function(_Handle, Pointer<_TurnProbs>),
          int Function(_Handle,
              Pointer<_TurnProbs>)>('crispasr_turns_get_probs')(handle, p);
      return TurnProbabilities._(p.ref);
    } finally {
      calloc.free(p);
    }
  }

  /// Says whether the agent is speaking; null, the default, decides by the level
  /// of its audio.
  void setAgentSpeaking(bool? speaking) => _lib.lookupFunction<
          Void Function(_Handle, Int32),
          void Function(_Handle, int)>('crispasr_turns_set_agent_speaking')(
      _open, speaking == null ? -1 : (speaking ? 1 : 0));

  /// Whether it is the user's turn. A short response over the agent does not make
  /// it so.
  bool get turnOpen =>
      _lib.lookupFunction<Int32 Function(_Handle), int Function(_Handle)>(
          'crispasr_turns_turn_open')(_open) !=
      0;

  /// The application ended the user's turn itself: no
  /// [TurnEventType.endOfTurn] follows for it.
  void closeTurn() => _call('crispasr_turns_close_turn');

  /// Starts a new conversation. Options stay.
  void reset() => _call('crispasr_turns_reset');

  void close() {
    if (_handle == nullptr) return;
    _call('crispasr_turns_free');
    _handle = nullptr;
    calloc.free(_event);
  }
}
