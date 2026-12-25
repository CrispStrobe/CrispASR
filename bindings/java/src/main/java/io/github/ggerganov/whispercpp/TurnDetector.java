package io.github.ggerganov.whispercpp;

import com.sun.jna.Library;
import com.sun.jna.Native;
import com.sun.jna.Pointer;
import com.sun.jna.Structure;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Tells a voice agent when the user has finished, interrupts or only responds shortly, from both
 * audio channels (16 kHz mono). Needs an Euphon VAD-R model
 * (huggingface.co/tetiai/euphon-vad-r-GGUF).
 *
 * <pre>{@code
 * try (TurnDetector turns = new TurnDetector("euphon-vad-r-q8_0.gguf", 1)) {
 *   for (TurnDetector.Event e : turns.push(user, agent)) { // agent: null while it is silent
 *     if (e.type == TurnDetector.EventType.END_OF_TURN) answer();
 *     else if (e.type == TurnDetector.EventType.BARGE_IN) stopSpeaking();
 *   }
 * }
 * }</pre>
 */
public final class TurnDetector implements AutoCloseable {
  /** What an {@link Event} reports, in the order of crispasr_turn_event_type. */
  public enum EventType {
    SPEECH_START,
    SPEECH_END,
    /** The agent should answer. */
    END_OF_TURN,
    /** The user interrupts: the agent should stop. */
    BARGE_IN,
    /** A short response while the agent speaks: go on. */
    USER_BACKCHANNEL,
    /** A short reaction of the agent would fit now. */
    BACKCHANNEL,
    /** The turn ended a while ago, the agent is still silent. */
    FILLER,
    USER_LAUGH,
    RAISED_VOICE,
    WHISPER,
    FILLED_PAUSE
  }

  /** One event. Times are stream seconds. */
  public static final class Event {
    public final EventType type;
    /** When it was decided. */
    public final double time;
    /** When the speech, silence or sound began. */
    public final double at;
    /** Of the output that decided it; 0 for FILLER. */
    public final float probability;
    /** END_OF_TURN only: decided by the length of the silence. */
    public final boolean byTimeout;
    Event(NativeEvent e) {
      type = EventType.values()[e.type - 1];
      time = e.time_s;
      at = e.at_s;
      probability = e.probability;
      byTimeout = e.by_timeout != 0;
    }
  }

  /** Model outputs for one 20 ms frame. */
  @Structure.FieldOrder({"vad", "endOfTurn", "backchannel", "bargeIn", "userLaugh", "raisedVoice", "whisper",
      "filledPause"})
  public static final class Probabilities extends Structure {
    public float vad, endOfTurn, backchannel, bargeIn, userLaugh, raisedVoice, whisper, filledPause;
  }

  @Structure.FieldOrder({"type", "by_timeout", "time_s", "at_s", "probability"})
  public static final class NativeEvent extends Structure {
    public int type, by_timeout;
    public double time_s, at_s;
    public float probability;
  }

  interface Turns extends Library {
    Turns INSTANCE = Native.load("crispasr", Turns.class, CrispasrSession.nativeOptions());
    Pointer crispasr_turns_open(String modelPath, int nThreads);
    void crispasr_turns_free(Pointer t);
    void crispasr_turns_reset(Pointer t);
    int crispasr_turns_set_option(Pointer t, String name, double value);
    int crispasr_turns_push(Pointer t, float[] user, float[] agent, int nSamples);
    int crispasr_turns_next(Pointer t, NativeEvent out);
    int crispasr_turns_get_probs(Pointer t, Probabilities out);
    void crispasr_turns_set_agent_speaking(Pointer t, int speaking);
    int crispasr_turns_turn_open(Pointer t);
    void crispasr_turns_close_turn(Pointer t);
  }

  private Pointer handle;

  public TurnDetector(String modelPath, int nThreads) {
    handle = Turns.INSTANCE.crispasr_turns_open(Objects.requireNonNull(modelPath, "modelPath"), nThreads);
    if (handle == null)
      throw new IllegalStateException("turn-taking model could not open: " + modelPath);
  }

  private Pointer handle() {
    if (handle == null)
      throw new IllegalStateException("TurnDetector is closed");
    return handle;
  }

  /**
   * Overrides a threshold of the model, for example "eot_threshold"; include/crispasr.h lists them
   * at crispasr_turns_set_option.
   */
  public synchronized void setOption(String name, double value) {
    if (Turns.INSTANCE.crispasr_turns_set_option(handle(), Objects.requireNonNull(name, "name"), value) != 0)
      throw new IllegalArgumentException("no such option: " + name);
  }

  /**
   * Processes the next samples and returns the events they led to.
   *
   * @param agent what the agent is playing, as long as user, or null while it is silent
   */
  public synchronized List<Event> push(float[] user, float[] agent) {
    Pointer t = handle();
    if (agent != null && agent.length != user.length)
      throw new IllegalArgumentException("user and agent need the same number of samples");
    List<Event> events = new ArrayList<>();
    if (user.length == 0)
      return events;
    int rc = Turns.INSTANCE.crispasr_turns_push(t, user, agent, user.length);
    if (rc < 0)
      throw new IllegalStateException("crispasr_turns_push failed (rc=" + rc + ")");
    NativeEvent e = new NativeEvent();
    while (Turns.INSTANCE.crispasr_turns_next(t, e) == 1)
      events.add(new Event(e));
    return events;
  }

  /** Model outputs for the last complete frame. */
  public synchronized Probabilities probabilities() {
    Probabilities p = new Probabilities();
    Turns.INSTANCE.crispasr_turns_get_probs(handle(), p);
    return p;
  }

  /** Says whether the agent is speaking; null, the default, decides by the level of its audio. */
  public synchronized void setAgentSpeaking(Boolean speaking) {
    Turns.INSTANCE.crispasr_turns_set_agent_speaking(handle(), speaking == null ? -1 : speaking ? 1 : 0);
  }

  /** Whether it is the user's turn. A short response over the agent does not make it so. */
  public synchronized boolean isTurnOpen() {
    return Turns.INSTANCE.crispasr_turns_turn_open(handle()) != 0;
  }

  /** The application ended the user's turn itself: no END_OF_TURN follows for it. */
  public synchronized void closeTurn() {
    Turns.INSTANCE.crispasr_turns_close_turn(handle());
  }

  /** Starts a new conversation. Options stay. */
  public synchronized void reset() {
    Turns.INSTANCE.crispasr_turns_reset(handle());
  }

  @Override
  public synchronized void close() {
    if (handle != null) {
      Turns.INSTANCE.crispasr_turns_free(handle);
      handle = null;
    }
  }
}
