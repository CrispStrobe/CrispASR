import com.sun.jna.*;
import io.github.ggerganov.whispercpp.TurnDetector;
import java.util.*;

public class JavaTurnsProbe {
  public interface Probe extends Library {
    Probe INSTANCE = Native.load("crispasr", Probe.class);
    int probe_turns_live();
    int probe_turns_resets();
  }
  static int n;
  static void eq(Object actual, Object expected) {
    n++;
    if (!Objects.equals(actual, expected))
      throw new AssertionError(n + ": got " + actual + ", expected " + expected);
  }
  static void rejects(Class<? extends Exception> type, Runnable action) {
    n++;
    try {
      action.run();
    } catch (Exception e) {
      if (type.isInstance(e))
        return;
      throw e;
    }
    throw new AssertionError(n + ": no " + type);
  }
  static List<Object> fields(TurnDetector.Event e) {
    return Arrays.asList(e.type, e.time, e.at, e.probability, e.byTimeout);
  }
  public static void main(String[] args) {
    rejects(IllegalStateException.class, () -> new TurnDetector("missing", 3));
    rejects(NullPointerException.class, () -> new TurnDetector(null, 3));
    TurnDetector d = new TurnDetector("t\u00fcrn", 3);
    d.setOption("eot_threshold", 0.75);
    rejects(IllegalArgumentException.class, () -> d.setOption("nope", 1));
    eq(d.isTurnOpen(), false);
    List<TurnDetector.Event> events = d.push(new float[] {1, 2.5f}, new float[] {3, 0.25f});
    eq(events.size(), 2);
    eq(fields(events.get(0)), Arrays.asList(TurnDetector.EventType.BARGE_IN, 2.0, 2.5, 0.25f, false));
    eq(fields(events.get(1)), Arrays.asList(TurnDetector.EventType.END_OF_TURN, 1000000.125, 0.02, 0.5f, true));
    eq(d.isTurnOpen(), true);
    eq(d.push(new float[] {4}, null).get(0).probability, 0f);
    eq(d.push(new float[0], null).size(), 0);
    rejects(IllegalStateException.class, () -> d.push(new float[] {99}, null));
    rejects(IllegalArgumentException.class, () -> d.push(new float[] {1, 2}, new float[] {1}));
    Boolean[] say = {null, true, false};
    float[] want = {-1, 1, 0};
    for (int i = 0; i < say.length; i++) {
      d.setAgentSpeaking(say[i]);
      TurnDetector.Probabilities p = d.probabilities();
      eq(Arrays.asList(p.vad, p.endOfTurn, p.backchannel, p.bargeIn, p.userLaugh, p.raisedVoice, p.whisper,
             p.filledPause),
          Arrays.asList(want[i], 0.75f, 3f, 4f, 5f, 6f, 7f, 8f));
    }
    d.closeTurn();
    eq(d.isTurnOpen(), false);
    d.reset();
    eq(Probe.INSTANCE.probe_turns_resets(), 1);
    eq(Probe.INSTANCE.probe_turns_live(), 1);
    d.close();
    d.close();
    eq(Probe.INSTANCE.probe_turns_live(), 0);
    rejects(IllegalStateException.class, () -> d.push(new float[] {1}, null));
    System.out.println("PASS Java turns: " + n + " assertions");
  }
}
