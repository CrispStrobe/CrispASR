using CrispASR;
using System;
using System.Linq;
using System.Runtime.InteropServices;

int n = 0;
void Eq<T>(T actual, T expected) { n++; if (!Equals(actual, expected)) throw new Exception($"{n}: got {actual}, expected {expected}"); }
void Throws<E>(Action action) where E : Exception { n++; try { action(); } catch (E) { return; } throw new Exception($"{n}: no {typeof(E).Name}"); }

Throws<InvalidOperationException>(() => new TurnDetector("missing", 3));
Throws<ArgumentNullException>(() => new TurnDetector(null!, 3));
var d = new TurnDetector("türn", 3);
d.SetOption("eot_threshold", 0.75);
Throws<ArgumentException>(() => d.SetOption("nope", 1));
Eq(d.TurnOpen, false);
var events = d.Push(new[] { 1f, 2.5f }, new[] { 3f, 0.25f });
Eq(events.Count, 2);
Eq(events[0], new TurnEvent(TurnEventType.BargeIn, 2, 2.5, 0.25f, false));
Eq(events[1], new TurnEvent(TurnEventType.EndOfTurn, 1000000.125, 0.02, 0.5f, true));
Eq(d.TurnOpen, true);
Eq(d.Push(new[] { 4f })[0].Probability, 0f);
Eq(d.Push(Array.Empty<float>()).Count, 0);
Throws<InvalidOperationException>(() => d.Push(new[] { 99f }));
Throws<ArgumentException>(() => d.Push(new[] { 1f, 2f }, new[] { 1f }));
foreach (var (say, want) in new (bool?, float)[] { (null, -1), (true, 1), (false, 0) })
{
    d.SetAgentSpeaking(say);
    Eq(d.Probabilities, new TurnProbabilities(want, 0.75f, 3, 4, 5, 6, 7, 8));
}
d.CloseTurn();
Eq(d.TurnOpen, false);
d.Reset();
Eq(Probe.probe_turns_resets(), 1);
Eq(Probe.probe_turns_live(), 1);
d.Dispose();
d.Dispose();
Eq(Probe.probe_turns_live(), 0);
Throws<ObjectDisposedException>(() => d.Push(new[] { 1f }));
Throws<ObjectDisposedException>(() => d.Push(Array.Empty<float>()));
Console.WriteLine($"PASS C# turns: {n} assertions");

static class Probe
{
    [DllImport("crispasr")] internal static extern int probe_turns_live();
    [DllImport("crispasr")] internal static extern int probe_turns_resets();
}
