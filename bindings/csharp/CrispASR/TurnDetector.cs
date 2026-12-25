using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace CrispASR
{
    internal static partial class NativeMethods
    {
        [StructLayout(LayoutKind.Sequential)]
        internal struct NativeTurnEvent
        {
            internal int Type, ByTimeout;
            internal double Time, At;
            internal float Probability;
        }

        [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
        internal static extern IntPtr crispasr_turns_open([MarshalAs(UnmanagedType.LPUTF8Str)] string modelPath, int threads);
        [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
        internal static extern void crispasr_turns_free(IntPtr t);
        [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
        internal static extern void crispasr_turns_reset(IntPtr t);
        [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
        internal static extern int crispasr_turns_set_option(IntPtr t, [MarshalAs(UnmanagedType.LPUTF8Str)] string name, double value);
        [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
        internal static extern int crispasr_turns_push(IntPtr t, ref float user, ref float agent, int samples);
        [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
        internal static extern int crispasr_turns_next(IntPtr t, out NativeTurnEvent e);
        [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
        internal static extern int crispasr_turns_get_probs(IntPtr t, out TurnProbabilities p);
        [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
        internal static extern void crispasr_turns_set_agent_speaking(IntPtr t, int speaking);
        [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
        internal static extern int crispasr_turns_turn_open(IntPtr t);
        [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
        internal static extern void crispasr_turns_close_turn(IntPtr t);
    }

    /// <summary>What a <see cref="TurnEvent"/> reports.</summary>
    public enum TurnEventType
    {
        SpeechStart = 1,
        SpeechEnd = 2,
        /// <summary>The agent should answer.</summary>
        EndOfTurn = 3,
        /// <summary>The user interrupts: the agent should stop.</summary>
        BargeIn = 4,
        /// <summary>A short response while the agent speaks: go on.</summary>
        UserBackchannel = 5,
        /// <summary>A short reaction of the agent would fit now.</summary>
        Backchannel = 6,
        /// <summary>The turn ended a while ago, the agent is still silent.</summary>
        Filler = 7,
        UserLaugh = 8,
        RaisedVoice = 9,
        Whisper = 10,
        FilledPause = 11,
    }

    /// <summary>One event of a <see cref="TurnDetector"/>. Times are stream seconds.</summary>
    /// <param name="Time">When it was decided.</param>
    /// <param name="At">When the speech, silence or sound began.</param>
    /// <param name="Probability">Of the output that decided it; 0 for Filler.</param>
    /// <param name="ByTimeout">EndOfTurn only: decided by the length of the silence.</param>
    public readonly record struct TurnEvent(TurnEventType Type, double Time, double At, float Probability, bool ByTimeout);

    /// <summary>Model outputs for one 20 ms frame.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly record struct TurnProbabilities(float Vad, float EndOfTurn, float Backchannel, float BargeIn, float UserLaugh, float RaisedVoice, float Whisper, float FilledPause);

    /// <summary>
    /// Tells a voice agent when the user has finished, interrupts or only responds shortly, from both
    /// audio channels (16 kHz mono). Needs an Euphon VAD-R model (huggingface.co/tetiai/euphon-vad-r-GGUF).
    /// </summary>
    public sealed class TurnDetector : IDisposable
    {
        private IntPtr handle;
        private readonly object gate = new();
        private IntPtr Handle => handle == IntPtr.Zero ? throw new ObjectDisposedException(nameof(TurnDetector)) : handle;

        public TurnDetector(string modelPath, int threads = 1)
        {
            ArgumentNullException.ThrowIfNull(modelPath);
            handle = NativeMethods.crispasr_turns_open(modelPath, threads);
            if (handle == IntPtr.Zero)
                throw new InvalidOperationException($"Turn-taking model could not open: {modelPath}");
        }

        /// <summary>Overrides a threshold of the model, for example "eot_threshold"; include/crispasr.h lists them at crispasr_turns_set_option.</summary>
        public void SetOption(string name, double value)
        {
            ArgumentNullException.ThrowIfNull(name);
            lock (gate)
                if (NativeMethods.crispasr_turns_set_option(Handle, name, value) != 0)
                    throw new ArgumentException($"No such option: {name}", nameof(name));
        }

        /// <summary>Processes the next samples and returns the events they led to.</summary>
        /// <param name="agent">What the agent is playing, as long as <paramref name="user"/>; empty while it is silent.</param>
        public IReadOnlyList<TurnEvent> Push(ReadOnlySpan<float> user, ReadOnlySpan<float> agent = default)
        {
            if (!agent.IsEmpty && agent.Length != user.Length)
                throw new ArgumentException("User and agent need the same number of samples", nameof(agent));
            var events = new List<TurnEvent>();
            lock (gate)
            {
                var t = Handle;
                if (user.IsEmpty)
                    return events;
                // The reference of an empty span is null, which is what a silent agent is.
                int rc = NativeMethods.crispasr_turns_push(t, ref MemoryMarshal.GetReference(user), ref MemoryMarshal.GetReference(agent), user.Length);
                if (rc < 0)
                    throw new InvalidOperationException($"crispasr_turns_push failed (rc={rc})");
                while (NativeMethods.crispasr_turns_next(t, out var e) == 1)
                    events.Add(new TurnEvent((TurnEventType)e.Type, e.Time, e.At, e.Probability, e.ByTimeout != 0));
            }
            return events;
        }

        /// <summary>Model outputs for the last complete frame.</summary>
        public TurnProbabilities Probabilities
        {
            get
            {
                lock (gate)
                {
                    NativeMethods.crispasr_turns_get_probs(Handle, out var p);
                    return p;
                }
            }
        }

        /// <summary>Whether it is the user's turn. A short response over the agent does not make it so.</summary>
        public bool TurnOpen { get { lock (gate) return NativeMethods.crispasr_turns_turn_open(Handle) != 0; } }

        /// <summary>Says whether the agent is speaking; null, the default, decides by the level of its audio.</summary>
        public void SetAgentSpeaking(bool? speaking)
        {
            lock (gate)
                NativeMethods.crispasr_turns_set_agent_speaking(Handle, speaking is null ? -1 : speaking.Value ? 1 : 0);
        }

        /// <summary>The application ended the user's turn itself: no EndOfTurn follows for it.</summary>
        public void CloseTurn() { lock (gate) NativeMethods.crispasr_turns_close_turn(Handle); }

        /// <summary>Starts a new conversation. Options stay.</summary>
        public void Reset() { lock (gate) NativeMethods.crispasr_turns_reset(Handle); }

        public void Dispose()
        {
            lock (gate)
            {
                if (handle != IntPtr.Zero)
                    NativeMethods.crispasr_turns_free(handle);
                handle = IntPtr.Zero;
            }
            GC.SuppressFinalize(this);
        }

        ~TurnDetector()
        {
            if (handle != IntPtr.Zero)
                NativeMethods.crispasr_turns_free(handle);
        }
    }
}
