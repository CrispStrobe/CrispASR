//! Turn-taking for voice agents (`crispasr_turns_*`).

use std::ffi::CString;
use std::os::raw::c_int;

/// What a [`TurnEvent`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TurnEventType {
    SpeechStart,
    SpeechEnd,
    /// The agent should answer.
    EndOfTurn,
    /// The user interrupts: the agent should stop.
    BargeIn,
    /// A short response while the agent speaks: go on.
    UserBackchannel,
    /// A short reaction of the agent would fit now.
    Backchannel,
    /// The turn ended a while ago, the agent is still silent.
    Filler,
    UserLaugh,
    RaisedVoice,
    Whisper,
    FilledPause,
}

impl TurnEventType {
    fn from_native(value: i32) -> Option<Self> {
        use TurnEventType::*;
        [
            SpeechStart,
            SpeechEnd,
            EndOfTurn,
            BargeIn,
            UserBackchannel,
            Backchannel,
            Filler,
            UserLaugh,
            RaisedVoice,
            Whisper,
            FilledPause,
        ]
        .get(usize::try_from(value).ok()?.checked_sub(1)?)
        .copied()
    }
}

/// One event of a [`TurnDetector`]. Times are stream seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnEvent {
    pub kind: TurnEventType,
    /// When it was decided.
    pub time: f64,
    /// When the speech, silence or sound began.
    pub at: f64,
    /// Of the output that decided it; 0 for `Filler`.
    pub probability: f32,
    /// `EndOfTurn` only: decided by the length of the silence.
    pub by_timeout: bool,
}

/// Model outputs for one 20 ms frame.
pub use crispasr_sys::crispasr_turn_probs as TurnProbabilities;

/// Tells a voice agent when the user has finished, interrupts or only responds
/// shortly, from both audio channels (16 kHz mono).
///
/// Needs an Euphon VAD-R model (huggingface.co/tetiai/euphon-vad-r-GGUF).
///
/// ```no_run
/// use crispasr::{TurnDetector, TurnEventType};
///
/// let mut turns = TurnDetector::open("euphon-vad-r-q8_0.gguf", 1).unwrap();
/// # let (user, agent) = (vec![0.0f32; 320], vec![0.0f32; 320]);
/// // any length; `None` while the agent is silent
/// for event in turns.push(&user, Some(&agent)).unwrap() {
///     match event.kind {
///         TurnEventType::EndOfTurn => println!("answer"),
///         TurnEventType::BargeIn => println!("stop speaking"),
///         _ => {}
///     }
/// }
/// ```
pub struct TurnDetector {
    handle: *mut crispasr_sys::crispasr_turns,
}

// A detector has its own state and may move to another thread; the model it
// shares with others is only read. Not Sync: one call at a time.
unsafe impl Send for TurnDetector {}

impl TurnDetector {
    pub fn open(model_path: &str, n_threads: i32) -> Result<Self, String> {
        let path = CString::new(model_path).map_err(|e| e.to_string())?;
        let handle = unsafe { crispasr_sys::crispasr_turns_open(path.as_ptr(), n_threads) };
        if handle.is_null() {
            return Err(format!("Failed to load turn-taking model: {model_path}"));
        }
        Ok(Self { handle })
    }

    /// Override a threshold of the model, for example `eot_threshold`;
    /// include/crispasr.h lists them at `crispasr_turns_set_option`.
    pub fn set_option(&mut self, name: &str, value: f64) -> Result<(), String> {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        match unsafe {
            crispasr_sys::crispasr_turns_set_option(self.handle, c_name.as_ptr(), value)
        } {
            0 => Ok(()),
            _ => Err(format!("no such option: {name}")),
        }
    }

    /// Process the next samples and return the events they led to. `agent` is
    /// what the agent is playing, as long as `user`, or `None` while it is silent.
    pub fn push(&mut self, user: &[f32], agent: Option<&[f32]>) -> Result<Vec<TurnEvent>, String> {
        if agent.is_some_and(|a| a.len() != user.len()) {
            return Err("user and agent need the same number of samples".into());
        }
        let n = c_int::try_from(user.len()).map_err(|_| "too many samples in one call")?;
        let mut events = Vec::new();
        if n == 0 {
            return Ok(events);
        }
        let agent = agent.map_or(std::ptr::null(), |a| a.as_ptr());
        let rc = unsafe { crispasr_sys::crispasr_turns_push(self.handle, user.as_ptr(), agent, n) };
        if rc < 0 {
            return Err(format!("crispasr_turns_push failed (rc={rc})"));
        }
        let mut e = crispasr_sys::crispasr_turn_event::default();
        while unsafe { crispasr_sys::crispasr_turns_next(self.handle, &mut e) } == 1 {
            // Types that a newer library may add are left out.
            if let Some(kind) = TurnEventType::from_native(e.type_) {
                events.push(TurnEvent {
                    kind,
                    time: e.time_s,
                    at: e.at_s,
                    probability: e.probability,
                    by_timeout: e.by_timeout != 0,
                });
            }
        }
        Ok(events)
    }

    /// Model outputs for the last complete frame.
    pub fn probabilities(&self) -> TurnProbabilities {
        let mut p = TurnProbabilities::default();
        unsafe { crispasr_sys::crispasr_turns_get_probs(self.handle, &mut p) };
        p
    }

    /// Say whether the agent is speaking; `None`, the default, decides by the
    /// level of its audio.
    pub fn set_agent_speaking(&mut self, speaking: Option<bool>) {
        let state = speaking.map_or(-1, c_int::from);
        unsafe { crispasr_sys::crispasr_turns_set_agent_speaking(self.handle, state) }
    }

    /// Whether it is the user's turn. A short response over the agent does not
    /// make it so.
    pub fn turn_open(&self) -> bool {
        unsafe { crispasr_sys::crispasr_turns_turn_open(self.handle) != 0 }
    }

    /// The application ended the user's turn itself: no `EndOfTurn` follows for it.
    pub fn close_turn(&mut self) {
        unsafe { crispasr_sys::crispasr_turns_close_turn(self.handle) }
    }

    /// Start a new conversation. Options stay.
    pub fn reset(&mut self) {
        unsafe { crispasr_sys::crispasr_turns_reset(self.handle) }
    }
}

impl Drop for TurnDetector {
    fn drop(&mut self) {
        unsafe { crispasr_sys::crispasr_turns_free(self.handle) }
    }
}
