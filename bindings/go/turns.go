package whisper

/*
#include <stdlib.h>
#include "crispasr.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"unsafe"
)

// TurnEventType says what a TurnEvent reports.
type TurnEventType int

const (
	TurnSpeechStart     TurnEventType = C.CRISPASR_TURN_SPEECH_START
	TurnSpeechEnd       TurnEventType = C.CRISPASR_TURN_SPEECH_END
	TurnEndOfTurn       TurnEventType = C.CRISPASR_TURN_END_OF_TURN      // the agent should answer
	TurnBargeIn         TurnEventType = C.CRISPASR_TURN_BARGE_IN         // the user interrupts: the agent should stop
	TurnUserBackchannel TurnEventType = C.CRISPASR_TURN_USER_BACKCHANNEL // a short response while the agent speaks: go on
	TurnBackchannel     TurnEventType = C.CRISPASR_TURN_BACKCHANNEL      // a short reaction of the agent would fit now
	TurnFiller          TurnEventType = C.CRISPASR_TURN_FILLER           // the turn ended a while ago, the agent is still silent
	TurnUserLaugh       TurnEventType = C.CRISPASR_TURN_USER_LAUGH
	TurnRaisedVoice     TurnEventType = C.CRISPASR_TURN_RAISED_VOICE
	TurnWhisper         TurnEventType = C.CRISPASR_TURN_WHISPER
	TurnFilledPause     TurnEventType = C.CRISPASR_TURN_FILLED_PAUSE
)

// TurnEvent is one event of a TurnDetector. Times are stream seconds.
type TurnEvent struct {
	Type        TurnEventType
	Time        float64 // when it was decided
	At          float64 // when the speech, silence or sound began
	Probability float32 // of the output that decided it; 0 for TurnFiller
	ByTimeout   bool    // TurnEndOfTurn only: decided by the length of the silence
}

// TurnProbabilities are the model outputs for one 20 ms frame.
type TurnProbabilities struct {
	VAD, EndOfTurn, Backchannel, BargeIn, UserLaugh, RaisedVoice, Whisper, FilledPause float32
}

// TurnDetector tells a voice agent when the user has finished, interrupts or
// only responds shortly, from both audio channels (16 kHz mono). It needs an
// Euphon VAD-R model (huggingface.co/tetiai/euphon-vad-r-GGUF). Detectors are
// independent; use each from one goroutine at a time.
type TurnDetector struct {
	handle *C.struct_crispasr_turns
}

// NewTurnDetector loads the model. Call Close when done.
func NewTurnDetector(modelPath string, nThreads int) (*TurnDetector, error) {
	path := C.CString(modelPath)
	defer C.free(unsafe.Pointer(path))
	h := C.crispasr_turns_open(path, C.int(nThreads))
	if h == nil {
		return nil, errors.New("crispasr_turns_open failed for " + modelPath)
	}
	return &TurnDetector{handle: h}, nil
}

func (t *TurnDetector) native() (*C.struct_crispasr_turns, error) {
	if t == nil || t.handle == nil {
		return nil, errors.New("turn detector is closed")
	}
	return t.handle, nil
}

// SetOption overrides a threshold of the model, for example "eot_threshold";
// include/crispasr.h lists them at crispasr_turns_set_option.
func (t *TurnDetector) SetOption(name string, value float64) error {
	h, err := t.native()
	if err != nil {
		return err
	}
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	if C.crispasr_turns_set_option(h, cname, C.double(value)) != 0 {
		return fmt.Errorf("no such turn detector option: %q", name)
	}
	return nil
}

// Push processes the next samples and returns the events they led to. agent is
// what the agent is playing, as long as user, or nil while it is silent.
func (t *TurnDetector) Push(user, agent []float32) ([]TurnEvent, error) {
	h, err := t.native()
	if err != nil {
		return nil, err
	}
	if agent != nil && len(agent) != len(user) {
		return nil, errors.New("user and agent need the same number of samples")
	}
	if len(user) == 0 {
		return nil, nil
	}
	if len(user) > math.MaxInt32 {
		return nil, errors.New("too many samples in one call")
	}
	var a *C.float
	if agent != nil {
		a = (*C.float)(unsafe.Pointer(&agent[0]))
	}
	if rc := C.crispasr_turns_push(h, (*C.float)(unsafe.Pointer(&user[0])), a, C.int(len(user))); rc < 0 {
		return nil, fmt.Errorf("crispasr_turns_push failed (rc=%d)", int(rc))
	}
	var events []TurnEvent
	var e C.struct_crispasr_turn_event
	for C.crispasr_turns_next(h, &e) == 1 {
		events = append(events, TurnEvent{Type: TurnEventType(e._type), Time: float64(e.time_s), At: float64(e.at_s),
			Probability: float32(e.probability), ByTimeout: e.by_timeout != 0})
	}
	return events, nil
}

// Probabilities returns the model outputs for the last complete frame.
func (t *TurnDetector) Probabilities() (TurnProbabilities, error) {
	h, err := t.native()
	if err != nil {
		return TurnProbabilities{}, err
	}
	var p C.struct_crispasr_turn_probs
	C.crispasr_turns_get_probs(h, &p)
	return TurnProbabilities{VAD: float32(p.vad), EndOfTurn: float32(p.eot), Backchannel: float32(p.backchannel),
		BargeIn: float32(p.barge_in), UserLaugh: float32(p.user_laugh), RaisedVoice: float32(p.raised_voice),
		Whisper: float32(p.whisper), FilledPause: float32(p.filled_pause)}, nil
}

// SetAgentSpeaking says whether the agent is speaking; nil, the default,
// decides by the level of its audio.
func (t *TurnDetector) SetAgentSpeaking(speaking *bool) {
	if h, err := t.native(); err == nil {
		state := C.int(-1)
		if speaking != nil {
			state = 0
			if *speaking {
				state = 1
			}
		}
		C.crispasr_turns_set_agent_speaking(h, state)
	}
}

// TurnOpen reports whether it is the user's turn. A short response over the
// agent does not make it so.
func (t *TurnDetector) TurnOpen() bool {
	h, err := t.native()
	return err == nil && C.crispasr_turns_turn_open(h) != 0
}

// CloseTurn says that the application ended the user's turn itself; no
// TurnEndOfTurn follows for it.
func (t *TurnDetector) CloseTurn() {
	if h, err := t.native(); err == nil {
		C.crispasr_turns_close_turn(h)
	}
}

// Reset starts a new conversation. Options stay.
func (t *TurnDetector) Reset() {
	if h, err := t.native(); err == nil {
		C.crispasr_turns_reset(h)
	}
}

// Close frees the detector. It may be called more than once.
func (t *TurnDetector) Close() {
	if t != nil && t.handle != nil {
		C.crispasr_turns_free(t.handle)
		t.handle = nil
	}
}
