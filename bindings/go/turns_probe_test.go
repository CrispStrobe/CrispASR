//go:build probe

package whisper

import (
	"reflect"
	"testing"
)

func TestProbeTurnDetector(t *testing.T) {
	if _, err := NewTurnDetector("missing", 3); err == nil {
		t.Fatal("a missing model opened")
	}
	d, err := NewTurnDetector("türn", 3)
	if err != nil {
		t.Fatal(err)
	}
	if d.SetOption("eot_threshold", 0.75) != nil || d.SetOption("nope", 1) == nil {
		t.Fatal("options")
	}
	if d.TurnOpen() {
		t.Fatal("open before any audio")
	}
	got, err := d.Push([]float32{1, 2.5}, []float32{3, 0.25})
	want := []TurnEvent{{Type: TurnBargeIn, Time: 2, At: 2.5, Probability: 0.25},
		{Type: TurnEndOfTurn, Time: 1000000.125, At: 0.02, Probability: 0.5, ByTimeout: true}}
	if err != nil || !reflect.DeepEqual(got, want) || !d.TurnOpen() {
		t.Fatalf("got %+v, %v", got, err)
	}
	if got, err = d.Push([]float32{4}, nil); err != nil || got[0].Probability != 0 {
		t.Fatalf("silent agent: %+v, %v", got, err)
	}
	if got, err = d.Push(nil, nil); err != nil || len(got) != 0 {
		t.Fatalf("no samples: %+v, %v", got, err)
	}
	if _, err = d.Push([]float32{99}, nil); err == nil {
		t.Fatal("native failure not reported")
	}
	if _, err = d.Push([]float32{1, 2}, []float32{1}); err == nil {
		t.Fatal("channels of different length accepted")
	}
	yes := true
	for _, c := range []struct {
		say  *bool
		want float32
	}{{nil, -1}, {&yes, 1}, {new(bool), 0}} {
		d.SetAgentSpeaking(c.say)
		if p, err := d.Probabilities(); err != nil || p != (TurnProbabilities{c.want, 0.75, 3, 4, 5, 6, 7, 8}) {
			t.Fatalf("got %+v, %v", p, err)
		}
	}
	d.CloseTurn()
	if d.TurnOpen() {
		t.Fatal("still open")
	}
	d.Reset()
	if probeTurnsLive() != 1 || probeTurnsResets() != 1 {
		t.Fatal("reset or live count")
	}
	d.Close()
	d.Close()
	if _, err = d.Push([]float32{1}, nil); err == nil || probeTurnsLive() != 0 {
		t.Fatal("closed detector")
	}
}
