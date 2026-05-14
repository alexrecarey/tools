package main

import (
	"strings"
	"testing"
)

func TestFormatTimestamp(t *testing.T) {
	got := formatTimestamp(3_723_004)
	want := "01:02:03,004"
	if got != want {
		t.Fatalf("formatTimestamp() = %q, want %q", got, want)
	}
}

func TestFormatSRTIncludesSpeakerLabels(t *testing.T) {
	got := formatSRT([]utterance{
		{Speaker: "A", Text: "Hello there.", Start: 1000, End: 2500},
		{Speaker: "B", Text: "This is a follow up.", Start: 3000, End: 5000},
	}, 90)

	for _, want := range []string{
		"1\n00:00:01,000 --> 00:00:02,500\nSpeaker A: Hello there.",
		"2\n00:00:03,000 --> 00:00:05,000\nSpeaker B: This is a follow up.",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("SRT missing %q\n\n%s", want, got)
		}
	}
}

func TestSplitTextByLines(t *testing.T) {
	got := splitTextByLines("one\ntwo\nthree\nfour\n", 12)
	if len(got) != 2 {
		t.Fatalf("len(splitTextByLines()) = %d, want 2: %#v", len(got), got)
	}
	if got[0] != "one\ntwo" {
		t.Fatalf("first chunk = %q", got[0])
	}
	if got[1] != "three\nfour" {
		t.Fatalf("second chunk = %q", got[1])
	}
}
