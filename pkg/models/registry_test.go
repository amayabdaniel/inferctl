package models

import "testing"

func TestLookupHuggingFace_Known(t *testing.T) {
	tests := []struct {
		ollama string
		hf     string
	}{
		{"qwen3:8b", "Qwen/Qwen3-8B"},
		{"llama3.3:70b", "meta-llama/Llama-3.3-70B-Instruct"},
		{"deepseek-r1:7b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"},
		{"ministral:8b", "mistralai/Ministral-8B-Instruct-2410"},
		{"nomic-embed-text", "nomic-ai/nomic-embed-text-v1.5"},
	}

	for _, tt := range tests {
		got := LookupHuggingFace(tt.ollama)
		if got != tt.hf {
			t.Errorf("LookupHuggingFace(%q) = %q, want %q", tt.ollama, got, tt.hf)
		}
	}
}

func TestLookupHuggingFace_Unknown(t *testing.T) {
	got := LookupHuggingFace("some-custom-model:latest")
	if got != "some-custom-model:latest" {
		t.Errorf("expected passthrough for unknown model, got %q", got)
	}
}

func TestRegistryCompleteness(t *testing.T) {
	// Every entry should have both Ollama and HuggingFace fields
	for key, entry := range KnownModels {
		if entry.Ollama == "" {
			t.Errorf("model %q has empty Ollama name", key)
		}
		if entry.HuggingFace == "" {
			t.Errorf("model %q has empty HuggingFace name", key)
		}
		if entry.VRAM_GB <= 0 {
			t.Errorf("model %q has invalid VRAM estimate: %f", key, entry.VRAM_GB)
		}
	}
}

// TestRegistrySelfConsistency replaces the prior TestBidirectionalLookup.
// The roundtrip property it pinned — "Ollama → HF → Ollama works for every
// known model" — survives as three field-level invariants on KnownModels
// that do not call LookupOllama (which is gone, see commit body for the
// no-production-caller evidence):
//
//  1. Self-key consistency: every map KEY equals its entry.Ollama. If this
//     breaks, LookupHuggingFace cannot find the entry by its Ollama name.
//  2. Forward roundtrip: LookupHuggingFace(key) equals entry.HuggingFace.
//     This is the direction pkg/spec/model.go:173 depends on.
//  3. HuggingFace uniqueness: no two entries share a HuggingFace value. The
//     reverse direction (HF → Ollama) is still well-defined on the data,
//     so if a caller ever needs it they can walk the map; this invariant
//     is what made the deleted LookupOllama correct, and asserting it
//     keeps the data honest independent of whether the function exists.
func TestRegistrySelfConsistency(t *testing.T) {
	// 1. Self-key consistency.
	for key, entry := range KnownModels {
		if entry.Ollama != key {
			t.Errorf("map key %q does not match entry.Ollama %q", key, entry.Ollama)
		}
	}

	// 2. Forward roundtrip through LookupHuggingFace (the live caller path).
	for key, entry := range KnownModels {
		if got := LookupHuggingFace(key); got != entry.HuggingFace {
			t.Errorf("LookupHuggingFace(%q) = %q, want %q", key, got, entry.HuggingFace)
		}
	}

	// 3. HuggingFace uniqueness — proves the reverse direction is well-
	// defined on the data without calling it.
	seen := make(map[string]string, len(KnownModels))
	for key, entry := range KnownModels {
		if other, dup := seen[entry.HuggingFace]; dup {
			t.Errorf("HuggingFace %q shared by %q and %q — reverse direction ambiguous",
				entry.HuggingFace, other, key)
		}
		seen[entry.HuggingFace] = key
	}
}
