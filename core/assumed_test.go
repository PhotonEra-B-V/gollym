package core

import "testing"

func assumedRegistry() *Registry {
	rec := func(id, provider string, more map[string]any) *Info {
		data := map[string]any{
			"id": id, "name": id, "provider": provider, "context_window": 1048576, "max_output_tokens": 65536,
			"modalities":   map[string]any{"input": []any{"text"}, "output": []any{"text"}},
			"capabilities": []any{"function_calling", "reasoning"},
			"pricing":      map[string]any{"text_tokens": map[string]any{"standard": map[string]any{"input_per_million": 1.5}}},
			"metadata": map[string]any{"source": "models.dev", "reasoning_options": []any{
				map[string]any{"type": "effort", "values": []any{"low", "high"}},
			}},
		}
		for k, v := range more {
			data[k] = v
		}
		return NewInfo(data)
	}
	return NewRegistry([]*Info{
		rec("qwen/qwen4-max", "openrouter", nil),
		rec("qwen/qwen4-35b-a3b", "openrouter", nil),
		rec("qwen/qwen4-35b-a3b:free", "openrouter", map[string]any{"context_window": 8}),
		rec("thinkingmachines/inkling-2-mini", "openrouter", nil),
		rec("grok-4.7", "openrouter", map[string]any{"context_window": 1}),
		rec("grok-4.7", "xai", nil),
	})
}

func TestBorrow(t *testing.T) {
	reg := assumedRegistry()
	for id, want := range map[string]string{
		"qwen4-max":                   "openrouter:qwen/qwen4-max",                  // vendor path dropped
		"Qwen/Qwen4-Max":              "openrouter:qwen/qwen4-max",                  // case
		"qwen4:35b":                   "openrouter:qwen/qwen4-35b-a3b",              // tag joined, unique prefix
		"inkling-2-mini:latest":       "openrouter:thinkingmachines/inkling-2-mini", // tag dropped
		"inkling-2-mini:8b-q4_K_M":    "openrouter:thinkingmachines/inkling-2-mini",
		"grok-4.7":                    "xai:grok-4.7", // first-party record preferred
		"qwen4":                       "",             // max or 35b: ambiguous
		"qwen4:latest":                "",
		"llama3":                      "",
		"inkling-2-mini-uncensored":   "",
		"thinkingmachines/inkling-2":  "openrouter:thinkingmachines/inkling-2-mini",
		"thinkingmachines/inkling-20": "",
	} {
		got := ""
		if m := reg.Borrow(id); m != nil {
			got = m.Provider + ":" + m.ID
		}
		if got != want {
			t.Errorf("Borrow(%q) = %q, want %q", id, got, want)
		}
	}
}

func TestAssumedInfo(t *testing.T) {
	reg := assumedRegistry()
	m := reg.AssumedInfo("qwen4:35b", "ollama")
	if m.ID != "qwen4:35b" || m.Provider != "ollama" {
		t.Fatalf("id/provider = %q/%q", m.ID, m.Provider)
	}
	if m.ContextWindow == nil || *m.ContextWindow != 1048576 || m.MaxOutputTokens == nil || *m.MaxOutputTokens != 65536 {
		t.Errorf("limits = %v/%v", m.ContextWindow, m.MaxOutputTokens)
	}
	if !m.IsReasoning() || !m.SupportsFunctions() || !m.IsStreaming() || m.SupportsVision() {
		t.Errorf("capabilities = %v, modalities = %v", m.Capabilities, m.Modalities)
	}
	if got := m.ReasoningOptionValues("effort"); len(got) != 2 {
		t.Errorf("reasoning options = %v", got)
	}
	if m.InputPricePerMillion() != nil {
		t.Errorf("pricing borrowed: %v", *m.InputPricePerMillion())
	}
	if m.Metadata["borrowed_from"] != "openrouter:qwen/qwen4-35b-a3b" || m.Metadata["source"] != nil {
		t.Errorf("metadata = %v", m.Metadata)
	}
	// The reference record is untouched.
	if ref := reg.Borrow("qwen4:35b"); ref.IsStreaming() || ref.InputPricePerMillion() == nil || ref.Provider != "openrouter" {
		t.Errorf("reference changed: %+v", ref)
	}

	d := reg.AssumedInfo("llama3", "ollama")
	if d.Metadata["warning"] != "Assuming model exists, capabilities may not be accurate" || !d.SupportsVision() || d.ContextWindow != nil {
		t.Errorf("default record = %+v", d)
	}
}

// The embedded registry: a local tag and a native id pick up the OpenRouter
// record; a registered id still wins.
func TestResolveModelBorrows(t *testing.T) {
	cfg := NewConfig()
	cfg.Set("ollama_api_base", "http://localhost:11434/v1")
	m, _, err := ResolveModel("inkling-2-mini:latest", "ollama", false, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if m.Provider != "ollama" || !m.IsReasoning() || m.ContextWindow == nil || m.InputPricePerMillion() != nil {
		t.Errorf("borrowed = %+v", m)
	}
	m, _, err = ResolveModel("llama3", "ollama", true, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if m.Metadata["borrowed_from"] != nil || m.Name != "Llama3" {
		t.Errorf("default = %+v", m)
	}
}
