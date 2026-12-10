package spec

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoad_ValidSpec(t *testing.T) {
	yaml := `
name: support-chat
model: qwen3:8b
context_length: 8192
quantization: q4_k_m
prompt_template: "You are a helpful assistant."
observability:
  metrics: true
scaling:
  min_replicas: 1
  max_replicas: 4
  target_tokens_per_second: 500
resources:
  gpu: nvidia-l4
  gpu_count: 1
  memory_mi: 16384
  cpu_cores: 4
security:
  criticality: Standard
`
	path := writeTempFile(t, yaml)
	spec, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if spec.Name != "support-chat" {
		t.Errorf("expected name support-chat, got %s", spec.Name)
	}
	if spec.Model != "qwen3:8b" {
		t.Errorf("expected model qwen3:8b, got %s", spec.Model)
	}
	if spec.ContextLength != 8192 {
		t.Errorf("expected context_length 8192, got %d", spec.ContextLength)
	}
	if spec.Scaling.MaxReplicas != 4 {
		t.Errorf("expected max_replicas 4, got %d", spec.Scaling.MaxReplicas)
	}
	if spec.Security.Criticality != "Standard" {
		t.Errorf("expected criticality Standard, got %q", spec.Security.Criticality)
	}
	if !spec.Observability.Metrics {
		t.Error("expected observability.metrics true")
	}
	if spec.Resources.GPU != "nvidia-l4" {
		t.Errorf("expected gpu nvidia-l4, got %s", spec.Resources.GPU)
	}
}

func TestLoad_MissingName(t *testing.T) {
	yaml := `model: qwen3:8b`
	path := writeTempFile(t, yaml)
	_, err := Load(path)
	if err == nil {
		t.Fatal("expected error for missing name")
	}
}

func TestLoad_MissingModel(t *testing.T) {
	yaml := `name: test`
	path := writeTempFile(t, yaml)
	_, err := Load(path)
	if err == nil {
		t.Fatal("expected error for missing model")
	}
}

func TestLoad_InvalidScaling(t *testing.T) {
	yaml := `
name: test
model: qwen3:8b
scaling:
  min_replicas: 5
  max_replicas: 2
`
	path := writeTempFile(t, yaml)
	_, err := Load(path)
	if err == nil {
		t.Fatal("expected error for max_replicas < min_replicas")
	}
}

func TestLoad_MinimalSpec(t *testing.T) {
	yaml := `
name: simple
model: llama3.3:8b
`
	path := writeTempFile(t, yaml)
	spec, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if spec.Name != "simple" {
		t.Errorf("expected name simple, got %s", spec.Name)
	}
}

func TestLoad_WithTools(t *testing.T) {
	yaml := `
name: agent
model: qwen3:8b
tools:
  - name: search
    endpoint: http://search-api/v1/query
  - name: calculator
`
	path := writeTempFile(t, yaml)
	spec, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(spec.Tools) != 2 {
		t.Fatalf("expected 2 tools, got %d", len(spec.Tools))
	}
	if spec.Tools[0].Name != "search" {
		t.Errorf("expected tool name search, got %s", spec.Tools[0].Name)
	}
}

// TestLoad_ToolSchemaIsRemovedAndFailsLoudly pins the 2026-11-23
// deletion of ToolSpec.Schema. The field was declared with
// yaml:"schema,omitempty" and tested by TestLoad_WithTools's
// `schema: '{"type": "object"}'` fixture, but every consumer under
// pkg/generate/ ignored ToolSpec entirely — tool-use wiring on the
// vLLM Deployment was never emitted — so an operator writing
// `schema:` under a tool entry got a spec that validated and
// generated manifests that ignored their JSON schema. Same shape as
// 4d5fac0's three ModelSpec deletions (Tracing + two LLM flags) and
// 5ded82f's allowed_origins: an operator-facing name promising
// behavior the runtime does not perform.
//
// Under strict decoding (Load uses KnownFields(true)) a stale
// `schema:` now fails at parse with the field name in the error
// message, so an operator migrating a config sees exactly which
// line to delete. Pattern-mates
// TestLoad_AllowedOriginsIsRemovedAndFailsLoudly for the sibling
// class.
func TestLoad_ToolSchemaIsRemovedAndFailsLoudly(t *testing.T) {
	yaml := `
name: agent
model: qwen3:8b
tools:
  - name: search
    endpoint: http://search-api/v1/query
    schema: '{"type": "object"}'
`
	path := writeTempFile(t, yaml)
	_, err := Load(path)
	if err == nil {
		t.Fatal("expected error for removed ToolSpec.Schema field, got nil — a silent accept would reopen the declared-but-inert class the deletion closed")
	}
	if !strings.Contains(err.Error(), "schema") {
		t.Errorf("error must name the removed field so an operator can find their stale config; got: %v", err)
	}
}

func TestLoad_FileNotFound(t *testing.T) {
	_, err := Load("/nonexistent/model.yaml")
	if err == nil {
		t.Fatal("expected error for nonexistent file")
	}
}

// Strict decoding: a spec carrying an unknown key MUST fail at parse
// rather than being silently dropped. Prevents typos (`securty:`
// instead of `security:`) from producing a spec that validates,
// generates cleanly, and quietly discards the operator's intent.
func TestLoad_UnknownFieldFailsLoudly(t *testing.T) {
	path := writeTempFile(t, `
name: test
model: qwen3:8b
bogus_field: hi
`)
	_, err := Load(path)
	if err == nil {
		t.Fatal("expected error for unknown field, got nil (silent drop is the defect)")
	}
	if !strings.Contains(err.Error(), "bogus_field") {
		t.Errorf("error should name the unknown field so an operator can find it; got: %v", err)
	}
}

func TestLoad_TypoedTopLevelKeyFailsLoudly(t *testing.T) {
	// A realistic scenario: operator mistypes `security` as `securty`.
	// Before strict decoding this parsed as a spec with no security
	// block, which then generated manifests missing the entire security
	// posture the operator thought they configured.
	path := writeTempFile(t, `
name: test
model: qwen3:8b
securty:
  criticality: Standard
`)
	_, err := Load(path)
	if err == nil {
		t.Fatal("expected error for typoed security key, got nil")
	}
	if !strings.Contains(err.Error(), "securty") {
		t.Errorf("error should name the typoed key; got: %v", err)
	}
}

func writeTempFile(t *testing.T, content string) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "model.yaml")
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		t.Fatalf("writing temp file: %v", err)
	}
	return path
}

// TestLoad_RejectsEnvBlock_NoEnvSurfaceExists pins the mechanism that
// actually refuses environment variables in a spec, now that the inert
// reservedEnvVars allowlist is gone from sanitize.go. The allowlist
// named PATH/HOME/USER/SHELL/LD_PRELOAD/LD_LIBRARY_PATH and had zero
// readers: ModelSpec has no env field and inferctl emits no env into
// any manifest, so the real control is Load's KnownFields(true), which
// rejects the key outright.
//
// Both halves matter. The reserved name is rejected for the same reason
// an innocuous one is — because there is no env surface at all, not
// because the name is on a list — so the test asserts both, and the
// error must name the field either way. If env support is ever added,
// this test fails on the plain `env:` case and that failure is the
// reminder to reintroduce the reserved-name check WITH a consumer in
// Sanitize rather than as a map nothing calls.
func TestLoad_RejectsEnvBlock_NoEnvSurfaceExists(t *testing.T) {
	cases := map[string]string{
		"reserved name": `
name: test
model: qwen3:8b
env:
  LD_PRELOAD: /tmp/evil.so
`,
		"innocuous name": `
name: test
model: qwen3:8b
env:
  MY_FLAG: "1"
`,
	}
	for label, yaml := range cases {
		path := writeTempFile(t, yaml)
		_, err := Load(path)
		if err == nil {
			t.Fatalf("%s: a spec with an env block loaded without error — inferctl has no env surface, so this key must be refused at parse", label)
		}
		if !strings.Contains(err.Error(), "env") {
			t.Errorf("%s: error must name the offending field; got: %v", label, err)
		}
	}
}
