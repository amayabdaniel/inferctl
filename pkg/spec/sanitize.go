package spec

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/amayabdaniel/inferctl/pkg/models"
)

var (
	// safeNamePattern allows only DNS-compatible names.
	safeNamePattern = regexp.MustCompile(`^[a-z0-9][a-z0-9\-]{0,62}[a-z0-9]$`)

	// pathTraversalPattern detects path traversal attempts.
	pathTraversalPattern = regexp.MustCompile(`\.\./|\.\.\\`)

	// shellInjectionChars that should never appear in model names or identifiers.
	shellInjectionChars = regexp.MustCompile("[;|&`$(){}\\[\\]<>!]")
)

// A reservedEnvVars allowlist (PATH, HOME, USER, SHELL, LD_PRELOAD,
// LD_LIBRARY_PATH) used to live here, commented "that specs should not
// override". Nothing read it: ModelSpec has no env field, inferctl emits
// no env into any manifest, and Load's KnownFields(true) refuses an
// `env:` key at parse time -- so the surface the list guarded does not
// exist, and the protection operators actually have is the strict
// decoder, pinned by TestLoad_RejectsEnvBlock_NoEnvSurfaceExists in
// model_test.go. Keeping the map would have been a guard that reads as
// enforcement in review while enforcing nothing. If env support lands,
// re-add the list WITH a validateEnv call in Sanitize and a test that
// drives a reserved name through it; the list alone is not the control.

// Sanitize performs deep validation and sanitization of a ModelSpec
// beyond basic field validation. Catches security issues.
func (s *ModelSpec) Sanitize() error {
	if err := validateName(s.Name, "name"); err != nil {
		return err
	}

	if err := validateModelRef(s.Model); err != nil {
		return err
	}

	if s.Quantization != "" {
		if err := validateQuantization(s.Quantization); err != nil {
			return err
		}
	}

	for i, tool := range s.Tools {
		if err := validateToolSpec(tool, i); err != nil {
			return err
		}
	}

	if s.PromptTemplate != "" {
		if err := validatePromptTemplate(s.PromptTemplate); err != nil {
			return err
		}
	}

	if err := validateCriticality(s.Security.Criticality); err != nil {
		return err
	}

	return nil
}

// validateCriticality accepts the three InferenceModel CRD values or an
// empty string (which means "omit the field, defer to the CRD default").
// Strict decoding catches a misspelled KEY like `critcality:`; this
// catches a misspelled VALUE like `criticality: Stanadard`.
func validateCriticality(c string) error {
	switch c {
	case "", "Critical", "Standard", "Sheddable":
		return nil
	}
	return fmt.Errorf("security.criticality %q is not a valid InferenceModel classification (must be Critical, Standard, Sheddable, or omitted)", c)
}

func validateName(name, field string) error {
	if !safeNamePattern.MatchString(name) {
		return fmt.Errorf("%s %q is not a valid DNS-compatible name (lowercase alphanumeric and hyphens only)", field, name)
	}
	return nil
}

func validateModelRef(model string) error {
	if pathTraversalPattern.MatchString(model) {
		return fmt.Errorf("model reference %q contains path traversal", model)
	}
	if shellInjectionChars.MatchString(model) {
		return fmt.Errorf("model reference %q contains disallowed characters", model)
	}
	if len(model) > 256 {
		return fmt.Errorf("model reference exceeds 256 characters")
	}
	return nil
}

// validateQuantization accepts any quantization scheme listed in
// models.QuantizationBytes (the canonical map that also drives VRAM
// estimation). Keeping the allowlist in that one map prevents the
// sanitize-allows-but-Simulate-silently-defaults-to-fp16 drift — see
// the godoc on QuantizationBytes.
func validateQuantization(q string) error {
	if _, ok := models.QuantizationBytes[strings.ToLower(q)]; !ok {
		return fmt.Errorf("unsupported quantization %q", q)
	}
	return nil
}

func validateToolSpec(tool ToolSpec, index int) error {
	if tool.Name == "" {
		return fmt.Errorf("tool[%d] has empty name", index)
	}
	if shellInjectionChars.MatchString(tool.Name) {
		return fmt.Errorf("tool[%d] name %q contains disallowed characters", index, tool.Name)
	}
	if tool.Endpoint != "" {
		if !strings.HasPrefix(tool.Endpoint, "http://") && !strings.HasPrefix(tool.Endpoint, "https://") {
			return fmt.Errorf("tool[%d] endpoint must be http:// or https://", index)
		}
		if pathTraversalPattern.MatchString(tool.Endpoint) {
			return fmt.Errorf("tool[%d] endpoint contains path traversal", index)
		}
	}
	return nil
}

func validatePromptTemplate(tmpl string) error {
	if len(tmpl) > 10000 {
		return fmt.Errorf("prompt_template exceeds 10000 character limit")
	}
	if shellInjectionChars.MatchString(tmpl) {
		return fmt.Errorf("prompt_template contains disallowed shell characters")
	}
	return nil
}
