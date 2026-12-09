// © 2026 Tony dev web. SPDX-License-Identifier: MIT
package jepa

import "testing"

// go test (needs target/release/libmoteur_jepa and models/jepa-test-f16.gguf, see the README).
func TestModel(t *testing.T) {
	m, err := Load("../../models/jepa-test-f16.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	a, err := m.Encode("Le chat dort", true, false)
	if err != nil || len(a) != m.NEmbd {
		t.Fatal(err)
	}
	vs, err := m.EncodeBatch([]string{"Le chat dort", "Il pleut"}, 2, true, false)
	if err != nil || len(vs) != 2 {
		t.Fatal(err)
	}
	for i := range a {
		if a[i] != vs[0][i] {
			t.Fatal("batch differs from single")
		}
	}
	if name, ok := m.Meta("general.architecture"); !ok || name != "jepa" {
		t.Fatal("bad metadata")
	}
	if f, err := m.Tokenize("Été 2024"); err != nil || len(f) != 10 {
		t.Fatal("bad features", f, err)
	}
	if _, err := Load("/no/such/file.gguf"); err == nil {
		t.Fatal("loading a missing file must fail")
	}
}
