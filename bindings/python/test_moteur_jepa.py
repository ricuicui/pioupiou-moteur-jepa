# © 2026 Tony dev web. SPDX-License-Identifier: MIT
"""Tests of the Python bindings, checked against the plain-Python reference of the spec.

    cargo build --release
    target/release/jepa-gguf new-test -o models/jepa-test-f16.gguf
    python3 bindings/python/test_moteur_jepa.py
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import moteur_jepa  # noqa: E402
import reference_jepa  # noqa: E402

MODEL = os.environ.get("JEPA_TEST_MODEL", os.path.join(ROOT, "models", "jepa-test-f16.gguf"))
TEXTS = [
    "Le chat dort sur le canapé.",
    "Été 2024 : 3 × 4 = 12 ?",
    "Où est la gare ? Je cherche le quai n°5, s'il vous plaît.",
    "ÇA MARCHE ! naïve façade, Ñandú, Σίσυφος",
    "",
    "   ...   ",
    " ".join("mot%d" % i for i in range(100)),
    "Ne mets pas le mode sombre, mets le clair. Paul n'appelle jamais Marie.",
    "Il reste 3,50 € et 12 pommes ; 007, 1.000.000 et 123456789012345 ou 2.",
    "12.",
]


class Bindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = moteur_jepa.Model(MODEL)
        cls.meta, cls.tensors = reference_jepa.read_gguf(MODEL)

    def test_info(self):
        self.assertEqual(self.m.n_embd, self.meta["jepa.embedding_length"])
        self.assertEqual(self.m.meta("general.architecture"), "jepa")
        self.assertIsNone(self.m.meta("no.such.key"))
        self.assertTrue(moteur_jepa.version())

    def test_tokenizer_matches_spec(self):
        for t in TEXTS:
            got = [(b, round(w, 6)) for b, w in self.m.tokenize(t)]
            want = [(b, round(w, 6)) for b, w in reference_jepa.tokenize(self.meta, t)]
            self.assertEqual(got, want, t)

    def test_encoder_matches_spec(self):
        for t in TEXTS:
            got = self.m.encode(t, normalize=False)
            want = reference_jepa.encode(self.meta, self.tensors, t)
            self.assertEqual(len(got), len(want))
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, delta=1e-4, msg=t)

    def test_predictor_matches_spec(self):
        if not self.m.has_predictor:
            self.skipTest("no predictor")
        z = self.m.encode(TEXTS[0], normalize=False)
        for a, b in zip(self.m.predict(z), reference_jepa.predict(self.tensors, z)):
            self.assertAlmostEqual(a, b, delta=1e-4)

    def test_batch_and_normalize(self):
        vs = self.m.encode_batch(TEXTS, threads=3)
        for t, v in zip(TEXTS, vs):
            self.assertEqual(v, self.m.encode(t))
            # A text without features gives W2·tanh(b1) + b2, zero for the test model (zero
            # biases); a zero vector stays zero.
            self.assertAlmostEqual(sum(x * x for x in v), 1.0 if any(v) else 0.0, places=5)
        self.assertEqual(self.m.encode_batch([]), [])

    def test_long_text(self):
        long = " ".join(TEXTS[:4]) * 10
        a = self.m.encode(long, long_text=True)
        self.assertNotEqual(a, self.m.encode(long))
        self.assertEqual(self.m.encode(TEXTS[0], long_text=True), self.m.encode(TEXTS[0]))
        self.assertEqual(self.m.encode_batch([long, TEXTS[0]], long_text=True)[0], a)

    def test_from_bytes_and_errors(self):
        with open(MODEL, "rb") as f:
            data = f.read()
        m2 = moteur_jepa.Model(data)
        self.assertEqual(m2.encode(TEXTS[0]), self.m.encode(TEXTS[0]))
        with self.assertRaises(moteur_jepa.JepaError):
            moteur_jepa.Model(data[:100])
        with self.assertRaises(moteur_jepa.JepaError):
            moteur_jepa.Model("/no/such/file.gguf")


if __name__ == "__main__":
    unittest.main(verbosity=2)
