// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! Robustness: damaged GGUF files and arbitrary texts must give errors or results, never a
//! panic, a hang or a huge allocation. Deterministic (a fixed seed), so failures reproduce.

use moteur_jepa::gguf::{Gguf, TensorType, Value};
use moteur_jepa::{Hparams, Model, Tokenizer, TokenizerConfig, Weights};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn small_model() -> Vec<u8> {
    let hp = Hparams { tokenizer: TokenizerConfig { hash_bits: 6, max_words: 8, ..TokenizerConfig::extended() }, n_feat: 32, n_hidden: 8, n_embd: 4, n_pred_hidden: Some(4) };
    Weights::random(hp, 3).to_gguf("fuzz", TensorType::F16, TensorType::F32).unwrap().to_bytes().unwrap()
}

/// Loads, and if that works, encodes and predicts: none of it may panic.
fn exercise(bytes: Vec<u8>) {
    if let Ok(m) = Model::from_bytes(bytes) {
        for t in ["", "Le chat dort.", "ne pas 3,5 x 12 ; 007", "ÉTÉ €€€ ??? ×÷"] {
            let z = m.encode(t);
            assert_eq!(z.len(), m.n_embd());
            let _ = m.encode_document(&t.repeat(20));
            let _ = m.predict(&z);
        }
    }
}

#[test]
fn every_truncation() {
    let good = small_model();
    assert!(Model::from_bytes(good.clone()).is_ok());
    for n in 0..good.len() {
        exercise(good[..n].to_vec());
    }
}

#[test]
fn random_mutations() {
    let good = small_model();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for _ in 0..20_000 {
        let mut b = good.clone();
        for _ in 0..1 + rng.below(8) {
            let i = rng.below(b.len());
            match rng.below(4) {
                0 => b[i] ^= 1 << rng.below(8),
                1 => b[i] = rng.next() as u8,
                // Large values in length and count fields.
                2 => {
                    let end = (i + 8).min(b.len());
                    b[i..end].fill(0xff);
                }
                _ => {
                    let end = (i + 8).min(b.len());
                    b[i..end].fill(0);
                }
            }
        }
        exercise(b);
    }
}

#[test]
fn hostile_metadata() {
    // A valid file whose sizes say something else, or absurd tokenizer settings.
    let cases: Vec<(&str, Value)> = vec![
        ("jepa.tokenizer.hash_bits", Value::U64(1 << 40)),
        ("jepa.tokenizer.hash_bits", Value::U32(0)),
        ("jepa.tokenizer.max_words", Value::U64(u64::MAX)),
        ("jepa.tokenizer.max_words", Value::U32(0)),
        ("jepa.embedding_length", Value::U64(u64::MAX)),
        ("jepa.feature_length", Value::U32(0)),
        ("jepa.encoder.hidden_length", Value::I32(-1)),
        ("jepa.predictor.hidden_length", Value::U64(1 << 50)),
        ("jepa.tokenizer.features", Value::strings(&["word", "telepathy"])),
        ("jepa.tokenizer.negation.words", Value::U32(3)),
        ("jepa.tokenizer.negation.scope", Value::U64(u64::MAX)),
        ("jepa.tokenizer.ordered_pair.max_distance", Value::U32(1000)),
        ("jepa.tokenizer.word.weight", Value::String("heavy".into())),
        ("general.alignment", Value::U32(3)),
        ("general.architecture", Value::String("llama".into())),
    ];
    for (k, v) in cases {
        let g = Gguf::from_bytes(small_model()).unwrap();
        let mut w = moteur_jepa::model::quantize(&g, TensorType::F32).unwrap();
        w.set(k, v.clone());
        let r = w.to_bytes().map(Model::from_bytes);
        assert!(!matches!(r, Ok(Ok(_))), "{k} = {v:?} was accepted");
    }
}

#[test]
fn random_texts() {
    let t = Tokenizer::new(TokenizerConfig { hash_bits: 12, max_words: 16, ..TokenizerConfig::extended() }).unwrap();
    let alphabet: Vec<char> = "aZé9 .,;:!?\n\t€×÷0123456789'-İıΣσßﬁ\u{301}\u{200b}🙂中文".chars().collect();
    let mut rng = Rng(42);
    for _ in 0..20_000 {
        let n = rng.below(200);
        let s: String = (0..n).map(|_| if rng.below(10) == 0 { char::from_u32(rng.below(0x11_0000) as u32).unwrap_or('?') } else { alphabet[rng.below(alphabet.len())] }).collect();
        for f in t.tokenize(&s) {
            assert!(f.bucket < 4096);
        }
        assert!(t.count_words(&s) <= 17);
    }
}
