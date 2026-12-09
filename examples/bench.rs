// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! Encoding speed on a random model of a realistic size (2^17 buckets × 128, 384, 256):
//!
//!     cargo run --release --example bench

use std::time::Instant;

use moteur_jepa::gguf::TensorType;
use moteur_jepa::{Hparams, Model, TokenizerConfig, Weights};

fn main() {
    let hp = Hparams { tokenizer: TokenizerConfig { hash_bits: 17, ..Default::default() }, n_feat: 128, n_hidden: 384, n_embd: 256, n_pred_hidden: Some(512) };
    let bytes = Weights::random(hp, 1).to_gguf("bench", TensorType::F16, TensorType::F16).unwrap().to_bytes().unwrap();
    let size = bytes.len();
    let t = Instant::now();
    let m = Model::from_bytes(bytes).unwrap();
    println!("model: {:.1} MB, {} parameters, loaded in {:.1} ms", size as f64 / 1e6, m.n_params(), t.elapsed().as_secs_f64() * 1e3);
    let texts: Vec<String> = (0..20_000).map(|i| format!("Phrase de test numéro {i} : le chat dort sur le canapé du salon, près de la fenêtre.")).collect();
    let n_feat: usize = texts.iter().take(100).map(|t| m.tokenize(t).len()).sum::<usize>() / 100;
    let t = Instant::now();
    let feats: Vec<_> = texts.iter().take(5_000).map(|s| m.tokenize(s)).collect();
    let tok = t.elapsed().as_secs_f64() / 5_000.0;
    let t = Instant::now();
    for f in &feats {
        std::hint::black_box(m.encode_features(f));
    }
    let enc = t.elapsed().as_secs_f64() / 5_000.0;
    let t = Instant::now();
    for _ in 0..5_000 {
        std::hint::black_box(m.encode_features(&[]));
    }
    let dense = t.elapsed().as_secs_f64() / 5_000.0;
    println!("tokenize {:.1} µs, encode features {:.1} µs (dense layers alone {:.1} µs)", tok * 1e6, enc * 1e6, dense * 1e6);
    let t = Instant::now();
    for s in texts.iter().take(5_000) {
        std::hint::black_box(m.encode(s));
    }
    let one = t.elapsed().as_secs_f64() / 5_000.0;
    println!("one thread: {:.1} µs per text ({} features), {:.0} texts/s", one * 1e6, n_feat, 1.0 / one);
    let threads = moteur_jepa::model::effective_threads(0);
    let t = Instant::now();
    std::hint::black_box(m.encode_batch(&texts, threads, true));
    let all = t.elapsed().as_secs_f64();
    println!("{threads} threads: {:.0} texts/s", texts.len() as f64 / all);
}
