// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! **Pioupiou moteur JEPA** (`pioupiou-moteur-jepa`): a CPU inference engine for JEPA text encoders stored as GGUF files.
//!
//! ```no_run
//! let model = moteur_jepa::Model::load("model.gguf".as_ref()).unwrap();
//! let a = model.encode("The cat sleeps on the sofa");
//! let b = model.encode("A cat is napping on the couch");
//! println!("{}", moteur_jepa::math::cosine(&a, &b));
//! ```
//!
//! Modules: [`gguf`] (file reader and writer), [`tokenizer`] (hashed features), [`model`]
//! (encoder and predictor), [`ffi`] (the C API declared in `include/jepa.h`).

pub mod ffi;
pub mod gguf;
pub mod half;
pub mod math;
pub mod model;
#[cfg(feature = "server")]
pub mod server;
pub mod tokenizer;

pub use model::{Hparams, Model, Weights};
pub use tokenizer::{Feature, Tokenizer, TokenizerConfig};

/// Version of this crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
