// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! A JEPA text encoder (and its optional predictor) read from a GGUF file.
//!
//! Encoder: features → weighted sum of embedding rows, scaled by `1 / sqrt(max(Σ weights, 1))`
//! → `h = tanh(W1·e + b1)` → `z = W2·h + b2`. Predictor (optional): the meaning expected next,
//! `p = W4·relu(W3·z + b3) + b4`. The layout is given in `docs/GGUF-JEPA.md`.

use std::path::Path;

use crate::gguf::{Gguf, GgufWriter, TensorInfo, TensorType, Value, decode};
use crate::math::{axpy, linear, normalize};
use crate::tokenizer::{Feature, FeatureKind, FeatureParams, Tokenizer, TokenizerConfig};

pub const ARCH: &str = "jepa";
pub const TOKENIZER_MODEL: &str = "jepa-hash";
pub const TOKENIZER_VERSION: u64 = 1;

/// Metadata keys.
pub mod keys {
    pub const ARCHITECTURE: &str = "general.architecture";
    pub const NAME: &str = "general.name";
    pub const FILE_TYPE: &str = "general.file_type";
    pub const EMBEDDING_LENGTH: &str = "jepa.embedding_length";
    pub const FEATURE_LENGTH: &str = "jepa.feature_length";
    pub const ENCODER_HIDDEN: &str = "jepa.encoder.hidden_length";
    pub const ENCODER_ACTIVATION: &str = "jepa.encoder.activation";
    pub const POOLING: &str = "jepa.pooling";
    pub const PREDICTOR_HIDDEN: &str = "jepa.predictor.hidden_length";
    pub const PREDICTOR_ACTIVATION: &str = "jepa.predictor.activation";
    pub const TOK_MODEL: &str = "jepa.tokenizer.model";
    pub const TOK_VERSION: &str = "jepa.tokenizer.version";
    pub const TOK_HASH_BITS: &str = "jepa.tokenizer.hash_bits";
    pub const TOK_MAX_WORDS: &str = "jepa.tokenizer.max_words";
    pub const TOK_FEATURES: &str = "jepa.tokenizer.features";
    pub const TOK_SYMBOLS: &str = "jepa.tokenizer.symbols";
    pub const TOK_DIGITS: &str = "jepa.tokenizer.digits_to_zero";
    pub const TOK_ACCENTS: &str = "jepa.tokenizer.fold_accents";
    pub const TOK_ORDERED_MAX_DISTANCE: &str = "jepa.tokenizer.ordered_pair.max_distance";
    pub const TOK_NEGATION_WORDS: &str = "jepa.tokenizer.negation.words";
    pub const TOK_NEGATION_SCOPE: &str = "jepa.tokenizer.negation.scope";
    pub const TOK_NEGATION_BREAKS: &str = "jepa.tokenizer.negation.breaks";
    pub const TOK_NUMBER_MAX_EXACT: &str = "jepa.tokenizer.number.max_exact";
    pub const TOK_FINALIZER: &str = "jepa.tokenizer.hash_finalizer";
    pub const TOK_FOLD_TABLE: &str = "jepa.tokenizer.fold_table";
    pub const GGML_TOK_MODEL: &str = "tokenizer.ggml.model";
}

/// Tensor names.
pub mod tensors {
    pub const TOKEN_EMBD: &str = "token_embd.weight";
    pub const ENC_FC1_W: &str = "enc.fc1.weight";
    pub const ENC_FC1_B: &str = "enc.fc1.bias";
    pub const ENC_FC2_W: &str = "enc.fc2.weight";
    pub const ENC_FC2_B: &str = "enc.fc2.bias";
    pub const PRED_FC1_W: &str = "pred.fc1.weight";
    pub const PRED_FC1_B: &str = "pred.fc1.bias";
    pub const PRED_FC2_W: &str = "pred.fc2.weight";
    pub const PRED_FC2_B: &str = "pred.fc2.bias";
}

pub const POOLING_RSQRT: &str = "weighted_sum_rsqrt";

/// The sizes of a model.
#[derive(Clone, Debug, PartialEq)]
pub struct Hparams {
    pub tokenizer: TokenizerConfig,
    /// Width of a feature embedding (`e`).
    pub n_feat: usize,
    /// Hidden layer of the encoder (`c`).
    pub n_hidden: usize,
    /// Size of the output meaning vector (`z`).
    pub n_embd: usize,
    /// Hidden layer of the predictor, when there is one.
    pub n_pred_hidden: Option<usize>,
}

/// Plain f32 weights, laid out as in the file (rows of the input size, ggml order).
#[derive(Clone, Debug)]
pub struct Weights {
    pub hp: Hparams,
    /// `n_buckets × n_feat`.
    pub token_embd: Vec<f32>,
    /// `n_hidden × n_feat`, `n_hidden`.
    pub enc_fc1: (Vec<f32>, Vec<f32>),
    /// `n_embd × n_hidden`, `n_embd`.
    pub enc_fc2: (Vec<f32>, Vec<f32>),
    /// `n_pred_hidden × n_embd`, `n_pred_hidden`, `n_embd × n_pred_hidden`, `n_embd`.
    pub predictor: Option<[Vec<f32>; 4]>,
}

/// Small deterministic generator (SplitMix64), for test models.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in [-a, a].
    fn uniform(&mut self, a: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    }
    fn vec(&mut self, n: usize, a: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform(a)).collect()
    }
}

impl Weights {
    /// Untrained random weights (Glorot uniform, zero biases). For tests only: the vectors they
    /// give carry no meaning.
    pub fn random(hp: Hparams, seed: u64) -> Weights {
        let mut r = SplitMix(seed);
        let (e, c, z) = (hp.n_feat, hp.n_hidden, hp.n_embd);
        let glorot = |a: usize, b: usize| (6.0 / (a + b) as f32).sqrt();
        let token_embd = r.vec(hp.tokenizer.n_buckets() * e, 0.87);
        let enc_fc1 = (r.vec(c * e, glorot(e, c)), vec![0.0; c]);
        let enc_fc2 = (r.vec(z * c, glorot(c, z)), vec![0.0; z]);
        let predictor = hp.n_pred_hidden.map(|p| [r.vec(p * z, glorot(z, p)), vec![0.0; p], r.vec(z * p, glorot(z, p)), vec![0.0; z]]);
        Weights { hp, token_embd, enc_fc1, enc_fc2, predictor }
    }

    /// The GGUF file for these weights: embeddings stored as `embd_type`, layers as `dense_type`.
    pub fn to_gguf(&self, name: &str, embd_type: TensorType, dense_type: TensorType) -> Result<GgufWriter, String> {
        use tensors::*;
        let hp = &self.hp;
        let (e, c, z) = (hp.n_feat, hp.n_hidden, hp.n_embd);
        let mut w = GgufWriter::new();
        w.set(keys::ARCHITECTURE, Value::String(ARCH.into()));
        w.set(keys::NAME, Value::String(name.into()));
        w.set(keys::FILE_TYPE, Value::U32(file_type(embd_type)));
        w.set(keys::EMBEDDING_LENGTH, Value::U32(z as u32));
        w.set(keys::FEATURE_LENGTH, Value::U32(e as u32));
        w.set(keys::ENCODER_HIDDEN, Value::U32(c as u32));
        w.set(keys::ENCODER_ACTIVATION, Value::String("tanh".into()));
        w.set(keys::POOLING, Value::String(POOLING_RSQRT.into()));
        if let Some(p) = hp.n_pred_hidden {
            w.set(keys::PREDICTOR_HIDDEN, Value::U32(p as u32));
            w.set(keys::PREDICTOR_ACTIVATION, Value::String("relu".into()));
        }
        let t = &hp.tokenizer;
        w.set(keys::TOK_MODEL, Value::String(TOKENIZER_MODEL.into()));
        w.set(keys::TOK_VERSION, Value::U32(TOKENIZER_VERSION as u32));
        w.set(keys::TOK_HASH_BITS, Value::U32(t.hash_bits));
        w.set(keys::TOK_MAX_WORDS, Value::U32(t.max_words as u32));
        let kinds: Vec<&str> = FeatureKind::ALL.iter().filter(|k| t.params(**k).is_some()).map(|k| k.name()).collect();
        w.set(keys::TOK_FEATURES, Value::strings(&kinds));
        for k in FeatureKind::ALL {
            if let Some(p) = t.params(k) {
                w.set(&format!("jepa.tokenizer.{k}.seed"), Value::U64(p.seed));
                w.set(&format!("jepa.tokenizer.{k}.weight"), Value::F32(p.weight));
            }
        }
        w.set(keys::TOK_SYMBOLS, Value::String(t.symbols.clone()));
        w.set(keys::TOK_DIGITS, Value::Bool(t.digits_to_zero));
        w.set(keys::TOK_ACCENTS, Value::Bool(t.fold_accents));
        if t.ordered_pair.is_some() {
            w.set(keys::TOK_ORDERED_MAX_DISTANCE, Value::U32(t.ordered_pair_max_distance as u32));
        }
        if t.negation.is_some() {
            w.set(keys::TOK_NEGATION_WORDS, Value::strings(&t.negation_words));
            w.set(keys::TOK_NEGATION_SCOPE, Value::U32(t.negation_scope as u32));
            w.set(keys::TOK_NEGATION_BREAKS, Value::String(t.negation_breaks.clone()));
        }
        if t.number.is_some() {
            w.set(keys::TOK_NUMBER_MAX_EXACT, Value::U64(t.number_max_exact));
        }
        if !t.finalizer {
            w.set(keys::TOK_FINALIZER, Value::String("none".into()));
        }
        if let Some(table) = &t.fold_table {
            w.set(keys::TOK_FOLD_TABLE, Value::String(table.iter().flat_map(|(a, b)| [*a, *b]).collect()));
        }
        w.set(keys::GGML_TOK_MODEL, Value::String(TOKENIZER_MODEL.into()));
        // Biases stay F32 (as in llama.cpp): they are tiny and keep the results closer.
        w.add_tensor(TOKEN_EMBD, &[e, t.n_buckets()], embd_type, &self.token_embd)?;
        w.add_tensor(ENC_FC1_W, &[e, c], dense_type, &self.enc_fc1.0)?;
        w.add_tensor(ENC_FC1_B, &[c], TensorType::F32, &self.enc_fc1.1)?;
        w.add_tensor(ENC_FC2_W, &[c, z], dense_type, &self.enc_fc2.0)?;
        w.add_tensor(ENC_FC2_B, &[z], TensorType::F32, &self.enc_fc2.1)?;
        if let (Some(p), Some(pw)) = (hp.n_pred_hidden, &self.predictor) {
            w.add_tensor(PRED_FC1_W, &[z, p], dense_type, &pw[0])?;
            w.add_tensor(PRED_FC1_B, &[p], TensorType::F32, &pw[1])?;
            w.add_tensor(PRED_FC2_W, &[p, z], dense_type, &pw[2])?;
            w.add_tensor(PRED_FC2_B, &[z], TensorType::F32, &pw[3])?;
        }
        Ok(w)
    }
}

/// A loaded model. Embedding rows stay in the (mapped) file and are decoded on use; the dense
/// layers are decoded to f32 once, at load time.
pub struct Model {
    gguf: Gguf,
    hp: Hparams,
    tokenizer: Tokenizer,
    embd: TensorInfo,
    row_bytes: usize,
    enc_fc1: (Vec<f32>, Vec<f32>),
    enc_fc2: (Vec<f32>, Vec<f32>),
    predictor: Option<[Vec<f32>; 4]>,
}

fn read_tokenizer(g: &Gguf) -> Result<TokenizerConfig, String> {
    match g.get_str(keys::TOK_MODEL) {
        Some(TOKENIZER_MODEL) => {}
        Some(m) => return Err(format!("unsupported tokenizer model {m:?} (expected {TOKENIZER_MODEL:?})")),
        None => return Err(format!("missing metadata {}", keys::TOK_MODEL)),
    }
    let version = g.get_u64(keys::TOK_VERSION).unwrap_or(TOKENIZER_VERSION);
    if version != TOKENIZER_VERSION {
        return Err(format!("unsupported tokenizer version {version}"));
    }
    let mut cfg = TokenizerConfig {
        hash_bits: u32::try_from(g.require_u64(keys::TOK_HASH_BITS)?).unwrap_or(u32::MAX),
        max_words: usize::try_from(g.require_u64(keys::TOK_MAX_WORDS)?).unwrap_or(usize::MAX),
        word: None,
        trigram: None,
        pair: None,
        symbol: None,
        symbols: String::new(),
        negation_words: Vec::new(),
        ..TokenizerConfig::default()
    };
    let features = g.get(keys::TOK_FEATURES).and_then(|v| v.as_array()).ok_or_else(|| format!("missing metadata {}", keys::TOK_FEATURES))?;
    for f in features {
        let name = f.as_str().ok_or_else(|| format!("{} must be an array of strings", keys::TOK_FEATURES))?;
        let k = FeatureKind::from_name(name).ok_or_else(|| format!("unsupported tokenizer feature {name:?}"))?;
        let seed = g.require_u64(&format!("jepa.tokenizer.{k}.seed"))?;
        let wkey = format!("jepa.tokenizer.{k}.weight");
        let weight = g.get(&wkey).and_then(|v| v.as_f64()).ok_or_else(|| format!("missing metadata {wkey}"))? as f32;
        *cfg.params_mut(k) = Some(FeatureParams { seed, weight });
    }
    match g.get(keys::TOK_FINALIZER).map(|v| v.as_str()) {
        None | Some(Some("fmix64")) => {}
        Some(Some("none")) => cfg.finalizer = false,
        _ => return Err(format!("{} must be \"fmix64\" or \"none\"", keys::TOK_FINALIZER)),
    }
    if let Some(v) = g.get(keys::TOK_FOLD_TABLE) {
        let chars: Vec<char> = v.as_str().ok_or_else(|| format!("{} must be a string", keys::TOK_FOLD_TABLE))?.chars().collect();
        if chars.len() % 2 != 0 {
            return Err(format!("{} must hold pairs of characters", keys::TOK_FOLD_TABLE));
        }
        cfg.fold_table = Some(chars.chunks(2).map(|p| (p[0], p[1])).collect());
    }
    if cfg.symbol.is_some() {
        cfg.symbols = g.get_str(keys::TOK_SYMBOLS).ok_or_else(|| format!("missing metadata {}", keys::TOK_SYMBOLS))?.to_string();
    }
    if let Some(v) = g.get(keys::TOK_DIGITS) {
        cfg.digits_to_zero = v.as_bool().ok_or_else(|| format!("{} must be a boolean", keys::TOK_DIGITS))?;
    }
    if let Some(v) = g.get(keys::TOK_ACCENTS) {
        cfg.fold_accents = v.as_bool().ok_or_else(|| format!("{} must be a boolean", keys::TOK_ACCENTS))?;
    }
    let small = |key: &str, max: u64| -> Result<Option<u64>, String> {
        match g.get(key) {
            None => Ok(None),
            Some(v) => match v.as_u64() {
                Some(n) if n <= max => Ok(Some(n)),
                _ => Err(format!("{key} must be an integer up to {max}")),
            },
        }
    };
    if cfg.ordered_pair.is_some()
        && let Some(n) = small(keys::TOK_ORDERED_MAX_DISTANCE, 16)?
    {
        cfg.ordered_pair_max_distance = n as usize;
    }
    if cfg.negation.is_some() {
        let words = g.get(keys::TOK_NEGATION_WORDS).and_then(|v| v.as_array()).ok_or_else(|| format!("missing metadata {}", keys::TOK_NEGATION_WORDS))?;
        cfg.negation_words = words
            .iter()
            .map(|w| w.as_str().map(str::to_string).ok_or_else(|| format!("{} must be an array of strings", keys::TOK_NEGATION_WORDS)))
            .collect::<Result<_, _>>()?;
        if let Some(n) = small(keys::TOK_NEGATION_SCOPE, 1 << 16)? {
            cfg.negation_scope = n as usize;
        }
        if let Some(v) = g.get(keys::TOK_NEGATION_BREAKS) {
            cfg.negation_breaks = v.as_str().ok_or_else(|| format!("{} must be a string", keys::TOK_NEGATION_BREAKS))?.to_string();
        }
    }
    if cfg.number.is_some()
        && let Some(n) = small(keys::TOK_NUMBER_MAX_EXACT, u64::MAX)?
    {
        cfg.number_max_exact = n;
    }
    cfg.validate()?;
    Ok(cfg)
}

fn expect_str(g: &Gguf, key: &str, want: &str) -> Result<(), String> {
    match g.get_str(key) {
        None => Ok(()),
        Some(v) if v == want => Ok(()),
        Some(v) => Err(format!("unsupported {key} {v:?} (this engine knows {want:?})")),
    }
}

impl Model {
    pub fn load(path: &Path) -> Result<Model, String> {
        Model::from_gguf(Gguf::open(path)?)
    }

    /// Loads a model from the bytes of a GGUF file (for instance decrypted by the host).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Model, String> {
        Model::from_gguf(Gguf::from_bytes(bytes)?)
    }

    pub fn from_gguf(g: Gguf) -> Result<Model, String> {
        use tensors::*;
        match g.get_str(keys::ARCHITECTURE) {
            Some(ARCH) => {}
            Some("pioupiou-jepa") => {
                return Err("this is the full Pioupiou JEPA model, not a single JEPA encoder: run it with the Rust engine shipped with it \
                            (https://github.com/ricuicui/pioupiou-jepa) / c'est le modèle Pioupiou JEPA complet, pas un encodeur JEPA seul : \
                            lancez-le avec le moteur Rust fourni avec lui (https://github.com/ricuicui/pioupiou-jepa)"
                    .into())
            }
            Some(a) => return Err(format!("this is a {a:?} model, not a JEPA encoder")),
            None => return Err(format!("missing metadata {}", keys::ARCHITECTURE)),
        }
        expect_str(&g, keys::ENCODER_ACTIVATION, "tanh")?;
        expect_str(&g, keys::POOLING, POOLING_RSQRT)?;
        let tokenizer_cfg = read_tokenizer(&g)?;
        let size = |key: &str| -> Result<usize, String> { usize::try_from(g.require_u64(key)?).map_err(|_| format!("{key} is too large")) };
        let n_embd = size(keys::EMBEDDING_LENGTH)?;
        let n_feat = size(keys::FEATURE_LENGTH)?;
        let n_hidden = size(keys::ENCODER_HIDDEN)?;
        let n_pred_hidden = match g.get(keys::PREDICTOR_HIDDEN) {
            None => None,
            Some(_) => Some(size(keys::PREDICTOR_HIDDEN)?),
        };
        if n_pred_hidden.is_some() {
            expect_str(&g, keys::PREDICTOR_ACTIVATION, "relu")?;
        }
        if n_embd == 0 || n_feat == 0 || n_hidden == 0 || n_pred_hidden == Some(0) {
            return Err("model sizes must not be zero".into());
        }
        let hp = Hparams { tokenizer: tokenizer_cfg.clone(), n_feat, n_hidden, n_embd, n_pred_hidden };

        let tensor = |name: &str, dims: &[usize]| -> Result<&TensorInfo, String> {
            let t = g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
            if t.dims != dims {
                return Err(format!("tensor {name} has shape {:?}, expected {dims:?}", t.dims));
            }
            if t.ttype.block().is_none() {
                return Err(format!("tensor {name}: {} is not supported", t.ttype.name()));
            }
            Ok(t)
        };
        let dense = |name: &str, dims: &[usize]| -> Result<Vec<f32>, String> { g.tensor_f32(tensor(name, dims)?) };

        let embd = tensor(TOKEN_EMBD, &[n_feat, tokenizer_cfg.n_buckets()])?.clone();
        let row_bytes = embd.ttype.size_of(n_feat).ok_or_else(|| format!("{TOKEN_EMBD}: a row of {n_feat} does not fill whole {} blocks", embd.ttype.name()))?;
        let enc_fc1 = (dense(ENC_FC1_W, &[n_feat, n_hidden])?, dense(ENC_FC1_B, &[n_hidden])?);
        let enc_fc2 = (dense(ENC_FC2_W, &[n_hidden, n_embd])?, dense(ENC_FC2_B, &[n_embd])?);
        let predictor = match n_pred_hidden {
            Some(p) => Some([dense(PRED_FC1_W, &[n_embd, p])?, dense(PRED_FC1_B, &[p])?, dense(PRED_FC2_W, &[p, n_embd])?, dense(PRED_FC2_B, &[n_embd])?]),
            None => None,
        };
        let tokenizer = Tokenizer::new(tokenizer_cfg)?;
        Ok(Model { gguf: g, hp, tokenizer, embd, row_bytes, enc_fc1, enc_fc2, predictor })
    }

    pub fn hparams(&self) -> &Hparams {
        &self.hp
    }

    /// Size of the vectors `encode` returns.
    pub fn n_embd(&self) -> usize {
        self.hp.n_embd
    }

    pub fn has_predictor(&self) -> bool {
        self.predictor.is_some()
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn gguf(&self) -> &Gguf {
        &self.gguf
    }

    pub fn name(&self) -> Option<&str> {
        self.gguf.get_str(keys::NAME)
    }

    /// Total parameter count.
    pub fn n_params(&self) -> usize {
        self.gguf.tensors.iter().map(|t| t.n_elements()).sum()
    }

    /// The features of a text (the "tokens" of this model).
    pub fn tokenize(&self, text: &str) -> Vec<Feature> {
        self.tokenizer.tokenize(text)
    }

    /// The pooled feature embedding `e` of a list of features.
    fn pool(&self, features: &[Feature]) -> Vec<f32> {
        let e = self.hp.n_feat;
        let total: f32 = features.iter().map(|f| f.weight).sum();
        let s = 1.0 / total.max(1.0).sqrt();
        let mut out = vec![0.0f32; e];
        let bytes = self.gguf.tensor_bytes(&self.embd);
        let mut row = vec![0.0f32; e];
        for f in features {
            let r = &bytes[f.bucket as usize * self.row_bytes..(f.bucket as usize + 1) * self.row_bytes];
            let a = f.weight * s;
            match self.embd.ttype {
                TensorType::F16 => crate::math::axpy_f16(&mut out, a, r),
                t => {
                    decode(t, r, &mut row).expect("checked at load");
                    axpy(&mut out, a, &row);
                }
            }
        }
        out
    }

    /// The meaning vector of a list of features (not normalized).
    pub fn encode_features(&self, features: &[Feature]) -> Vec<f32> {
        let e = self.pool(features);
        let mut h = vec![0.0; self.hp.n_hidden];
        linear(&self.enc_fc1.0, &self.enc_fc1.1, &e, &mut h);
        h.iter_mut().for_each(|x| *x = x.tanh());
        let mut z = vec![0.0; self.hp.n_embd];
        linear(&self.enc_fc2.0, &self.enc_fc2.1, &h, &mut z);
        z
    }

    /// The meaning vector of a text (not normalized; compare vectors with the cosine).
    pub fn encode(&self, text: &str) -> Vec<f32> {
        self.encode_features(&self.tokenize(text))
    }

    /// Encodes several texts on `n_threads` threads (0 = all cores), optionally L2-normalized.
    /// The pieces `encode_document` encodes: sentences packed together up to `max_words` words,
    /// a sentence longer than that cut between words. A text that fits gives one piece.
    pub fn chunks<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let max = self.hp.tokenizer.max_words;
        let tok = &self.tokenizer;
        // Sentences end after . ! ? … ; or a line break, when followed by a space or the end.
        let mut sentences: Vec<&str> = Vec::new();
        let mut start = 0;
        let mut it = text.char_indices().peekable();
        while let Some((i, c)) = it.next() {
            let end = i + c.len_utf8();
            let next_is_space = it.peek().is_none_or(|(_, n)| n.is_whitespace());
            if (matches!(c, '.' | '!' | '?' | '…' | ';') && next_is_space) || c == '\n' {
                sentences.push(&text[start..end]);
                start = end;
            }
        }
        if start < text.len() {
            sentences.push(&text[start..]);
        }
        // Words never span a separator, so word counts add up: pack greedily.
        let mut out: Vec<&str> = Vec::new();
        let (mut cs, mut ce, mut cw) = (0usize, 0usize, 0usize);
        let offset = |s: &str| s.as_ptr() as usize - text.as_ptr() as usize;
        let mut add = |piece: &'a str, n: usize, out: &mut Vec<&'a str>| {
            let (ps, pe) = (offset(piece), offset(piece) + piece.len());
            if cw > 0 && cw + n > max {
                out.push(text[cs..ce].trim());
                cw = 0;
            }
            if cw == 0 {
                cs = ps;
            }
            ce = pe;
            cw += n;
        };
        for s in sentences {
            let n = tok.count_words(s);
            if n < max {
                add(s, n, &mut out);
                continue;
            }
            // Too long for one piece: cut between whitespace-separated runs.
            let mut ws = 0;
            for (i, c) in s.char_indices() {
                if c.is_whitespace() {
                    let run = &s[ws..i + c.len_utf8()];
                    add(run, tok.count_words(run), &mut out);
                    ws = i + c.len_utf8();
                }
            }
            if ws < s.len() {
                let run = &s[ws..];
                add(run, tok.count_words(run), &mut out);
            }
        }
        if cw > 0 || out.is_empty() {
            out.push(text[cs..ce].trim());
        }
        out.retain(|p| !p.is_empty());
        if out.is_empty() {
            out.push(text);
        }
        out
    }

    /// The meaning vector of a text of any length: a text that fits in `max_words` words is
    /// encoded as by `encode`; a longer one is cut by `chunks`, and the unit vectors of the pieces
    /// are averaged, each weighted by its number of words (not normalized).
    pub fn encode_document(&self, text: &str) -> Vec<f32> {
        if self.tokenizer.count_words(text) < self.hp.tokenizer.max_words {
            return self.encode(text);
        }
        let mut out = vec![0.0f32; self.hp.n_embd];
        let mut total = 0.0f32;
        for piece in self.chunks(text) {
            let n = self.tokenizer.count_words(piece).max(1) as f32;
            let mut v = self.encode(piece);
            normalize(&mut v);
            axpy(&mut out, n, &v);
            total += n;
        }
        out.iter_mut().for_each(|x| *x /= total);
        out
    }

    /// Encodes several texts on `n_threads` threads (0 = all cores), optionally L2-normalized.
    /// `long` chooses how texts longer than `max_words` words are read.
    pub fn encode_batch_with<S: AsRef<str> + Sync>(&self, texts: &[S], n_threads: usize, unit: bool, long: LongText) -> Vec<Vec<f32>> {
        let n_threads = effective_threads(n_threads).min(texts.len().max(1));
        let run = |t: &S| {
            let mut v = match long {
                LongText::Truncate => self.encode(t.as_ref()),
                LongText::Chunks => self.encode_document(t.as_ref()),
            };
            if unit {
                normalize(&mut v);
            }
            v
        };
        if n_threads <= 1 || texts.len() < 2 {
            return texts.iter().map(run).collect();
        }
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); texts.len()];
        let chunk = texts.len().div_ceil(n_threads);
        std::thread::scope(|s| {
            for (ins, outs) in texts.chunks(chunk).zip(out.chunks_mut(chunk)) {
                s.spawn(move || {
                    for (t, o) in ins.iter().zip(outs) {
                        *o = run(t);
                    }
                });
            }
        });
        out
    }

    /// Encodes several texts on `n_threads` threads (0 = all cores), optionally L2-normalized;
    /// long texts are cut at `max_words` words, as the specification says.
    pub fn encode_batch<S: AsRef<str> + Sync>(&self, texts: &[S], n_threads: usize, unit: bool) -> Vec<Vec<f32>> {
        self.encode_batch_with(texts, n_threads, unit, LongText::Truncate)
    }

    /// The predictor: the meaning expected to follow `z`.
    pub fn predict(&self, z: &[f32]) -> Result<Vec<f32>, String> {
        let p = self.predictor.as_ref().ok_or("this model has no predictor")?;
        if z.len() != self.hp.n_embd {
            return Err(format!("the predictor reads vectors of {} numbers, got {}", self.hp.n_embd, z.len()));
        }
        let mut h = vec![0.0; p[1].len()];
        linear(&p[0], &p[1], z, &mut h);
        h.iter_mut().for_each(|x| *x = x.max(0.0));
        let mut out = vec![0.0; self.hp.n_embd];
        linear(&p[2], &p[3], &h, &mut out);
        Ok(out)
    }
}

/// llama.cpp file types: 0 = all F32, 1 = mostly F16, 2 = mostly Q4_0, 7 = mostly Q8_0.
pub fn file_type(t: TensorType) -> u32 {
    match t {
        TensorType::F32 => 0,
        TensorType::Q4_0 => 2,
        TensorType::Q8_0 => 7,
        _ => 1,
    }
}

/// A copy of a GGUF file with its weight matrices (and embedding table) stored as `t`. Biases
/// and one-dimensional tensors stay F32; every metadata entry is kept (`general.file_type` is
/// updated). Quantizing to Q8_0 or Q4_0 needs rows whose length is a multiple of 32.
pub fn quantize(g: &Gguf, t: TensorType) -> Result<GgufWriter, String> {
    let mut w = GgufWriter::new();
    for (k, v) in &g.metadata {
        w.set(k, v.clone());
    }
    w.set(keys::FILE_TYPE, Value::U32(file_type(t)));
    for info in &g.tensors {
        let data = g.tensor_f32(info)?;
        let target = if info.dims.len() >= 2 { t } else { TensorType::F32 };
        if target.size_of(info.dims[0]).is_none() {
            return Err(format!("tensor {}: rows of {} cannot be stored as {} (multiple of 32 needed)", info.name, info.dims[0], target.name()));
        }
        w.add_tensor(&info.name, &info.dims, target, &data)?;
    }
    Ok(w)
}

/// How texts longer than `max_words` words are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LongText {
    /// Only the first `max_words` words count (the specification's encoder).
    Truncate,
    /// The text is cut into pieces whose vectors are averaged (`Model::encode_document`).
    Chunks,
}

impl LongText {
    pub fn parse(s: &str) -> Option<LongText> {
        match s {
            "truncate" => Some(LongText::Truncate),
            "chunks" => Some(LongText::Chunks),
            _ => None,
        }
    }
}

/// `0` means every available core.
pub fn effective_threads(n: usize) -> usize {
    if n > 0 { n } else { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{cosine, dot};

    fn small(pred: bool) -> Hparams {
        Hparams { tokenizer: TokenizerConfig { hash_bits: 10, ..Default::default() }, n_feat: 16, n_hidden: 24, n_embd: 8, n_pred_hidden: pred.then_some(12) }
    }

    /// The same computation written out naively, from the f32 weights.
    fn reference(w: &Weights, text: &str) -> Vec<f32> {
        let tok = Tokenizer::new(w.hp.tokenizer.clone()).unwrap();
        let f = tok.tokenize(text);
        let e = w.hp.n_feat;
        let s = 1.0 / f.iter().map(|x| x.weight).sum::<f32>().max(1.0).sqrt();
        let mut pooled = vec![0.0; e];
        for x in &f {
            for j in 0..e {
                pooled[j] += x.weight * s * w.token_embd[x.bucket as usize * e + j];
            }
        }
        let h: Vec<f32> = (0..w.hp.n_hidden).map(|k| (w.enc_fc1.1[k] + dot(&w.enc_fc1.0[k * e..(k + 1) * e], &pooled)).tanh()).collect();
        let c = w.hp.n_hidden;
        (0..w.hp.n_embd).map(|k| w.enc_fc2.1[k] + dot(&w.enc_fc2.0[k * c..(k + 1) * c], &h)).collect()
    }

    #[test]
    fn f32_file_matches_reference() {
        let w = Weights::random(small(true), 7);
        let bytes = w.to_gguf("test", TensorType::F32, TensorType::F32).unwrap().to_bytes().unwrap();
        let m = Model::from_bytes(bytes).unwrap();
        for t in ["Bonjour tout le monde", "2 + 2 = 4 ?", ""] {
            let (a, b) = (m.encode(t), reference(&w, t));
            assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5), "{t}");
        }
        assert_eq!(m.predict(&m.encode("salut")).unwrap().len(), 8);
    }

    #[test]
    fn f16_file_stays_close() {
        let w = Weights::random(small(false), 3);
        let m = Model::from_bytes(w.to_gguf("t", TensorType::F16, TensorType::F16).unwrap().to_bytes().unwrap()).unwrap();
        assert!(!m.has_predictor());
        assert!(m.predict(&[0.0; 8]).is_err());
        let t = "Le chat dort sur le canapé";
        assert!(cosine(&m.encode(t), &reference(&w, t)) > 0.999);
    }

    #[test]
    fn batch_equals_single() {
        let w = Weights::random(small(false), 11);
        let m = Model::from_bytes(w.to_gguf("t", TensorType::F16, TensorType::F32).unwrap().to_bytes().unwrap()).unwrap();
        let texts: Vec<String> = (0..37).map(|i| format!("phrase numéro {i} de test")).collect();
        let b = m.encode_batch(&texts, 4, false);
        for (t, v) in texts.iter().zip(&b) {
            assert_eq!(&m.encode(t), v);
        }
    }

    #[test]
    fn extended_tokenizer_round_trips() {
        let hp = Hparams { tokenizer: TokenizerConfig { hash_bits: 10, negation_scope: 2, number_max_exact: 9, ..TokenizerConfig::extended() }, ..small(false) };
        let w = Weights::random(hp.clone(), 2);
        let m = Model::from_bytes(w.to_gguf("t", TensorType::F32, TensorType::F32).unwrap().to_bytes().unwrap()).unwrap();
        assert_eq!(m.hparams(), &hp);
        let t = "Ne mets pas 3 pommes, Paul appelle Marie.";
        assert!(m.encode(t).iter().zip(&reference(&w, t)).all(|(x, y)| (x - y).abs() < 1e-5));
    }

    #[test]
    fn long_texts() {
        let hp = Hparams { tokenizer: TokenizerConfig { hash_bits: 10, max_words: 8, ..Default::default() }, ..small(false) };
        let m = Model::from_bytes(Weights::random(hp, 9).to_gguf("t", TensorType::F32, TensorType::F32).unwrap().to_bytes().unwrap()).unwrap();
        let short = "Le chat dort.";
        assert_eq!(m.chunks(short), [short]);
        assert_eq!(m.encode_document(short), m.encode(short));
        let text = "Le chat dort sur le canapé. Le chien aboie dans le jardin ! Il pleut. Un très long passage sans aucune ponctuation qui dépasse nettement la limite de huit mots";
        let pieces = m.chunks(text);
        assert!(pieces.len() >= 4, "{pieces:?}");
        for p in &pieces {
            assert!(m.tokenizer().count_words(p) <= 8, "{p}");
            assert!(text.contains(p));
        }
        let words: usize = pieces.iter().map(|p| m.tokenizer().count_words(p)).sum();
        assert_eq!(words, text.split_whitespace().filter(|w| w.chars().any(char::is_alphanumeric)).count());
        let d = m.encode_document(text);
        assert_eq!(d.len(), 8);
        assert_ne!(d, m.encode(text));
        // The last words now count.
        assert_ne!(m.encode_document(&format!("{text} zèbre")), d);
        assert_eq!(m.encode(&format!("{text} zèbre")), m.encode(text));
    }

    #[test]
    fn refuses_other_architectures() {
        let mut w = Weights::random(small(false), 1).to_gguf("t", TensorType::F16, TensorType::F16).unwrap();
        w.set(keys::ARCHITECTURE, Value::String("llama".into()));
        assert!(Model::from_bytes(w.to_bytes().unwrap()).is_err());
        w.set(keys::ARCHITECTURE, Value::String("pioupiou-jepa".into()));
        let e = Model::from_bytes(w.to_bytes().unwrap()).err().unwrap();
        assert!(e.contains("github.com/ricuicui/pioupiou-jepa"), "{e}");
    }
}
