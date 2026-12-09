// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! The hashed-feature tokenizer (`jepa-hash`, version 1).
//!
//! A JEPA text encoder has no vocabulary. Text is turned into a bag of *features* (words, letter
//! trigrams, pairs of neighbouring words, symbols, and optionally ordered word pairs, words under
//! a negation and typed numbers); each feature is hashed into one of `2^hash_bits` buckets and
//! carries a weight. A bucket plays the part of a token id: it selects one row of the embedding
//! table. The exact algorithm is specified in `docs/GGUF-JEPA.md`, and every parameter is stored
//! in the model file, so any implementation can reproduce it bit for bit.

use std::fmt;

/// FNV-1a offset basis, the default seed for words.
pub const SEED_WORD: u64 = 0xcbf2_9ce4_8422_2325;
pub const SEED_TRIGRAM: u64 = 0x8422_2325_cbf2_9ce4;
pub const SEED_PAIR: u64 = 0x1f3d_5b79_a2c4_e608;
pub const SEED_SYMBOL: u64 = 0x5bd1_e995_7f4a_7c15;
pub const SEED_ORDERED_PAIR: u64 = 0x2545_f491_4f6c_dd1d;
pub const SEED_NEGATION: u64 = 0x6a09_e667_f3bc_c908;
pub const SEED_NUMBER: u64 = 0xbb67_ae85_84ca_a73b;
pub const DEFAULT_SYMBOLS: &str = "+-×*/÷=%€$£?";
pub const DEFAULT_BREAKS: &str = ".,;:!?";
/// Default negation words (French and English), as normalized words (lowercase, no accents).
pub const DEFAULT_NEGATIONS: &[&str] = &[
    "ne", "n", "pas", "jamais", "rien", "aucun", "aucune", "sans", "personne", "not", "no", "never", "without", "nothing", "nobody", "none",
    "cannot", "don", "doesn", "didn", "isn", "aren", "wasn", "weren", "won", "wouldn", "shouldn", "couldn",
];

const FNV_PRIME: u64 = 0x0100_0000_01b3;
/// Largest accepted `max_words`.
pub const MAX_WORDS_LIMIT: usize = 1 << 16;
/// Number magnitudes above this count of digits share one feature.
const MAX_MAGNITUDE: usize = 12;

/// One kind of feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FeatureKind {
    Word,
    Trigram,
    Pair,
    Symbol,
    OrderedPair,
    Negation,
    Number,
}

impl FeatureKind {
    pub const ALL: [FeatureKind; 7] = [
        FeatureKind::Word,
        FeatureKind::Trigram,
        FeatureKind::Pair,
        FeatureKind::Symbol,
        FeatureKind::OrderedPair,
        FeatureKind::Negation,
        FeatureKind::Number,
    ];

    pub fn name(self) -> &'static str {
        match self {
            FeatureKind::Word => "word",
            FeatureKind::Trigram => "trigram",
            FeatureKind::Pair => "pair",
            FeatureKind::Symbol => "symbol",
            FeatureKind::OrderedPair => "ordered_pair",
            FeatureKind::Negation => "negation",
            FeatureKind::Number => "number",
        }
    }

    pub fn from_name(s: &str) -> Option<FeatureKind> {
        FeatureKind::ALL.into_iter().find(|k| k.name() == s)
    }

    /// Default seed and weight.
    pub fn default_params(self) -> FeatureParams {
        let (seed, weight) = match self {
            FeatureKind::Word => (SEED_WORD, 1.0),
            FeatureKind::Trigram => (SEED_TRIGRAM, 0.5),
            FeatureKind::Pair => (SEED_PAIR, 0.7),
            FeatureKind::Symbol => (SEED_SYMBOL, 1.0),
            FeatureKind::OrderedPair => (SEED_ORDERED_PAIR, 0.5),
            FeatureKind::Negation => (SEED_NEGATION, 1.0),
            FeatureKind::Number => (SEED_NUMBER, 0.7),
        };
        FeatureParams { seed, weight }
    }
}

impl fmt::Display for FeatureKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Every parameter of the tokenizer, as stored under `jepa.tokenizer.*`.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenizerConfig {
    /// `2^hash_bits` buckets (rows of the embedding table), 1 to 31.
    pub hash_bits: u32,
    /// Reading stops at the first separator once this many words have been read.
    pub max_words: usize,
    /// Kinds of features emitted. A kind that is absent emits nothing.
    pub word: Option<FeatureParams>,
    pub trigram: Option<FeatureParams>,
    pub pair: Option<FeatureParams>,
    pub symbol: Option<FeatureParams>,
    pub ordered_pair: Option<FeatureParams>,
    pub negation: Option<FeatureParams>,
    pub number: Option<FeatureParams>,
    /// Separators that also emit a symbol feature.
    pub symbols: String,
    /// Replace each ASCII digit by `0` in words (so « 12 » and « 47 » share their word features).
    pub digits_to_zero: bool,
    /// Fold the accented letters of `ACCENT_FOLDING` to their base letter.
    pub fold_accents: bool,
    /// Ordered pairs link words 2 to `max_distance` apart.
    pub ordered_pair_max_distance: usize,
    /// Normalized words that open a negation.
    pub negation_words: Vec<String>,
    /// How many words a negation covers.
    pub negation_scope: usize,
    /// Separators that end a negation.
    pub negation_breaks: String,
    /// Integers up to this value also get a feature of their own.
    pub number_max_exact: u64,
    /// Mix the FNV-1a value with `fmix64` before taking its low bits (default). Without it the
    /// bucket is the FNV-1a value modulo `2^hash_bits` (files converted from older engines).
    pub finalizer: bool,
    /// Replaces `ACCENT_FOLDING` when set: pairs (letter, replacement).
    pub fold_table: Option<Vec<(char, char)>>,
}

/// Seed and weight of one kind of feature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureParams {
    pub seed: u64,
    pub weight: f32,
}

impl Default for TokenizerConfig {
    /// The base tokenizer: words, trigrams, pairs and symbols.
    fn default() -> Self {
        TokenizerConfig {
            hash_bits: 17,
            max_words: 64,
            word: Some(FeatureKind::Word.default_params()),
            trigram: Some(FeatureKind::Trigram.default_params()),
            pair: Some(FeatureKind::Pair.default_params()),
            symbol: Some(FeatureKind::Symbol.default_params()),
            ordered_pair: None,
            negation: None,
            number: None,
            symbols: DEFAULT_SYMBOLS.to_string(),
            digits_to_zero: true,
            fold_accents: true,
            ordered_pair_max_distance: 3,
            negation_words: DEFAULT_NEGATIONS.iter().map(|s| s.to_string()).collect(),
            negation_scope: 4,
            negation_breaks: DEFAULT_BREAKS.to_string(),
            number_max_exact: 100,
            finalizer: true,
            fold_table: None,
        }
    }
}

impl TokenizerConfig {
    /// The base tokenizer plus ordered pairs, negation and numbers.
    pub fn extended() -> Self {
        let mut c = TokenizerConfig::default();
        for k in [FeatureKind::OrderedPair, FeatureKind::Negation, FeatureKind::Number] {
            *c.params_mut(k) = Some(k.default_params());
        }
        c
    }

    pub fn n_buckets(&self) -> usize {
        1usize << self.hash_bits
    }

    pub fn params(&self, k: FeatureKind) -> Option<FeatureParams> {
        match k {
            FeatureKind::Word => self.word,
            FeatureKind::Trigram => self.trigram,
            FeatureKind::Pair => self.pair,
            FeatureKind::Symbol => self.symbol,
            FeatureKind::OrderedPair => self.ordered_pair,
            FeatureKind::Negation => self.negation,
            FeatureKind::Number => self.number,
        }
    }

    pub fn params_mut(&mut self, k: FeatureKind) -> &mut Option<FeatureParams> {
        match k {
            FeatureKind::Word => &mut self.word,
            FeatureKind::Trigram => &mut self.trigram,
            FeatureKind::Pair => &mut self.pair,
            FeatureKind::Symbol => &mut self.symbol,
            FeatureKind::OrderedPair => &mut self.ordered_pair,
            FeatureKind::Negation => &mut self.negation,
            FeatureKind::Number => &mut self.number,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(1..=31).contains(&self.hash_bits) {
            return Err(format!("jepa.tokenizer.hash_bits must be between 1 and 31, got {}", self.hash_bits));
        }
        if !(1..=MAX_WORDS_LIMIT).contains(&self.max_words) {
            return Err(format!("jepa.tokenizer.max_words must be between 1 and {MAX_WORDS_LIMIT}"));
        }
        if FeatureKind::ALL.iter().all(|k| self.params(*k).is_none()) {
            return Err("the tokenizer emits no feature".into());
        }
        if self.ordered_pair.is_some() && !(2..=16).contains(&self.ordered_pair_max_distance) {
            return Err("jepa.tokenizer.ordered_pair.max_distance must be between 2 and 16".into());
        }
        Ok(())
    }
}

/// The accented letters folded when `fold_accents` is set, after lowercasing.
pub const ACCENT_FOLDING: &[(char, char)] = &[
    ('à', 'a'), ('â', 'a'), ('ä', 'a'), ('á', 'a'),
    ('é', 'e'), ('è', 'e'), ('ê', 'e'), ('ë', 'e'),
    ('î', 'i'), ('ï', 'i'), ('í', 'i'),
    ('ô', 'o'), ('ö', 'o'), ('ó', 'o'),
    ('ù', 'u'), ('û', 'u'), ('ü', 'u'), ('ú', 'u'),
    ('ç', 'c'), ('ÿ', 'y'), ('ñ', 'n'),
];

fn fold(c: char) -> char {
    match c {
        'à' | 'â' | 'ä' | 'á' => 'a',
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'î' | 'ï' | 'í' => 'i',
        'ô' | 'ö' | 'ó' => 'o',
        'ù' | 'û' | 'ü' | 'ú' => 'u',
        'ç' => 'c',
        'ÿ' => 'y',
        'ñ' => 'n',
        _ => c,
    }
}

/// 64-bit FNV-1a, continued from `h`.
#[inline]
pub fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(FNV_PRIME);
    }
    h
}

/// The 64-bit finalizer of MurmurHash3 (`fmix64`).
#[inline]
pub fn fmix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^ (h >> 33)
}

/// One weighted feature: the bucket it falls in and its weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feature {
    pub bucket: u32,
    pub weight: f32,
}

/// A number read from the original text: digits before and after the decimal separator.
struct Number {
    int: String,
    frac: Option<String>,
}

#[derive(Default)]
struct NumberReader {
    int: String,
    frac: Option<String>,
    sep_pending: bool,
}

impl NumberReader {
    fn flush(&mut self, out: &mut Vec<Number>) {
        if !self.int.is_empty() {
            out.push(Number { int: std::mem::take(&mut self.int), frac: self.frac.take() });
        }
        self.int.clear();
        self.frac = None;
        self.sep_pending = false;
    }

    fn feed(&mut self, c0: char, out: &mut Vec<Number>) {
        if c0.is_ascii_digit() {
            if self.sep_pending {
                self.frac = Some(String::new());
                self.sep_pending = false;
            }
            match &mut self.frac {
                Some(f) => f.push(c0),
                None => self.int.push(c0),
            }
        } else if (c0 == '.' || c0 == ',') && !self.int.is_empty() && self.frac.is_none() && !self.sep_pending {
            self.sep_pending = true;
        } else {
            self.flush(out);
        }
    }
}

/// What reading a text gives: the words, which words follow a negation break, the numbers.
struct Reading {
    words: Vec<String>,
    break_before: Vec<bool>,
    numbers: Vec<Number>,
}

/// The tokenizer described by a configuration.
#[derive(Clone, Debug)]
pub struct Tokenizer {
    cfg: TokenizerConfig,
    mask: u64,
}

impl Tokenizer {
    pub fn new(cfg: TokenizerConfig) -> Result<Tokenizer, String> {
        cfg.validate()?;
        let mask = (1u64 << cfg.hash_bits) - 1;
        Ok(Tokenizer { cfg, mask })
    }

    pub fn config(&self) -> &TokenizerConfig {
        &self.cfg
    }

    #[inline]
    fn bucket(&self, h: u64) -> u32 {
        (if self.cfg.finalizer { fmix64(h) } else { h } & self.mask) as u32
    }

    #[inline]
    fn fold(&self, c: char) -> char {
        match &self.cfg.fold_table {
            None => fold(c),
            Some(t) => t.iter().find(|(a, _)| *a == c).map_or(c, |p| p.1),
        }
    }

    #[inline]
    fn push(&self, out: &mut Vec<Feature>, p: FeatureParams, h: u64) {
        out.push(Feature { bucket: self.bucket(h), weight: p.weight });
    }

    /// Reads the words of `text`, emitting the symbol features met on the way.
    fn read(&self, text: &str, out: &mut Vec<Feature>) -> Reading {
        let want_numbers = self.cfg.number.is_some();
        let want_breaks = self.cfg.negation.is_some();
        let mut r = Reading { words: Vec::new(), break_before: Vec::new(), numbers: Vec::new() };
        let mut word = String::new();
        let mut pending_break = false;
        let mut numbers = NumberReader::default();
        'reading: for c0 in text.chars() {
            if want_numbers {
                numbers.feed(c0, &mut r.numbers);
            }
            for c in c0.to_lowercase() {
                let c = if self.cfg.digits_to_zero && c.is_ascii_digit() { '0' } else { c };
                let c = if self.cfg.fold_accents { self.fold(c) } else { c };
                if c.is_alphanumeric() {
                    word.push(c);
                    continue;
                }
                if !word.is_empty() {
                    r.words.push(std::mem::take(&mut word));
                    r.break_before.push(pending_break);
                    pending_break = false;
                }
                if want_breaks && self.cfg.negation_breaks.contains(c) {
                    pending_break = true;
                }
                if let Some(p) = self.cfg.symbol
                    && self.cfg.symbols.contains(c)
                {
                    let mut b = [0u8; 4];
                    self.push(out, p, fnv1a(p.seed, c.encode_utf8(&mut b).as_bytes()));
                }
                if r.words.len() >= self.cfg.max_words {
                    break 'reading;
                }
            }
        }
        if !word.is_empty() {
            r.words.push(word);
            r.break_before.push(pending_break);
        }
        if want_numbers {
            numbers.flush(&mut r.numbers);
        }
        r
    }

    /// The features of `text`, in the order the specification gives.
    pub fn tokenize(&self, text: &str) -> Vec<Feature> {
        let mut out = Vec::with_capacity(16 + text.len() * 2);
        let r = self.read(text, &mut out);
        let words = &r.words;
        let mut letters: Vec<char> = Vec::new();
        let mut buf = [0u8; 12];
        for (i, w) in words.iter().enumerate() {
            if let Some(p) = self.cfg.word {
                self.push(&mut out, p, fnv1a(p.seed, w.as_bytes()));
            }
            if let Some(p) = self.cfg.pair
                && i > 0
            {
                self.push(&mut out, p, fnv1a(fnv1a(fnv1a(p.seed, words[i - 1].as_bytes()), b" "), w.as_bytes()));
            }
            if let Some(p) = self.cfg.trigram {
                letters.clear();
                letters.push('<');
                letters.extend(w.chars());
                letters.push('>');
                for t in letters.windows(3) {
                    let mut n = 0;
                    for c in t {
                        n += c.encode_utf8(&mut buf[n..]).len();
                    }
                    self.push(&mut out, p, fnv1a(p.seed, &buf[..n]));
                }
            }
        }
        if let Some(p) = self.cfg.ordered_pair {
            for i in 0..words.len() {
                for d in 2..=self.cfg.ordered_pair_max_distance.min(i) {
                    let h = fnv1a(fnv1a(p.seed, words[i - d].as_bytes()), format!(">{d}").as_bytes());
                    self.push(&mut out, p, fnv1a(h, words[i].as_bytes()));
                }
            }
        }
        if let Some(p) = self.cfg.negation {
            let mut remaining = 0;
            let mut any = false;
            for (w, &brk) in words.iter().zip(&r.break_before) {
                if brk {
                    remaining = 0;
                }
                if self.cfg.negation_words.iter().any(|n| n == w) {
                    remaining = self.cfg.negation_scope;
                    any = true;
                } else if remaining > 0 {
                    self.push(&mut out, p, fnv1a(fnv1a(p.seed, b"!"), w.as_bytes()));
                    remaining -= 1;
                }
            }
            if any {
                self.push(&mut out, p, fnv1a(p.seed, b"!"));
            }
        }
        if let Some(p) = self.cfg.number {
            for n in &r.numbers {
                let v = n.int.trim_start_matches('0');
                let v = if v.is_empty() { "0" } else { v };
                self.push(&mut out, p, fnv1a(p.seed, format!("m{}", v.len().min(MAX_MAGNITUDE)).as_bytes()));
                self.push(&mut out, p, fnv1a(p.seed, if n.frac.is_some() { b"dec" } else { b"int" }));
                if n.frac.is_none()
                    && let Ok(x) = v.parse::<u64>()
                    && x <= self.cfg.number_max_exact
                {
                    self.push(&mut out, p, fnv1a(p.seed, format!("={x}").as_bytes()));
                }
            }
        }
        out
    }

    /// The number of words `tokenize` reads from `text` (at most `max_words`, plus a last word).
    pub fn count_words(&self, text: &str) -> usize {
        let mut sink = Vec::new();
        self.read(text, &mut sink).words.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(bits: u32) -> Tokenizer {
        Tokenizer::new(TokenizerConfig { hash_bits: bits, ..Default::default() }).unwrap()
    }

    fn ext(bits: u32) -> Tokenizer {
        Tokenizer::new(TokenizerConfig { hash_bits: bits, ..TokenizerConfig::extended() }).unwrap()
    }

    #[test]
    fn fnv_reference_values() {
        // Published FNV-1a 64 test vectors.
        assert_eq!(fnv1a(SEED_WORD, b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(SEED_WORD, b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(SEED_WORD, b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn counts_features() {
        // « Été 2024 ! » → words « ete », « 0000 »; « ! » is not a symbol.
        let f = tok(12).tokenize("Été 2024 !");
        // 2 words + 1 pair + trigrams: « <ete> » → 3, « <0000> » → 4.
        assert_eq!(f.len(), 2 + 1 + 3 + 4);
        assert!(f.iter().all(|x| x.bucket < 4096));
        assert_eq!(tok(12).tokenize("ÉTÉ 1999 !"), f);
    }

    #[test]
    fn symbols_come_first() {
        let t = tok(12);
        let f = t.tokenize("a + b");
        assert_eq!(f[0].weight, 1.0);
        assert_eq!(f[0].bucket, t.bucket(fnv1a(SEED_SYMBOL, "+".as_bytes())));
        assert_eq!(f[1].bucket, t.bucket(fnv1a(SEED_WORD, b"a")));
    }

    #[test]
    fn stops_after_max_words() {
        let t = Tokenizer::new(TokenizerConfig { hash_bits: 10, max_words: 2, ..Default::default() }).unwrap();
        assert_eq!(t.tokenize("un deux trois"), t.tokenize("un deux"));
    }

    #[test]
    fn empty_text() {
        assert!(tok(10).tokenize("  ... ").is_empty());
        assert!(ext(10).tokenize("  ... ").is_empty());
    }

    #[test]
    fn extensions_extend_the_base() {
        // The extended tokenizer starts with exactly the base features.
        for t in ["Paul appelle Marie.", "Ne mets pas le mode sombre", "3,5 kg pour 12 €"] {
            let (b, e) = (tok(16).tokenize(t), ext(16).tokenize(t));
            assert_eq!(&e[..b.len()], &b[..], "{t}");
            assert!(e.len() > b.len(), "{t}");
        }
    }

    #[test]
    fn order_and_negation_separate_sentences() {
        let t = ext(20);
        assert_ne!(t.tokenize("paul appelle marie"), t.tokenize("marie appelle paul"));
        // Negation features alone: the comma ends the scope, so they cover different words.
        let only = TokenizerConfig { hash_bits: 20, word: None, trigram: None, pair: None, symbol: None, negation: Some(FeatureKind::Negation.default_params()), ..Default::default() };
        let n = Tokenizer::new(only).unwrap();
        let p = FeatureKind::Negation.default_params();
        let neg = |w: &str| n.bucket(fnv1a(fnv1a(p.seed, b"!"), w.as_bytes()));
        let a: Vec<u32> = n.tokenize("pas le chat, le chien").iter().map(|f| f.bucket).collect();
        let b: Vec<u32> = n.tokenize("le chat, pas le chien").iter().map(|f| f.bucket).collect();
        let any = n.bucket(fnv1a(p.seed, b"!"));
        assert_eq!(a, [neg("le"), neg("chat"), any]);
        assert_eq!(b, [neg("le"), neg("chien"), any]);
        assert!(n.tokenize("le chat dort").is_empty());
    }

    #[test]
    fn numbers() {
        let t = ext(20);
        let p = FeatureKind::Number.default_params();
        let has = |f: &[Feature], s: &str| f.iter().any(|x| x.bucket == t.bucket(fnv1a(p.seed, s.as_bytes())));
        let f = t.tokenize("J'ai 12 pommes et 3,50 € ; 007 et 123456");
        assert!(has(&f, "=12") && has(&f, "m2") && has(&f, "int"));
        assert!(has(&f, "dec") && has(&f, "m1"));
        assert!(has(&f, "=7"));
        assert!(has(&f, "m6") && !has(&f, "=123456"));
        // Base word features cannot tell 12 from 47; number features can.
        assert_ne!(t.tokenize("12 pommes"), t.tokenize("47 pommes"));
        assert_eq!(tok(20).tokenize("12 pommes"), tok(20).tokenize("47 pommes"));
    }
}
