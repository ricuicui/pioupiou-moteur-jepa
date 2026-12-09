<!-- © 2026 Tony dev web. SPDX-License-Identifier: MIT -->
# GGUF-JEPA: file format of a JEPA text encoder

Version 1 · status: draft

This document specifies how a JEPA text encoder (and its optional predictor) is stored in a
[GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) file, and exactly how to compute
its output. An implementation that follows it gives the same vectors as `pioupiou-moteur-jepa`, up to
floating-point summation order. `tools/reference_jepa.py` is a plain-Python implementation of this
document, used by the test suite to check that the document is complete.

The key words MUST, SHOULD and MAY are used as in RFC 2119.

## 1. Container

The container is GGUF, version 3 (version 2 MAY be read), little-endian, as written by llama.cpp:

| Field | Type |
|---|---|
| magic | the 4 bytes `GGUF` |
| version | u32 = 3 |
| tensor_count | u64 |
| metadata_kv_count | u64 |
| metadata | `metadata_kv_count` × (key: string, type: u32, value) |
| tensor infos | `tensor_count` × (name: string, n_dims: u32, dims: n_dims × u64, type: u32, offset: u64) |
| padding | zeros up to a multiple of `general.alignment` |
| tensor data | each tensor at `data_start + offset`; offsets are multiples of the alignment |

A string is a u64 byte length followed by UTF-8 bytes, without terminator. Metadata types are
those of GGUF (0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array,
10 u64, 11 i64, 12 f64). `general.alignment` defaults to 32.

As in ggml, `dims[0]` varies fastest. A tensor of dims `[n_in, n_out]` is `n_out` rows of `n_in`
consecutive numbers; row `k` starts at element `k · n_in`.

## 2. Metadata

Readers MUST reject a file whose required keys are missing or whose values they do not support.
Integer keys MAY use any unsigned GGUF integer type (writers SHOULD use u32, and u64 for seeds).

### 2.1 General

| Key | Type | Required | Value |
|---|---|---|---|
| `general.architecture` | string | yes | `jepa` |
| `general.name` | string | no | model name |
| `general.description` | string | no | free text |
| `general.file_type` | u32 | no | as llama.cpp: 0 all F32, 1 mostly F16, 7 mostly Q8_0 |
| `general.alignment` | u32 | no | power of two, default 32 |

### 2.2 Model

| Key | Type | Required | Value |
|---|---|---|---|
| `jepa.embedding_length` | u32 | yes | `n_embd`: size of the output vector (z) |
| `jepa.feature_length` | u32 | yes | `n_feat`: width of a feature embedding (e) |
| `jepa.encoder.hidden_length` | u32 | yes | `n_hidden`: encoder hidden layer (c) |
| `jepa.encoder.activation` | string | no | `tanh` (the only value of version 1) |
| `jepa.pooling` | string | no | `weighted_sum_rsqrt` (the only value of version 1) |
| `jepa.predictor.hidden_length` | u32 | no | `n_pred`: present if and only if the file has a predictor |
| `jepa.predictor.activation` | string | no | `relu` (the only value of version 1) |

### 2.3 Tokenizer

| Key | Type | Required | Value |
|---|---|---|---|
| `jepa.tokenizer.model` | string | yes | `jepa-hash` |
| `jepa.tokenizer.version` | u32 | no | `1` (default 1) |
| `jepa.tokenizer.hash_bits` | u32 | yes | `B`, 1 to 31: the table has `2^B` buckets |
| `jepa.tokenizer.max_words` | u32 | yes | `W`, 1 to 65 536, reading limit (§3.2) |
| `jepa.tokenizer.features` | array of string | yes | subset of `word`, `trigram`, `pair`, `symbol`, `ordered_pair`, `negation`, `number` |
| `jepa.tokenizer.<kind>.seed` | u64 | for each kind listed | hash seed of that kind |
| `jepa.tokenizer.<kind>.weight` | f32 | for each kind listed | weight of that kind |
| `jepa.tokenizer.symbols` | string | if `symbol` is listed | characters that emit a symbol feature |
| `jepa.tokenizer.digits_to_zero` | bool | no | default true |
| `jepa.tokenizer.fold_accents` | bool | no | default true |
| `jepa.tokenizer.ordered_pair.max_distance` | u32 | no | `D`, 2 to 16, default 3 (§3.4) |
| `jepa.tokenizer.negation.words` | array of string | if `negation` is listed | normalized words that open a negation (§3.5) |
| `jepa.tokenizer.negation.scope` | u32 | no | words covered by a negation, default 4 |
| `jepa.tokenizer.negation.breaks` | string | no | separators that end a negation, default `.,;:!?` |
| `jepa.tokenizer.number.max_exact` | u64 | no | integers up to this value get an exact feature, default 100 (§3.6) |
| `tokenizer.ggml.model` | string | no | `jepa-hash`, for generic GGUF tools |

A reader MUST reject an unknown feature kind. Defaults written by `pioupiou-moteur-jepa`:

| kind | seed | weight |
|---|---|---|
| word | `0xcbf29ce484222325` | 1.0 |
| trigram | `0x84222325cbf29ce4` | 0.5 |
| pair | `0x1f3d5b79a2c4e608` | 0.7 |
| symbol | `0x5bd1e9957f4a7c15` | 1.0 |
| ordered_pair | `0x2545f4914f6cdd1d` | 0.5 |
| negation | `0x6a09e667f3bcc908` | 1.0 |
| number | `0xbb67ae8584caa73b` | 0.7 |

with `max_words = 64` and `symbols = "+-×*/÷=%€$£?"`. The first four kinds form the *base*
tokenizer; `ordered_pair`, `negation` and `number` are optional extensions, emitted after all
base features, so a file without them gives exactly the base features.

## 3. Tokenizer `jepa-hash` version 1

The tokenizer turns a text into an ordered list of **features** `(bucket, weight)`. A bucket is an
integer in `[0, 2^B)` and selects a row of `token_embd.weight`: it plays the part of a token id,
but there is no vocabulary. Different features may fall in the same bucket.

### 3.1 Hash functions

- `fnv1a(h, bytes)`: for each byte `b`, `h = (h XOR b) × 0x00000100000001b3 mod 2^64`.
  (With `h = 0xcbf29ce484222325` this is standard 64-bit FNV-1a.)
- `fmix64(h)`: the MurmurHash3 finalizer, all mod 2^64:
  `h ^= h >> 33; h *= 0xff51afd7ed558ccd; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53; h ^= h >> 33`.
- `bucket(h) = fmix64(h) AND (2^B − 1)`.

### 3.2 Reading the words

The text is read one Unicode code point at a time. Each code point `c0` is replaced by its
**lowercase mapping**, which may be several code points (the full, context-free mapping of
Unicode: `char::to_lowercase` in Rust; `c0.lower()` applied to a single code point in Python).
Each resulting code point `c`, in order:

1. if `digits_to_zero` and `c` is an ASCII digit `0`–`9`, `c` becomes `0`;
2. if `fold_accents` and `c` is in the folding table (§3.8), `c` becomes its base letter;
3. if `c` is **alphanumeric** (Unicode property `Alphabetic`, or general category `Nd`, `Nl`
   or `No`), it is appended to the current word;
4. otherwise `c` is a separator:
   1. if the current word is not empty, it is appended to the word list and emptied;
   2. if the `symbol` kind is enabled and `c` is one of `symbols`, the feature
      `(bucket(fnv1a(seed_symbol, utf8(c))), weight_symbol)` is emitted immediately;
   3. if the word list now holds `W` words or more, reading stops (the rest of the text is
      ignored).

Each word also records whether a **negation break** came before it: a flag, false at the start,
set when a separator (after steps 1–2) belongs to `negation.breaks`, attached to the next word
appended and then cleared. (Only needed when `negation` is enabled.)

At the end of the text, a non-empty current word is appended to the list (even past `W`
words, since the limit is only checked at separators).

### 3.3 Word features

Then, for each word `w[i]` of the list in order (words are UTF-8 strings), the following
features are emitted in this order:

1. `word`: `(bucket(fnv1a(seed_word, w[i])), weight_word)`;
2. `pair`, if `i > 0`: `(bucket(fnv1a(fnv1a(fnv1a(seed_pair, w[i−1]), " "), w[i])), weight_pair)`,
   where `" "` is the single byte 0x20;
3. `trigram`: let `L` be the code points of `"<" + w[i] + ">"`; for each `j` from 0 to
   `len(L) − 3`, `(bucket(fnv1a(seed_trigram, utf8(L[j] L[j+1] L[j+2]))), weight_trigram)`.

A disabled kind emits nothing. Symbol features therefore all come before word features.
Then come, in this order, the optional features of §3.4, §3.5 and §3.6.

### 3.4 Ordered pairs (`ordered_pair`)

After all base features, for each word `w[i]` in order and each distance `d` from 2 to
`min(D, i)`: `(bucket(fnv1a(fnv1a(fnv1a(seed, w[i−d]), ">" + d), w[i])), weight)`, where
`">" + d` is the byte `>` followed by `d` in decimal ASCII (`>2`, `>3`, …). Unlike `pair`, these
features keep the order of words that are not neighbours: « paul appelle marie » and « marie
appelle paul » differ.

### 3.5 Negation (`negation`)

Then, with `remaining = 0` and `any = false`, for each word `w[i]` in order:

1. if a negation break came before `w[i]`, `remaining = 0`;
2. if `w[i]` is one of `negation.words`, `remaining = scope` and `any = true`;
3. otherwise, if `remaining > 0`: emit `(bucket(fnv1a(fnv1a(seed, "!"), w[i])), weight)` and
   decrease `remaining` by one.

At the end, if `any`, emit `(bucket(fnv1a(seed, "!")), weight)`. Default words:
`ne n pas jamais rien aucun aucune sans personne not no never without nothing nobody none cannot
don doesn didn isn aren wasn weren won wouldn shouldn couldn`.

### 3.6 Numbers (`number`)

Numbers are read from the **original** code points `c0` (before lowercasing and before
`digits_to_zero`), during the same reading as §3.2, with a small state: an integer part `I`
(digits), an optional fractional part `F`, and a flag `sep`. For each `c0`, before it is
lowercased:

- an ASCII digit: if `sep`, start `F` (empty) and clear `sep`; append the digit to `F` if `F`
  has started, else to `I`;
- `.` or `,` when `I` is not empty, `F` has not started and `sep` is clear: set `sep`;
- anything else: *flush*.

To flush: if `I` is not empty, record the number `(I, F)`; then clear `I`, `F` and `sep`. A
flush also happens at the end of the reading (including when reading stops at `W` words).

Then, after the negation features, for each recorded number in order, with `v` = `I` without
its leading zeros (`0` if nothing is left):

1. `(bucket(fnv1a(seed, "m" + min(len(v), 12))), weight)`: the order of magnitude;
2. `(bucket(fnv1a(seed, "dec" if F has started else "int")), weight)`;
3. if `F` has not started and `v` ≤ `max_exact`: `(bucket(fnv1a(seed, "=" + v)), weight)`.

Lengths and numbers are written in decimal ASCII. « 3,50 » gives `m1`, `dec`; « 007 » gives
`m1`, `int`, `=7`; « 1.000.000 » is read as `1.000` then `000`.

### 3.7 Example

With the defaults and `B = 12`, `"Été 2024 !"` reads the words `ete` and `0000` (`!` is a
separator, not a symbol) and gives 10 features: `word(ete)`, trigrams `<et`, `ete`, `te>`,
`word(0000)`, `pair(ete 0000)`, trigrams `<00`, `000`, `000`, `00>`.
`jepa-cli -m model.gguf --tokenize -p "Été 2024"` prints them.

### 3.8 Accent folding table

| from | to |
|---|---|
| à â ä á | a |
| é è ê ë | e |
| î ï í | i |
| ô ö ó | o |
| ù û ü ú | u |
| ç | c |
| ÿ | y |
| ñ | n |

Only these lowercase code points are folded (the input has already been lowercased).

## 4. Tensors

| Name | dims (ggml order) | Content |
|---|---|---|
| `token_embd.weight` | `[n_feat, 2^B]` | one row per bucket |
| `enc.fc1.weight` | `[n_feat, n_hidden]` | W1 |
| `enc.fc1.bias` | `[n_hidden]` | b1 |
| `enc.fc2.weight` | `[n_hidden, n_embd]` | W2 |
| `enc.fc2.bias` | `[n_embd]` | b2 |
| `pred.fc1.weight` | `[n_embd, n_pred]` | W3 (predictor only) |
| `pred.fc1.bias` | `[n_pred]` | b3 |
| `pred.fc2.weight` | `[n_pred, n_embd]` | W4 |
| `pred.fc2.bias` | `[n_embd]` | b4 |

Tensor types: readers MUST support F32 (0) and F16 (1), and MAY support BF16 (30) and Q8_0 (8).
Writers SHOULD store `token_embd.weight` as F16, and biases as F32. F32 and F16 keep the
results of the original weights (F16 within its rounding); Q8_0 changes them slightly and
SHOULD be measured before use. Other tensors MAY be present and are ignored.

## 5. Computation

For a text, with features `(b_k, w_k)` from §3:

```
s = 1 / sqrt(max(Σ_k w_k, 1))
e = Σ_k (w_k · s) · token_embd[b_k]          (vector of n_feat)
h = tanh(W1 · e + b1)                          (n_hidden)
z = W2 · h + b2                                (n_embd): the output vector
```

`W · x` is the product of a matrix stored as `[n_in, n_out]` with `x`:
`(W · x)[k] = Σ_j W[k · n_in + j] · x[j]`. A text without features gives `z = W2 · tanh(b1) + b2`.

The output `z` is not normalized. Vectors are compared with the cosine similarity; servers
SHOULD scale them to unit length by default (as the OpenAI API does).

Predictor, when present: the vector expected to follow `z` (for instance the meaning of the next
sentence):

```
p = W4 · relu(W3 · z + b3) + b4                (n_embd)
```

## 6. Compatibility

- A future incompatible change of the tokenizer increments `jepa.tokenizer.version`; a new
  feature kind adds a name to `jepa.tokenizer.features`. Readers reject what they do not know.
- New optional metadata keys and tensors may be added without changing the version.
- Results depend on the Unicode version used for lowercasing and the `Alphabetic` property,
  only for code points whose properties changed between versions.

## 7. Engine behaviour (not part of the format)

Texts longer than `max_words` words: the reference engine splits them into sentences (after
`. ! ? … ;` followed by whitespace or the end, and at line breaks), packs sentences greedily
into pieces of at most `max_words` words (a longer sentence is cut between words), encodes each
piece, and averages the unit vectors of the pieces weighted by their word counts. Truncation
(§3.2) stays available. Implementations may differ here; files do not record it.

## 8. Options for converted models

Two optional keys let models trained by other hashed-feature engines be read without
retraining. A file that sets neither behaves as above.

| Key | Type | Meaning |
|---|---|---|
| `jepa.tokenizer.hash_finalizer` | string | `fmix64` (default) or `none`: the bucket is then the FNV-1a value modulo `2^B`, without §3.1's finalizer |
| `jepa.tokenizer.fold_table` | string | pairs of characters (letter, replacement) used instead of the table of §3.8 |

A prefix hashed before a word (for example `m:`) is expressed by the seed: FNV-1a continues, so
the seed is the FNV-1a value of the prefix. An encoder with one layer is stored with an
identity `enc.fc2` (zero bias).
