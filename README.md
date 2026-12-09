<!-- © 2026 Tony dev web. SPDX-License-Identifier: MIT -->
# Pioupiou moteur JEPA

**English** · [Français](README.fr.md)

Website: https://ricuicui.com/modeles/pioupiou-moteur-jepa

`pioupiou-moteur-jepa`: the engine only. The Pioupiou models themselves (weights, training,
data) are not part of this project and are not distributed.

A small, dependency-light inference engine for **JEPA text encoders**, in Rust, on the CPU.
Models are single **GGUF** files; the engine ships an **OpenAI-compatible HTTP server**, a
command-line tool, a **stable C API** (`jepa.h`) and Python bindings, in the spirit of llama.cpp.

> Status: pre-release (0.1.0). MIT license, see `LICENSE`.

## What is a JEPA text encoder?

A JEPA (Joint-Embedding Predictive Architecture) learns to predict the *meaning* of the missing
or next part of its input in an embedding space, instead of predicting words. The encoder maps a
text to a meaning vector; an optional predictor maps that vector to the meaning expected next.

The encoders run by this engine are deliberately small and fast:

```
text ──► hashed features ──► weighted sum of embedding rows ──► tanh layer ──► linear ──► z
          (words, letter        (2^B rows × e)                   (c)                    (n_embd)
           trigrams, word
           pairs, symbols)
```

There is no vocabulary: words, letter trigrams, pairs of neighbouring words and a few symbols are
hashed into `2^B` buckets, which play the part of token ids. Unknown words, typos and new names
therefore still get a vector. A model with 2^17 buckets × 128, a 384 hidden layer and 256 outputs
(34 MB in F16) encodes a 15-word sentence in about 12 µs on one core of an Apple silicon Mac,
about 390 000 sentences per second on 12 cores (`cargo run --release --example bench`).

## Build

Rust 1.88 or later.

```bash
cargo build --release
```

This gives `target/release/jepa-server`, `jepa-cli`, `jepa-gguf`, and the libraries
`libmoteur_jepa.{a,dylib,so}` / `moteur_jepa.dll`. The library alone needs only `memmap2`
(`cargo build --release --no-default-features` leaves out the server and its two dependencies).

`scripts/build-release.sh` builds archives for macOS (universal), Linux (x86_64, glibc ≥ 2.17)
and Windows (x86_64) from a Mac.

## Quick start

No trained model is distributed yet. To try the engine, write a model with random weights (its
vectors carry no meaning, but every code path runs):

```bash
target/release/jepa-gguf new-test -o models/jepa-test-f16.gguf
target/release/jepa-gguf info models/jepa-test-f16.gguf
target/release/jepa-cli -m models/jepa-test-f16.gguf --sim "The cat sleeps" "the cat sleeps!"
```

## Server

```bash
target/release/jepa-server -m models/jepa-test-f16.gguf --port 8080 -t 8
```

| Option | Default | Meaning |
|---|---|---|
| `-m, --model FILE` | (required) | GGUF model |
| `--host ADDR` | `127.0.0.1` | listening address |
| `--port N` | `8080` | port |
| `-t, --threads N` | all cores | threads used for one request |
| `--threads-http N` | `4` | requests handled at once |
| `-a, --alias NAME` | `general.name` | model id shown by the API |
| `--api-key KEY` | none | require `Authorization: Bearer KEY` on `/v1/*` |
| `--embd-normalize N` | `2` | `2` unit-length vectors, `-1` raw vectors |
| `--max-inputs N` | `2048` | texts in one request |
| `--long-text M` | `chunks` | texts longer than `max_words`: `chunks` reads them in pieces, `truncate` cuts |
| `--index FILE` | none | one document per line, encoded at start, searched by `/v1/search` |
| `--metrics` | off | Prometheus metrics on `/metrics` |
| `--timeout S` | `30` | read and write timeout per connection |
| `--max-body BYTES` | `16777216` | largest request body (`413` above) |

The HTTP layer is built in (no web framework): keep-alive, pipelining, chunked bodies,
`Expect: 100-continue`, a bounded queue that answers `503` when full, `408` for slow clients.

Routes:

| Route | |
|---|---|
| `POST /v1/embeddings` | OpenAI embeddings: `input` is a string or an array of strings; `encoding_format` `float` or `base64`; `usage.prompt_tokens` counts hashed features |
| `GET /v1/models` | the loaded model, with a `meta` object (sizes, tokenizer, predictor) |
| `POST /v1/rerank` | `query` + `documents` (strings or `{text}`), `top_n`, `return_documents`; results sorted by cosine (Jina/Cohere shape, also `/rerank`, `/v1/reranking`) |
| `POST /v1/jepa/predict` | predictor output for each `input` (400 if the model has none) |
| `POST /v1/search` | `query`, `top_n`: nearest documents of `--index`, `{index, score, text}` |
| `GET /metrics` | requests, errors and time per route, texts, features (with `--metrics`) |
| `GET /health` | `{"status":"ok"}` |
| `POST /v1/chat/completions`, `/v1/completions` | `501`: an encoder does not generate text |

```bash
curl http://127.0.0.1:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "jepa", "input": ["The cat sleeps", "A dog barks"]}'
```

Any OpenAI client works by pointing its base URL at the server:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.embeddings.create(model="jepa", input=["The cat sleeps"])
```

## Command line

```bash
jepa-cli -m model.gguf -p "a sentence"            # vector as a JSON array
jepa-cli -m model.gguf --sim "first" "second"     # cosine similarity
jepa-cli -m model.gguf -f lines.txt -t 8          # one JSON vector per line (- reads stdin)
jepa-cli -m model.gguf --tokenize -p "a sentence" # hashed features, bucket:weight
jepa-cli -m model.gguf --predict -p "a sentence"  # predictor output
jepa-cli -m model.gguf --chunks -p "long text"    # how a long text is cut into pieces
jepa-gguf info model.gguf                         # metadata and tensors of any GGUF file
jepa-gguf quantize in.gguf out.gguf q8_0          # f32, f16, q8_0 or q4_0; prints cosine to the original
jepa-gguf new-test -o t.gguf --extended           # random-weight test model (all feature kinds)
```

## C API

`include/jepa.h`, linked against `libmoteur_jepa` (shared or static). The API is versioned by
`JEPA_API_VERSION`; models are opaque, read-only handles that can be shared between threads.

```c
#include "jepa.h"

jepa_model * m = jepa_model_load_from_file("model.gguf");
if (!m) { fprintf(stderr, "%s\n", jepa_last_error()); return 1; }
int n = jepa_model_n_embd(m);
float * v = malloc(n * sizeof(float));
jepa_encode(m, "The cat sleeps", -1, v, n, true);
jepa_model_free(m);
```

Functions: `jepa_model_load_from_file`, `jepa_model_load_from_buffer` (bytes already in memory,
for example after decryption by the host), `jepa_model_free`, `jepa_model_n_embd`,
`jepa_model_has_predictor`, `jepa_model_meta_val_str`, `jepa_tokenize`, `jepa_encode`,
`jepa_encode_document` (long texts in pieces), `jepa_encode_batch`, `jepa_encode_batch_ex`
(flags `JEPA_FLAG_NORMALIZE`, `JEPA_FLAG_LONG_TEXT`), `jepa_predict`, `jepa_last_error`, `jepa_version`, `jepa_api_version`.
See `examples/c/simple.c`:

```bash
cc examples/c/simple.c -Iinclude target/release/libmoteur_jepa.a -o simple
./simple models/jepa-test-f16.gguf "first text" "second text"
```

## Python

`bindings/python/moteur_jepa/` uses `ctypes` and needs nothing else.
`python3 bindings/python/build_wheel.py` builds a local wheel with the library inside
(`dist/python/`, nothing uploaded).

```python
from moteur_jepa import Model, cosine
m = Model("models/jepa-test-f16.gguf")
a, b = m.encode_batch(["The cat sleeps", "A cat is napping"], threads=4)
print(cosine(a, b))
```

## Rust

```rust
let model = moteur_jepa::Model::load("model.gguf".as_ref())?;
let z = model.encode("The cat sleeps");
let next = model.predict(&z)?; // when the model has a predictor
```

## File format

`docs/GGUF-JEPA.md` specifies the GGUF metadata (`jepa.*`), the tensors and their layout, the
hashed-feature tokenizer down to the byte, and the computation. `tools/reference_jepa.py` is a
plain-Python implementation written from that document; the tests check that it agrees with the
engine. The files are plain GGUF version 3, so generic GGUF tools can list their metadata and
tensors.

Tensors may be F32, F16, BF16, Q8_0 or Q4_0. F16 is the recommended storage. On a
17-million-parameter test model, Q8_0 keeps a mean cosine of 0.99998 to the F16 vectors
(34 → 18 MB), Q4_0 0.9936 (→ 10 MB).

Besides words, word pairs, trigrams and symbols, the tokenizer can add ordered pairs (word
order), negation scope and number features; a model enables them in its metadata. Texts longer
than `max_words` are split at sentence boundaries and the pieces' vectors averaged.

## Tests

```bash
cargo test
target/release/jepa-gguf new-test -o models/jepa-test-f16.gguf
python3 bindings/python/test_moteur_jepa.py
cargo run --release --example bench      # speed
```

`tests/fuzz.rs` damages GGUF files and feeds random Unicode; `tests/header.rs` checks that
`jepa.h` matches the exported functions.

## Layout

| Path | |
|---|---|
| `src/gguf.rs` | GGUF reader (memory-mapped or from bytes) and writer |
| `src/tokenizer.rs` | hashed-feature tokenizer `jepa-hash` |
| `src/model.rs` | encoder and predictor |
| `src/ffi.rs`, `include/jepa.h` | C API |
| `src/bin/` | `jepa-server`, `jepa-cli`, `jepa-gguf` |
| `src/server/` | HTTP layer and OpenAI-compatible routes |
| `bindings/python/` | Python bindings, tests, wheel build |
| `bindings/go/`, `bindings/node/` | Go (cgo) and Node (koffi) bindings, **not tested yet** |
| `docs/GGUF-JEPA.md` | file format specification |
| `tools/reference_jepa.py` | reference implementation of the specification |

## Not yet

- Go and Node bindings compiled and tested (written, no toolchain at hand).
- Continuous integration.
- A trained model on public data.
- Text generation endpoints: a JEPA encoder does not generate text.
