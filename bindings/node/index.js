// © 2026 Tony dev web. SPDX-License-Identifier: MIT
// Node bindings of Pioupiou moteur JEPA, through the C API (include/jepa.h) and koffi.
// Status: written without Node at hand, not yet run or tested.
'use strict';

const path = require('path');
const fs = require('fs');
const koffi = require('koffi');

const LIB = { darwin: 'libmoteur_jepa.dylib', win32: 'moteur_jepa.dll' }[process.platform] || 'libmoteur_jepa.so';
const candidates = [process.env.MOTEUR_JEPA_LIB, path.join(__dirname, LIB), path.join(__dirname, '..', '..', 'target', 'release', LIB)];
const libPath = candidates.find((p) => p && fs.existsSync(p));
if (!libPath) throw new Error('moteur-jepa library not found; set MOTEUR_JEPA_LIB to the path of ' + LIB);
const lib = koffi.load(libPath);

const API_VERSION = 1;
const JEPA_ERROR = -2147483648;
const c = {
  apiVersion: lib.func('uint32_t jepa_api_version(void)'),
  version: lib.func('const char *jepa_version(void)'),
  lastError: lib.func('const char *jepa_last_error(void)'),
  loadFile: lib.func('void *jepa_model_load_from_file(const char *path)'),
  loadBuffer: lib.func('void *jepa_model_load_from_buffer(const uint8_t *data, size_t size)'),
  free: lib.func('void jepa_model_free(void *model)'),
  nEmbd: lib.func('int32_t jepa_model_n_embd(void *model)'),
  hasPredictor: lib.func('int32_t jepa_model_has_predictor(void *model)'),
  meta: lib.func('int32_t jepa_model_meta_val_str(void *model, const char *key, _Out_ uint8_t *buf, size_t size)'),
  tokenize: lib.func('int32_t jepa_tokenize(void *model, const char *text, int32_t len, _Out_ uint32_t *buckets, _Out_ float *weights, int32_t n)'),
  encode: lib.func('int32_t jepa_encode(void *model, const char *text, int32_t len, _Out_ float *out, int32_t n, bool normalize)'),
  encodeDocument: lib.func('int32_t jepa_encode_document(void *model, const char *text, int32_t len, _Out_ float *out, int32_t n, bool normalize)'),
  encodeBatchEx: lib.func('int32_t jepa_encode_batch_ex(void *model, const char **texts, const int32_t *lens, int32_t n, _Out_ float *out, int64_t n_out, int32_t threads, uint32_t flags)'),
  predict: lib.func('int32_t jepa_predict(void *model, const float *z, _Out_ float *out, int32_t n)'),
};
if (c.apiVersion() !== API_VERSION) throw new Error(`moteur-jepa library has API ${c.apiVersion()}, these bindings expect ${API_VERSION}`);

function check(r) {
  if (r === JEPA_ERROR || r === null) throw new Error(c.lastError());
  return r;
}

class Model {
  /** @param {string|Buffer} source a GGUF file path, or its bytes */
  constructor(source) {
    this.h = Buffer.isBuffer(source) ? c.loadBuffer(source, source.length) : c.loadFile(source);
    if (!this.h) throw new Error(c.lastError());
    this.nEmbd = check(c.nEmbd(this.h));
    this.hasPredictor = check(c.hasPredictor(this.h)) === 1;
  }

  close() {
    if (this.h) c.free(this.h);
    this.h = null;
  }

  meta(key) {
    const n = c.meta(this.h, key, null, 0);
    if (n < 0) return null;
    const buf = Buffer.alloc(n + 1);
    c.meta(this.h, key, buf, n + 1);
    return buf.subarray(0, n).toString('utf8');
  }

  tokenize(text) {
    const n = -check(c.tokenize(this.h, text, -1, null, null, 0));
    if (n <= 0) return [];
    const b = new Uint32Array(n);
    const w = new Float32Array(n);
    check(c.tokenize(this.h, text, -1, b, w, n));
    return Array.from(b, (bucket, i) => ({ bucket, weight: w[i] }));
  }

  /** The vector of a text (Float32Array). longText: read long texts in pieces. */
  encode(text, { normalize = true, longText = false } = {}) {
    const out = new Float32Array(this.nEmbd);
    check((longText ? c.encodeDocument : c.encode)(this.h, text, -1, out, this.nEmbd, normalize));
    return out;
  }

  encodeBatch(texts, { threads = 0, normalize = true, longText = false } = {}) {
    if (texts.length === 0) return [];
    const out = new Float32Array(texts.length * this.nEmbd);
    const flags = (normalize ? 1 : 0) | (longText ? 2 : 0);
    check(c.encodeBatchEx(this.h, texts, null, texts.length, out, out.length, threads, flags));
    return texts.map((_, i) => out.subarray(i * this.nEmbd, (i + 1) * this.nEmbd));
  }

  predict(z) {
    const out = new Float32Array(this.nEmbd);
    check(c.predict(this.h, Float32Array.from(z), out, this.nEmbd));
    return out;
  }
}

function cosine(a, b) {
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return na && nb ? d / Math.sqrt(na * nb) : 0;
}

module.exports = { Model, cosine, version: () => c.version() };
