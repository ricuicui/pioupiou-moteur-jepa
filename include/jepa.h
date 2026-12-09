/* © 2026 Tony dev web. SPDX-License-Identifier: MIT */
/*
 * jepa.h: the stable C API of pioupiou-moteur-jepa.
 *
 * Kept in step with src/ffi.rs (regenerate with `cbindgen --config cbindgen.toml -o include/jepa.h`
 * once cbindgen is installed, then restore this comment).
 *
 * Rules
 *  - A model is an opaque handle, read-only once loaded: one model may be used by several
 *    threads at once, and every function may be called from any thread.
 *  - Strings are UTF-8 (invalid sequences are replaced). A text length < 0 means the string is
 *    NUL-terminated.
 *  - On failure a function returns NULL or a negative number; jepa_last_error() then describes
 *    the failure on the calling thread.
 *  - JEPA_API_VERSION changes whenever a declaration below changes incompatibly.
 */
#ifndef JEPA_H
#define JEPA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && !defined(JEPA_STATIC)
#  define JEPA_API __declspec(dllimport)
#else
#  define JEPA_API
#endif

#define JEPA_API_VERSION 1

/* Error return of the functions returning a count. */
#define JEPA_ERROR INT32_MIN

/* Flags of jepa_encode_batch_ex. */
#define JEPA_FLAG_NORMALIZE 1u /* scale vectors to unit length */
#define JEPA_FLAG_LONG_TEXT 2u /* read long texts in pieces, as jepa_encode_document */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct JepaModel jepa_model;

/* Version of the C API (JEPA_API_VERSION of the library actually loaded). */
JEPA_API uint32_t jepa_api_version(void);

/* Version of the library, e.g. "0.1.0" (owned by the library). */
JEPA_API const char * jepa_version(void);

/* Last error on this thread ("" if none); valid until the next failing call on this thread. */
JEPA_API const char * jepa_last_error(void);

/* Loads a GGUF model from a file (UTF-8 path); the file is mapped in memory. NULL on failure. */
JEPA_API jepa_model * jepa_model_load_from_file(const char * path);

/* Loads a GGUF model from bytes in memory; they are copied, so the buffer may be freed after. */
JEPA_API jepa_model * jepa_model_load_from_buffer(const uint8_t * data, size_t size);

/* Frees a model (NULL is accepted). */
JEPA_API void jepa_model_free(jepa_model * model);

/* Size of the vectors the model returns, or JEPA_ERROR. */
JEPA_API int32_t jepa_model_n_embd(const jepa_model * model);

/* 1 if the model has a predictor, 0 if not, JEPA_ERROR on error. */
JEPA_API int32_t jepa_model_has_predictor(const jepa_model * model);

/* Writes the metadata value `key` as text into buf (NUL-terminated, truncated to buf_size).
 * Returns the full length of the text without the NUL (>= buf_size means truncated), or -1 if
 * the key is absent. buf may be NULL with buf_size 0 to ask for the length. */
JEPA_API int32_t jepa_model_meta_val_str(const jepa_model * model, const char * key, char * buf, size_t buf_size);

/* The hashed features of a text: buckets[i] (embedding row) and weights[i]. Either array may be
 * NULL. Returns the number written; if more than n_max are needed, writes nothing and returns
 * minus the number needed (as llama_tokenize). JEPA_ERROR on error. */
JEPA_API int32_t jepa_tokenize(const jepa_model * model, const char * text, int32_t text_len,
                               uint32_t * buckets, float * weights, int32_t n_max);

/* Encodes a text into out (n_out >= n_embd floats), scaled to unit length if normalize.
 * Returns n_embd, or JEPA_ERROR. */
JEPA_API int32_t jepa_encode(const jepa_model * model, const char * text, int32_t text_len,
                             float * out, int32_t n_out, bool normalize);

/* Like jepa_encode, for a text of any length: a text longer than jepa.tokenizer.max_words words
 * is cut into pieces (sentences, then words) whose unit vectors are averaged, weighted by their
 * word counts. A text that fits gives the same vector as jepa_encode. */
JEPA_API int32_t jepa_encode_document(const jepa_model * model, const char * text, int32_t text_len,
                                      float * out, int32_t n_out, bool normalize);

/* Encodes n_texts texts on n_threads threads (0 = all cores). Vector i is written at
 * out + i * n_embd; n_out is the size of out in floats. text_lens may be NULL (all texts
 * NUL-terminated). Returns n_texts, or JEPA_ERROR. */
JEPA_API int32_t jepa_encode_batch(const jepa_model * model, const char * const * texts,
                                   const int32_t * text_lens, int32_t n_texts,
                                   float * out, int64_t n_out, int32_t n_threads, bool normalize);

/* As jepa_encode_batch, with flags = JEPA_FLAG_NORMALIZE and/or JEPA_FLAG_LONG_TEXT. */
JEPA_API int32_t jepa_encode_batch_ex(const jepa_model * model, const char * const * texts,
                                      const int32_t * text_lens, int32_t n_texts,
                                      float * out, int64_t n_out, int32_t n_threads, uint32_t flags);

/* Runs the predictor: the vector expected to follow z. z and out hold n_embd floats each.
 * Returns n_embd, or JEPA_ERROR (also when the model has no predictor). */
JEPA_API int32_t jepa_predict(const jepa_model * model, const float * z, float * out, int32_t n_embd);

#ifdef __cplusplus
}
#endif

#endif /* JEPA_H */
