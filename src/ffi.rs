// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! The stable C API, declared in `include/jepa.h` (in the spirit of `llama.h`).
//!
//! Rules: a model is an opaque handle; every function may be called from any thread, and one
//! model may be used by several threads at once (it is read-only after loading). Functions that
//! fail return NULL or a negative number; `jepa_last_error` then describes the failure on that
//! thread. No Rust panic crosses the boundary.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use crate::math::normalize;
use crate::model::{LongText, Model};

/// Bumped whenever a function of `jepa.h` changes in an incompatible way.
pub const JEPA_API_VERSION: u32 = 1;

/// Error return of the functions returning a count.
pub const JEPA_ERROR: i32 = i32::MIN;

/// Flags of `jepa_encode_batch_ex`: scale vectors to unit length.
pub const JEPA_FLAG_NORMALIZE: u32 = 1;
/// Flags of `jepa_encode_batch_ex`: read long texts in pieces (`jepa_encode_document`).
pub const JEPA_FLAG_LONG_TEXT: u32 = 2;

/// Opaque model handle (`jepa_model *` in C).
pub struct JepaModel {
    model: Model,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: &str) {
    let c = CString::new(msg.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = c);
}

fn guard<T>(fail: T, f: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            set_error(&e);
            fail
        }
        Err(_) => {
            set_error("internal error (panic) in pioupiou-moteur-jepa");
            fail
        }
    }
}

/// # Safety
/// `text` must point to `len` readable bytes, or be NUL-terminated when `len < 0`.
unsafe fn text_arg<'a>(text: *const c_char, len: i32) -> Result<std::borrow::Cow<'a, str>, String> {
    if text.is_null() {
        return Err("text is NULL".into());
    }
    let bytes: &[u8] = if len < 0 {
        // SAFETY: the caller promises a NUL-terminated string.
        unsafe { CStr::from_ptr(text) }.to_bytes()
    } else {
        // SAFETY: the caller promises `len` readable bytes.
        unsafe { std::slice::from_raw_parts(text as *const u8, len as usize) }
    };
    Ok(String::from_utf8_lossy(bytes))
}

fn model_arg<'a>(m: *const JepaModel) -> Result<&'a Model, String> {
    if m.is_null() {
        return Err("model is NULL".into());
    }
    // SAFETY: a non-null handle comes from jepa_model_load_* and has not been freed.
    Ok(unsafe { &(*m).model })
}

/// Version of the C API (`JEPA_API_VERSION`).
#[unsafe(no_mangle)]
pub extern "C" fn jepa_api_version() -> u32 {
    JEPA_API_VERSION
}

/// Version of the library, as a NUL-terminated string owned by the library.
#[unsafe(no_mangle)]
pub extern "C" fn jepa_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// The last error on this thread (empty string if none). Valid until the next failing call on
/// this thread.
#[unsafe(no_mangle)]
pub extern "C" fn jepa_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Loads a GGUF model from a file (UTF-8 path). Returns NULL on failure.
///
/// # Safety
/// `path` must be a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jepa_model_load_from_file(path: *const c_char) -> *mut JepaModel {
    guard(std::ptr::null_mut(), || {
        if path.is_null() {
            return Err("path is NULL".into());
        }
        // SAFETY: NUL-terminated, per the contract.
        let p = unsafe { CStr::from_ptr(path) }.to_str().map_err(|_| "path is not UTF-8".to_string())?;
        let model = Model::load(Path::new(p))?;
        Ok(Box::into_raw(Box::new(JepaModel { model })))
    })
}

/// Loads a GGUF model from bytes in memory (copied: the buffer may be freed afterwards).
///
/// # Safety
/// `data` must point to `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jepa_model_load_from_buffer(data: *const u8, size: usize) -> *mut JepaModel {
    guard(std::ptr::null_mut(), || {
        if data.is_null() {
            return Err("data is NULL".into());
        }
        // SAFETY: `size` readable bytes, per the contract.
        let bytes = unsafe { std::slice::from_raw_parts(data, size) }.to_vec();
        let model = Model::from_bytes(bytes)?;
        Ok(Box::into_raw(Box::new(JepaModel { model })))
    })
}

/// Frees a model. NULL is accepted.
///
/// # Safety
/// `model` must come from `jepa_model_load_*` and not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jepa_model_free(model: *mut JepaModel) {
    if !model.is_null() {
        // SAFETY: the handle was made by Box::into_raw and is freed once.
        drop(unsafe { Box::from_raw(model) });
    }
}

/// Size of the vectors the model returns, or `JEPA_ERROR`.
#[unsafe(no_mangle)]
pub extern "C" fn jepa_model_n_embd(model: *const JepaModel) -> i32 {
    guard(JEPA_ERROR, || Ok(model_arg(model)?.n_embd() as i32))
}

/// 1 if the model has a predictor, 0 if not, `JEPA_ERROR` on error.
#[unsafe(no_mangle)]
pub extern "C" fn jepa_model_has_predictor(model: *const JepaModel) -> i32 {
    guard(JEPA_ERROR, || Ok(model_arg(model)?.has_predictor() as i32))
}

/// Writes a metadata value as text into `buf` (NUL-terminated, truncated to `buf_size`).
/// Returns the full length of the text (without the NUL), or -1 if the key is absent. As with
/// `snprintf`, a return value `>= buf_size` means the text was truncated.
///
/// # Safety
/// `key` must be NUL-terminated; `buf` must hold `buf_size` bytes (or be NULL with size 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jepa_model_meta_val_str(model: *const JepaModel, key: *const c_char, buf: *mut c_char, buf_size: usize) -> i32 {
    guard(-1, || {
        let m = model_arg(model)?;
        if key.is_null() {
            return Err("key is NULL".into());
        }
        // SAFETY: NUL-terminated, per the contract.
        let k = unsafe { CStr::from_ptr(key) }.to_string_lossy();
        let Some(v) = m.gguf().get(&k) else {
            set_error(&format!("no metadata {k}"));
            return Ok(-1);
        };
        let s = match v {
            crate::gguf::Value::String(s) => s.clone(),
            crate::gguf::Value::U64(x) => x.to_string(),
            other => other.display(),
        };
        if !buf.is_null() && buf_size > 0 {
            let n = s.len().min(buf_size - 1);
            // SAFETY: `buf` holds `buf_size` bytes and `n < buf_size`.
            unsafe {
                std::ptr::copy_nonoverlapping(s.as_ptr(), buf as *mut u8, n);
                *buf.add(n) = 0;
            }
        }
        Ok(s.len() as i32)
    })
}

/// The features (buckets and weights) of a text. `text_len < 0` reads a NUL-terminated string.
/// Returns the number of features written; if more than `n_max` are needed, writes nothing and
/// returns minus the number needed (as `llama_tokenize`). `JEPA_ERROR` on error.
///
/// # Safety
/// `buckets` and `weights` must each hold `n_max` elements (either may be NULL to skip it).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jepa_tokenize(model: *const JepaModel, text: *const c_char, text_len: i32, buckets: *mut u32, weights: *mut f32, n_max: i32) -> i32 {
    guard(JEPA_ERROR, || {
        let m = model_arg(model)?;
        // SAFETY: per the contract.
        let t = unsafe { text_arg(text, text_len) }?;
        let f = m.tokenize(&t);
        if f.len() > n_max.max(0) as usize {
            return Ok(-(f.len().min(i32::MAX as usize) as i32));
        }
        for (i, x) in f.iter().enumerate() {
            // SAFETY: i < n_max, within the caller's buffers.
            unsafe {
                if !buckets.is_null() {
                    *buckets.add(i) = x.bucket;
                }
                if !weights.is_null() {
                    *weights.add(i) = x.weight;
                }
            }
        }
        Ok(f.len() as i32)
    })
}

/// Encodes a text into `out` (`n_out >= n_embd` floats), L2-normalized if `normalize` is true.
/// Returns `n_embd`, or `JEPA_ERROR`.
///
/// # Safety
/// `text` as in `jepa_tokenize`; `out` must hold `n_out` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jepa_encode(model: *const JepaModel, text: *const c_char, text_len: i32, out: *mut f32, n_out: i32, normalize_out: bool) -> i32 {
    guard(JEPA_ERROR, || {
        let m = model_arg(model)?;
        // SAFETY: per the contract.
        let t = unsafe { text_arg(text, text_len) }?;
        let n = m.n_embd();
        if out.is_null() || (n_out as i64) < n as i64 {
            return Err(format!("output buffer too small: {n} floats needed"));
        }
        let mut v = m.encode(&t);
        if normalize_out {
            normalize(&mut v);
        }
        // SAFETY: `out` holds at least n floats.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), out, n) };
        Ok(n as i32)
    })
}

/// Like `jepa_encode`, for a text of any length: a text longer than `max_words` words is cut
/// into pieces whose vectors are averaged.
///
/// # Safety
/// As `jepa_encode`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jepa_encode_document(model: *const JepaModel, text: *const c_char, text_len: i32, out: *mut f32, n_out: i32, normalize_out: bool) -> i32 {
    guard(JEPA_ERROR, || {
        let m = model_arg(model)?;
        // SAFETY: per the contract.
        let t = unsafe { text_arg(text, text_len) }?;
        let n = m.n_embd();
        if out.is_null() || (n_out as i64) < n as i64 {
            return Err(format!("output buffer too small: {n} floats needed"));
        }
        let mut v = m.encode_document(&t);
        if normalize_out {
            normalize(&mut v);
        }
        // SAFETY: `out` holds at least n floats.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), out, n) };
        Ok(n as i32)
    })
}

/// Encodes `n_texts` texts on `n_threads` threads (0 = all cores). Vector `i` is written at
/// `out + i * n_embd`; `n_out` is the size of `out` in floats. `text_lens` may be NULL (all texts
/// NUL-terminated). Returns `n_texts`, or `JEPA_ERROR`.
///
/// # Safety
/// `texts` must hold `n_texts` pointers (and `text_lens`, if not NULL, `n_texts` lengths);
/// `out` must hold `n_out` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jepa_encode_batch(
    model: *const JepaModel,
    texts: *const *const c_char,
    text_lens: *const i32,
    n_texts: i32,
    out: *mut f32,
    n_out: i64,
    n_threads: i32,
    normalize_out: bool,
) -> i32 {
    let flags = if normalize_out { JEPA_FLAG_NORMALIZE } else { 0 };
    // SAFETY: same contract.
    unsafe { jepa_encode_batch_ex(model, texts, text_lens, n_texts, out, n_out, n_threads, flags) }
}

/// As `jepa_encode_batch`, with `flags` = `JEPA_FLAG_NORMALIZE` and/or `JEPA_FLAG_LONG_TEXT`.
///
/// # Safety
/// As `jepa_encode_batch`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn jepa_encode_batch_ex(
    model: *const JepaModel,
    texts: *const *const c_char,
    text_lens: *const i32,
    n_texts: i32,
    out: *mut f32,
    n_out: i64,
    n_threads: i32,
    flags: u32,
) -> i32 {
    guard(JEPA_ERROR, || {
        if flags & !(JEPA_FLAG_NORMALIZE | JEPA_FLAG_LONG_TEXT) != 0 {
            return Err(format!("unknown flags {flags:#x}"));
        }
        let normalize_out = flags & JEPA_FLAG_NORMALIZE != 0;
        let long = if flags & JEPA_FLAG_LONG_TEXT != 0 { LongText::Chunks } else { LongText::Truncate };
        let m = model_arg(model)?;
        if n_texts < 0 || (n_texts > 0 && texts.is_null()) {
            return Err("invalid text list".into());
        }
        let n = m.n_embd();
        let need = n as i64 * n_texts as i64;
        if n_texts > 0 && (out.is_null() || n_out < need) {
            return Err(format!("output buffer too small: {need} floats needed"));
        }
        let mut owned = Vec::with_capacity(n_texts as usize);
        for i in 0..n_texts as usize {
            // SAFETY: arrays of n_texts elements, per the contract.
            let (p, len) = unsafe { (*texts.add(i), if text_lens.is_null() { -1 } else { *text_lens.add(i) }) };
            owned.push(unsafe { text_arg(p, len) }?.into_owned());
        }
        let vs = m.encode_batch_with(&owned, n_threads.max(0) as usize, normalize_out, long);
        for (i, v) in vs.iter().enumerate() {
            // SAFETY: `out` holds n_texts × n floats.
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), out.add(i * n), n) };
        }
        Ok(n_texts)
    })
}

/// Runs the predictor on `z` (`n_embd` floats) and writes the predicted vector to `out`
/// (`n_embd` floats). Returns `n_embd`, or `JEPA_ERROR` (also when there is no predictor).
///
/// # Safety
/// `z` and `out` must each hold `n_embd` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jepa_predict(model: *const JepaModel, z: *const f32, out: *mut f32, n_embd: i32) -> i32 {
    guard(JEPA_ERROR, || {
        let m = model_arg(model)?;
        if z.is_null() || out.is_null() || n_embd as i64 != m.n_embd() as i64 {
            return Err(format!("z and out must each hold n_embd = {} floats", m.n_embd()));
        }
        // SAFETY: n_embd floats, per the contract.
        let input = unsafe { std::slice::from_raw_parts(z, n_embd as usize) };
        let p = m.predict(input)?;
        unsafe { std::ptr::copy_nonoverlapping(p.as_ptr(), out, p.len()) };
        Ok(n_embd)
    })
}
