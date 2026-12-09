// © 2026 Tony dev web. SPDX-License-Identifier: MIT

// Package jepa binds the C API of Pioupiou moteur JEPA (include/jepa.h) with cgo.
// Build the library first (cargo build --release); the paths below point at a source checkout.
//
// Status: written without a Go toolchain at hand, not yet compiled or tested.
package jepa

/*
#cgo CFLAGS: -I${SRCDIR}/../../include -DJEPA_STATIC
#cgo LDFLAGS: -L${SRCDIR}/../../target/release -lmoteur_jepa
#cgo darwin LDFLAGS: -Wl,-rpath,${SRCDIR}/../../target/release
#cgo linux LDFLAGS: -Wl,-rpath,${SRCDIR}/../../target/release -lm -ldl -lpthread
#include <stdlib.h>
#include "jepa.h"
*/
import "C"

import (
	"errors"
	"runtime"
	"unsafe"
)

// Model is a loaded JEPA encoder. It is safe for concurrent use.
type Model struct {
	h    *C.jepa_model
	NEmbd int
}

func lastError() error {
	return errors.New(C.GoString(C.jepa_last_error()))
}

func wrap(h *C.jepa_model) (*Model, error) {
	if h == nil {
		return nil, lastError()
	}
	m := &Model{h: h, NEmbd: int(C.jepa_model_n_embd(h))}
	runtime.SetFinalizer(m, (*Model).Close)
	return m, nil
}

// Load maps a GGUF model file.
func Load(path string) (*Model, error) {
	p := C.CString(path)
	defer C.free(unsafe.Pointer(p))
	return wrap(C.jepa_model_load_from_file(p))
}

// LoadBytes loads a GGUF model from memory (the bytes are copied).
func LoadBytes(b []byte) (*Model, error) {
	if len(b) == 0 {
		return nil, errors.New("empty model")
	}
	return wrap(C.jepa_model_load_from_buffer((*C.uint8_t)(unsafe.Pointer(&b[0])), C.size_t(len(b))))
}

// Close frees the model; it is also freed by the garbage collector.
func (m *Model) Close() {
	if m.h != nil {
		C.jepa_model_free(m.h)
		m.h = nil
	}
}

// HasPredictor tells whether the model has a predictor.
func (m *Model) HasPredictor() bool {
	return C.jepa_model_has_predictor(m.h) == 1
}

// Meta returns a metadata value as text, and whether it exists.
func (m *Model) Meta(key string) (string, bool) {
	k := C.CString(key)
	defer C.free(unsafe.Pointer(k))
	n := C.jepa_model_meta_val_str(m.h, k, nil, 0)
	if n < 0 {
		return "", false
	}
	buf := make([]byte, int(n)+1)
	C.jepa_model_meta_val_str(m.h, k, (*C.char)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)))
	return string(buf[:n]), true
}

func text(s string) (*C.char, C.int32_t, func()) {
	c := C.CString(s)
	return c, C.int32_t(len(s)), func() { C.free(unsafe.Pointer(c)) }
}

// Encode returns the vector of a text. With longText, texts longer than the model's
// max_words are read in pieces instead of being cut.
func (m *Model) Encode(s string, normalize, longText bool) ([]float32, error) {
	t, n, free := text(s)
	defer free()
	out := make([]float32, m.NEmbd)
	var r C.int32_t
	if longText {
		r = C.jepa_encode_document(m.h, t, n, (*C.float)(&out[0]), C.int32_t(m.NEmbd), C.bool(normalize))
	} else {
		r = C.jepa_encode(m.h, t, n, (*C.float)(&out[0]), C.int32_t(m.NEmbd), C.bool(normalize))
	}
	if r < 0 {
		return nil, lastError()
	}
	return out, nil
}

// EncodeBatch encodes several texts on threads threads (0 = all cores).
func (m *Model) EncodeBatch(texts []string, threads int, normalize, longText bool) ([][]float32, error) {
	n := len(texts)
	if n == 0 {
		return nil, nil
	}
	// The pointer array must live in C memory (cgo forbids Go memory holding Go pointers).
	ptrs := (*[1 << 28]*C.char)(C.malloc(C.size_t(n) * C.size_t(unsafe.Sizeof(uintptr(0)))))[:n:n]
	lens := make([]C.int32_t, n)
	for i, s := range texts {
		ptrs[i] = C.CString(s)
		lens[i] = C.int32_t(len(s))
	}
	defer func() {
		for _, p := range ptrs {
			C.free(unsafe.Pointer(p))
		}
		C.free(unsafe.Pointer(&ptrs[0]))
	}()
	flat := make([]float32, n*m.NEmbd)
	flags := C.uint32_t(0)
	if normalize {
		flags |= C.JEPA_FLAG_NORMALIZE
	}
	if longText {
		flags |= C.JEPA_FLAG_LONG_TEXT
	}
	r := C.jepa_encode_batch_ex(m.h, &ptrs[0], &lens[0], C.int32_t(n), (*C.float)(&flat[0]), C.int64_t(len(flat)), C.int32_t(threads), flags)
	if r < 0 {
		return nil, lastError()
	}
	out := make([][]float32, n)
	for i := range out {
		out[i] = flat[i*m.NEmbd : (i+1)*m.NEmbd]
	}
	return out, nil
}

// Predict runs the predictor on z.
func (m *Model) Predict(z []float32) ([]float32, error) {
	if len(z) != m.NEmbd {
		return nil, errors.New("z has the wrong size")
	}
	out := make([]float32, m.NEmbd)
	if C.jepa_predict(m.h, (*C.float)(&z[0]), (*C.float)(&out[0]), C.int32_t(m.NEmbd)) < 0 {
		return nil, lastError()
	}
	return out, nil
}

// Feature is one hashed feature of a text.
type Feature struct {
	Bucket uint32
	Weight float32
}

// Tokenize returns the hashed features of a text.
func (m *Model) Tokenize(s string) ([]Feature, error) {
	t, n, free := text(s)
	defer free()
	need := C.jepa_tokenize(m.h, t, n, nil, nil, 0)
	if need == C.JEPA_ERROR {
		return nil, lastError()
	}
	count := int(-need)
	if count == 0 {
		return nil, nil
	}
	b := make([]uint32, count)
	w := make([]float32, count)
	C.jepa_tokenize(m.h, t, n, (*C.uint32_t)(&b[0]), (*C.float)(&w[0]), C.int32_t(count))
	out := make([]Feature, count)
	for i := range out {
		out[i] = Feature{b[i], w[i]}
	}
	return out, nil
}
