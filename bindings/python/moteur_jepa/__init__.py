# © 2026 Tony dev web. SPDX-License-Identifier: MIT
"""Python bindings for pioupiou-moteur-jepa (ctypes, no dependency).

    from moteur_jepa import Model
    m = Model("model.gguf")
    v = m.encode("The cat sleeps")          # list of floats, unit length
    vs = m.encode_batch(["a", "b"], threads=4)

The shared library is looked up in $MOTEUR_JEPA_LIB, inside this package (installed wheel),
then in target/release of a source checkout.
"""

import ctypes
import os
import sys
from ctypes import POINTER, c_bool, c_char_p, c_float, c_int32, c_int64, c_size_t, c_uint8, c_uint32, c_void_p

API_VERSION = 1
_ERROR = -(2**31)


def _lib_name():
    if sys.platform == "darwin":
        return "libmoteur_jepa.dylib"
    if sys.platform == "win32":
        return "moteur_jepa.dll"
    return "libmoteur_jepa.so"


def _load():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.environ.get("MOTEUR_JEPA_LIB"),
                  os.path.join(here, _lib_name()),
                  os.path.join(here, "..", "..", "..", "target", "release", _lib_name())]
    for c in candidates:
        if c and os.path.exists(c):
            return ctypes.CDLL(c)
    raise OSError("pioupiou-moteur-jepa library not found; set MOTEUR_JEPA_LIB to the path of " + _lib_name())


_lib = _load()
_lib.jepa_api_version.restype = c_uint32
_lib.jepa_version.restype = c_char_p
_lib.jepa_last_error.restype = c_char_p
_lib.jepa_model_load_from_file.argtypes = [c_char_p]
_lib.jepa_model_load_from_file.restype = c_void_p
_lib.jepa_model_load_from_buffer.argtypes = [POINTER(c_uint8), c_size_t]
_lib.jepa_model_load_from_buffer.restype = c_void_p
_lib.jepa_model_free.argtypes = [c_void_p]
_lib.jepa_model_n_embd.argtypes = [c_void_p]
_lib.jepa_model_n_embd.restype = c_int32
_lib.jepa_model_has_predictor.argtypes = [c_void_p]
_lib.jepa_model_has_predictor.restype = c_int32
_lib.jepa_model_meta_val_str.argtypes = [c_void_p, c_char_p, c_char_p, c_size_t]
_lib.jepa_model_meta_val_str.restype = c_int32
_lib.jepa_tokenize.argtypes = [c_void_p, c_char_p, c_int32, POINTER(c_uint32), POINTER(c_float), c_int32]
_lib.jepa_tokenize.restype = c_int32
_lib.jepa_encode.argtypes = [c_void_p, c_char_p, c_int32, POINTER(c_float), c_int32, c_bool]
_lib.jepa_encode.restype = c_int32
_lib.jepa_encode_batch.argtypes = [c_void_p, POINTER(c_char_p), POINTER(c_int32), c_int32, POINTER(c_float), c_int64, c_int32, c_bool]
_lib.jepa_encode_batch.restype = c_int32
_lib.jepa_encode_document.argtypes = [c_void_p, c_char_p, c_int32, POINTER(c_float), c_int32, c_bool]
_lib.jepa_encode_document.restype = c_int32
_lib.jepa_encode_batch_ex.argtypes = [c_void_p, POINTER(c_char_p), POINTER(c_int32), c_int32, POINTER(c_float), c_int64, c_int32, c_uint32]
_lib.jepa_encode_batch_ex.restype = c_int32
_lib.jepa_predict.argtypes = [c_void_p, POINTER(c_float), POINTER(c_float), c_int32]
_lib.jepa_predict.restype = c_int32

if _lib.jepa_api_version() != API_VERSION:
    raise OSError("pioupiou-moteur-jepa library has API %d, these bindings expect %d" % (_lib.jepa_api_version(), API_VERSION))


class JepaError(RuntimeError):
    pass


def _check(r):
    if r == _ERROR or r is None:
        raise JepaError(_lib.jepa_last_error().decode("utf-8", "replace"))
    return r


def version():
    return _lib.jepa_version().decode()


class Model:
    """A JEPA encoder loaded from a GGUF file (path) or from bytes."""

    def __init__(self, source):
        if isinstance(source, (bytes, bytearray)):
            buf = (c_uint8 * len(source)).from_buffer_copy(source)
            h = _lib.jepa_model_load_from_buffer(buf, len(source))
        else:
            h = _lib.jepa_model_load_from_file(os.fsencode(source))
        if not h:
            raise JepaError(_lib.jepa_last_error().decode("utf-8", "replace"))
        self._h = h
        self.n_embd = _check(_lib.jepa_model_n_embd(h))
        self.has_predictor = bool(_check(_lib.jepa_model_has_predictor(h)))

    def close(self):
        if getattr(self, "_h", None):
            _lib.jepa_model_free(self._h)
            self._h = None

    __del__ = close

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def meta(self, key):
        """A metadata value as text, or None if absent."""
        k = key.encode()
        n = _lib.jepa_model_meta_val_str(self._h, k, None, 0)
        if n < 0:
            return None
        buf = ctypes.create_string_buffer(n + 1)
        _lib.jepa_model_meta_val_str(self._h, k, buf, n + 1)
        return buf.value.decode("utf-8", "replace")

    def tokenize(self, text):
        """The hashed features of a text: list of (bucket, weight)."""
        t = text.encode("utf-8")
        n = -_check(_lib.jepa_tokenize(self._h, t, len(t), None, None, 0))
        if n <= 0:
            return []
        b, w = (c_uint32 * n)(), (c_float * n)()
        _check(_lib.jepa_tokenize(self._h, t, len(t), b, w, n))
        return list(zip(b, w))

    def encode(self, text, normalize=True, long_text=False):
        """The vector of a text. With long_text, a text longer than max_words words is read
        in pieces instead of being cut."""
        t = text.encode("utf-8")
        out = (c_float * self.n_embd)()
        f = _lib.jepa_encode_document if long_text else _lib.jepa_encode
        _check(f(self._h, t, len(t), out, self.n_embd, normalize))
        return list(out)

    def encode_batch(self, texts, threads=0, normalize=True, long_text=False):
        enc = [t.encode("utf-8") for t in texts]
        n = len(enc)
        if n == 0:
            return []
        ptrs = (c_char_p * n)(*enc)
        lens = (c_int32 * n)(*[len(e) for e in enc])
        out = (c_float * (n * self.n_embd))()
        flags = (1 if normalize else 0) | (2 if long_text else 0)
        _check(_lib.jepa_encode_batch_ex(self._h, ptrs, lens, n, out, n * self.n_embd, threads, flags))
        d = self.n_embd
        return [list(out[i * d:(i + 1) * d]) for i in range(n)]

    def predict(self, z):
        """The predictor: the vector expected to follow z."""
        if len(z) != self.n_embd:
            raise ValueError("z must hold %d numbers" % self.n_embd)
        zin, out = (c_float * self.n_embd)(*z), (c_float * self.n_embd)()
        _check(_lib.jepa_predict(self._h, zin, out, self.n_embd))
        return list(out)


def cosine(a, b):
    import math
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0
