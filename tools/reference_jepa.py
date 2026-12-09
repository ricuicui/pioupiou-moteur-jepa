# © 2026 Tony dev web. SPDX-License-Identifier: MIT
"""Plain-Python reference implementation of docs/GGUF-JEPA.md (no dependency, slow).

Written from the specification only, to check that the document is complete:

    python3 tools/reference_jepa.py model.gguf "some text"

Known approximation: §3.2 defines "alphanumeric" with the Unicode Alphabetic property, which the
Python standard library does not expose; str.isalpha() differs on some combining marks.
"""

import math
import struct
import sys
import unicodedata

MASK64 = (1 << 64) - 1
FNV_PRIME = 0x00000100000001B3
FOLD = {}
for src, dst in [("àâäá", "a"), ("éèêë", "e"), ("îïí", "i"), ("ôöó", "o"), ("ùûüú", "u"), ("ç", "c"), ("ÿ", "y"), ("ñ", "n")]:
    for ch in src:
        FOLD[ch] = dst


# ——— §1 container ———

class Reader:
    def __init__(self, data):
        self.d, self.p = data, 0

    def take(self, n):
        if self.p + n > len(self.d):
            raise ValueError("truncated")
        b = self.d[self.p:self.p + n]
        self.p += n
        return b

    def unpack(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self):
        return self.take(self.unpack("Q")).decode("utf-8")

    def value(self, t):
        simple = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 10: "Q", 11: "q", 12: "d"}
        if t in simple:
            return self.unpack(simple[t])
        if t == 7:
            return self.unpack("B") != 0
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.unpack("I"), self.unpack("Q")
            return [self.value(et) for _ in range(n)]
        raise ValueError("metadata type %d" % t)


def read_gguf(path):
    with open(path, "rb") as f:
        data = f.read()
    r = Reader(data)
    assert r.take(4) == b"GGUF", "not GGUF"
    version = r.unpack("I")
    assert version in (2, 3)
    n_t, n_kv = r.unpack("Q"), r.unpack("Q")
    meta = {}
    for _ in range(n_kv):
        k = r.string()
        meta[k] = r.value(r.unpack("I"))
    infos = []
    for _ in range(n_t):
        name = r.string()
        nd = r.unpack("I")
        dims = [r.unpack("Q") for _ in range(nd)]
        infos.append((name, dims, r.unpack("I"), r.unpack("Q")))
    align = meta.get("general.alignment", 32)
    start = (r.p + align - 1) // align * align
    tensors = {}
    for name, dims, t, off in infos:
        n = math.prod(dims)
        p = start + off
        if t == 0:
            vals = struct.unpack_from("<%df" % n, data, p)
        elif t == 1:
            vals = struct.unpack_from("<%de" % n, data, p)
        else:
            raise ValueError("tensor type %d not in this reference" % t)
        tensors[name] = (dims, list(vals))
    return meta, tensors


# ——— §3 tokenizer ———

def fnv1a(h, b):
    for x in b:
        h = ((h ^ x) * FNV_PRIME) & MASK64
    return h


def fmix64(h):
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & MASK64
    h ^= h >> 33
    h = (h * 0xC4CEB9FE1A85EC53) & MASK64
    return h ^ (h >> 33)


def alphanumeric(c):
    return c.isalpha() or unicodedata.category(c) in ("Nd", "Nl", "No")


def tokenize(meta, text):
    B = meta["jepa.tokenizer.hash_bits"]
    W = meta["jepa.tokenizer.max_words"]
    kinds = {k: (meta["jepa.tokenizer.%s.seed" % k], meta["jepa.tokenizer.%s.weight" % k])
             for k in meta["jepa.tokenizer.features"]}
    symbols = meta.get("jepa.tokenizer.symbols", "")
    digits = meta.get("jepa.tokenizer.digits_to_zero", True)
    accents = meta.get("jepa.tokenizer.fold_accents", True)
    breaks = meta.get("jepa.tokenizer.negation.breaks", ".,;:!?")
    mask = (1 << B) - 1

    def bucket(h):
        return fmix64(h) & mask

    out, words, brk, word = [], [], [], ""
    pending_break = False
    numbers = []
    num = {"int": "", "frac": None, "sep": False}

    def flush_number():
        if num["int"]:
            numbers.append((num["int"], num["frac"]))
        num["int"], num["frac"], num["sep"] = "", None, False

    stop = False
    for c0 in text:
        if "number" in kinds:  # §3.6, on the original code point
            if c0 in "0123456789":
                if num["sep"]:
                    num["frac"], num["sep"] = "", False
                if num["frac"] is not None:
                    num["frac"] += c0
                else:
                    num["int"] += c0
            elif c0 in ".," and num["int"] and num["frac"] is None and not num["sep"]:
                num["sep"] = True
            else:
                flush_number()
        for c in c0.lower():
            if digits and c in "0123456789":
                c = "0"
            if accents:
                c = FOLD.get(c, c)
            if alphanumeric(c):
                word += c
                continue
            if word:
                words.append(word)
                brk.append(pending_break)
                pending_break = False
                word = ""
            if "negation" in kinds and c in breaks:
                pending_break = True
            if "symbol" in kinds and c in symbols:
                seed, w = kinds["symbol"]
                out.append((bucket(fnv1a(seed, c.encode())), w))
            if len(words) >= W:
                stop = True
                break
        if stop:
            break
    if word and not stop:
        words.append(word)
        brk.append(pending_break)
    if "number" in kinds:
        flush_number()
    for i, w in enumerate(words):
        if "word" in kinds:
            seed, wt = kinds["word"]
            out.append((bucket(fnv1a(seed, w.encode())), wt))
        if "pair" in kinds and i > 0:
            seed, wt = kinds["pair"]
            out.append((bucket(fnv1a(fnv1a(fnv1a(seed, words[i - 1].encode()), b" "), w.encode())), wt))
        if "trigram" in kinds:
            seed, wt = kinds["trigram"]
            L = "<" + w + ">"
            for j in range(len(L) - 2):
                out.append((bucket(fnv1a(seed, L[j:j + 3].encode())), wt))
    if "ordered_pair" in kinds:  # §3.4
        seed, wt = kinds["ordered_pair"]
        D = meta.get("jepa.tokenizer.ordered_pair.max_distance", 3)
        for i in range(len(words)):
            for d in range(2, min(D, i) + 1):
                h = fnv1a(fnv1a(seed, words[i - d].encode()), (">%d" % d).encode())
                out.append((bucket(fnv1a(h, words[i].encode())), wt))
    if "negation" in kinds:  # §3.5
        seed, wt = kinds["negation"]
        negs = set(meta["jepa.tokenizer.negation.words"])
        scope = meta.get("jepa.tokenizer.negation.scope", 4)
        remaining, any_neg = 0, False
        for w, b in zip(words, brk):
            if b:
                remaining = 0
            if w in negs:
                remaining, any_neg = scope, True
            elif remaining > 0:
                out.append((bucket(fnv1a(fnv1a(seed, b"!"), w.encode())), wt))
                remaining -= 1
        if any_neg:
            out.append((bucket(fnv1a(seed, b"!")), wt))
    if "number" in kinds:  # §3.6
        seed, wt = kinds["number"]
        max_exact = meta.get("jepa.tokenizer.number.max_exact", 100)
        for ip, fp in numbers:
            v = ip.lstrip("0") or "0"
            out.append((bucket(fnv1a(seed, ("m%d" % min(len(v), 12)).encode())), wt))
            out.append((bucket(fnv1a(seed, b"dec" if fp is not None else b"int")), wt))
            if fp is None and int(v) <= max_exact:
                out.append((bucket(fnv1a(seed, ("=%d" % int(v)).encode())), wt))
    return out


# ——— §5 computation ———

def matvec(W, b, x):
    n_in = len(x)
    return [b[k] + sum(W[k * n_in + j] * x[j] for j in range(n_in)) for k in range(len(b))]


def encode(meta, tensors, text):
    n_feat = meta["jepa.feature_length"]
    feats = tokenize(meta, text)
    s = 1.0 / math.sqrt(max(sum(w for _, w in feats), 1.0))
    E = tensors["token_embd.weight"][1]
    e = [0.0] * n_feat
    for b, w in feats:
        for j in range(n_feat):
            e[j] += w * s * E[b * n_feat + j]
    h = [math.tanh(v) for v in matvec(tensors["enc.fc1.weight"][1], tensors["enc.fc1.bias"][1], e)]
    return matvec(tensors["enc.fc2.weight"][1], tensors["enc.fc2.bias"][1], h)


def predict(tensors, z):
    h = [max(v, 0.0) for v in matvec(tensors["pred.fc1.weight"][1], tensors["pred.fc1.bias"][1], z)]
    return matvec(tensors["pred.fc2.weight"][1], tensors["pred.fc2.bias"][1], h)


if __name__ == "__main__":
    meta, tensors = read_gguf(sys.argv[1])
    assert meta["general.architecture"] == "jepa"
    print(encode(meta, tensors, sys.argv[2]))
