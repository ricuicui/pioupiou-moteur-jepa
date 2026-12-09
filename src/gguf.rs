// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! GGUF files (version 3, little-endian): reader and writer.
//!
//! The reader works on any byte buffer: a file mapped in memory (nothing is copied until a tensor
//! is read) or bytes already in memory, for example decrypted by the host application.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use crate::half::{bf16_to_f32, f16_to_f32, f32_to_f16};

pub const MAGIC: &[u8; 4] = b"GGUF";
pub const VERSION: u32 = 3;
pub const DEFAULT_ALIGNMENT: usize = 32;

/// A metadata value, with its GGUF type.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    /// Element type and elements (all of that type).
    Array(ValueType, Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

/// The GGUF metadata type numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl ValueType {
    fn from_u32(n: u32) -> Result<ValueType, String> {
        use ValueType::*;
        Ok(match n {
            0 => U8,
            1 => I8,
            2 => U16,
            3 => I16,
            4 => U32,
            5 => I32,
            6 => F32,
            7 => Bool,
            8 => String,
            9 => Array,
            10 => U64,
            11 => I64,
            12 => F64,
            _ => return Err(format!("unknown GGUF metadata type {n}")),
        })
    }
}

impl Value {
    pub fn value_type(&self) -> ValueType {
        match self {
            Value::U8(_) => ValueType::U8,
            Value::I8(_) => ValueType::I8,
            Value::U16(_) => ValueType::U16,
            Value::I16(_) => ValueType::I16,
            Value::U32(_) => ValueType::U32,
            Value::I32(_) => ValueType::I32,
            Value::F32(_) => ValueType::F32,
            Value::Bool(_) => ValueType::Bool,
            Value::String(_) => ValueType::String,
            Value::Array(..) => ValueType::Array,
            Value::U64(_) => ValueType::U64,
            Value::I64(_) => ValueType::I64,
            Value::F64(_) => ValueType::F64,
        }
    }

    /// Any integer type, as u64 (negative values give None).
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Any number, as f64.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(_, v) => Some(v),
            _ => None,
        }
    }

    /// An array of strings.
    pub fn strings<S: AsRef<str>>(items: &[S]) -> Value {
        Value::Array(ValueType::String, items.iter().map(|s| Value::String(s.as_ref().to_string())).collect())
    }

    /// A short human-readable form, for dumps.
    pub fn display(&self) -> String {
        match self {
            Value::String(s) => format!("{s:?}"),
            Value::Array(t, v) => {
                let head: Vec<String> = v.iter().take(8).map(|x| x.display()).collect();
                let more = if v.len() > 8 { format!(", … ({} items)", v.len()) } else { String::new() };
                format!("[{}{}] ({:?})", head.join(", "), more, t)
            }
            Value::U8(v) => v.to_string(),
            Value::I8(v) => v.to_string(),
            Value::U16(v) => v.to_string(),
            Value::I16(v) => v.to_string(),
            Value::U32(v) => v.to_string(),
            Value::I32(v) => v.to_string(),
            Value::F32(v) => v.to_string(),
            Value::Bool(v) => v.to_string(),
            Value::U64(v) => format!("{v} ({v:#x})"),
            Value::I64(v) => v.to_string(),
            Value::F64(v) => v.to_string(),
        }
    }
}

/// Tensor element types (ggml numbering). Only the ones this engine decodes are named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    BF16,
    Other(u32),
}

impl TensorType {
    pub fn from_u32(n: u32) -> TensorType {
        match n {
            0 => TensorType::F32,
            1 => TensorType::F16,
            2 => TensorType::Q4_0,
            8 => TensorType::Q8_0,
            30 => TensorType::BF16,
            n => TensorType::Other(n),
        }
    }

    pub fn to_u32(self) -> u32 {
        match self {
            TensorType::F32 => 0,
            TensorType::F16 => 1,
            TensorType::Q4_0 => 2,
            TensorType::Q8_0 => 8,
            TensorType::BF16 => 30,
            TensorType::Other(n) => n,
        }
    }

    /// (elements per block, bytes per block), or None for a type this engine does not know.
    pub fn block(self) -> Option<(usize, usize)> {
        match self {
            TensorType::F32 => Some((1, 4)),
            TensorType::F16 | TensorType::BF16 => Some((1, 2)),
            TensorType::Q4_0 => Some((32, 18)),
            TensorType::Q8_0 => Some((32, 34)),
            TensorType::Other(_) => None,
        }
    }

    pub fn name(self) -> String {
        match self {
            TensorType::F32 => "F32".into(),
            TensorType::F16 => "F16".into(),
            TensorType::Q4_0 => "Q4_0".into(),
            TensorType::Q8_0 => "Q8_0".into(),
            TensorType::BF16 => "BF16".into(),
            TensorType::Other(n) => format!("type {n}"),
        }
    }

    /// Bytes taken by `n` elements.
    pub fn size_of(self, n: usize) -> Option<usize> {
        let (per, bytes) = self.block()?;
        if !n.is_multiple_of(per) {
            return None;
        }
        (n / per).checked_mul(bytes)
    }
}

/// A tensor: name, shape (first dimension varies fastest, as in ggml), type, absolute offset.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ttype: TensorType,
    /// Absolute position of the first byte in the buffer.
    pub start: usize,
    pub size: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().product()
    }
}

/// The bytes behind a GGUF file.
enum Storage {
    Mapped(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl Storage {
    fn bytes(&self) -> &[u8] {
        match self {
            Storage::Mapped(m) => m,
            Storage::Owned(v) => v,
        }
    }
}

/// A parsed GGUF file.
pub struct Gguf {
    storage: Storage,
    pub version: u32,
    pub alignment: usize,
    /// Metadata, in file order.
    pub metadata: Vec<(String, Value)>,
    index: HashMap<String, usize>,
    /// Tensors, in file order.
    pub tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self.p.checked_add(n).ok_or("GGUF file truncated")?;
        let s = self.b.get(self.p..end).ok_or("GGUF file truncated")?;
        self.p = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], String> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn len(&mut self) -> Result<usize, String> {
        let n = self.u64()?;
        // A length can never exceed what is left in the buffer: refuse it before allocating.
        if n > (self.b.len() - self.p) as u64 {
            return Err("GGUF file truncated (length past end of file)".into());
        }
        Ok(n as usize)
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.len()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "GGUF string is not UTF-8".to_string())
    }
    fn value(&mut self, t: ValueType, depth: u32) -> Result<Value, String> {
        Ok(match t {
            ValueType::U8 => Value::U8(self.arr::<1>()?[0]),
            ValueType::I8 => Value::I8(self.arr::<1>()?[0] as i8),
            ValueType::U16 => Value::U16(u16::from_le_bytes(self.arr()?)),
            ValueType::I16 => Value::I16(i16::from_le_bytes(self.arr()?)),
            ValueType::U32 => Value::U32(self.u32()?),
            ValueType::I32 => Value::I32(i32::from_le_bytes(self.arr()?)),
            ValueType::F32 => Value::F32(f32::from_le_bytes(self.arr()?)),
            ValueType::Bool => Value::Bool(self.arr::<1>()?[0] != 0),
            ValueType::String => Value::String(self.string()?),
            ValueType::Array => {
                if depth > 4 {
                    return Err("GGUF arrays nested too deeply".into());
                }
                let et = ValueType::from_u32(self.u32()?)?;
                let n = self.len()?;
                let mut v = Vec::with_capacity(n.min(1 << 16));
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Array(et, v)
            }
            ValueType::U64 => Value::U64(self.u64()?),
            ValueType::I64 => Value::I64(i64::from_le_bytes(self.arr()?)),
            ValueType::F64 => Value::F64(f64::from_le_bytes(self.arr()?)),
        })
    }
}

impl Gguf {
    /// Maps a file in memory and parses it.
    pub fn open(path: &Path) -> Result<Gguf, String> {
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // SAFETY: the file must not be modified while the model is loaded (as with llama.cpp).
        let map = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| format!("{}: {e}", path.display()))?;
        Gguf::parse(Storage::Mapped(map))
    }

    /// Parses a GGUF file already in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Gguf, String> {
        Gguf::parse(Storage::Owned(bytes))
    }

    fn parse(storage: Storage) -> Result<Gguf, String> {
        let b = storage.bytes();
        let mut c = Cursor { b, p: 0 };
        if c.take(4)? != MAGIC {
            return Err("not a GGUF file".into());
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let n_tensors = c.len()?;
        let n_kv = c.len()?;
        // Counts come from the file: never reserve more than a modest amount up front.
        let mut metadata = Vec::with_capacity(n_kv.min(1 << 12));
        let mut index = HashMap::new();
        for _ in 0..n_kv {
            let key = c.string()?;
            let t = ValueType::from_u32(c.u32()?)?;
            let v = c.value(t, 0)?;
            if index.insert(key.clone(), metadata.len()).is_some() {
                return Err(format!("duplicate metadata key {key}"));
            }
            metadata.push((key, v));
        }
        let alignment = match index.get("general.alignment") {
            Some(&i) => metadata[i].1.as_u64().ok_or("general.alignment must be an integer")? as usize,
            None => DEFAULT_ALIGNMENT,
        };
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(format!("general.alignment must be a power of two, got {alignment}"));
        }
        let mut raw = Vec::with_capacity(n_tensors.min(1 << 12));
        for _ in 0..n_tensors {
            let name = c.string()?;
            let nd = c.u32()? as usize;
            if nd == 0 || nd > 4 {
                return Err(format!("tensor {name}: {nd} dimensions (1 to 4 expected)"));
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(c.u64()? as usize);
            }
            let ttype = TensorType::from_u32(c.u32()?);
            let offset = c.u64()? as usize;
            raw.push((name, dims, ttype, offset));
        }
        let data = c.p.div_ceil(alignment) * alignment;
        let mut tensors = Vec::with_capacity(n_tensors.min(1 << 12));
        let mut tensor_index = HashMap::new();
        for (name, dims, ttype, offset) in raw {
            let n = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| format!("tensor {name}: shape overflows"))?;
            if offset % alignment != 0 {
                return Err(format!("tensor {name}: offset {offset} is not aligned to {alignment}"));
            }
            // Types this engine cannot decode are listed with size 0; using one is an error later.
            let size = match ttype.block() {
                Some(_) => ttype.size_of(n).ok_or_else(|| format!("tensor {name}: {n} elements do not fill whole {} blocks", ttype.name()))?,
                None => 0,
            };
            let start = data.checked_add(offset).ok_or("tensor offset overflows")?;
            if start.checked_add(size).is_none_or(|e| e > b.len()) {
                return Err(format!("tensor {name} runs past the end of the file"));
            }
            if tensor_index.insert(name.clone(), tensors.len()).is_some() {
                return Err(format!("duplicate tensor {name}"));
            }
            tensors.push(TensorInfo { name, dims, ttype, start, size });
        }
        Ok(Gguf { storage, version, alignment, metadata, index, tensors, tensor_index })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.index.get(key).map(|&i| &self.metadata[i].1)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }

    pub fn require_u64(&self, key: &str) -> Result<u64, String> {
        match self.get(key) {
            None => Err(format!("missing metadata {key}")),
            Some(v) => v.as_u64().ok_or_else(|| format!("metadata {key} must be a non-negative integer")),
        }
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// The raw bytes of a tensor.
    pub fn tensor_bytes(&self, t: &TensorInfo) -> &[u8] {
        &self.storage.bytes()[t.start..t.start + t.size]
    }

    /// A whole tensor decoded to f32.
    pub fn tensor_f32(&self, t: &TensorInfo) -> Result<Vec<f32>, String> {
        // Only types with a known size were checked against the file length.
        if t.ttype.block().is_none() {
            return Err(format!("tensor {}: {} is not supported", t.name, t.ttype.name()));
        }
        let mut out = vec![0.0; t.n_elements()];
        decode(t.ttype, self.tensor_bytes(t), &mut out).map_err(|e| format!("tensor {}: {e}", t.name))?;
        Ok(out)
    }
}

/// Decodes `out.len()` elements of type `t` from `bytes`.
pub fn decode(t: TensorType, bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    match t {
        TensorType::F32 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        TensorType::F16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        TensorType::BF16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        TensorType::Q8_0 => {
            for (o, blk) in out.chunks_mut(32).zip(bytes.chunks_exact(34)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for (l, x) in o.iter_mut().enumerate() {
                    *x = d * (blk[2 + l] as i8) as f32;
                }
            }
        }
        TensorType::Q4_0 => {
            for (o, blk) in out.chunks_mut(32).zip(bytes.chunks_exact(18)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..16 {
                    o[j] = d * ((blk[2 + j] & 0x0f) as i32 - 8) as f32;
                    o[j + 16] = d * ((blk[2 + j] >> 4) as i32 - 8) as f32;
                }
            }
        }
        TensorType::Other(n) => return Err(format!("tensor type {n} is not supported")),
    }
    Ok(())
}

/// Encodes f32 numbers as `t` (F32, F16, Q8_0 or Q4_0, the last two as ggml rounds them).
pub fn encode(t: TensorType, data: &[f32]) -> Result<Vec<u8>, String> {
    let mut o = Vec::with_capacity(t.size_of(data.len()).ok_or("element count does not fill whole blocks")?);
    match t {
        TensorType::F32 => data.iter().for_each(|x| o.extend(x.to_le_bytes())),
        TensorType::F16 => data.iter().for_each(|x| o.extend(f32_to_f16(*x).to_le_bytes())),
        TensorType::Q8_0 => {
            for blk in data.chunks_exact(32) {
                let amax = blk.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let d = amax / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                o.extend(f32_to_f16(d).to_le_bytes());
                o.extend(blk.iter().map(|x| (x * id).round() as i8 as u8));
            }
        }
        TensorType::Q4_0 => {
            for blk in data.chunks_exact(32) {
                // The value of largest magnitude, with its sign, maps to -8.
                let max = blk.iter().fold(0.0f32, |m, &x| if x.abs() > m.abs() { x } else { m });
                let d = max / -8.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                o.extend(f32_to_f16(d).to_le_bytes());
                for j in 0..16 {
                    let q = |x: f32| ((x * id + 8.5) as i32).clamp(0, 15) as u8;
                    o.push(q(blk[j]) | (q(blk[j + 16]) << 4));
                }
            }
        }
        other => return Err(format!("cannot write tensors of type {}", other.name())),
    }
    Ok(o)
}

/// Builds a GGUF file: metadata first, then tensors, each aligned.
pub struct GgufWriter {
    alignment: usize,
    metadata: Vec<(String, Value)>,
    tensors: Vec<(String, Vec<usize>, TensorType, Vec<u8>)>,
}

impl Default for GgufWriter {
    fn default() -> Self {
        GgufWriter::new()
    }
}

impl GgufWriter {
    pub fn new() -> GgufWriter {
        GgufWriter { alignment: DEFAULT_ALIGNMENT, metadata: Vec::new(), tensors: Vec::new() }
    }

    /// Adds or replaces a metadata entry. `general.alignment` also sets the alignment used.
    pub fn set(&mut self, key: &str, v: Value) {
        if key == "general.alignment"
            && let Some(a) = v.as_u64()
        {
            self.alignment = a as usize;
        }
        match self.metadata.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = v,
            None => self.metadata.push((key.to_string(), v)),
        }
    }

    /// Adds a tensor from f32 numbers, stored as `t`. `dims` puts the fastest dimension first.
    pub fn add_tensor(&mut self, name: &str, dims: &[usize], t: TensorType, data: &[f32]) -> Result<(), String> {
        if dims.iter().product::<usize>() != data.len() {
            return Err(format!("tensor {name}: shape {dims:?} does not hold {} numbers", data.len()));
        }
        if self.tensors.iter().any(|x| x.0 == name) {
            return Err(format!("duplicate tensor {name}"));
        }
        let bytes = encode(t, data).map_err(|e| format!("tensor {name}: {e}"))?;
        self.tensors.push((name.to_string(), dims.to_vec(), t, bytes));
        Ok(())
    }

    /// The whole file.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let a = self.alignment;
        if a == 0 || !a.is_power_of_two() {
            return Err(format!("alignment must be a power of two, got {a}"));
        }
        let mut o = Vec::new();
        o.extend(MAGIC);
        o.extend(VERSION.to_le_bytes());
        o.extend((self.tensors.len() as u64).to_le_bytes());
        o.extend((self.metadata.len() as u64).to_le_bytes());
        for (k, v) in &self.metadata {
            put_string(&mut o, k);
            o.extend((v.value_type() as u32).to_le_bytes());
            put_value(&mut o, v)?;
        }
        let mut offset = 0usize;
        for (name, dims, t, bytes) in &self.tensors {
            put_string(&mut o, name);
            o.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                o.extend((*d as u64).to_le_bytes());
            }
            o.extend(t.to_u32().to_le_bytes());
            o.extend((offset as u64).to_le_bytes());
            offset = (offset + bytes.len()).div_ceil(a) * a;
        }
        o.resize(o.len().div_ceil(a) * a, 0);
        for (_, _, _, bytes) in &self.tensors {
            o.extend(bytes);
            o.resize(o.len().div_ceil(a) * a, 0);
        }
        Ok(o)
    }

    pub fn write_to(&self, path: &Path) -> Result<(), String> {
        let bytes = self.to_bytes()?;
        let mut f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        f.write_all(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }
}

fn put_string(o: &mut Vec<u8>, s: &str) {
    o.extend((s.len() as u64).to_le_bytes());
    o.extend(s.as_bytes());
}

fn put_value(o: &mut Vec<u8>, v: &Value) -> Result<(), String> {
    match v {
        Value::U8(x) => o.push(*x),
        Value::I8(x) => o.push(*x as u8),
        Value::U16(x) => o.extend(x.to_le_bytes()),
        Value::I16(x) => o.extend(x.to_le_bytes()),
        Value::U32(x) => o.extend(x.to_le_bytes()),
        Value::I32(x) => o.extend(x.to_le_bytes()),
        Value::F32(x) => o.extend(x.to_le_bytes()),
        Value::Bool(x) => o.push(*x as u8),
        Value::String(s) => put_string(o, s),
        Value::Array(t, items) => {
            o.extend((*t as u32).to_le_bytes());
            o.extend((items.len() as u64).to_le_bytes());
            for it in items {
                if it.value_type() != *t {
                    return Err(format!("array of {t:?} holds a {:?}", it.value_type()));
                }
                put_value(o, it)?;
            }
        }
        Value::U64(x) => o.extend(x.to_le_bytes()),
        Value::I64(x) => o.extend(x.to_le_bytes()),
        Value::F64(x) => o.extend(x.to_le_bytes()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_then_read() {
        let mut w = GgufWriter::new();
        w.set("general.architecture", Value::String("jepa".into()));
        w.set("a.u64", Value::U64(u64::MAX));
        w.set("a.list", Value::strings(&["x", "yz"]));
        w.set("a.f", Value::F32(0.5));
        let data: Vec<f32> = (0..64).map(|i| i as f32 * 0.25 - 3.0).collect();
        w.add_tensor("t.f16", &[8, 8], TensorType::F16, &data).unwrap();
        w.add_tensor("t.f32", &[3], TensorType::F32, &[1.0, 2.0, 3.0]).unwrap();
        w.add_tensor("t.q8", &[64], TensorType::Q8_0, &data).unwrap();
        w.add_tensor("t.q4", &[64], TensorType::Q4_0, &data).unwrap();
        let g = Gguf::from_bytes(w.to_bytes().unwrap()).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.get_str("general.architecture"), Some("jepa"));
        assert_eq!(g.get_u64("a.u64"), Some(u64::MAX));
        assert_eq!(g.get("a.list").unwrap().as_array().unwrap().len(), 2);
        let t = g.tensor("t.f16").unwrap();
        assert_eq!(t.dims, [8, 8]);
        assert_eq!(t.start % 32, 0);
        assert_eq!(g.tensor_f32(t).unwrap(), data);
        assert_eq!(g.tensor_f32(g.tensor("t.f32").unwrap()).unwrap(), [1.0, 2.0, 3.0]);
        let q = g.tensor_f32(g.tensor("t.q8").unwrap()).unwrap();
        // Q8_0 error is at most half a step, step = max |x| / 127 ≈ 0.1 here.
        assert!(q.iter().zip(&data).all(|(a, b)| (a - b).abs() <= 0.051));
        // Q4_0: 16 levels, step = max |x| / 8 per block of 32.
        let q = g.tensor_f32(g.tensor("t.q4").unwrap()).unwrap();
        for (blk, orig) in q.chunks(32).zip(data.chunks(32)) {
            let step = orig.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 8.0;
            assert!(blk.iter().zip(orig).all(|(a, b)| (a - b).abs() <= step * 0.51 + 1e-3), "{blk:?}");
        }
    }

    #[test]
    fn rejects_garbage() {
        assert!(Gguf::from_bytes(b"GGML".to_vec()).is_err());
        assert!(Gguf::from_bytes(b"GGUF\x03\0\0\0".to_vec()).is_err());
        // Absurd metadata count must not allocate.
        let mut b = b"GGUF\x03\0\0\0".to_vec();
        b.extend(0u64.to_le_bytes());
        b.extend(u64::MAX.to_le_bytes());
        assert!(Gguf::from_bytes(b).is_err());
    }
}
