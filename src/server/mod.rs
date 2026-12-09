// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! The OpenAI-compatible server behind `jepa-server`: routes, search index and metrics.

pub mod http;

use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::math::{dot, normalize};
use crate::model::{LongText, Model};
use http::{Limits, Request, Response};

/// Server settings (`jepa-server` options).
#[derive(Clone, Debug)]
pub struct Config {
    pub model: String,
    pub host: String,
    pub port: u16,
    /// Threads used to encode one request (0 = all cores).
    pub threads: usize,
    /// Connections handled at once.
    pub threads_http: usize,
    pub alias: Option<String>,
    pub api_key: Option<String>,
    /// Unit-length vectors (as OpenAI).
    pub normalize: bool,
    pub long_text: LongText,
    pub max_inputs: usize,
    /// Text file, one document per line, searchable with /v1/search.
    pub index: Option<String>,
    /// Serve /metrics.
    pub metrics: bool,
    pub timeout: Duration,
    pub max_body: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            model: String::new(),
            host: "127.0.0.1".into(),
            port: 8080,
            threads: 0,
            threads_http: 4,
            alias: None,
            api_key: None,
            normalize: true,
            long_text: LongText::Chunks,
            max_inputs: 2048,
            index: None,
            metrics: false,
            timeout: Duration::from_secs(30),
            max_body: 16 << 20,
        }
    }
}

/// Routes counted by the metrics.
const ROUTES: [&str; 9] = ["/health", "/metrics", "/v1/models", "/v1/embeddings", "/v1/rerank", "/v1/jepa/predict", "/v1/search", "unsupported", "other"];

#[derive(Default)]
struct Metrics {
    requests: [AtomicU64; ROUTES.len()],
    errors: [AtomicU64; ROUTES.len()],
    micros: [AtomicU64; ROUTES.len()],
    texts: AtomicU64,
    features: AtomicU64,
}

/// A searchable list of documents.
struct Index {
    texts: Vec<String>,
    /// Unit vectors, `n_embd` each, back to back.
    vectors: Vec<f32>,
}

pub struct State {
    model: Model,
    id: String,
    created: u64,
    cfg: Config,
    index: Option<Index>,
    metrics: Metrics,
    started: Instant,
}

type Reply = Result<Value, (u16, String)>;

fn bad(msg: impl Into<String>) -> (u16, String) {
    (400, msg.into())
}

impl State {
    /// Loads the model (and the index, if any).
    pub fn new(cfg: Config) -> Result<State, String> {
        let model = Model::load(cfg.model.as_ref()).map_err(|e| format!("cannot load {}: {e}", cfg.model))?;
        let id = cfg.alias.clone().or_else(|| model.name().map(str::to_string)).unwrap_or_else(|| {
            std::path::Path::new(&cfg.model).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "jepa".into())
        });
        let index = match &cfg.index {
            None => None,
            Some(path) => {
                let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
                let texts: Vec<String> = text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect();
                let vs = model.encode_batch_with(&texts, cfg.threads, true, cfg.long_text);
                Some(Index { texts, vectors: vs.concat() })
            }
        };
        let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        Ok(State { model, id, created, cfg, index, metrics: Metrics::default(), started: Instant::now() })
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn index_len(&self) -> Option<usize> {
        self.index.as_ref().map(|i| i.texts.len())
    }

    fn authorized(&self, req: &Request) -> bool {
        let Some(key) = &self.cfg.api_key else { return true };
        let want = format!("Bearer {key}");
        let got = req.header("authorization").unwrap_or("").as_bytes();
        // Constant-time comparison.
        got.len() == want.len() && got.iter().zip(want.as_bytes()).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0
    }

    /// Handles one request.
    pub fn handle(&self, req: &Request) -> Response {
        let t0 = Instant::now();
        let path = req.path.trim_end_matches('/');
        let (route, resp) = self.route(req, path);
        let r = ROUTES.iter().position(|x| *x == route).unwrap_or(ROUTES.len() - 1);
        let m = &self.metrics;
        m.requests[r].fetch_add(1, Ordering::Relaxed);
        if resp.status >= 400 {
            m.errors[r].fetch_add(1, Ordering::Relaxed);
        }
        m.micros[r].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        eprintln!("{} {} {} {:.1} ms", req.method, req.path, resp.status, t0.elapsed().as_secs_f64() * 1e3);
        resp.header("Access-Control-Allow-Origin", "*")
    }

    fn route(&self, req: &Request, path: &str) -> (&'static str, Response) {
        let method = req.method.as_str();
        if method == "OPTIONS" {
            return (
                "other",
                Response::new(204, "text/plain", "").header("Access-Control-Allow-Methods", "GET, POST, OPTIONS").header("Access-Control-Allow-Headers", "Authorization, Content-Type"),
            );
        }
        let route: &'static str = match path {
            "/health" => "/health",
            "/metrics" => "/metrics",
            "" | "/v1/models" | "/models" => "/v1/models",
            "/v1/embeddings" | "/embeddings" => "/v1/embeddings",
            "/v1/rerank" | "/rerank" | "/v1/reranking" | "/reranking" => "/v1/rerank",
            "/v1/jepa/predict" => "/v1/jepa/predict",
            "/v1/search" => "/v1/search",
            "/v1/chat/completions" | "/chat/completions" | "/v1/completions" | "/completions" => "unsupported",
            _ => "other",
        };
        let needs_post = matches!(route, "/v1/embeddings" | "/v1/rerank" | "/v1/jepa/predict" | "/v1/search" | "unsupported");
        let reply: Reply = if route == "other" {
            Err((404, format!("Unknown route {path}")))
        } else if (needs_post && method != "POST") || (!needs_post && method != "GET") {
            Err((405, "Method not allowed".into()))
        } else if route == "/health" {
            Ok(json!({ "status": "ok" }))
        } else if route == "/metrics" {
            if !self.cfg.metrics {
                Err((404, "metrics are off (start the server with --metrics)".into()))
            } else {
                return (route, Response::new(200, "text/plain; version=0.0.4", self.prometheus()));
            }
        } else if path.starts_with("/v1") && !self.authorized(req) {
            Err((401, "Invalid API key".into()))
        } else if route == "unsupported" {
            Err((501, "A JEPA encoder does not generate text: this server provides /v1/embeddings, /v1/rerank, /v1/models.".into()))
        } else if route == "/v1/models" {
            Ok(self.models())
        } else {
            match serde_json::from_slice::<Value>(&req.body) {
                Err(e) => Err(bad(format!("invalid JSON: {e}"))),
                Ok(body) => match route {
                    "/v1/embeddings" => self.embeddings(&body),
                    "/v1/rerank" => self.rerank(&body),
                    "/v1/jepa/predict" => self.predict(&body),
                    _ => self.search(&body),
                },
            }
        };
        let resp = match reply {
            Ok(v) => Response::new(200, "application/json", v.to_string()),
            Err((status, msg)) => {
                let kind = match status {
                    401 => "authentication_error",
                    501 => "not_implemented_error",
                    s if s >= 500 => "server_error",
                    _ => "invalid_request_error",
                };
                Response::new(status, "application/json", json!({ "error": { "message": msg, "type": kind, "param": null, "code": null } }).to_string())
            }
        };
        (route, resp)
    }

    fn models(&self) -> Value {
        let m = &self.model;
        let hp = m.hparams();
        let features: Vec<&str> = crate::tokenizer::FeatureKind::ALL.iter().filter(|k| hp.tokenizer.params(**k).is_some()).map(|k| k.name()).collect();
        json!({
            "object": "list",
            "data": [{
                "id": self.id,
                "object": "model",
                "created": self.created,
                "owned_by": "pioupiou-moteur-jepa",
                "meta": {
                    "architecture": "jepa",
                    "n_embd": m.n_embd(),
                    "n_params": m.n_params(),
                    "n_buckets": hp.tokenizer.n_buckets(),
                    "max_words": hp.tokenizer.max_words,
                    "tokenizer": "jepa-hash",
                    "features": features,
                    "has_predictor": m.has_predictor(),
                    "long_text": if self.cfg.long_text == LongText::Chunks { "chunks" } else { "truncate" },
                    "index_size": self.index_len(),
                }
            }]
        })
    }

    /// Strings from `input` (a string or an array of strings).
    fn inputs<'a>(&self, body: &'a Value, field: &str) -> Result<Vec<&'a str>, (u16, String)> {
        let input = body.get(field).ok_or_else(|| bad(format!("missing field `{field}`")))?;
        let texts: Vec<&str> = match input {
            Value::String(s) => vec![s.as_str()],
            Value::Array(items) => {
                if items.is_empty() {
                    return Err(bad(format!("`{field}` must not be empty")));
                }
                items
                    .iter()
                    .map(|v| v.as_str().ok_or_else(|| bad(format!("`{field}` must be a string or an array of strings (token ids are not supported: this model has no vocabulary)"))))
                    .collect::<Result<_, _>>()?
            }
            _ => return Err(bad(format!("`{field}` must be a string or an array of strings"))),
        };
        if texts.len() > self.cfg.max_inputs {
            return Err(bad(format!("too many inputs: {} (at most {})", texts.len(), self.cfg.max_inputs)));
        }
        Ok(texts)
    }

    fn count(&self, texts: &[&str]) -> usize {
        let n: usize = texts.iter().map(|t| self.model.tokenize(t).len()).sum();
        self.metrics.texts.fetch_add(texts.len() as u64, Ordering::Relaxed);
        self.metrics.features.fetch_add(n as u64, Ordering::Relaxed);
        n
    }

    fn vectors(&self, texts: &[&str], unit: bool) -> Vec<Vec<f32>> {
        self.model.encode_batch_with(texts, self.cfg.threads, unit, self.cfg.long_text)
    }

    fn encoding(body: &Value) -> Result<bool, (u16, String)> {
        match body.get("encoding_format").and_then(Value::as_str) {
            None | Some("float") => Ok(false),
            Some("base64") => Ok(true),
            Some(f) => Err(bad(format!("unsupported encoding_format {f:?} (float or base64)"))),
        }
    }

    fn vector_json(v: &[f32], base64: bool) -> Value {
        if base64 {
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            Value::String(base64_encode(&bytes))
        } else {
            json!(v)
        }
    }

    fn embeddings(&self, body: &Value) -> Reply {
        let texts = self.inputs(body, "input")?;
        let b64 = Self::encoding(body)?;
        if let Some(d) = body.get("dimensions").filter(|d| !d.is_null())
            && d.as_u64() != Some(self.model.n_embd() as u64)
        {
            return Err(bad(format!("this model returns vectors of {} dimensions", self.model.n_embd())));
        }
        let tokens = self.count(&texts);
        let vs = self.vectors(&texts, self.cfg.normalize);
        let data: Vec<Value> = vs.iter().enumerate().map(|(i, v)| json!({ "object": "embedding", "index": i, "embedding": Self::vector_json(v, b64) })).collect();
        Ok(json!({ "object": "list", "data": data, "model": self.id, "usage": { "prompt_tokens": tokens, "total_tokens": tokens } }))
    }

    fn top_n(body: &Value, n: usize) -> Result<usize, (u16, String)> {
        match body.get("top_n").filter(|v| !v.is_null()) {
            None => Ok(n),
            Some(v) => v.as_u64().map(|k| (k as usize).min(n)).ok_or_else(|| bad("`top_n` must be a non-negative integer")),
        }
    }

    /// Rerank (Jina / Cohere / llama.cpp shape): documents sorted by cosine to the query.
    fn rerank(&self, body: &Value) -> Reply {
        let query = body.get("query").and_then(Value::as_str).ok_or_else(|| bad("missing string field `query`"))?;
        let docs = body.get("documents").and_then(Value::as_array).ok_or_else(|| bad("missing array field `documents`"))?;
        if docs.is_empty() {
            return Err(bad("`documents` must not be empty"));
        }
        if docs.len() > self.cfg.max_inputs {
            return Err(bad(format!("too many documents: {} (at most {})", docs.len(), self.cfg.max_inputs)));
        }
        let texts: Vec<&str> = docs
            .iter()
            .map(|d| d.as_str().or_else(|| d.get("text").and_then(Value::as_str)).ok_or_else(|| bad("each document must be a string or an object with a `text` string")))
            .collect::<Result<_, _>>()?;
        let top = Self::top_n(body, texts.len())?;
        let with_docs = body.get("return_documents").and_then(Value::as_bool).unwrap_or(false);
        let mut all = vec![query];
        all.extend(&texts);
        let tokens = self.count(&all);
        let vs = self.vectors(&all, true);
        let mut scored: Vec<(usize, f32)> = vs[1..].iter().map(|v| dot(&vs[0], v)).enumerate().collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let results: Vec<Value> = scored
            .iter()
            .take(top)
            .map(|&(i, s)| {
                let mut r = json!({ "index": i, "relevance_score": s });
                if with_docs {
                    r["document"] = json!({ "text": texts[i] });
                }
                r
            })
            .collect();
        Ok(json!({ "object": "list", "model": self.id, "results": results, "usage": { "prompt_tokens": tokens, "total_tokens": tokens } }))
    }

    /// The predictor: for each input, the vector expected to follow it.
    fn predict(&self, body: &Value) -> Reply {
        if !self.model.has_predictor() {
            return Err(bad("this model has no predictor"));
        }
        let texts = self.inputs(body, "input")?;
        let b64 = Self::encoding(body)?;
        let tokens = self.count(&texts);
        let mut data = Vec::with_capacity(texts.len());
        for (i, z) in self.vectors(&texts, false).iter().enumerate() {
            let mut p = self.model.predict(z).map_err(bad)?;
            if self.cfg.normalize {
                normalize(&mut p);
            }
            data.push(json!({ "object": "prediction", "index": i, "embedding": Self::vector_json(&p, b64) }));
        }
        Ok(json!({ "object": "list", "data": data, "model": self.id, "usage": { "prompt_tokens": tokens, "total_tokens": tokens } }))
    }

    /// Nearest documents of the index.
    fn search(&self, body: &Value) -> Reply {
        let index = self.index.as_ref().ok_or_else(|| bad("no index loaded (start the server with --index FILE)"))?;
        let query = body.get("query").and_then(Value::as_str).ok_or_else(|| bad("missing string field `query`"))?;
        let top = match body.get("top_n").filter(|v| !v.is_null()) {
            None => 10,
            Some(v) => v.as_u64().ok_or_else(|| bad("`top_n` must be a non-negative integer"))? as usize,
        }
        .min(1000);
        let tokens = self.count(&[query]);
        let q = &self.vectors(&[query], true)[0];
        let n = self.model.n_embd();
        let mut best: Vec<(usize, f32)> = index.vectors.chunks_exact(n).map(|v| dot(q, v)).enumerate().collect();
        let k = top.min(best.len());
        if k < best.len() && k > 0 {
            best.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        }
        best.truncate(k);
        best.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let results: Vec<Value> = best.iter().map(|&(i, s)| json!({ "index": i, "score": s, "text": index.texts[i] })).collect();
        Ok(json!({ "object": "list", "model": self.id, "results": results, "usage": { "prompt_tokens": tokens, "total_tokens": tokens } }))
    }

    /// Metrics in the Prometheus text format.
    fn prometheus(&self) -> String {
        let m = &self.metrics;
        let mut s = String::new();
        s.push_str("# HELP jepa_requests_total HTTP requests handled, by route.\n# TYPE jepa_requests_total counter\n");
        for (i, r) in ROUTES.iter().enumerate() {
            s.push_str(&format!("jepa_requests_total{{route=\"{r}\"}} {}\n", m.requests[i].load(Ordering::Relaxed)));
        }
        s.push_str("# HELP jepa_request_errors_total Requests answered with a 4xx or 5xx status, by route.\n# TYPE jepa_request_errors_total counter\n");
        for (i, r) in ROUTES.iter().enumerate() {
            s.push_str(&format!("jepa_request_errors_total{{route=\"{r}\"}} {}\n", m.errors[i].load(Ordering::Relaxed)));
        }
        s.push_str("# HELP jepa_request_seconds_total Time spent handling requests, by route.\n# TYPE jepa_request_seconds_total counter\n");
        for (i, r) in ROUTES.iter().enumerate() {
            s.push_str(&format!("jepa_request_seconds_total{{route=\"{r}\"}} {:.6}\n", m.micros[i].load(Ordering::Relaxed) as f64 / 1e6));
        }
        s.push_str(&format!("# HELP jepa_texts_total Texts encoded.\n# TYPE jepa_texts_total counter\njepa_texts_total {}\n", m.texts.load(Ordering::Relaxed)));
        s.push_str(&format!("# HELP jepa_features_total Hashed features read.\n# TYPE jepa_features_total counter\njepa_features_total {}\n", m.features.load(Ordering::Relaxed)));
        s.push_str(&format!("# HELP jepa_index_documents Documents in the search index.\n# TYPE jepa_index_documents gauge\njepa_index_documents {}\n", self.index_len().unwrap_or(0)));
        s.push_str(&format!("# HELP jepa_uptime_seconds Time since the server started.\n# TYPE jepa_uptime_seconds gauge\njepa_uptime_seconds {:.0}\n", self.started.elapsed().as_secs_f64()));
        let id = self.id.replace('\\', "\\\\").replace('"', "\\\"");
        s.push_str(&format!(
            "# HELP jepa_model_info The loaded model.\n# TYPE jepa_model_info gauge\njepa_model_info{{model=\"{id}\",n_embd=\"{}\",version=\"{}\"}} 1\n",
            self.model.n_embd(),
            crate::VERSION
        ));
        s
    }
}

pub fn base64_encode(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        s.push(A[(n >> 18) as usize & 63] as char);
        s.push(A[(n >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 { A[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if c.len() > 2 { A[n as usize & 63] as char } else { '=' });
    }
    s
}

/// Loads everything, then serves forever.
pub fn run(cfg: Config) -> Result<(), String> {
    let t0 = Instant::now();
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let limits = Limits { timeout: cfg.timeout, max_body: cfg.max_body, ..Limits::default() };
    let workers = cfg.threads_http;
    let state = Arc::new(State::new(cfg)?);
    let m = state.model();
    eprintln!(
        "loaded {} in {:.0} ms: vectors of {}, {} parameters, predictor: {}{}",
        state.cfg.model,
        t0.elapsed().as_secs_f64() * 1000.0,
        m.n_embd(),
        m.n_params(),
        if m.has_predictor() { "yes" } else { "no" },
        state.index_len().map(|n| format!(", index of {n} documents")).unwrap_or_default()
    );
    let listener = TcpListener::bind(&addr).map_err(|e| format!("cannot listen on {addr}: {e}"))?;
    eprintln!("listening on http://{addr} (model id {:?})", state.id());
    let handler: Arc<dyn Fn(&Request) -> Response + Send + Sync> = Arc::new(move |r: &Request| state.handle(r));
    http::serve(listener, workers, limits, handler);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }
}
