// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! End-to-end tests: write a test model, start `jepa-server`, talk to it over TCP.

#![cfg(feature = "server")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use moteur_jepa::gguf::TensorType;
use moteur_jepa::{Hparams, Model, TokenizerConfig, Weights};
use serde_json::Value;

struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("pioupiou-moteur-jepa-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_model(dir: &Path, predictor: bool) -> PathBuf {
    let path = dir.join("model.gguf");
    let hp = Hparams { tokenizer: TokenizerConfig { hash_bits: 10, max_words: 16, ..TokenizerConfig::extended() }, n_feat: 16, n_hidden: 32, n_embd: 24, n_pred_hidden: predictor.then_some(20) };
    let mut w = Weights::random(hp, 5);
    w.enc_fc2.1.iter_mut().for_each(|b| *b = 0.1); // non-zero bias: the empty text is not a zero vector
    w.to_gguf("server-test", TensorType::F16, TensorType::F16).unwrap().write_to(&path).unwrap();
    path
}

fn start(model: &Path, extra: &[&str]) -> Server {
    let port = free_port();
    let mut args = vec!["-m".to_string(), model.to_str().unwrap().to_string(), "--port".into(), port.to_string(), "-t".into(), "2".into()];
    args.extend(extra.iter().map(|s| s.to_string()));
    let child = Command::new(env!("CARGO_BIN_EXE_jepa-server")).args(&args).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let t0 = Instant::now();
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(t0.elapsed() < Duration::from_secs(10), "server did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    Server { child, port }
}

/// Reads one response (status, body) from a keep-alive connection.
fn read_response(r: &mut BufReader<TcpStream>) -> (u16, String) {
    let mut line = String::new();
    r.read_line(&mut line).unwrap();
    let status: u16 = line.get(9..12).unwrap_or("0").parse().unwrap();
    let mut len = 0usize;
    loop {
        line.clear();
        r.read_line(&mut line).unwrap();
        if line == "\r\n" || line.is_empty() {
            break;
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            len = v.trim().parse().unwrap();
        }
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).unwrap();
    (status, String::from_utf8(body).unwrap())
}

fn http(port: u16, method: &str, path: &str, body: &str, extra: &str) -> (u16, String) {
    let s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut w = s.try_clone().unwrap();
    write!(w, "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n{body}", body.len()).unwrap();
    read_response(&mut BufReader::new(s))
}

fn json(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or_else(|e| panic!("{e}: {s}"))
}

const AUTH: &str = "Authorization: Bearer secret-test\r\n";

#[test]
fn openai_routes() {
    let dir = temp_dir("routes");
    let path = write_model(&dir, true);
    let model = Model::load(&path).unwrap();
    let index = dir.join("docs.txt");
    std::fs::write(&index, "Le chat dort sur le canapé\n\nLe chien aboie dans le jardin\nIl pleut sur Paris\n").unwrap();
    let srv = start(&path, &["--api-key", "secret-test", "--index", index.to_str().unwrap(), "--metrics"]);
    let port = srv.port;

    assert_eq!(http(port, "GET", "/health", "", "").0, 200);
    assert_eq!(http(port, "GET", "/v1/models", "", "").0, 401);
    let (st, body) = http(port, "GET", "/v1/models", "", AUTH);
    assert_eq!(st, 200);
    let v = json(&body);
    assert_eq!(v["data"][0]["id"], "server-test");
    assert_eq!(v["data"][0]["meta"]["n_embd"], 24);
    assert_eq!(v["data"][0]["meta"]["index_size"], 3);

    // Embeddings: same vectors as the library (long texts read in pieces by default).
    let long = "Une phrase assez longue pour dépasser la limite de seize mots du modèle de test, puis une autre encore.";
    let inputs = ["Le chat dort", "", "Bonjour à tous", long];
    let req = serde_json::json!({ "model": "x", "input": inputs }).to_string();
    let (st, body) = http(port, "POST", "/v1/embeddings", &req, AUTH);
    assert_eq!(st, 200, "{body}");
    let v = json(&body);
    let data = v["data"].as_array().unwrap();
    assert_eq!(data.len(), inputs.len());
    for (i, (d, text)) in data.iter().zip(inputs).enumerate() {
        assert_eq!(d["index"], i);
        let got: Vec<f32> = d["embedding"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        let mut want = model.encode_document(text);
        moteur_jepa::math::normalize(&mut want);
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6), "{text}");
    }
    let tokens: usize = inputs.iter().map(|t| model.tokenize(t).len()).sum();
    assert_eq!(v["usage"]["prompt_tokens"], tokens);

    let (st, body) = http(port, "POST", "/v1/embeddings", r#"{"input":"Le chat dort","encoding_format":"base64"}"#, AUTH);
    assert_eq!(st, 200);
    assert_eq!(json(&body)["data"][0]["embedding"].as_str().unwrap().len(), (24 * 4usize).div_ceil(3) * 4);

    for bad in [r#"{"input":[]}"#, r#"{"input":[1,2,3]}"#, r#"{"nope":1}"#, "not json", r#"{"input":"a","dimensions":7}"#] {
        let (st, body) = http(port, "POST", "/v1/embeddings", bad, AUTH);
        assert_eq!(st, 400, "{bad}");
        assert!(body.contains("invalid_request_error"));
    }

    // Rerank: sorted by score, top_n, documents as strings or objects.
    let req = r#"{"query":"chat","documents":["Le chien aboie",{"text":"Le chat dort"},"Il pleut"],"top_n":2,"return_documents":true}"#;
    let (st, body) = http(port, "POST", "/v1/rerank", req, AUTH);
    assert_eq!(st, 200, "{body}");
    let v = json(&body);
    let r = v["results"].as_array().unwrap();
    assert_eq!(r.len(), 2);
    assert!(r[0]["relevance_score"].as_f64().unwrap() >= r[1]["relevance_score"].as_f64().unwrap());
    assert!(r[0]["document"]["text"].is_string());
    assert_eq!(http(port, "POST", "/v1/rerank", r#"{"query":"x","documents":[]}"#, AUTH).0, 400);

    // Predictor.
    let (st, body) = http(port, "POST", "/v1/jepa/predict", r#"{"input":["Le chat dort","Il pleut"]}"#, AUTH);
    assert_eq!(st, 200, "{body}");
    let v = json(&body);
    let got: Vec<f32> = v["data"][0]["embedding"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
    let mut want = model.predict(&model.encode_document("Le chat dort")).unwrap();
    moteur_jepa::math::normalize(&mut want);
    assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6));

    // Search: an indexed document finds itself first.
    let (st, body) = http(port, "POST", "/v1/search", r#"{"query":"Il pleut sur Paris","top_n":2}"#, AUTH);
    assert_eq!(st, 200, "{body}");
    let v = json(&body);
    assert_eq!(v["results"].as_array().unwrap().len(), 2);
    assert_eq!(v["results"][0]["text"], "Il pleut sur Paris");
    assert_eq!(v["results"][0]["index"], 2);

    assert_eq!(http(port, "POST", "/v1/chat/completions", "{}", AUTH).0, 501);
    assert_eq!(http(port, "GET", "/v1/nothing", "", AUTH).0, 404);
    assert_eq!(http(port, "GET", "/v1/embeddings", "", AUTH).0, 405);

    let (st, body) = http(port, "GET", "/metrics", "", "");
    assert_eq!(st, 200);
    assert!(body.contains("jepa_requests_total{route=\"/v1/embeddings\"} 8"), "{body}");
    assert!(body.contains("jepa_index_documents 3"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn http_behaviour() {
    let dir = temp_dir("http");
    let path = write_model(&dir, false);
    let srv = start(&path, &["--timeout", "1", "--max-body", "2048"]);
    let port = srv.port;

    // Keep-alive: several requests on one connection, then a pipelined pair.
    let s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut w = s.try_clone().unwrap();
    let mut r = BufReader::new(s);
    for _ in 0..3 {
        let body = r#"{"input":"bonjour"}"#;
        write!(w, "POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        assert_eq!(read_response(&mut r).0, 200);
    }
    write!(w, "GET /health HTTP/1.1\r\nHost: x\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
    assert_eq!(read_response(&mut r).0, 200);
    assert_eq!(read_response(&mut r).0, 200);

    // Chunked body and Expect: 100-continue.
    let body = r#"{"input":"le chat"}"#;
    write!(w, "POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n", &body[..5], body.len() - 5, &body[5..]).unwrap();
    let (st, b) = read_response(&mut r);
    assert_eq!(st, 200, "{b}");
    write!(w, "POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
    assert_eq!(read_response(&mut r).0, 100);
    w.write_all(body.as_bytes()).unwrap();
    assert_eq!(read_response(&mut r).0, 200);

    // Too large a body: 413 before reading it.
    let (st, _) = http(port, "POST", "/v1/embeddings", &"x".repeat(4096), "");
    assert_eq!(st, 413);
    // Malformed request line.
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.write_all(b"HELLO\r\n\r\n").unwrap();
    let (st, _) = read_response(&mut BufReader::new(s));
    assert_eq!(st, 400);

    // A client that stops halfway gets 408 after the timeout, and the server still answers.
    let mut slow = TcpStream::connect(("127.0.0.1", port)).unwrap();
    slow.write_all(b"POST /v1/embeddings HTTP/1.1\r\nContent-Length: 50\r\n\r\n{\"inp").unwrap();
    slow.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let t0 = Instant::now();
    let (st, _) = read_response(&mut BufReader::new(slow));
    assert_eq!(st, 408);
    assert!(t0.elapsed() < Duration::from_secs(4));
    assert_eq!(http(port, "GET", "/health", "", "").0, 200);

    // /metrics is off by default; /v1/jepa/predict without predictor is a 400.
    assert_eq!(http(port, "GET", "/metrics", "", "").0, 404);
    assert_eq!(http(port, "POST", "/v1/jepa/predict", r#"{"input":"a"}"#, "").0, 400);
    assert_eq!(http(port, "POST", "/v1/search", r#"{"query":"a"}"#, "").0, 400);
    let _ = std::fs::remove_dir_all(&dir);
}
