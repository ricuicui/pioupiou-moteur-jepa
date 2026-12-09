// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! A small HTTP/1.1 server on `std::net`: fixed worker threads, bounded queue, read and write
//! timeouts, size limits, keep-alive, `Expect: 100-continue` and chunked request bodies.
//! Enough for a local API server; TLS is left to a reverse proxy.

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Limits of the server.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Largest request head (request line and headers).
    pub max_head: usize,
    /// Largest request body.
    pub max_body: usize,
    /// Read and write timeout of a connection.
    pub timeout: Duration,
    /// Requests served on one connection before it is closed.
    pub max_requests_per_connection: usize,
    /// Connections waiting for a worker; beyond, new connections get 503.
    pub queue: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { max_head: 16 << 10, max_body: 16 << 20, timeout: Duration::from_secs(30), max_requests_per_connection: 1000, queue: 64 }
    }
}

/// A parsed request.
#[derive(Debug)]
pub struct Request {
    pub method: String,
    /// Path without the query string.
    pub path: String,
    pub query: String,
    /// Header names in lowercase.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

/// A response.
#[derive(Debug)]
pub struct Response {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
    pub headers: Vec<(&'static str, String)>,
}

impl Response {
    pub fn new(status: u16, content_type: &'static str, body: impl Into<Vec<u8>>) -> Response {
        Response { status, content_type, body: body.into(), headers: Vec::new() }
    }

    pub fn header(mut self, k: &'static str, v: impl Into<String>) -> Response {
        self.headers.push((k, v.into()));
        self
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Status",
    }
}

fn write_response(s: &mut impl Write, r: &Response, keep_alive: bool) -> io::Result<()> {
    let mut head = format!("HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: {}\r\n", r.status, reason(r.status), r.body.len(), if keep_alive { "keep-alive" } else { "close" });
    if !r.body.is_empty() || r.status != 204 {
        head.push_str(&format!("Content-Type: {}\r\n", r.content_type));
    }
    for (k, v) in &r.headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    s.write_all(head.as_bytes())?;
    s.write_all(&r.body)?;
    s.flush()
}

/// Why a request could not be read.
enum ReadError {
    /// The connection is closed or timed out before a request started: close quietly.
    Closed,
    /// Answer with this status, then close.
    Reply(u16, &'static str),
}

impl From<io::Error> for ReadError {
    fn from(_: io::Error) -> Self {
        ReadError::Closed
    }
}

/// Bytes read from a connection, with what is left over for the next request.
struct Conn {
    stream: TcpStream,
    buf: Vec<u8>,
}

impl Conn {
    /// Reads more bytes; false at end of stream.
    fn fill(&mut self) -> io::Result<bool> {
        let mut tmp = [0u8; 8192];
        let n = self.stream.read(&mut tmp)?;
        self.buf.extend_from_slice(&tmp[..n]);
        Ok(n > 0)
    }

    fn read_head(&mut self, limits: &Limits) -> Result<Vec<u8>, ReadError> {
        loop {
            if let Some(i) = find(&self.buf, b"\r\n\r\n") {
                let head = self.buf[..i].to_vec();
                self.buf.drain(..i + 4);
                return Ok(head);
            }
            if self.buf.len() > limits.max_head {
                return Err(ReadError::Reply(431, "request head too large"));
            }
            let started = !self.buf.is_empty();
            match self.fill() {
                Ok(true) => {}
                Ok(false) => return Err(ReadError::Closed),
                Err(_) if started => return Err(ReadError::Reply(408, "request timed out")),
                Err(_) => return Err(ReadError::Closed),
            }
        }
    }

    fn read_exact_body(&mut self, n: usize) -> Result<Vec<u8>, ReadError> {
        while self.buf.len() < n {
            match self.fill() {
                Ok(true) => {}
                Ok(false) => return Err(ReadError::Closed),
                Err(_) => return Err(ReadError::Reply(408, "request body timed out")),
            }
        }
        Ok(self.buf.drain(..n).collect())
    }

    fn read_line(&mut self, max: usize) -> Result<Vec<u8>, ReadError> {
        loop {
            if let Some(i) = find(&self.buf, b"\r\n") {
                let line = self.buf[..i].to_vec();
                self.buf.drain(..i + 2);
                return Ok(line);
            }
            if self.buf.len() > max {
                return Err(ReadError::Reply(400, "malformed chunked body"));
            }
            match self.fill() {
                Ok(true) => {}
                Ok(false) => return Err(ReadError::Closed),
                Err(_) => return Err(ReadError::Reply(408, "request body timed out")),
            }
        }
    }

    fn read_chunked(&mut self, limits: &Limits) -> Result<Vec<u8>, ReadError> {
        let mut body = Vec::new();
        loop {
            let line = self.read_line(1024)?;
            let size_txt = std::str::from_utf8(&line).map_err(|_| ReadError::Reply(400, "malformed chunked body"))?;
            let size_txt = size_txt.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(size_txt, 16).map_err(|_| ReadError::Reply(400, "malformed chunked body"))?;
            if size == 0 {
                // Trailers, up to the empty line.
                loop {
                    if self.read_line(limits.max_head)?.is_empty() {
                        return Ok(body);
                    }
                }
            }
            if body.len() + size > limits.max_body {
                return Err(ReadError::Reply(413, "request body too large"));
            }
            body.extend(self.read_exact_body(size)?);
            if !self.read_line(2)?.is_empty() {
                return Err(ReadError::Reply(400, "malformed chunked body"));
            }
        }
    }
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

/// Reads one request; `Ok((request, keep_alive))`.
fn read_request(c: &mut Conn, limits: &Limits) -> Result<(Request, bool), ReadError> {
    let head = c.read_head(limits)?;
    let head = std::str::from_utf8(&head).map_err(|_| ReadError::Reply(400, "request head is not UTF-8"))?;
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split(' ');
    let (Some(method), Some(target), Some(version), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else {
        return Err(ReadError::Reply(400, "malformed request line"));
    };
    let http11 = match version {
        "HTTP/1.1" => true,
        "HTTP/1.0" => false,
        _ => return Err(ReadError::Reply(505, "only HTTP/1.0 and HTTP/1.1 are supported")),
    };
    let mut headers = Vec::new();
    for l in lines {
        let (k, v) = l.split_once(':').ok_or(ReadError::Reply(400, "malformed header"))?;
        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
    }
    let get = |n: &str| headers.iter().find(|(k, _)| k == n).map(|(_, v)| v.to_ascii_lowercase());
    let connection = get("connection").unwrap_or_default();
    let keep_alive = if http11 { !connection.contains("close") } else { connection.contains("keep-alive") };
    let chunked = get("transfer-encoding").is_some_and(|t| t.contains("chunked"));
    let length = match get("content-length") {
        Some(v) => Some(v.parse::<usize>().map_err(|_| ReadError::Reply(400, "invalid Content-Length"))?),
        None => None,
    };
    if length.is_some_and(|n| n > limits.max_body) {
        return Err(ReadError::Reply(413, "request body too large"));
    }
    if get("expect").is_some_and(|e| e == "100-continue") && (chunked || length.unwrap_or(0) > 0) {
        c.stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    let body = if chunked {
        c.read_chunked(limits)?
    } else {
        c.read_exact_body(length.unwrap_or(0))?
    };
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.to_string(), String::new()),
    };
    Ok((Request { method: method.to_string(), path, query, headers, body }, keep_alive))
}

fn serve_connection(stream: TcpStream, limits: &Limits, handler: &(dyn Fn(&Request) -> Response + Sync)) {
    let _ = stream.set_read_timeout(Some(limits.timeout));
    let _ = stream.set_write_timeout(Some(limits.timeout));
    let _ = stream.set_nodelay(true);
    let mut c = Conn { stream, buf: Vec::new() };
    for i in 0..limits.max_requests_per_connection {
        match read_request(&mut c, limits) {
            Ok((req, keep_alive)) => {
                let keep_alive = keep_alive && i + 1 < limits.max_requests_per_connection;
                let resp = handler(&req);
                if write_response(&mut c.stream, &resp, keep_alive).is_err() || !keep_alive {
                    return;
                }
            }
            Err(ReadError::Closed) => return,
            Err(ReadError::Reply(status, msg)) => {
                let body = format!("{{\"error\":{{\"message\":\"{msg}\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":null}}}}");
                let _ = write_response(&mut c.stream, &Response::new(status, "application/json", body), false);
                return;
            }
        }
    }
}

/// Serves forever on `listener` with `workers` threads.
pub fn serve(listener: TcpListener, workers: usize, limits: Limits, handler: Arc<dyn Fn(&Request) -> Response + Send + Sync>) {
    let (tx, rx) = sync_channel::<TcpStream>(limits.queue);
    let rx = Arc::new(Mutex::new(rx));
    for _ in 0..workers.max(1) {
        let (rx, limits, handler) = (rx.clone(), limits.clone(), handler.clone());
        std::thread::spawn(move || {
            loop {
                let next = rx.lock().map(|r| r.recv());
                match next {
                    Ok(Ok(stream)) => serve_connection(stream, &limits, &*handler),
                    _ => return,
                }
            }
        });
    }
    accept_loop(listener, tx, &limits);
}

fn accept_loop(listener: TcpListener, tx: SyncSender<TcpStream>, limits: &Limits) {
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        if let Err(TrySendError::Full(mut s)) = tx.try_send(stream) {
            let _ = s.set_write_timeout(Some(limits.timeout));
            let body = r#"{"error":{"message":"server busy","type":"server_error","param":null,"code":null}}"#;
            let _ = write_response(&mut s, &Response::new(503, "application/json", body).header("Retry-After", "1"), false);
        }
    }
}
