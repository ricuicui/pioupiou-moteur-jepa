// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! `jepa-server`: an HTTP server compatible with the OpenAI API (embeddings, models, rerank).
//!
//!     jepa-server -m model.gguf --port 8080 -t 8

use std::process::ExitCode;
use std::time::Duration;

use moteur_jepa::model::LongText;
use moteur_jepa::server::{Config, run};

const USAGE: &str = "usage: jepa-server -m MODEL.gguf [options]
  -m, --model FILE        GGUF model to serve (required)
      --host ADDR         address to listen on (default 127.0.0.1)
      --port N            port (default 8080)
  -t, --threads N         threads used to encode one request (default: all cores)
      --threads-http N    connections handled at once (default 4)
  -a, --alias NAME        model name shown by /v1/models (default: general.name or the file name)
      --api-key KEY       require `Authorization: Bearer KEY` on /v1/* routes
      --embd-normalize N  2 = unit-length vectors (default, as OpenAI), -1 = raw vectors
      --long-text MODE    chunks (default): long texts are read in pieces; truncate: cut at
                          jepa.tokenizer.max_words words
      --max-inputs N      most texts in one request (default 2048)
      --index FILE        documents to search with /v1/search, one per line
      --metrics           serve Prometheus metrics on /metrics
      --timeout SECONDS   read and write timeout of a connection (default 30)
      --max-body BYTES    largest request body (default 16777216)
  -h, --help              this help
      --version           print the version";

fn parse() -> Result<Config, String> {
    let mut c = Config::default();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{a} needs a value"));
        let num = |s: String| s.parse::<usize>().map_err(|_| format!("{a}: number expected, got {s:?}"));
        match a.as_str() {
            "-m" | "--model" => c.model = val()?,
            "--host" => c.host = val()?,
            "--port" => c.port = num(val()?)?.try_into().map_err(|_| "--port: 0 to 65535")?,
            "-t" | "--threads" => c.threads = num(val()?)?,
            "--threads-http" => c.threads_http = num(val()?)?.max(1),
            "-a" | "--alias" => c.alias = Some(val()?),
            "--api-key" => c.api_key = Some(val()?),
            "--embd-normalize" => {
                c.normalize = match val()?.as_str() {
                    "2" => true,
                    "-1" => false,
                    v => return Err(format!("--embd-normalize: 2 or -1 expected, got {v}")),
                }
            }
            "--long-text" => c.long_text = LongText::parse(&val()?).ok_or("--long-text: chunks or truncate")?,
            "--max-inputs" => c.max_inputs = num(val()?)?.max(1),
            "--index" => c.index = Some(val()?),
            "--metrics" => c.metrics = true,
            "--timeout" => c.timeout = Duration::from_secs(num(val()?)?.max(1) as u64),
            "--max-body" => c.max_body = num(val()?)?.max(1024),
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "--version" => {
                println!("jepa-server {}", moteur_jepa::VERSION);
                std::process::exit(0);
            }
            _ => return Err(format!("unknown option {a}\n\n{USAGE}")),
        }
    }
    if c.model.is_empty() {
        return Err(format!("-m MODEL.gguf is required\n\n{USAGE}"));
    }
    Ok(c)
}

fn main() -> ExitCode {
    match parse().and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
