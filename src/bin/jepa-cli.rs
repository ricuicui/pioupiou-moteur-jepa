// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! `jepa-cli`: encode texts from the command line.
//!
//!     jepa-cli -m model.gguf -p "a sentence"           # prints the vector (JSON array)
//!     jepa-cli -m model.gguf --sim "first" "second"    # prints the cosine similarity
//!     jepa-cli -m model.gguf -f lines.txt -t 8          # one JSON vector per input line
//!     jepa-cli -m model.gguf --tokenize -p "a sentence" # prints the hashed features

use std::io::{BufRead, Write};
use std::process::ExitCode;

use moteur_jepa::Model;
use moteur_jepa::model::LongText;
use moteur_jepa::math::{cosine, normalize};

const USAGE: &str = "usage: jepa-cli -m MODEL.gguf [options]
  -m, --model FILE      GGUF model to load (required)
  -p, --prompt TEXT     encode TEXT and print its vector
  -f, --file FILE       encode every line of FILE (- for standard input)
      --sim A B         print the cosine similarity of A and B
      --predict         print the predictor's output instead of the vector
      --tokenize        print the features (bucket:weight) instead of the vector
      --embd-normalize N  2 = unit length (default), -1 = raw vectors
      --long-text MODE  chunks (default): long texts are read in pieces; truncate: cut at
                        jepa.tokenizer.max_words words
      --chunks          print how a text is cut into pieces (with -p)
  -t, --threads N       threads for -f (default: all cores)
  -h, --help            this help
      --version         print the version";

struct Opts {
    model: Option<String>,
    prompt: Option<String>,
    file: Option<String>,
    sim: Option<(String, String)>,
    predict: bool,
    tokenize: bool,
    normalize: bool,
    threads: usize,
    long: LongText,
    chunks: bool,
}

fn parse() -> Result<Opts, String> {
    let mut o = Opts { model: None, prompt: None, file: None, sim: None, predict: false, tokenize: false, normalize: true, threads: 0, long: LongText::Chunks, chunks: false };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "-m" | "--model" => o.model = Some(val()?),
            "-p" | "--prompt" => o.prompt = Some(val()?),
            "-f" | "--file" => o.file = Some(val()?),
            "--sim" => {
                let x = val()?;
                let y = it.next().ok_or("--sim needs two texts")?;
                o.sim = Some((x, y));
            }
            "--predict" => o.predict = true,
            "--tokenize" => o.tokenize = true,
            "--chunks" => o.chunks = true,
            "--long-text" => o.long = LongText::parse(&val()?).ok_or("--long-text: chunks or truncate")?,
            "--embd-normalize" => {
                o.normalize = match val()?.as_str() {
                    "2" => true,
                    "-1" => false,
                    v => return Err(format!("--embd-normalize: 2 or -1 expected, got {v}")),
                }
            }
            "-t" | "--threads" => o.threads = val()?.parse().map_err(|_| "-t: number expected")?,
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "--version" => {
                println!("jepa-cli {}", moteur_jepa::VERSION);
                std::process::exit(0);
            }
            _ => return Err(format!("unknown option {a}\n\n{USAGE}")),
        }
    }
    Ok(o)
}

fn json(v: &[f32]) -> String {
    let items: Vec<String> = v.iter().map(|x| format!("{x}")).collect();
    format!("[{}]", items.join(","))
}

fn run() -> Result<(), String> {
    let o = parse()?;
    let path = o.model.as_deref().ok_or_else(|| format!("-m MODEL.gguf is required\n\n{USAGE}"))?;
    let m = Model::load(path.as_ref())?;
    let vector = |t: &str| -> Result<Vec<f32>, String> {
        let mut v = match o.long {
            LongText::Chunks => m.encode_document(t),
            LongText::Truncate => m.encode(t),
        };
        if o.predict {
            v = m.predict(&v)?;
        }
        if o.normalize {
            normalize(&mut v);
        }
        Ok(v)
    };
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    if let Some((a, b)) = &o.sim {
        writeln!(out, "{:.6}", cosine(&vector(a)?, &vector(b)?)).map_err(|e| e.to_string())?;
    } else if let Some(p) = &o.prompt {
        if o.chunks {
            for c in m.chunks(p) {
                writeln!(out, "{c}").map_err(|e| e.to_string())?;
            }
        } else if o.tokenize {
            let f: Vec<String> = m.tokenize(p).iter().map(|x| format!("{}:{}", x.bucket, x.weight)).collect();
            writeln!(out, "{}", f.join(" ")).map_err(|e| e.to_string())?;
        } else {
            writeln!(out, "{}", json(&vector(p)?)).map_err(|e| e.to_string())?;
        }
    } else if let Some(f) = &o.file {
        let lines: Vec<String> = if f == "-" {
            std::io::stdin().lock().lines().collect::<Result<_, _>>().map_err(|e| e.to_string())?
        } else {
            std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?.lines().map(str::to_string).collect()
        };
        let mut vs = m.encode_batch_with(&lines, o.threads, false, o.long);
        for v in vs.iter_mut() {
            if o.predict {
                *v = m.predict(v)?;
            }
            if o.normalize {
                normalize(v);
            }
            writeln!(out, "{}", json(v)).map_err(|e| e.to_string())?;
        }
    } else {
        return Err(format!("nothing to do: give -p, -f or --sim\n\n{USAGE}"));
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
