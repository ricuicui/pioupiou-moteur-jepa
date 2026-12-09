// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! `jepa-gguf`: inspect GGUF files and write test models.
//!
//!     jepa-gguf info model.gguf
//!     jepa-gguf new-test -o test.gguf [--hash-bits 12] [--feat 32] [--hidden 64] [--embd 32]
//!                        [--predictor 64] [--type f16|f32|q8_0] [--seed 1]
//!                        [--extended]

use std::path::PathBuf;
use std::process::ExitCode;

use moteur_jepa::gguf::{Gguf, TensorType};
use moteur_jepa::model::{Hparams, Model, Weights};
use moteur_jepa::tokenizer::TokenizerConfig;

const USAGE: &str = "usage:
  jepa-gguf info FILE.gguf
  jepa-gguf new-test -o FILE.gguf [options]
  jepa-gguf quantize IN.gguf OUT.gguf TYPE      TYPE: f32, f16, q8_0 or q4_0

quantize stores the weight matrices of a JEPA model as TYPE (biases stay F32), then compares
both models on built-in sentences and prints how close their vectors are.

new-test writes a model with random, untrained weights, to test an installation or a client.
Its vectors carry no meaning. Options:
  --hash-bits N   2^N embedding rows (default 12)
  --feat N        feature embedding width (default 32)
  --hidden N      encoder hidden layer (default 64)
  --embd N        output vector size (default 32)
  --predictor N   predictor hidden layer, 0 for none (default 64)
  --type T        f16 (default), f32, q8_0 or q4_0 for the weight matrices
  --seed N        random seed (default 1)
  --extended      also ordered pairs, negation and number features";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("info") if args.len() == 2 => info(&args[1]),
        Some("new-test") => new_test(&args[1..]),
        Some("quantize") if args.len() == 4 => quantize(&args[1], &args[2], &args[3]),
        Some("-h" | "--help") => {
            println!("{USAGE}");
            Ok(())
        }
        _ => Err(USAGE.to_string()),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn info(path: &str) -> Result<(), String> {
    let g = Gguf::open(path.as_ref())?;
    println!("GGUF version {}, alignment {}, {} metadata, {} tensors", g.version, g.alignment, g.metadata.len(), g.tensors.len());
    for (k, v) in &g.metadata {
        println!("  {k:<40} {}", v.display());
    }
    let mut total = 0usize;
    for t in &g.tensors {
        total += t.n_elements();
        println!("  {:<24} {:<6} {:?} ({} bytes)", t.name, t.ttype.name(), t.dims, t.size);
    }
    println!("{total} parameters");
    if g.get_str("general.architecture") == Some("jepa") {
        let m = Model::from_gguf(g)?;
        println!("valid JEPA model: vectors of {} numbers, predictor: {}", m.n_embd(), if m.has_predictor() { "yes" } else { "no" });
    }
    Ok(())
}

fn new_test(args: &[String]) -> Result<(), String> {
    let mut out: Option<PathBuf> = None;
    let (mut bits, mut feat, mut hidden, mut embd, mut pred, mut seed) = (12u32, 32usize, 64usize, 32usize, 64usize, 1u64);
    let mut ttype = TensorType::F16;
    let mut extended = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{a} needs a value"));
        let num = |s: &String| s.parse::<u64>().map_err(|_| format!("{a}: number expected, got {s:?}"));
        match a.as_str() {
            "-o" | "--output" => out = Some(PathBuf::from(val()?)),
            "--hash-bits" => bits = num(val()?)? as u32,
            "--feat" => feat = num(val()?)? as usize,
            "--hidden" => hidden = num(val()?)? as usize,
            "--embd" => embd = num(val()?)? as usize,
            "--predictor" => pred = num(val()?)? as usize,
            "--seed" => seed = num(val()?)?,
            "--extended" => extended = true,
            "--type" => {
                ttype = parse_type(val()?)?
            }
            _ => return Err(format!("unknown option {a}\n\n{USAGE}")),
        }
    }
    let out = out.ok_or_else(|| format!("-o FILE is required\n\n{USAGE}"))?;
    let hp = Hparams {
        tokenizer: TokenizerConfig { hash_bits: bits, ..if extended { TokenizerConfig::extended() } else { TokenizerConfig::default() } },
        n_feat: feat,
        n_hidden: hidden,
        n_embd: embd,
        n_pred_hidden: (pred > 0).then_some(pred),
    };
    hp.tokenizer.validate()?;
    let w = Weights::random(hp, seed);
    let name = format!("jepa-test-random-{bits}-{feat}-{hidden}-{embd}{}", if extended { "-ext" } else { "" });
    let mut g = w.to_gguf(&name, ttype, ttype)?;
    g.set("general.description", moteur_jepa::gguf::Value::String("Random untrained weights, for tests only: the vectors carry no meaning.".into()));
    g.write_to(&out)?;
    // Check the file loads before saying it is written.
    let m = Model::load(&out)?;
    println!("wrote {} ({} parameters, vectors of {})", out.display(), m.n_params(), m.n_embd());
    Ok(())
}

fn parse_type(s: &str) -> Result<TensorType, String> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "f16" => TensorType::F16,
        "f32" => TensorType::F32,
        "q8_0" => TensorType::Q8_0,
        "q4_0" => TensorType::Q4_0,
        t => return Err(format!("unknown type {t:?} (f32, f16, q8_0 or q4_0)")),
    })
}

/// Sentences used to compare a model with its quantized copy.
const SAMPLES: &[&str] = &[
    "Le chat dort sur le canapé du salon.",
    "Peux-tu m'envoyer le rapport avant vendredi ?",
    "La réunion est reportée à 14 h 30.",
    "Il pleut depuis trois jours sur la Bretagne.",
    "Ne mets pas le mode sombre.",
    "Combien coûte un billet pour Lyon ?",
    "J'ai acheté 12 pommes et 3,5 kg de farine.",
    "Le serveur ne répond plus depuis la mise à jour.",
    "Merci beaucoup pour votre aide précieuse.",
    "Quelle est la capitale de l'Australie ?",
    "The cat is sleeping on the couch.",
    "Please send me the report before Friday.",
    "The meeting has been moved to 2:30 pm.",
    "How much is a train ticket to London?",
    "Do not turn on dark mode.",
    "The server stopped responding after the update.",
    "Rust est un langage de programmation sûr et rapide.",
    "Il faut redémarrer l'ordinateur pour terminer l'installation.",
    "Paul appelle Marie tous les soirs.",
    "Marie appelle Paul tous les soirs.",
    "Le prix a augmenté de 15 % en un an.",
    "Où se trouve la gare la plus proche ?",
    "Je voudrais réserver une table pour quatre personnes.",
    "La facture n° 2024-118 est arrivée hier.",
    "Ajoute du lait à la liste de courses.",
    "Les résultats du test sont encourageants mais incomplets.",
    "Il est interdit de fumer dans le bâtiment.",
    "Je ne trouve plus mes clés.",
    "Bonjour, je cherche un plombier disponible demain matin.",
    "Le match a été annulé à cause de la neige.",
];

fn quantize(src: &str, dst: &str, ty: &str) -> Result<(), String> {
    let t = parse_type(ty)?;
    let g = Gguf::open(src.as_ref())?;
    let original = Model::from_gguf(Gguf::open(src.as_ref())?)?;
    let w = moteur_jepa::model::quantize(&g, t)?;
    w.write_to(dst.as_ref())?;
    let q = Model::load(dst.as_ref())?;
    let (before, after) = (std::fs::metadata(src).map(|m| m.len()).unwrap_or(0), std::fs::metadata(dst).map(|m| m.len()).unwrap_or(0));
    let cos: Vec<f32> = SAMPLES.iter().map(|s| moteur_jepa::math::cosine(&original.encode(s), &q.encode(s))).collect();
    let mean = cos.iter().sum::<f32>() / cos.len() as f32;
    let min = cos.iter().fold(1.0f32, |m, &c| m.min(c));
    println!("wrote {dst} as {} ({:.1} MB → {:.1} MB)", t.name(), before as f64 / 1e6, after as f64 / 1e6);
    println!("cosine with the original on {} sentences: mean {mean:.6}, min {min:.6}", cos.len());
    Ok(())
}
