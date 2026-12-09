<!-- © 2026 Tony dev web. SPDX-License-Identifier: MIT -->
# Pioupiou moteur JEPA

[English](README.md) · **Français**

Site web : https://ricuicui.com/modeles/pioupiou-moteur-jepa

`pioupiou-moteur-jepa` : le moteur seul. Les modèles Pioupiou eux-mêmes (poids, entraînement,
données) ne font pas partie de ce projet et ne sont pas distribués.

Un petit moteur d'inférence pour **encodeurs de texte JEPA**, en Rust, sur le processeur, avec
très peu de dépendances. Un modèle tient dans un seul fichier **GGUF** ; le moteur fournit un
**serveur HTTP compatible OpenAI**, un outil en ligne de commande, une **API C stable**
(`jepa.h`) et des liaisons Python, dans l'esprit de llama.cpp.

> État : préversion (0.1.0). Licence MIT, voir `LICENSE`.

## Qu'est-ce qu'un encodeur de texte JEPA ?

Une JEPA (Joint-Embedding Predictive Architecture) apprend à prédire le *sens* de la partie
manquante ou suivante de son entrée, dans un espace de vecteurs, au lieu de prédire des mots.
L'encodeur transforme un texte en vecteur de sens ; un prédicteur optionnel transforme ce
vecteur en sens attendu ensuite.

```
texte ──► traits hachés ──► somme pondérée de lignes ──► couche tanh ──► linéaire ──► z
          (mots, trigrammes    (2^B lignes × e)            (c)                         (n_embd)
           de lettres, paires
           de mots, symboles)
```

Il n'y a pas de vocabulaire : mots, trigrammes de lettres, paires de mots voisins et quelques
symboles sont hachés dans `2^B` cases, qui jouent le rôle des identifiants de jetons. Les mots
inconnus, les fautes de frappe et les noms nouveaux ont donc quand même un vecteur. Un modèle de
2^17 cases × 128, une couche cachée de 384 et 256 sorties (34 Mo en F16) encode une phrase de
15 mots en 12 µs environ sur un cœur d'un Mac Apple silicon, soit environ 390 000 phrases par
seconde sur 12 cœurs (`cargo run --release --example bench`).

## Compiler

Rust 1.88 ou plus récent.

```bash
cargo build --release
```

On obtient `target/release/jepa-server`, `jepa-cli`, `jepa-gguf` et les bibliothèques
`libmoteur_jepa.{a,dylib,so}` / `moteur_jepa.dll`. La bibliothèque seule ne dépend que de
`memmap2` (`cargo build --release --no-default-features` laisse de côté le serveur).

`scripts/build-release.sh` construit, depuis un Mac, les archives macOS (universelle), Linux
(x86_64, glibc ≥ 2.17) et Windows (x86_64).

## Démarrage rapide

Aucun modèle entraîné n'est encore distribué. Pour essayer le moteur, créez un modèle aux poids
aléatoires (ses vecteurs n'ont pas de sens, mais tout le code s'exécute) :

```bash
target/release/jepa-gguf new-test -o models/jepa-test-f16.gguf
target/release/jepa-gguf info models/jepa-test-f16.gguf
target/release/jepa-cli -m models/jepa-test-f16.gguf --sim "Le chat dort" "le chat dort !"
```

## Serveur

```bash
target/release/jepa-server -m models/jepa-test-f16.gguf --port 8080 -t 8
```

| Option | Défaut | Rôle |
|---|---|---|
| `-m, --model FICHIER` | (obligatoire) | modèle GGUF |
| `--host ADRESSE` | `127.0.0.1` | adresse d'écoute |
| `--port N` | `8080` | port |
| `-t, --threads N` | tous les cœurs | fils de calcul par requête |
| `--threads-http N` | `4` | requêtes traitées en même temps |
| `-a, --alias NOM` | `general.name` | nom du modèle dans l'API |
| `--api-key CLÉ` | aucune | exige `Authorization: Bearer CLÉ` sur `/v1/*` |
| `--embd-normalize N` | `2` | `2` vecteurs de longueur 1, `-1` vecteurs bruts |
| `--max-inputs N` | `2048` | textes par requête |
| `--long-text M` | `chunks` | textes plus longs que `max_words` : `chunks` les lit par morceaux, `truncate` les coupe |
| `--index FICHIER` | aucun | un document par ligne, encodé au démarrage, cherché par `/v1/search` |
| `--metrics` | désactivé | statistiques Prometheus sur `/metrics` |
| `--timeout S` | `30` | délai de lecture et d'écriture par connexion |
| `--max-body OCTETS` | `16777216` | taille maximale d'une requête (`413` au-delà) |

La couche HTTP est intégrée (sans framework web) : keep-alive, requêtes enchaînées, corps
`chunked`, `Expect: 100-continue`, file d'attente bornée qui répond `503` quand elle est pleine,
`408` pour les clients trop lents.

Routes :

| Route | |
|---|---|
| `POST /v1/embeddings` | vecteurs OpenAI : `input` est un texte ou une liste de textes ; `encoding_format` `float` ou `base64` ; `usage.prompt_tokens` compte les traits hachés |
| `GET /v1/models` | le modèle chargé, avec un objet `meta` (tailles, tokenizer, prédicteur) |
| `POST /v1/rerank` | `query` + `documents` (textes ou `{text}`), `top_n`, `return_documents` ; résultats triés par cosinus (format Jina/Cohere, aussi `/rerank`, `/v1/reranking`) |
| `POST /v1/jepa/predict` | sortie du prédicteur pour chaque `input` (400 si le modèle n'en a pas) |
| `POST /v1/search` | `query`, `top_n` : documents les plus proches de `--index`, `{index, score, text}` |
| `GET /metrics` | requêtes, erreurs et temps par route, textes, traits (avec `--metrics`) |
| `GET /health` | `{"status":"ok"}` |
| `POST /v1/chat/completions`, `/v1/completions` | `501` : un encodeur ne génère pas de texte |

```bash
curl http://127.0.0.1:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "jepa", "input": ["Le chat dort", "Un chien aboie"]}'
```

Tout client OpenAI fonctionne en pointant son adresse de base sur le serveur :

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.embeddings.create(model="jepa", input=["Le chat dort"])
```

## Ligne de commande

```bash
jepa-cli -m modele.gguf -p "une phrase"             # vecteur en tableau JSON
jepa-cli -m modele.gguf --sim "premier" "second"    # similarité cosinus
jepa-cli -m modele.gguf -f lignes.txt -t 8          # un vecteur JSON par ligne (- lit l'entrée standard)
jepa-cli -m modele.gguf --tokenize -p "une phrase"  # traits hachés, case:poids
jepa-cli -m modele.gguf --predict -p "une phrase"   # sortie du prédicteur
jepa-cli -m modele.gguf --chunks -p "texte long"    # découpage d'un texte long en morceaux
jepa-gguf info modele.gguf                          # métadonnées et tenseurs de tout fichier GGUF
jepa-gguf quantize in.gguf out.gguf q8_0            # f32, f16, q8_0 ou q4_0 ; affiche le cosinus avec l'original
jepa-gguf new-test -o t.gguf --extended             # modèle de test aléatoire (tous les traits)
```

## API C

`include/jepa.h`, avec `libmoteur_jepa` (partagée ou statique). L'API est versionnée par
`JEPA_API_VERSION` ; les modèles sont des poignées opaques en lecture seule, partageables entre
fils.

```c
#include "jepa.h"

jepa_model * m = jepa_model_load_from_file("modele.gguf");
if (!m) { fprintf(stderr, "%s\n", jepa_last_error()); return 1; }
int n = jepa_model_n_embd(m);
float * v = malloc(n * sizeof(float));
jepa_encode(m, "Le chat dort", -1, v, n, true);
jepa_model_free(m);
```

Fonctions : `jepa_model_load_from_file`, `jepa_model_load_from_buffer` (octets déjà en mémoire,
par exemple après déchiffrement par l'application), `jepa_model_free`, `jepa_model_n_embd`,
`jepa_model_has_predictor`, `jepa_model_meta_val_str`, `jepa_tokenize`, `jepa_encode`,
`jepa_encode_document` (textes longs par morceaux), `jepa_encode_batch`, `jepa_encode_batch_ex`
(drapeaux `JEPA_FLAG_NORMALIZE`, `JEPA_FLAG_LONG_TEXT`), `jepa_predict`, `jepa_last_error`,
`jepa_version`, `jepa_api_version`. Exemple dans `examples/c/simple.c` :

```bash
cc examples/c/simple.c -Iinclude target/release/libmoteur_jepa.a -o simple
./simple models/jepa-test-f16.gguf "premier texte" "second texte"
```

## Python

`bindings/python/moteur_jepa/` utilise `ctypes` et rien d'autre.
`python3 bindings/python/build_wheel.py` construit une roue locale avec la bibliothèque dedans
(`dist/python/`, rien n'est envoyé).

```python
from moteur_jepa import Model, cosine
m = Model("models/jepa-test-f16.gguf")
a, b = m.encode_batch(["Le chat dort", "Un chat fait la sieste"], threads=4)
print(cosine(a, b))
```

## Rust

```rust
let model = moteur_jepa::Model::load("modele.gguf".as_ref())?;
let z = model.encode("Le chat dort");
let suite = model.predict(&z)?; // si le modèle a un prédicteur
```

## Format de fichier

`docs/GGUF-JEPA.md` (en anglais) décrit les métadonnées GGUF (`jepa.*`), les tenseurs et leur
disposition, le tokenizer à traits hachés à l'octet près, et le calcul. `tools/reference_jepa.py`
est une implémentation en Python pur écrite d'après ce document ; les tests vérifient qu'elle
donne les mêmes résultats que le moteur. Les fichiers sont du GGUF version 3 standard : les
outils GGUF génériques savent lister leurs métadonnées et tenseurs.

Les tenseurs peuvent être en F32, F16, BF16, Q8_0 ou Q4_0. F16 est recommandé. Sur un modèle de
test de 17 millions de paramètres, Q8_0 garde un cosinus moyen de 0,99998 avec les vecteurs F16
(34 → 18 Mo), Q4_0 0,9936 (→ 10 Mo).

En plus des mots, paires de mots, trigrammes et symboles, le tokenizer peut ajouter des paires
ordonnées (ordre des mots), la portée des négations et des traits de nombres ; un modèle les
active dans ses métadonnées. Les textes plus longs que `max_words` sont découpés en phrases et
les vecteurs des morceaux moyennés.

## Tests

```bash
cargo test
target/release/jepa-gguf new-test -o models/jepa-test-f16.gguf
python3 bindings/python/test_moteur_jepa.py
cargo run --release --example bench      # vitesse
```

`tests/fuzz.rs` abîme des fichiers GGUF et envoie de l'Unicode aléatoire ; `tests/header.rs`
vérifie que `jepa.h` correspond aux fonctions exportées.

## Organisation

| Chemin | |
|---|---|
| `src/gguf.rs` | lecture (projection mémoire ou octets) et écriture GGUF |
| `src/tokenizer.rs` | tokenizer à traits hachés `jepa-hash` |
| `src/model.rs` | encodeur et prédicteur |
| `src/ffi.rs`, `include/jepa.h` | API C |
| `src/bin/` | `jepa-server`, `jepa-cli`, `jepa-gguf` |
| `src/server/` | couche HTTP et routes compatibles OpenAI |
| `bindings/python/` | liaisons Python, tests, construction de la roue |
| `bindings/go/`, `bindings/node/` | liaisons Go (cgo) et Node (koffi), **pas encore testées** |
| `docs/GGUF-JEPA.md` | spécification du format |
| `tools/reference_jepa.py` | implémentation de référence de la spécification |

## Pas encore

- Liaisons Go et Node compilées et testées (écrites, sans outils pour les essayer).
- Intégration continue.
- Un modèle entraîné sur des données publiques.
- Génération de texte : un encodeur JEPA ne génère pas de texte.
