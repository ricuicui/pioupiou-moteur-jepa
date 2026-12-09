# © 2026 Tony dev web. SPDX-License-Identifier: MIT
# Serveur compatible OpenAI. Le modèle n'est pas inclus : montez-le dans /models.
#   docker run -p 8080:8080 -v "$PWD/models:/models" ricuicui/pioupiou-moteur-jepa -m /models/modele.gguf
FROM rust:1-slim AS build
WORKDIR /src
COPY . .
RUN cargo build --release --bin jepa-server --bin jepa-cli --bin jepa-gguf

FROM debian:stable-slim
COPY --from=build /src/target/release/jepa-server /src/target/release/jepa-cli /src/target/release/jepa-gguf /usr/local/bin/
COPY LICENSE /usr/share/doc/pioupiou-moteur-jepa/LICENSE
USER 65534
EXPOSE 8080
ENTRYPOINT ["jepa-server", "--host", "0.0.0.0", "--port", "8080"]
