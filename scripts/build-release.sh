#!/bin/sh
# © 2026 Tony dev web. SPDX-License-Identifier: MIT
# Builds the release binaries and libraries for macOS, Linux and Windows from a Mac, into dist/.
# Needs: rustup targets x86_64-apple-darwin, x86_64-unknown-linux-gnu, x86_64-pc-windows-gnu
# (and optionally aarch64-unknown-linux-gnu), cargo-zigbuild + zig for Linux, mingw-w64 for Windows.
# Nothing is signed, notarized or uploaded.
set -eu
cd "$(dirname "$0")/.."
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
OUT=dist/$VERSION
rm -rf "$OUT"
mkdir -p "$OUT"

pack() { # name, target dir, exe suffix, lib files...
    name=$1; dir=$2; exe=$3; shift 3
    d="$OUT/pioupiou-moteur-jepa-$VERSION-$name"
    mkdir -p "$d/bin" "$d/lib" "$d/include"
    for b in jepa-server jepa-cli jepa-gguf; do cp "$dir/$b$exe" "$d/bin/"; done
    for l in "$@"; do cp "$dir/$l" "$d/lib/"; done
    cp include/jepa.h "$d/include/"
    cp README.md docs/GGUF-JEPA.md "$d/"
    (cd "$OUT" && tar czf "pioupiou-moteur-jepa-$VERSION-$name.tar.gz" "pioupiou-moteur-jepa-$VERSION-$name")
}

# macOS: universal binaries (Apple silicon + Intel).
cargo build --release --target aarch64-apple-darwin
cargo build --release --target x86_64-apple-darwin
U=target/universal-apple-darwin/release
mkdir -p "$U"
for f in jepa-server jepa-cli jepa-gguf libmoteur_jepa.dylib libmoteur_jepa.a; do
    lipo -create "target/aarch64-apple-darwin/release/$f" "target/x86_64-apple-darwin/release/$f" -output "$U/$f"
done
install_name_tool -id @rpath/libmoteur_jepa.dylib "$U/libmoteur_jepa.dylib"
pack macos-universal "$U" "" libmoteur_jepa.dylib libmoteur_jepa.a

# Linux (glibc 2.17 and later), through zig.
cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.17
pack linux-x86_64 target/x86_64-unknown-linux-gnu/release "" libmoteur_jepa.so libmoteur_jepa.a
if rustup target list --installed | grep -q aarch64-unknown-linux-gnu; then
    cargo zigbuild --release --target aarch64-unknown-linux-gnu.2.17
    pack linux-aarch64 target/aarch64-unknown-linux-gnu/release "" libmoteur_jepa.so libmoteur_jepa.a
fi

# Windows, through mingw-w64.
cargo build --release --target x86_64-pc-windows-gnu
pack windows-x86_64 target/x86_64-pc-windows-gnu/release .exe moteur_jepa.dll libmoteur_jepa.dll.a libmoteur_jepa.a

(cd "$OUT" && shasum -a 256 ./*.tar.gz > SHA256SUMS)
ls -l "$OUT"
