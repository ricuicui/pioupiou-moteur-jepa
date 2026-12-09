// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! `include/jepa.h` is written by hand: check it declares exactly the functions `src/ffi.rs`
//! exports, and the same constants.

use std::collections::BTreeSet;

fn idents_after(text: &str, marker: &str) -> BTreeSet<String> {
    text.lines()
        .filter_map(|l| l.split_once(marker))
        .filter_map(|(_, rest)| {
            let name: String = rest.trim_start().chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
            name.starts_with("jepa_").then_some(name)
        })
        .collect()
}

#[test]
fn header_matches_ffi() {
    let root = env!("CARGO_MANIFEST_DIR");
    let header = std::fs::read_to_string(format!("{root}/include/jepa.h")).unwrap();
    let ffi = std::fs::read_to_string(format!("{root}/src/ffi.rs")).unwrap();
    let exported = idents_after(&ffi, "extern \"C\" fn ");
    // In the header, a declaration is a `JEPA_API` line: the name is the identifier before `(`.
    let declared: BTreeSet<String> = header
        .lines()
        .filter(|l| l.starts_with("JEPA_API "))
        .filter_map(|l| l.split('(').next())
        .filter_map(|l| l.split(|c: char| c == ' ' || c == '*').filter(|s| !s.is_empty()).last())
        .map(str::to_string)
        .collect();
    assert!(exported.len() >= 15, "{exported:?}");
    assert_eq!(declared, exported);
    for (name, value) in [("JEPA_API_VERSION", moteur_jepa::ffi::JEPA_API_VERSION.to_string()), ("JEPA_FLAG_NORMALIZE", format!("{}u", moteur_jepa::ffi::JEPA_FLAG_NORMALIZE)), ("JEPA_FLAG_LONG_TEXT", format!("{}u", moteur_jepa::ffi::JEPA_FLAG_LONG_TEXT))] {
        assert!(header.contains(&format!("#define {name} {value}")), "{name}");
    }
}
