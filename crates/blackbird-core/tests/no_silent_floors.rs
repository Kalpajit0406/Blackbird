//! Item 4: a workspace lint that keeps the "no silent floors" rule honest.
//!
//! A silent floor is a tiny constant put under a division so a zero divisor
//! cannot be reported: `x / y.max(1e-6)`. It does not crash, so nothing catches
//! it; it turns "the divisor was zero" into a plausible large number. This rule
//! has been repaired by hand about a dozen times in this repo, which is why it
//! needs a test rather than another repair.
//!
//! **Rule.** A source line that divides by an expression carrying
//! `.max(<constant>)` or `.clamp(<constant>, …)` with a constant below `1e-2`
//! must say why, with a `// floor: <reason>` comment on that line or the line
//! above. A large constant (`max(1.0)`, `max(2.0)`) is a physical scale and is
//! not a floor; a tiny one is.
//!
//! The scanner is a pure function so the injection test needs no scratch file:
//! a made-up source string with `x.max(1e-6)` must fail and name its line.

use std::path::{Path, PathBuf};

#[derive(Debug, PartialEq)]
struct Violation {
    file: String,
    line: usize,
    text: String,
}

/// `true` when `line` divides by something floored with a tiny constant.
fn divides_by_tiny_floor(line: &str) -> bool {
    let trimmed = line.trim_start();
    if trimmed.starts_with("//") {
        return false;
    }
    // Walk every `/` outside a comment; a token scan is enough for this code
    // base, where divisions are written inline.
    let code = match line.find("//") {
        Some(i) => &line[..i],
        None => line,
    };
    for (i, _) in code.char_indices() {
        if code.as_bytes()[i] != b'/' {
            continue;
        }
        // Skip `//` (comment) and `/*` (block comment opener).
        let rest = &code[i..];
        if rest.starts_with("//") || rest.starts_with("/*") {
            continue;
        }
        let rhs = &rest[1..];
        if !(rhs.contains(".max(") || rhs.contains(".clamp(")) {
            continue;
        }
        for pat in [".max(", ".clamp("] {
            let mut from = 0usize;
            while let Some(pos) = rhs[from..].find(pat) {
                let arg_start = from + pos + pat.len();
                let arg = &rhs[arg_start..];
                let end = arg
                    .find(|c: char| [',', ')'].contains(&c))
                    .unwrap_or(arg.len());
                let literal = arg[..end].trim();
                if let Ok(v) = literal.parse::<f64>() {
                    if v > 0.0 && v < 1e-2 {
                        return true;
                    }
                }
                from = arg_start;
            }
        }
    }
    false
}

fn justified(lines: &[&str], idx: usize) -> bool {
    let here = lines[idx];
    if here.contains("// floor:") {
        return true;
    }
    idx > 0 && lines[idx - 1].contains("// floor:")
}

fn scan(file: &str, source: &str) -> Vec<Violation> {
    let lines: Vec<&str> = source.lines().collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if divides_by_tiny_floor(line) && !justified(&lines, i) {
            out.push(Violation {
                file: file.to_string(),
                line: i + 1,
                text: line.trim().to_string(),
            });
        }
    }
    out
}

fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn the_rule_catches_an_injected_floor_and_names_the_line() {
    let injected = "fn scratch() {\n    let y = 0.0_f64;\n    let x = 1.0 / y.max(1e-6);\n    let _ = x;\n}\n";
    let hits = scan("scratch.rs", injected);
    assert_eq!(hits.len(), 1, "expected exactly one hit, got {hits:?}");
    assert_eq!(hits[0].line, 3);
    assert!(hits[0].text.contains("max(1e-6)"), "{:?}", hits[0]);

    // A `// floor:` comment on the line, or the one above, is the justification.
    let on_line = "let x = 1.0 / y.max(1e-6); // floor: y is a length, asserted > 0\n";
    assert!(scan("s.rs", on_line).is_empty(), "{:?}", scan("s.rs", on_line));
    let above = "// floor: y is asserted positive before this call\nlet x = 1.0 / y.max(1e-6);\n";
    assert!(scan("s.rs", above).is_empty(), "{:?}", scan("s.rs", above));

    // A physical scale is not a floor, and a comment is not code.
    assert!(scan("s.rs", "let a = 1.0 / b.max(1.0);\n").is_empty());
    assert!(scan("s.rs", "// the old 1.0 / y.max(1e-6) was wrong\n").is_empty());
}

/// The tree itself must pass. Every violation is a line that needs a stated
/// reason, so this test doubles as the list of floors the project accepts.
#[test]
fn the_workspace_src_tree_carries_no_unjustified_floor() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest
        .parent()
        .and_then(|p| p.parent())
        .expect("crates/<crate>/../../ is the workspace root");
    let crates_dir = root.join("crates");
    let mut files = Vec::new();
    let Ok(entries) = std::fs::read_dir(&crates_dir) else {
        panic!("cannot read {}", crates_dir.display());
    };
    for entry in entries.flatten() {
        let src = entry.path().join("src");
        if src.is_dir() {
            rust_sources(&src, &mut files);
        }
    }
    assert!(files.len() > 50, "the scan found {} files; check the path", files.len());

    let mut violations = Vec::new();
    for path in &files {
        let source = std::fs::read_to_string(path).expect("source file");
        violations.extend(scan(&path.display().to_string(), &source));
    }
    if !violations.is_empty() {
        let list: Vec<String> = violations
            .iter()
            .map(|v| format!("  {}:{}  {}", v.file, v.line, v.text))
            .collect();
        panic!(
            "{} division(s) by a tiny floor with no `// floor:` reason:\n{}",
            violations.len(),
            list.join("\n")
        );
    }
}
