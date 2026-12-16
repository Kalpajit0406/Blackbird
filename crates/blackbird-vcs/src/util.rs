//! Small pure helpers: SHA-256 hex, RFC 3339 UTC timestamps, and the one
//! validator for project-relative paths and branch names.
//!
//! Every refusal names the value and the reason; these functions never
//! normalize a bad path into a good one silently.

use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use crate::error::VcsError;

/// Lower-case hex SHA-256 of `bytes`.
///
/// The same `sha256_hex` as `blackbird_core::sha256_hex`; the object store
/// calls it on raw payload bytes so a scene object's id equals
/// `CaseScene::canonical_hash()` for the same bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest.as_slice() {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// `true` when `s` is a 64-character lower-case hex object id.
pub fn is_object_id(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The first 12 characters of an id, or the whole string if shorter.
pub fn short_id(id: &str) -> String {
    id.chars().take(12).collect()
}

/// Current UTC time as an RFC 3339 timestamp (`2026-12-16T12:34:56Z`).
pub fn now_rfc3339() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    unix_secs_to_rfc3339(secs)
}

/// Converts Unix seconds to RFC 3339 UTC without a calendar crate.
///
/// Howard Hinnant's `civil_from_days` algorithm: exact for every date the
/// Unix clock can produce, leap years included.
pub fn unix_secs_to_rfc3339(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    format!("{year:04}-{month:02}-{day:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Validates a timestamp the caller supplies explicitly.
///
/// The shape is the one the store writes: `YYYY-MM-DDTHH:MM:SSZ` in UTC
/// (a numeric `±HH:MM` offset is accepted too). This is a shape check, not
/// a calendar check: the timestamp is carried through verbatim so a
/// caller-supplied value appears in history as stated.
pub fn validate_timestamp(value: &str) -> Result<String, VcsError> {
    let bytes = value.as_bytes();
    let shape_ok = bytes.len() >= 20
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && (bytes[10] == b'T' || bytes[10] == b't' || bytes[10] == b' ')
        && bytes[13] == b':'
        && bytes[16] == b':'
        && bytes[..10]
            .iter()
            .enumerate()
            .all(|(i, b)| i == 4 || i == 7 || b.is_ascii_digit());
    if !shape_ok {
        return Err(VcsError::BadArgument {
            message: format!(
                "timestamp `{value}` is not RFC 3339 (expected `YYYY-MM-DDTHH:MM:SSZ`)"
            ),
        });
    }
    Ok(value.to_string())
}

/// Validates and normalizes a project-relative path.
///
/// Accepted: `cases/scene.json`, `meshes/wing.stl` (a Windows backslash is
/// normalized to `/`). Refused by name: empty, absolute (`/x`, `C:\x`),
/// any `..` segment, an empty segment (`a//b` or trailing `/`), `.`, NUL
/// or control characters, and anything under `.blackbird/` (the store
/// does not version itself).
pub fn validate_rel_path(raw: &str) -> Result<String, VcsError> {
    let invalid = |reason: String| VcsError::InvalidPath {
        path: raw.to_string(),
        reason,
    };
    if raw.is_empty() {
        return Err(invalid("path is empty".to_string()));
    }
    if raw.contains('\0') || raw.chars().any(|c| c.is_control()) {
        return Err(invalid(
            "path contains a NUL or control character".to_string(),
        ));
    }
    let normalized = raw.replace('\\', "/");
    if normalized.starts_with('/') {
        return Err(invalid(
            "absolute paths are not allowed; use a project-relative path".to_string(),
        ));
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return Err(invalid(format!(
            "`{}` is a drive-qualified absolute path; use a project-relative path",
            &normalized[..2]
        )));
    }
    for segment in normalized.split('/') {
        if segment.is_empty() {
            return Err(invalid(
                "empty path segment (`//` or a trailing `/`)".to_string(),
            ));
        }
        if segment == "." {
            return Err(invalid("`.` segments are not allowed".to_string()));
        }
        if segment == ".." {
            return Err(invalid(
                "`..` segments are not allowed; paths must stay inside the project".to_string(),
            ));
        }
    }
    if normalized == ".blackbird" || normalized.starts_with(".blackbird/") {
        return Err(invalid(
            "`.blackbird/` holds the version store and run state; commit the files it \
             versions, not the store itself"
                .to_string(),
        ));
    }
    Ok(normalized)
}

/// Validates a branch name (the part after `refs/heads/`).
///
/// The rules are the useful subset of git's: letters, digits and
/// `. _ - /`; no leading/trailing `/`, no `//`, no segment starting with
/// `.` or ending with `.lock`, no `..`, no whitespace or `~^:?*[\`, and
/// not `HEAD`.
pub fn validate_branch_name(name: &str) -> Result<(), VcsError> {
    let bad = |reason: String| VcsError::InvalidRef {
        name: name.to_string(),
        reason,
    };
    if name.is_empty() {
        return Err(bad("branch name is empty".to_string()));
    }
    if name.len() > 200 {
        return Err(bad("branch name is longer than 200 characters".to_string()));
    }
    if name == "HEAD" || name == "@" {
        return Err(bad(format!("`{name}` is reserved")));
    }
    if name.starts_with('-') {
        return Err(bad("branch name must not start with `-`".to_string()));
    }
    if name.starts_with('/') || name.ends_with('/') {
        return Err(bad("branch name must not start or end with `/`".to_string()));
    }
    if name.contains("..") || name.contains("//") || name.contains("@{") {
        return Err(bad(
            "branch name must not contain `..`, `//` or `@{`".to_string(),
        ));
    }
    if name.ends_with('.') || name.ends_with(".lock") {
        return Err(bad(
            "branch name must not end with `.` or `.lock`".to_string(),
        ));
    }
    for c in name.chars() {
        let allowed = c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/');
        if !allowed {
            return Err(bad(format!(
                "character `{c}` is not allowed; use ASCII letters, digits, `.`, `_`, `-`, `/`"
            )));
        }
    }
    for segment in name.split('/') {
        if segment.is_empty() {
            return Err(bad("empty path segment in branch name".to_string()));
        }
        if segment.starts_with('.') || segment.ends_with(".lock") {
            return Err(bad(format!(
                "branch segment `{segment}` must not start with `.` or end with `.lock`"
            )));
        }
    }
    Ok(())
}
