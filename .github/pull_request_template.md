## Summary

<!-- Describe what this PR changes and why. Link any related issue (`Closes #...`). -->

## Type of Change

- [ ] Bug fix
- [ ] New feature / solver / CAD capability
- [ ] Performance or GPU improvement
- [ ] Documentation / validation gates / tests

## Engineering & Licensing Checklist

- [ ] **License & Oracle Boundary**: Code is `MIT OR Apache-2.0` compatible; no GPL/LGPL/AGPL code, FluidX3D code, or banned crates (`AGENTS.md` §4) were linked, vendored, or copied.
- [ ] **No Silent Floors**: Invalid inputs or unphysical states return structured `Result` errors naming the field.
- [ ] **Formatting**: Follows `.editorconfig` (LF endings for `.rs`/`.md`/`.toml`, CRLF for `.ps1`).

## Verification

State the OS/GPU tested on and paste results:

- [ ] `.\scripts\cargo-msvc.ps1 test --workspace --locked` (Windows) / `./scripts/build-linux.sh verify` (Linux)
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` (zero warnings)
- [ ] `blackbird verify` (`all_green: true` for solver/core/CAD/UI changes)

**Environment tested**: <!-- e.g. Windows 11 MSVC, Rust 1.98.1, RTX 3050 6 GB -->
