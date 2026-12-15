# Contributing to Project Blackbird

Thank you for your interest in **Project Blackbird** (`https://github.com/Kalpajit0406/Blackbird`), created by **Kalpajit Bepary**. Contributions from both human engineers and AI-assisted workflows are welcome, provided they uphold the project's licensing, engineering standards, and verification gates.

## Code of Conduct

All contributors and participants are expected to follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Licensing & Attribution

- All contributions must be dual-licensed under **MIT OR Apache-2.0** (`license.workspace = true`), matching [LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE), and [NOTICE](NOTICE).
- **Oracle boundary**: GPL/LGPL/AGPL tools (such as SU2, OpenFOAM, OpenLB, waLBerla, XFOIL, AVL, Gmsh, FreeCAD, OpenSW) are external validators or separate child CLI processes only. Never link, vendor, or copy their code into Blackbird crates.
- **No non-commercial code**: Never copy code from custom non-commercial projects (such as FluidX3D). Implement algorithms strictly from open, published literature.
- **Do-not-take dependencies**: Respect the banned-crate list in [AGENTS.md](AGENTS.md) §4 (e.g., `occt-sys`, `opencascade-rs`, `fornjot`, `lbm-rs`, `hdf5`, `vulkano`, `rust-cuda`, etc.).

## Development Environment

Project Blackbird pins Rust **`1.98.1`** (stable) in `rust-toolchain.toml` with `clippy` and `rustfmt`.

### Windows (MSVC)

On Windows hosts with MinGW `CC`/`CXX` environment variables, plain `cargo` can trigger `LNK1143`. Always use the MSVC wrapper script:

```powershell
.\scripts\cargo-msvc.ps1 test --workspace --locked
.\scripts\cargo-msvc.ps1 clippy --workspace --all-targets -- -D warnings
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- verify
```

### Linux

```bash
./scripts/build-linux.sh headless   # workspace minus blackbird-ui
./scripts/build-linux.sh verify     # test + clippy + blackbird verify
```

## Engineering & Code Standards

1. **Read [AGENTS.md](AGENTS.md) first**: It documents crate boundaries, solver limits, and non-negotiable invariants.
2. **Library-first, thin adapters**: Simulation and CAD logic belongs in library crates (`blackbird-core`, `blackbird-cad`, `blackbird-solvers`, `blackbird-structures`, `blackbird-gpu`, etc.). CLI, daemon, MCP, and UI crates are thin adapters.
3. **Fail loudly, no silent floors**: Never mask invalid inputs, unknown units, non-watertight meshes, or unphysical divisions with silent fallbacks or arbitrary floors. Return structured `Result` errors naming the offending field.
4. **Keep clippy clean**: Warnings are errors (`-D warnings`).
5. **Formatting**: Follow `.editorconfig` (LF line endings and 4-space indentation for `.rs` files; 2-space indentation for Markdown/TOML/JSON).
6. **Honest status & verification**: Do not weaken tolerances or gates in `docs/VALIDATION_GATES.md` or `blackbird verify` to make a test pass. Every solver or physics change must keep `cargo test --workspace --locked` and `blackbird verify` green.

## Submitting Changes

1. Fork or branch from `main`.
2. Keep commits focused and descriptive (e.g., `feat(solvers): ...`, `fix(cad): ...`, `docs: ...`).
3. Verify locally before opening a pull request:
   - `cargo test --workspace --locked` passes with zero failures.
   - `cargo clippy --workspace --all-targets -- -D warnings` passes with zero warnings.
   - `blackbird verify` reports `all_green: true` for solver/core/CAD/UI changes.
4. In your pull request description, summarize what changed, which tests/gates were run, and on which OS/hardware they were verified.
