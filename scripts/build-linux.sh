#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-all}"

case "$MODE" in
  headless)
    cargo build --workspace --exclude blackbird-ui --release
    ;;
  ui)
    cargo build -p blackbird-ui --release
    ;;
  all)
    cargo build --workspace --release
    ;;
  verify)
    cargo test --workspace --locked
    cargo clippy --workspace --all-targets -- -D warnings
    cargo run --release --bin blackbird -- verify
    ;;
  *)
    echo "Usage: $0 [headless|ui|all|verify]" >&2
    exit 1
    ;;
esac
