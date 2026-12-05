#!/bin/bash
set -euo pipefail
cd "$1"
root=$PWD
export CARGO_TARGET_DIR="$root/cargo"
cd source
cargo test --locked --offline -p taverngym --lib
cargo build --locked --offline --release -p taverngym -p taverngym-py --lib --example extend_warbands
cd "$root"
python3 build_wheel.py
