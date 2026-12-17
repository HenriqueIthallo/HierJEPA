#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
bash build.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
compiler=c++
if command -v clang++ >/dev/null; then compiler=clang++; fi
"$compiler" -std=c++17 -O2 -pthread tests/v3.cpp -o "$tmp/grad"
"$tmp/grad"
python tests/v3.py
