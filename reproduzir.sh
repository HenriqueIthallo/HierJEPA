#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v python >/dev/null || ! command -v c++ >/dev/null; then
  pkg install -y python clang
fi
bash build.sh
c++ -std=c++17 -pthread -O2 tests/roll.cpp -o grad-roll
./grad-roll
mkdir -p local
for steps in 400 2000; do
  for seed in 23 47 77; do
    python roll.py "$seed" "$steps" | tee "local/experimento-$steps-$seed.jsonl"
  done
done
