#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
bash build.sh
dest=$(mktemp -d "$PWD/ensaio-XXXXXXXX")
echo "$dest"
export JEPA_HOME="$dest/local"
for seed in 23 47 77; do
  python experimento.py "$seed" 1200 > "$dest/exp$seed.jsonl"
  python controle.py "$seed" > "$dest/ctrl$seed.jsonl"
done
