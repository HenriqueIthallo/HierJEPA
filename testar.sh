#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
bash build.sh
python tests/check.py
python tests/validate.py
for name in grad v2; do
  c++ -std=c++17 -O2 -pthread "tests/$name.cpp" -o "local/test-$name"
  "local/test-$name"
done
python tests/io_v2.py
