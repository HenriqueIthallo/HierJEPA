#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
CXX="${CXX:-c++}"
if command -v clang++ >/dev/null; then CXX=clang++; fi
"$CXX" -std=c++17 -pthread -fPIC -O3 -ffp-contract=fast -fno-math-errno -shared baseline.cpp v4/native.cpp -o libjepa.tmp.so
mv -f libjepa.tmp.so libjepa.so
