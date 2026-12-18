#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${CXX:-}" ]]; then
    if command -v clang++ >/dev/null; then CXX=clang++; else CXX=c++; fi
fi
echo "Compilador: $(command -v "$CXX") • $("$CXX" -dumpmachine)"
tmp=$(mktemp "$PWD/libjepa.XXXXXXXX.so")
trap 'rm -f "$tmp"' EXIT
"$CXX" -std=c++17 -pthread -fPIC -O3 -ffp-contract=fast -fno-math-errno -shared baseline.cpp v4/native.cpp -o "$tmp"
# Validate under the same Python loader that will run the app, before replacement.
if ! python - "$tmp" <<'PY'
import ctypes,sys
try:
    lib=ctypes.CDLL(sys.argv[1])
    for sym in ('jl_new','jl_count','hj_open','hj_step','hj_close'):
        getattr(lib,sym)
except (OSError,AttributeError) as exc:
    sys.exit(f'Motor incompatível com {sys.executable}: {exc}')
PY
then
    if command -v readelf >/dev/null; then readelf -d "$tmp" | grep NEEDED || true; fi
    exit 1
fi
mv -f "$tmp" libjepa.so
