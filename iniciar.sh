#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
case "$PWD" in
  /sdcard/*|/storage/*) printf '%s\n' 'Extraia o ZIP na pasta pessoal do Termux, dentro de $HOME, para executar o motor.'; exit 1;;
esac
if ! command -v python >/dev/null || { ! command -v clang++ >/dev/null && ! command -v c++ >/dev/null; }; then
    if command -v pkg >/dev/null; then pkg install -y python clang; else echo 'Instale Python 3 e um compilador C++17.'; exit 1; fi
fi
if [[ ! -e libjepa.so || roll.hpp -nt libjepa.so || v4/native.cpp -nt libjepa.so || engine.cpp -nt libjepa.so || baseline.cpp -nt libjepa.so || sadl.hpp -nt libjepa.so || build.sh -nt libjepa.so ]] || ! python -c 'import jl' 2>/dev/null; then
    echo 'Compilando motor FP32 para este aparelho…'
    bash build.sh
fi
export PORT="${PORT:-8774}"
exec python -u server.py
