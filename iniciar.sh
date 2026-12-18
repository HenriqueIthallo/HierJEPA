set -eu
cd "$(dirname "$0")"
if ! command -v clang++ >/dev/null || ! command -v python >/dev/null; then
  pkg install -y clang python
fi
clang++ -std=c++17 -O3 -fPIC -shared native.cpp -o libhj5.so
exec python app.py "$@"
