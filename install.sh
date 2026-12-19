#!/usr/bin/env bash
set -euo pipefail
umask 077
url=https://github.com/HenriqueIthallo/HierJEPA.git
base="$HOME/.hierjepa5"
bin="${PREFIX:-$HOME/.local}/bin"
if command -v pkg >/dev/null; then
  missing=()
  command -v git >/dev/null || missing+=(git)
  command -v clang++ >/dev/null || missing+=(clang)
  command -v python >/dev/null || missing+=(python)
  if (( ${#missing[@]} )); then pkg install -y "${missing[@]}" </dev/null; fi
fi
for tool in git python bash; do command -v "$tool" >/dev/null || { echo "Falta $tool"; exit 1; }; done
compiler=$(command -v clang++ || command -v g++ || { echo 'Instale clang' >&2; exit 1; })
mkdir -p "$base/releases" "$bin"
if [[ -e "$bin/hierjepa5" || -L "$bin/hierjepa5" ]]; then
  grep -qx '# HierJEPA5 CLI' "$bin/hierjepa5" || { echo 'O nome hierjepa5 já está em uso.'; exit 1; }
fi
tmp=$(mktemp -d "$base/install.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
echo 'Baixando HierJEPA 5…'
git clone --quiet --depth 1 --single-branch --branch beta-v5 "$url" "$tmp/src"
cd "$tmp/src"
sha=$(git rev-parse HEAD)
release="$base/releases/$sha"
echo 'Compilando o leitor INT4…'
"$compiler" -std=c++17 -O3 -shared -fPIC native.cpp -o libhj5.so
python -c 'from mobile import reply
if reply("piloto/modelo.hj5","O código é 7. Qual é o código?")!="7": raise SystemExit("Falha no teste local")'
cd "$HOME"
if [[ -d "$release" ]]; then
  release="$release-$(basename "$tmp")"
fi
mv "$tmp/src" "$release"
launcher=$(mktemp "$bin/.hj5.XXXXXXXX")
{
  printf '#!%s\n# HierJEPA5 CLI\nset -eu\n' "$(command -v bash)"
  printf 'release=%q\n' "$release"
  cat <<'CLI'
case "${1:-}" in
  cpu|colab) exec bash "$release/proot.sh" "$1" ;;
  version|--version) echo "HierJEPA 5.2 beta 4"; exit 0 ;;
  atualizar|update) shift; exec bash "$release/install.sh" "$@" ;;
  teste) cd "$release"; exec python bench.py piloto/modelo.hj5 ;;
  terminal) shift; exec python "$release/mobile.py" "$@" ;;
esac
if [[ $# -eq 0 ]]; then
  cd "$release"
fi
exec python "$release/app.py" "$@"
CLI
} > "$launcher"
chmod 700 "$launcher"
mv -f "$launcher" "$bin/hierjepa5"
rm -rf "$tmp"
trap - EXIT
echo 'Instalado. Use hierjepa5 para abrir e hierjepa5 atualizar para atualizar.'
if [[ "${1:-}" == --ao-vivo ]]; then
  echo 'Atualizando somente a página do painel em uso…'
  proot-distro login "${HIER_DISTRO:-hier-colab}" --bind "$release:/mnt/hj53" -- /bin/bash /mnt/hj53/painel.sh
  exit 0
fi
if [[ "${1:-}" != --sem-abrir ]]; then
  if command -v termux-open-url >/dev/null; then
    (sleep 1; termux-open-url http://127.0.0.1:8775 || true) &
  fi
  exec "$bin/hierjepa5"
fi
