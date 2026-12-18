#!/usr/bin/env bash
set -euo pipefail
umask 077
repo='https://github.com/HenriqueIthallo/HierJEPA.git'
branch=beta-v4
base="$HOME/.hierjepa4"
bin="${PREFIX:-$HOME/.local}/bin"
if command -v pkg >/dev/null; then
  if ! command -v git >/dev/null || ! command -v python >/dev/null || ! command -v clang++ >/dev/null; then
    pkg install -y git python clang
  fi
fi
for program in git python bash; do
  command -v "$program" >/dev/null || { echo "Instale $program"; exit 1; }
done
mkdir -p "$bin" "$base/releases"
if [[ -e "$bin/hierjepa4" || -L "$bin/hierjepa4" ]]; then
  grep -q '^# HierJEPA4 CLI$' "$bin/hierjepa4" || { echo 'Outro programa já usa o nome hierjepa4.'; exit 1; }
fi
sha=$(git ls-remote --exit-code "$repo" "refs/heads/$branch" | cut -f1)
[[ "$sha" =~ ^[a-f0-9]{40}$ ]] || exit 1
release="$base/releases/$sha"
tmp=$(mktemp -d "$base/install.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
if [[ ! -d "$release" ]]; then
  git clone -q --depth=1 --single-branch --branch "$branch" "$repo" "$tmp/src"
  [[ "$(git -C "$tmp/src" rev-parse HEAD)" == "$sha" ]] || { echo 'A versão mudou durante o download. Repita o comando.'; exit 1; }
  (
    cd "$tmp/src"
    sha256sum -c --quiet SHA256.txt
    echo 'Compilando HierJEPA…'
    bash build.sh
    JEPA_HOME="$tmp/test" python -c 'import jl; m=jl.Net.load(jl.BASE/"v3.jepa"); print("Modelo verificado:",m.n,"parâmetros");m.close()'
    rm -rf .git
  )
  mv -T "$tmp/src" "$release"
else
  echo 'Versão já instalada.'
fi
if [[ ! -e "$base/data" && ! -L "$base/data" && -d "$HOME/HierV4/local" ]]; then
  ln -s "$HOME/HierV4/local" "$base/data"
  echo 'Usando os dados existentes de ~/HierV4/local. Preserve essa pasta.'
fi
mkdir -p "$base/data"
ln -s "$release" "$tmp/next"
python - "$tmp/next" "$base/current" <<'PY'
import os,sys
os.replace(*sys.argv[1:])
PY
launcher=$(mktemp "$bin/.hierjepa4.XXXXXXXX")
printf '#!%s\n' "$(command -v bash)" > "$launcher"
cat >> "$launcher" <<'CLI'
# HierJEPA4 CLI
set -eu
base="$HOME/.hierjepa4"
export JEPA_HOME="$base/data"
case "${1:-start}" in
  colab) exec bash "$base/current/proot.sh" ;;
  start) exec bash "$base/current/iniciar.sh" ;;
  update) exec bash "$base/current/install.sh" ;;
  version|--version) cat "$base/current/VERSION"; basename "$(readlink "$base/current")" ;;
  help|--help) echo 'hierjepa4 [start|colab|update|version|help]' ;;
  *) echo 'Use hierjepa4 help' >&2; exit 2 ;;
esac
CLI
chmod 700 "$launcher"
mv -f "$launcher" "$bin/hierjepa4"
echo "HierJEPA $(cat "$release/VERSION") • ${sha:0:10}"
echo 'Para abrir ou reiniciar, execute hierjepa4. Para atualizar, use hierjepa4 update.'
