#!/bin/bash
# Substitui somente o HTML lido a cada GET pelo app já em execução.
set -euo pipefail
umask 077
cd "$HOME/.hj5-linux/app"
if ! grep -Eq 'HierJEPA 5\.2 beta [23] ' app.py;then
  echo 'Página preservada. Abra a versão nova depois de concluir esta execução.'
  exit 1
fi
tmp=$(mktemp .page.XXXXXXXX)
trap 'rm -f "$tmp"' EXIT
cp /mnt/hj53/index.html "$tmp"
grep -q '__TOKEN__' "$tmp"
mv -f "$tmp" index.html
echo 'Recarregue http://127.0.0.1:8775. O servidor original continua rodando.'
