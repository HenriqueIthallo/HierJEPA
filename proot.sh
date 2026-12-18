#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v pkg >/dev/null; then
    echo 'No Linux, instale google-colab-cli em um ambiente virtual com Python 3.12+ e execute bash iniciar.sh.'
    exit 1
fi
if ! command -v proot-distro >/dev/null; then pkg install -y proot-distro; fi
name="${HIER_DISTRO:-hier-colab}"
if ! proot-distro login "$name" -- /bin/true >/dev/null 2>&1; then
   if [[ "$name" != hier-colab ]]; then echo 'Distribuição indicada não encontrada.'; exit 1; fi
   proot-distro install ubuntu:24.04 --name hier-colab
fi
data="${JEPA_HOME:-$HOME/.hierjepa4/data}"
mkdir -p "$data"
exec proot-distro login "$name" --bind "$(pwd -P):/mnt/hjsrc" --bind "$data:/mnt/hjdata" -- /bin/bash /mnt/hjsrc/linux-colab.sh
