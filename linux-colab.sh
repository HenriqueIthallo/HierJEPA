#!/usr/bin/env bash
set -euo pipefail
umask 077
export DEBIAN_FRONTEND=noninteractive
base="$HOME/.hier-linux"
mkdir -p "$base/app"
if [[ ! -x "$base/env/bin/colab" ]]; then
  apt-get update
  apt-get install -y --no-install-recommends ca-certificates python3 python3-venv g++ dbus-daemon dbus-x11 gnome-keyring libsecret-1-0
  python3 -c 'import sys;assert sys.version_info>=(3,12),"Use Ubuntu 24.04 ou mais recente"'
  python3 -m venv "$base/env"
  "$base/env/bin/pip" install 'google-colab-cli==0.8.1'
fi
source "$base/env/bin/activate"
export JEPA_HOME=/mnt/hjdata PORT=8774
cd /mnt/hjsrc
sha256sum --quiet -c SHA256.txt
while read -r hash filename;do
    mkdir -p "$base/app/$(dirname "$filename")"
    cp -p "$filename" "$base/app/$filename"
done < SHA256.txt
cd "$base/app"
colab version
echo 'A autorização será feita no terminal quando você tocar em Conectar. Nunca compartilhe o código gerado pelo Google.'
exec dbus-run-session -- bash keyring.sh
