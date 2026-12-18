#!/usr/bin/env bash
set -euo pipefail
umask 077
# The Termux clang targets Android/Bionic. Never mix it with Ubuntu Python.
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
unset LD_LIBRARY_PATH LD_PRELOAD LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH GCC_EXEC_PREFIX COMPILER_PATH LDFLAGS CXXFLAGS PYTHONHOME PYTHONPATH
export CXX=/usr/bin/g++ DEBIAN_FRONTEND=noninteractive
base="$HOME/.hier-linux"
mkdir -p "$base/app"
if [[ ! -x "$base/env/bin/colab" || ! -x "$CXX" ]]; then
  apt-get update
  apt-get install -y --no-install-recommends ca-certificates python3 python3-venv g++ dbus-daemon dbus-x11 gnome-keyring libsecret-1-0
fi
if [[ ! -x "$base/env/bin/colab" ]]; then
  python3 -c 'import sys;assert sys.version_info>=(3,12),"Use Ubuntu 24.04 ou mais recente"'
  python3 -m venv "$base/env"
  "$base/env/bin/pip" install 'google-colab-cli==0.8.1'
fi
case "$("$CXX" -dumpmachine)" in
    *-linux-gnu*) ;;
    *) echo "Compilador incompatível com Ubuntu: $CXX" >&2; exit 1 ;;
esac
source "$base/env/bin/activate"
export JEPA_HOME=/mnt/hjdata PORT=8774
cd /mnt/hjsrc
sha256sum --quiet -c SHA256.txt
while read -r hash filename;do
    mkdir -p "$base/app/$(dirname "$filename")"
    cp -p "$filename" "$base/app/$filename"
done < SHA256.txt
cd "$base/app"
# Rebuild on ABI or source changes even if PRoot preserved old timestamps.
stamp="$(sha256sum /mnt/hjsrc/SHA256.txt | cut -d' ' -f1)-$("$CXX" -dumpmachine)-$("$CXX" -dumpversion)"
if [[ "$(cat .ubuntu-build 2>/dev/null || true)" != "$stamp" ]] || ! python -c 'import jl; import v4.mobile' 2>/dev/null; then
    echo 'Preparando o motor Linux para o Ubuntu…'
    bash build.sh
    python -c 'import jl; import v4.mobile'
    printf '%s\n' "$stamp" > .ubuntu-build
fi
colab version
echo 'A autorização será feita no terminal quando você tocar em Conectar. Nunca compartilhe o código gerado pelo Google.'
exec dbus-run-session -- bash keyring.sh
