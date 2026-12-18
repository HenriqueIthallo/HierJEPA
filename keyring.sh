#!/usr/bin/env bash
set -euo pipefail
umask 077
export XDG_RUNTIME_DIR="$(mktemp -d)"
export XDG_DATA_HOME="$XDG_RUNTIME_DIR/session"
mkdir -p "$XDG_DATA_HOME"
trap 'rm -rf "$XDG_RUNTIME_DIR"' EXIT
python -c 'import secrets,sys;sys.stdout.write(secrets.token_urlsafe(40))' | gnome-keyring-daemon --unlock --components=secrets >/dev/null
gnome-keyring-daemon --start --components=secrets >/dev/null
python - <<'PY'
import keyring
keyring.set_password("hierjepa-test","local","ok")
assert keyring.get_password("hierjepa-test","local")=="ok"
keyring.delete_password("hierjepa-test","local")
PY
bash iniciar.sh
