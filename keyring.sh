#!/usr/bin/env bash
set -euo pipefail
umask 077
export XDG_RUNTIME_DIR="$(mktemp -d)"
trap 'rm -rf "$XDG_RUNTIME_DIR"' EXIT
export XDG_DATA_HOME="$HOME/.hj5-linux/private"
mkdir -p "$XDG_DATA_HOME"
chmod 700 "$XDG_DATA_HOME"
python - <<'PY'
import os,secrets
from pathlib import Path
p=Path(os.environ['XDG_DATA_HOME'])/'unlock'
if not p.exists():
    with p.open('x') as f:f.write(secrets.token_urlsafe(48))
p.chmod(0o600)
PY
gnome-keyring-daemon --unlock --components=secrets <"$XDG_DATA_HOME/unlock" >/dev/null
gnome-keyring-daemon --start --components=secrets >/dev/null
python - <<'PY'
import keyring
keyring.set_password("hierjepa-test","local","ok")
assert keyring.get_password("hierjepa-test","local")=="ok"
keyring.delete_password("hierjepa-test","local")
PY
python app.py
