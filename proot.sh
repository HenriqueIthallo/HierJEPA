set -eu
cd "$(dirname "$0")"
command -v proot-distro >/dev/null || pkg install -y proot-distro
distro="${HIER_DISTRO:-hier-colab}"
if ! proot-distro login "$distro" -- /bin/true >/dev/null 2>&1; then
  [[ "$distro" = hier-colab ]] || exit 1
  proot-distro install ubuntu:24.04 --name hier-colab
fi
mkdir -p "$HOME/.hierjepa5/data"
exec proot-distro login "$distro" --bind "$PWD:/mnt/hj5" --bind "$HOME/.hierjepa5/data:/mnt/hjdata" -- /bin/bash /mnt/hj5/linux.sh "$1"
