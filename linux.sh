set -euo pipefail
umask 077
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
unset LD_LIBRARY_PATH LD_PRELOAD LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH GCC_EXEC_PREFIX COMPILER_PATH LDFLAGS CXXFLAGS PYTHONHOME PYTHONPATH
export DEBIAN_FRONTEND=noninteractive HJ5_DATA=/mnt/hjdata
dir="$HOME/.hj5-linux"
if [[ ! -x "$dir/env/bin/python" ]];then
 apt-get update
 apt-get install -y --no-install-recommends ca-certificates python3 python3-venv g++ dbus-daemon dbus-x11 gnome-keyring libsecret-1-0
 python3 -m venv "$dir/env"
fi
source "$dir/env/bin/activate"
mkdir -p "$dir/app/piloto"
cd "$dir/app"
cp /mnt/hj5/{*.py,native.cpp,bpe.json,index.html,keyring.sh} .
cp /mnt/hj5/piloto/modelo.hj5 piloto/
if ! cmp -s native.cpp .built.cpp || ! python -c 'import mobile' 2>/dev/null; then
 g++ -std=c++17 -O3 -shared -fPIC native.cpp -o libhj5.tmp.so
 mv libhj5.tmp.so libhj5.so
 cp native.cpp .built.cpp
fi
echo 'Abra http://127.0.0.1:8775 quando o painel iniciar.'
if [[ "$1" = cpu ]];then
 python -c 'import torch,numpy' 2>/dev/null || python -m pip install 'torch>=2.6' numpy
 exec python app.py
fi
command -v colab >/dev/null || python -m pip install 'google-colab-cli==0.8.1'
exec dbus-run-session -- bash keyring.sh
