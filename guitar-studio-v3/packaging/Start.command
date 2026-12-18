#!/bin/bash
set -eu
cd "$(dirname "$0")"
app="$PWD"
chip="$(/usr/bin/uname -m)"
case "$chip" in
    arm64|x86_64) ;;
    *) echo '此包支持 Apple 芯片和 Intel Mac。'; exit 1 ;;
esac
support="$app/support/$chip"
dest="$app/.runtime-$chip"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ ! -f "$dest/ready" ]]; then
    echo '正在本地准备运行环境，首次启动需要一些时间。'
    (cd "$support" && /usr/bin/shasum -a 256 -c runtime.sha256)
    stage="$(/usr/bin/mktemp -d "$app/.prepare.XXXXXXXX")"
    /usr/bin/tar -xzf "$support/python.tar.gz" -C "$stage"
    "$stage/python/bin/python3" -I -B -X utf8 -m pip --isolated --disable-pip-version-check --no-cache-dir install \
        --no-index --no-deps --no-compile --no-warn-script-location --only-binary=:all: \
        --require-hashes --find-links "$support" --target "$stage/vendor" -r "$support/requirements.lock"
    "$stage/python/bin/python3" -I -B -X utf8 "$app/mac.py" "$stage" --probe
    /usr/bin/touch "$stage/ready"
    if [[ ! -e "$dest" ]]; then /bin/mv "$stage" "$dest"; fi
fi
exec "$dest/python/bin/python3" -I -B -X utf8 "$app/mac.py" "$dest" "$@"
