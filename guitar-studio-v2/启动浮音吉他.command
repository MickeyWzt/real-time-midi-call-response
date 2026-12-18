#!/bin/bash
set -eu
cd "$(dirname "$0")"
app="$PWD"
arch="$(/usr/bin/uname -m)"
case "$arch" in
    arm64|x86_64) ;;
    *) echo "这台 Mac 的处理器不受此版本支持。"; exit 1 ;;
esac

base="$app"
if [[ -f "$app/update-from-preview-1.txt" ]]; then
    base="$(cd .. && pwd)"
    if [[ ! -f "$base/support/$arch/python.tar.gz" ]] || ! /usr/bin/cmp -s "$app/assets.json" "$base/assets.json" || ! /usr/bin/cmp -s "$app/mac-lock.json" "$base/mac-lock.json"; then
        echo "请把完整的 Fuyin-Guitar-V2-Final-Update 文件夹放进旧版 Fuyin-Guitar-V2-Mac 文件夹，再双击更新目录中的启动文件。"
        exit 1
    fi
    for name in models instruments examples; do
        [[ -d "$base/$name" ]] || { echo "旧版缺少 $name，请使用完整包。"; exit 1; }
        if [[ ! -e "$app/$name" && ! -L "$app/$name" ]]; then
            /bin/ln -s "../$name" "$app/$name"
        fi
        [[ "$app/$name" -ef "$base/$name" ]] || { echo "目录冲突，请重新解压更新包。"; exit 1; }
    done
fi
vendor="$base/support/$arch"
if [[ ! -f "$vendor/python.tar.gz" ]]; then
    echo "请在 GitHub 的 Assets 中下载 Fuyin-Guitar-V2-Mac.zip，完整解压后再启动。"
    echo "源码压缩包不含 Mac 运行环境。"
    exit 1
fi
tag="$(/usr/bin/head -c 12 "$vendor/runtime.sha256")"
dest="$base/.runtime-$arch-$tag"
if [[ ! -f "$dest/ready" ]]; then
    echo "正在本机准备吉他工作室，首次启动需要一些时间。无需联网。"
    (cd "$vendor" && /usr/bin/shasum -a 256 -c runtime.sha256)
    stage="$(/usr/bin/mktemp -d "$app/.setup.XXXXXXXX")"
    /usr/bin/tar -xzf "$vendor/python.tar.gz" -C "$stage"
    py="$stage/python/bin/python3"
    "$py" -I -B -X utf8 -m pip --isolated --disable-pip-version-check --no-cache-dir install \
      --no-index --no-deps --no-compile --no-warn-script-location --only-binary=:all: \
      --require-hashes --find-links "$vendor" --target "$stage/vendor" -r "$vendor/requirements.lock"
    "$py" -I -B -X utf8 "$app/launch.py" "$stage" --probe
    /usr/bin/touch "$stage/ready"
    if [[ ! -e "$dest" ]]; then /bin/mv "$stage" "$dest"; fi
fi
exec "$dest/python/bin/python3" -I -B -X utf8 "$app/launch.py" "$dest" "$@"
