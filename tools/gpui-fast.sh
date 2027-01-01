#!/usr/bin/env bash
# Puts GPUI Fast (Apache-2.0) at a pinned commit into vendor/gpui-fast (not committed)
# and applies tools/gpui-fast.patch. Run it before building GPUI-FAST.
set -euo pipefail
cd "$(dirname "$0")/.."

rev=e798282b82ec09de08be5fdb06c43271a7163ca6
dir=vendor/gpui-fast

if [ ! -d "$dir/.git" ]; then
  git init -q "$dir"
  git -C "$dir" remote add origin https://github.com/longbridge/gpui-fast
fi
# The patch is LF, and so must be the files it applies to.
git -C "$dir" config core.autocrlf false
git -C "$dir" cat-file -e "$rev^{commit}" 2>/dev/null || git -C "$dir" fetch -q --depth 1 origin "$rev"
git -C "$dir" checkout -qf "$rev"
git -C "$dir" apply "$PWD/tools/gpui-fast.patch"
echo "GPUI Fast ready in $dir"
