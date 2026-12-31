#!/usr/bin/env bash
# Bring vendor/wgpui up to date with WGPUI, keeping the GPUI-3D patch on top.
#
#   tools/sync-upstream.sh            to the head of upstream
#   tools/sync-upstream.sh <commit>   to that commit
#
# A three-way merge: what upstream had when we last synced (vendor/wgpui/UPSTREAM), what
# upstream has now, and our tree. Conflicts are left in the files with the usual markers.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -z "$(git status --porcelain vendor/wgpui)" ] || { echo "commit your changes to vendor/wgpui first" >&2; exit 1; }

ref=${1:-HEAD}
base=$(cat vendor/wgpui/UPSTREAM)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git clone -q --filter=blob:none --no-checkout "${WGPUI:-https://github.com/Far-Beyond-Pulsar/WGPUI}" "$work/upstream"
target=$(git -C "$work/upstream" rev-parse "$ref")
echo "WGPUI ${base:0:7} -> ${target:0:7} ($(git -C "$work/upstream" rev-list --count "$base..$target") commits)"

# What we do not vendor: their CI and editor settings, the wasm demo, the dylib wrapper.
upstream_tree() {
    mkdir "$2"
    git -C "$work/upstream" archive "$1" | tar x -C "$2"
    (cd "$2" && rm -rf .agents .cargo .claude .config .github .zed .gitattributes .gitignore dylib wasm flake.* \
        script typos.toml logo.png rust-toolchain.toml Cargo.lock tests/dll* tests/support)
}
upstream_tree "$base" "$work/base"
upstream_tree "$target" "$work/theirs"
rm -rf "$work/base/.git"

merge=$work/merge
git init -q "$merge"
commit() { # branch, folder
    find "$merge" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
    cp -R "$2/." "$merge/"
    git -C "$merge" add -A -f
    git -C "$merge" -c user.name=sync -c user.email=sync@localhost commit -q --allow-empty -m "$1"
}
commit base "$work/base"
git -C "$merge" branch base
commit ours vendor/wgpui
git -C "$merge" branch ours
git -C "$merge" checkout -q base
git -C "$merge" checkout -q -b theirs
commit theirs "$work/theirs"
git -C "$merge" checkout -q ours
conflicts=no
git -C "$merge" -c user.name=sync -c user.email=sync@localhost merge -q -m sync theirs || conflicts=yes

find vendor/wgpui -mindepth 1 -maxdepth 1 -exec rm -rf {} +
(cd "$merge" && find . -mindepth 1 -maxdepth 1 ! -name .git -exec cp -R {} "$OLDPWD/vendor/wgpui/" \;)
echo "$target" > vendor/wgpui/UPSTREAM
if [ $conflicts = yes ]; then
    echo "conflicts to resolve:"
    git -C "$merge" diff --name-only --diff-filter=U | sed 's:^:  vendor/wgpui/:'
    exit 1
fi
echo "merged. Now: cargo test --workspace, then draw with each variant (docs/UPSTREAM.md)"
