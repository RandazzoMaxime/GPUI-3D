#!/usr/bin/env bash
# On a machine with a real GPU: draw with every API it has, compare each native renderer
# with wgpu on the same API, and measure both.
set -euo pipefail
cd "$(dirname "$0")/.."
case $(uname -s) in
    Darwin) natives="metal" exe="" ;;
    Linux) natives="vulkan" exe="" ;;
    *) natives="dx12 opengl vulkan" exe=".exe" ;;
esac
mkdir -p frames
rm -f frames/bench.jsonl
built=${CARGO_TARGET_DIR:-target}/release
cargo build --release --locked -p gpui3d-check
check=$built/gpui3d-check$exe

for api in $natives; do cargo build --release --locked -p "gpui-$api"; done
cargo build --release --locked -p gpui-wgpu

for api in $natives; do
    "$check" shot "$built/gpui-$api$exe" "frames/$api-native.png"
    "$check" bench "$built/gpui-$api$exe" "$api native" frames/bench.jsonl
    # wgpu's OpenGL on Windows needs ANGLE or a WGL window: compared with Direct3D instead.
    reference=$([ "$api" = opengl ] && echo dx12 || echo "$api")
    WGPU_BACKEND=$reference "$check" shot "$built/gpui-wgpu$exe" "frames/$reference-wgpu.png"
    "$check" diff "frames/$api-native.png" "frames/$reference-wgpu.png"
    [ "$api" = opengl ] || WGPU_BACKEND=$api "$check" bench "$built/gpui-wgpu$exe" "$api wgpu" frames/bench.jsonl
done
cat frames/bench.jsonl
