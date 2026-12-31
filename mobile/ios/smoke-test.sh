#!/usr/bin/env bash
# Start a simulator app, check that it draws and stays alive. Screenshot in frames/.
set -euo pipefail
app=$1
bundle_id=com.example.gpui3d
mkdir -p frames

device=$(xcrun simctl list devices available | grep -m1 -E '^ +iPhone' | grep -oE '[0-9A-F-]{36}')
xcrun simctl bootstatus "$device" -b
xcrun simctl install "$device" "$app"
SIMCTL_CHILD_GPUI3D_ENGINE=Shader xcrun simctl launch --console-pty "$device" $bundle_id > frames/ios.log 2>&1 &
sleep 30
xcrun simctl io "$device" screenshot frames/ios.png
tail -20 frames/ios.log
xcrun simctl spawn "$device" launchctl list | grep -q "$bundle_id" || { echo "the app died" >&2; exit 1; }
cargo run -q -p gpui3d-check -- picture frames/ios.png
