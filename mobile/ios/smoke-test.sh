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

running() { xcrun simctl spawn "$device" launchctl list | grep -q "$bundle_id"; }
give_up() {
    xcrun simctl io "$device" screenshot frames/ios.png || true
    tail -20 frames/ios.log
    find ~/Library/Logs/DiagnosticReports -name '*.ips' -newer frames/started -exec head -c 6000 {} +
    echo "$1" >&2
    exit 1
}

# A simulator just booted can take a minute to launch anything.
touch frames/started
for _ in $(seq 60); do running && break; sleep 2; done
running || give_up "the app did not start, or died at once"
# Then the first frames: pipelines compile on a slow machine.
cargo build -q -p gpui3d-check
for _ in $(seq 20); do
    sleep 3
    xcrun simctl io "$device" screenshot frames/ios.png
    target/debug/gpui3d-check picture frames/ios.png && break
done
sleep 5
running || give_up "the app died"
xcrun simctl io "$device" screenshot frames/ios.png
target/debug/gpui3d-check picture frames/ios.png || give_up "it drew nothing"
