#!/usr/bin/env bash
# Install an APK on the connected device, start it, and check that it draws and survives a
# trip to the background. Leaves screenshots in frames/.
set -euo pipefail
apk=$1
package=com.example.gpui3d
mkdir -p frames

alive() { adb shell pidof $package > /dev/null || { adb logcat -d | grep -iE "gpui3d|AndroidRuntime|DEBUG  " | tail -60; echo "the app died: $1" >&2; exit 1; }; }
picture() { adb exec-out screencap -p > "frames/android-$1.png"; }

adb install -r "$apk"
adb logcat -c
# The lightest engine: the emulator draws in software. Time stands still, so that pictures compare.
adb shell "setprop debug.gpui3d.env 'GPUI3D_ENGINE=Shader GPUI3D_TIME=3'"
adb shell am start -n $package/android.app.NativeActivity
for _ in $(seq 60); do
    adb logcat -d -s gpui3d | grep -q "engine: frame 8 " && break
    sleep 2
done
alive "at start"
adb logcat -d -s gpui3d | grep -v "wgpu_hal" | tail -40
if ! adb logcat -d -s gpui3d | grep -q "engine: frame 8 "; then
    picture stuck
    adb logcat -d -s gpui3d | tail -40
    echo "the engine never drew 8 frames; where its threads are:"
    adb root > /dev/null; sleep 3
    adb shell debuggerd -b "$(adb shell pidof $package)" | grep -vE "BuildId: .*\\(offset|^$" | grep -A14 -E 'name: (Thread-|render-3d|android_main|e.gpui3d|main|gpui)' | cut -c1-200 | head -150
    exit 1
fi
sleep 5
picture start

adb shell input keyevent KEYCODE_HOME
sleep 3
alive "in the background"
adb shell am start -n $package/android.app.NativeActivity
sleep 10
alive "back on screen"
picture resumed

# Along the Swirl slider, on the emulator's 320 x 640 screen.
adb shell input swipe 196 345 280 345 600
sleep 3
alive "after a drag"
picture dragged
# The whole panel, by its title, and past the corner: it must stop at the edge.
adb shell input swipe 200 198 0 639 600
sleep 3
alive "after moving the panel"
picture moved

adb logcat -d -s gpui3d | grep -v "wgpu_hal" | tail -40
cargo run -q -p gpui3d-check -- picture frames/android-start.png
cargo run -q -p gpui3d-check -- picture frames/android-resumed.png
cargo run -q -p gpui3d-check -- picture frames/android-dragged.png
cargo run -q -p gpui3d-check -- diff frames/android-start.png frames/android-resumed.png
for step in "start dragged" "dragged moved"; do
    read -r before after <<< "$step"
    if cargo run -q -p gpui3d-check -- diff "frames/android-$before.png" "frames/android-$after.png"; then
        echo "the finger moved nothing: $step" >&2
        exit 1
    fi
done
