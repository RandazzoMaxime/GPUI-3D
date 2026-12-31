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
adb shell am start -W -n $package/android.app.NativeActivity
sleep 25
alive "at start"
picture start

adb shell input keyevent KEYCODE_HOME
sleep 3
alive "in the background"
adb shell am start -W -n $package/android.app.NativeActivity
sleep 10
alive "back on screen"
picture resumed

adb shell input swipe 300 900 700 1000 600
sleep 3
alive "after a drag"
picture dragged

adb logcat -d -s gpui3d | tail -20
cargo run -q -p gpui3d-check -- picture frames/android-start.png
cargo run -q -p gpui3d-check -- picture frames/android-resumed.png
