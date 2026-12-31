#!/usr/bin/env bash
# Build an APK from a crate that exports `android_main`. No Gradle, no Java.
#
#   mobile/android/build.sh                       the demo gallery, for ARM64 phones
#   mobile/android/build.sh --install             ... then install and start it (adb)
#   ABI=x86_64 mobile/android/build.sh            for the emulator on a PC
#   mobile/android/build.sh my-app                your own crate
#
# Needs ANDROID_HOME with a platform, build-tools and an NDK (sdkmanager "platforms;android-35"
# "build-tools;35.0.0" "ndk;28.2.13676358"), and a JDK for apksigner.
# To sign for a store: KEYSTORE, KEYSTORE_PASS and KEY_ALIAS. Otherwise a debug key is made.
set -euo pipefail
cd "$(dirname "$0")/../.."

install=no
crate=demo-gallery
for argument in "$@"; do
    case $argument in
        --install) install=yes ;;
        *) crate=$argument ;;
    esac
done

: "${ANDROID_HOME:?set ANDROID_HOME to your Android SDK}"
abi=${ABI:-arm64-v8a}
min_sdk=28
case $abi in
    arm64-v8a) target=aarch64-linux-android ;;
    x86_64) target=x86_64-linux-android ;;
    *) echo "unknown ABI $abi (arm64-v8a or x86_64)" >&2; exit 1 ;;
esac

newest() { ls -d "$1"/*/ 2>/dev/null | sort -V | tail -1 | sed 's:/$::'; }
ndk=${ANDROID_NDK_HOME:-$(newest "$ANDROID_HOME/ndk")}
tools=$(newest "$ANDROID_HOME/build-tools")
platform=$(newest "$ANDROID_HOME/platforms")
[ -d "$ndk" ] && [ -d "$tools" ] && [ -d "$platform" ] || { echo "missing NDK, build-tools or platform in $ANDROID_HOME" >&2; exit 1; }
compilers=$(newest "$ndk/toolchains/llvm/prebuilt")/bin

underscored=${target//-/_}
export "CC_$underscored=$compilers/$target$min_sdk-clang"
export "CXX_$underscored=$compilers/$target$min_sdk-clang++"
export "AR_$underscored=$compilers/llvm-ar"
export "CARGO_TARGET_$(echo "$underscored" | tr '[:lower:]' '[:upper:]')_LINKER=$compilers/$target$min_sdk-clang"

rustup target add "$target" >/dev/null
# 16 KB pages: Android 15 and up refuse smaller ones on some phones.
cargo rustc -p "$crate" --lib --crate-type cdylib --release --target "$target" -- -C link-arg=-Wl,-z,max-page-size=16384

out=${CARGO_TARGET_DIR:-target}/android
rm -rf "$out/stage" && mkdir -p "$out/stage/lib/$abi"
# KEEP_SYMBOLS=1: names in the stack of a crash.
"$compilers/llvm-strip" ${KEEP_SYMBOLS:+--strip-debug} -o "$out/stage/lib/$abi/libapp.so" \
    "${CARGO_TARGET_DIR:-target}/$target/release/lib${crate//-/_}.so"

apk=$out/$crate-$abi.apk
unaligned=$(cd "$out" && pwd)/unaligned.apk
"$tools/aapt2" link -o "$unaligned" --manifest mobile/android/AndroidManifest.xml -I "$platform/android.jar" \
    --min-sdk-version $min_sdk --target-sdk-version 35 --version-code 1 --version-name 0.2.0
(cd "$out/stage" && zip -q -0 -r "$unaligned" lib)
"$tools/zipalign" -f -P 16 4 "$unaligned" "$apk"

if [ -z "${KEYSTORE:-}" ]; then
    KEYSTORE=$out/debug.keystore KEYSTORE_PASS=android KEY_ALIAS=debug
    [ -f "$KEYSTORE" ] || keytool -genkeypair -keystore "$KEYSTORE" -storepass android -keypass android \
        -alias debug -keyalg RSA -validity 10000 -dname CN=debug 2>/dev/null
fi
"$tools/apksigner" sign --ks "$KEYSTORE" --ks-pass "pass:$KEYSTORE_PASS" --ks-key-alias "$KEY_ALIAS" "$apk"
rm -f "$unaligned"
echo "$apk ($(du -h "$apk" | cut -f1))"

if [ $install = yes ]; then
    adb="$ANDROID_HOME/platform-tools/adb"
    "$adb" install -r "$apk"
    "$adb" shell am start -n com.example.gpui3d/android.app.NativeActivity
fi
