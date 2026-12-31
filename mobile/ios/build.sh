#!/usr/bin/env bash
# Build an iOS app from a crate with a `main`. No Xcode project; Xcode itself is needed.
#
#   mobile/ios/build.sh                      the demo gallery, for the simulator
#   mobile/ios/build.sh --run                ... then start it in the booted simulator
#   mobile/ios/build.sh --device             for an iPhone or iPad, signed
#   mobile/ios/build.sh my-app               your own crate
#
# --device needs IDENTITY (a name from `security find-identity -v -p codesigning`) and
# PROFILE (a .mobileprovision made for BUNDLE_ID). Install with
# `xcrun devicectl device install app --device <id> <path>`.
set -euo pipefail
cd "$(dirname "$0")/../.."

run=no
sdk=iphonesimulator
crate=demo-gallery
for argument in "$@"; do
    case $argument in
        --run) run=yes ;;
        --device) sdk=iphoneos ;;
        *) crate=$argument ;;
    esac
done
bundle_id=${BUNDLE_ID:-com.example.gpui3d}

if [ $sdk = iphoneos ]; then
    target=aarch64-apple-ios
elif [ "$(uname -m)" = arm64 ]; then
    target=aarch64-apple-ios-sim
else
    target=x86_64-apple-ios
fi

rustup target add $target >/dev/null
export IPHONEOS_DEPLOYMENT_TARGET=15.0
cargo build -p "$crate" --release --target $target

app=${CARGO_TARGET_DIR:-target}/ios/$crate-$sdk.app
rm -rf "$app" && mkdir -p "$app"
cp "${CARGO_TARGET_DIR:-target}/$target/release/$crate" "$app/app"
cp mobile/ios/Info.plist "$app/Info.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $bundle_id" "$app/Info.plist"

if [ $sdk = iphoneos ]; then
    : "${IDENTITY:?set IDENTITY to your signing identity}" "${PROFILE:?set PROFILE to your .mobileprovision}"
    cp "$PROFILE" "$app/embedded.mobileprovision"
    entitlements=$(mktemp)
    security cms -D -i "$PROFILE" | plutil -extract Entitlements xml1 -o "$entitlements" -
    codesign --force --sign "$IDENTITY" --entitlements "$entitlements" "$app"
    rm -f "$entitlements"
else
    codesign --force --sign - "$app"
fi
echo "$app"

if [ $run = yes ]; then
    xcrun simctl install booted "$app"
    xcrun simctl launch booted "$bundle_id"
fi
