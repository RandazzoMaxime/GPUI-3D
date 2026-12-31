# Android and iOS

The gallery runs on phones and tablets from the same code as on a desktop. No Gradle, no Java,
no Xcode project: a script per system.

## Android

```bash
export ANDROID_HOME=~/Android/Sdk
sdkmanager "platforms;android-35" "build-tools;35.0.0" "ndk;28.2.13676358" "platform-tools"
mobile/android/build.sh --install
```

It builds an APK for ARM64 phones with Android 9 and up, installs it and starts it. For the
emulator on a PC, `ABI=x86_64`. For a store, set `KEYSTORE`, `KEYSTORE_PASS` and `KEY_ALIAS`,
and change the package name in `mobile/android/AndroidManifest.xml`.

Your own app needs an entry point in its `lib.rs`:

```rust
#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
fn android_main(app: gpui::AndroidApp) {
    gpui::set_android_app(app);
    run(); // what your `main` does
}
```

then `mobile/android/build.sh my-app`.

## iOS

On a Mac with Xcode:

```bash
mobile/ios/build.sh --run        # in the booted simulator
```

For a device, `IDENTITY=... PROFILE=... BUNDLE_ID=... mobile/ios/build.sh --device`. Your own
app needs nothing special: its `main` is the entry point.

## What changes on a phone

- **Touch.** One finger is the left mouse button. Two fingers scroll, and a pinch scrolls too,
  so what zooms on a wheel zooms on a pinch.
- **Edges.** Pad your root view with `window.safe_area_insets()`: status bar, notch, home
  indicator. It is zero on a desktop.
- **Background.** Android takes the window back when the app leaves the screen. GPUI drops its
  swapchain and makes a new one on return. Your surface and your GPU resources stay.
- **GPU.** Do not count on texture binding arrays, timestamps or indirect counts. Ask the
  adapter, and keep to 4 bind groups. `GPUI_BASELINE_LIMITS=1` holds a desktop wgpu build to
  the limits every phone meets, so a shader too greedy fails on your desk first.
- **Clipboard and dialogs.** Copy and paste stay inside the app. File dialogs and
  `open_url` do nothing.
- **Text.** See the limits in [TROUBLESHOOTING.md](TROUBLESHOOTING.md#what-is-and-is-not-tested).

A phone draws more pixels than a laptop with a fraction of its power. The meadow has a grass
density slider; the ocean and the volume cost per pixel. Lower those first.
