//! Every demo behind tabs, and the app the phone builds ship.

use gpui3d_shell::{Engine, Ui, run_gallery};

pub fn run() {
    let engines = vec![
        Engine::new::<demo_meadow::Meadow>("Meadow"),
        Engine::new::<demo_ocean::Ocean>("Ocean"),
        Engine::new::<demo_galaxy::Galaxy>("Galaxy"),
        Engine::new::<demo_volume::Volume>("Volume"),
        Engine::new::<demo_postfx::PostFx>("Effects"),
        Engine::new::<demo_playground::Playground>("Shader"),
    ];
    run_gallery("GPUI-3D", engines, Ui::wgpu_from_env());
}

/// Android's `main`: the system loads the library and calls this on a thread of its own.
#[cfg(target_os = "android")]
// SAFETY: the one symbol of this name in the library; android-activity looks it up.
#[unsafe(no_mangle)]
fn android_main(app: gpui::AndroidApp) {
    android_logger::init_once(
        android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("gpui3d"),
    );
    // A panic prints to stderr, which Android throws away.
    std::panic::set_hook(Box::new(|panic| log::error!("{panic}")));
    environment_from_property();
    gpui::set_android_app(app);
    run();
}

/// An app has no command line: `adb shell setprop debug.gpui3d.env "GPUI3D_ENGINE=Ocean"`
/// sets environment variables (separated by spaces) for the next start.
#[cfg(target_os = "android")]
fn environment_from_property() {
    let Ok(output) = std::process::Command::new("getprop").arg("debug.gpui3d.env").output() else { return };
    for (name, value) in
        String::from_utf8_lossy(&output.stdout).split_whitespace().filter_map(|pair| pair.split_once('='))
    {
        log::info!("{name}={value}");
        // SAFETY: first thing in `android_main`, before any thread of ours exists.
        unsafe { std::env::set_var(name, value) };
    }
}
