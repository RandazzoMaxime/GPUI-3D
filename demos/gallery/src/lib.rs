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
    gpui::set_android_app(app);
    run();
}
