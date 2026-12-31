//! A GPUI window around a real-time 3D engine.
//!
//! The engine implements [`Renderer`]. It draws on its own thread, into a triple-buffered
//! surface that lives on the UI's own GPU device, and publishes each frame without
//! redrawing the UI. [`run`] opens the window and wires the two together.
//!
//! [`Ui`] picks what draws the UI: wgpu, or one native API with no wgpu in the binary.

mod camera;
mod cube;
#[cfg(feature = "wgpu")]
pub mod gpu;
mod render_thread;
#[cfg(feature = "image")]
pub mod slices;
mod slider;
mod ui;
mod view;
mod viewport;

use gpui::{App, Application, Bounds, TitlebarOptions, WindowBounds, WindowOptions, prelude::*, px, size};

pub use camera::{FAR, FOV_Y, NEAR, OrbitCamera, Scene};
pub use cube::{CUBE_INDICES, CUBE_VERTICES};
/// The GPUI this shell is built on: use it, so your app and the shell share one.
pub use gpui;
pub use gpui::{NativeBackBuffer, NativeDevice, NativeTexture, SURFACE_FORMAT, WgpuSurfaceHandle as Surface};
pub use slider::Slider;
pub use ui::Ui;
pub use viewport::{FpsLabel, Viewport};
#[cfg(feature = "wgpu")]
pub use wgpu;

pub const CLEAR_COLOR: [f64; 4] = [0.96, 0.96, 0.97, 1.0];

/// A 3D engine. Everything runs on the render thread, with the surface's submit guard held.
pub trait Renderer: 'static {
    /// Create the GPU resources, on the device `surface` belongs to.
    fn new(surface: &Surface) -> Self;

    /// Draw one frame into the back buffer and publish it: `present_synced_silent` (wgpu) or
    /// `swap_buffers` (native). `false` when there was nothing to publish.
    fn render(&mut self, surface: &Surface, scene: &Scene) -> bool;

    /// Values to tune live. They reach [`Scene::params`] in this order.
    fn sliders() -> &'static [Slider] {
        &[]
    }

    /// Something to tell the user over the viewport (a shader error), or nothing.
    fn message(&self) -> Option<String> {
        None
    }

    fn camera() -> OrbitCamera {
        OrbitCamera::default()
    }
}

/// An engine by name, for [`run_gallery`].
#[derive(Clone, Copy)]
pub struct Engine {
    pub(crate) name: &'static str,
    pub(crate) sliders: fn() -> &'static [Slider],
    pub(crate) camera: fn() -> OrbitCamera,
    pub(crate) spawn: fn(Surface, render_thread::Shared, f64),
}

impl Engine {
    pub const fn new<R: Renderer>(name: &'static str) -> Self {
        Self { name, sliders: R::sliders, camera: R::camera, spawn: render_thread::spawn::<R> }
    }
}

/// Open the window and start `R` on its own thread. Returns when the app quits.
pub fn run<R: Renderer>(title: &'static str, ui: Ui) {
    run_gallery(title, vec![Engine::new::<R>(title)], ui);
}

/// Like [`run`], with a tab per engine. One engine runs at a time.
pub fn run_gallery(title: &'static str, engines: Vec<Engine>, ui: Ui) {
    let application = Application::with_wgpu_options(ui.options());
    if let Some(reason) = application.gpu_error() {
        panic!("no GPU to draw with: {reason}");
    }
    application.run(move |cx: &mut App| {
        log::info!("application started");
        // Bundled, so text looks the same everywhere.
        let fonts = vec![
            include_bytes!("../../vendor/wgpui/assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf").as_slice().into(),
            include_bytes!("../../vendor/wgpui/assets/fonts/ibm-plex-sans/IBMPlexSans-Bold.ttf").as_slice().into(),
        ];
        cx.text_system().add_fonts(fonts).expect("bundled fonts");
        let (width, height) = window_size();
        let bounds = Bounds::centered(None, size(px(width), px(height)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions { title: Some(title.into()), ..Default::default() }),
            ..Default::default()
        };
        cx.open_window(options, |window, cx| cx.new(|cx| view::Shell::new(title, engines, window, cx)))
            .expect("the window did not open");
        log::info!("window opened");
        cx.on_window_closed(|cx, _| cx.quit()).detach();
        cx.activate(true);
    });
}

/// `GPUI3D_SIZE=960x600`, to compare frames taken on different screens.
fn window_size() -> (f32, f32) {
    let parse = |size: String| {
        let (width, height) = size.split_once('x')?;
        Some((width.parse().ok()?, height.parse().ok()?))
    };
    std::env::var("GPUI3D_SIZE").ok().and_then(parse).unwrap_or((1280., 800.))
}

/// Whether `GPUI_3D_FEATURES` (comma-separated) names `feature`. Known: `glass`, panels
/// that blur the 3D behind them.
pub(crate) fn preview(feature: &str) -> bool {
    std::env::var("GPUI_3D_FEATURES").is_ok_and(|list| list.split(',').any(|name| name.trim() == feature))
}

/// The API the UI and the engine share, for display.
fn api_name(surface: &Surface) -> String {
    #[cfg(feature = "wgpu")]
    return format!("wgpu on {:?}", surface.device().adapter_info().backend);
    #[cfg(not(feature = "wgpu"))]
    match surface.native_device() {
        Some(NativeDevice::Metal { .. }) => "Metal",
        Some(NativeDevice::Vulkan { .. }) => "Vulkan",
        Some(NativeDevice::Dx12 { .. }) => "Direct3D 12",
        Some(NativeDevice::OpenGl { .. }) => "OpenGL",
        None => "unknown API",
    }
    .into()
}
