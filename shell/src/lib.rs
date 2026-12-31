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
mod slider;
#[cfg(feature = "image")]
pub mod slices;
mod ui;
mod view;

use std::sync::{Arc, Mutex};

use gpui::{App, Application, Bounds, TitlebarOptions, WindowBounds, WindowOptions, prelude::*, px, size};

pub use camera::{FAR, FOV_Y, NEAR, OrbitCamera, Scene};
pub use cube::{CUBE_INDICES, CUBE_VERTICES};
pub use gpui::{NativeBackBuffer, NativeDevice, NativeTexture, SURFACE_FORMAT, WgpuSurfaceHandle as Surface};
pub use slider::Slider;
pub use ui::Ui;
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

/// Open the window and start `R` on its own thread. Returns when the app quits.
pub fn run<R: Renderer>(title: &'static str, ui: Ui) {
    Application::with_wgpu_options(ui.options()).run(move |cx: &mut App| {
        // Bundled, so text looks the same everywhere.
        let fonts = vec![
            include_bytes!("../../vendor/wgpui/assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf").as_slice().into(),
            include_bytes!("../../vendor/wgpui/assets/fonts/ibm-plex-sans/IBMPlexSans-Bold.ttf").as_slice().into(),
        ];
        cx.text_system().add_fonts(fonts).expect("bundled fonts");
        open_window::<R>(title, cx);
        cx.on_window_closed(|cx, _| cx.quit()).detach();
        cx.activate(true);
    });
}

fn open_window<R: Renderer>(title: &'static str, cx: &mut App) {
    let bounds = Bounds::centered(None, size(px(1280.), px(800.)), cx);
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        titlebar: Some(TitlebarOptions { title: Some(title.into()), ..Default::default() }),
        ..Default::default()
    };
    cx.open_window(options, |window, cx| {
        let scale = window.scale_factor();
        let viewport = window.viewport_size();
        let pixels = |length: gpui::Pixels| ((f32::from(length) * scale) as u32).max(1);
        let surface = window
            .create_wgpu_surface(pixels(viewport.width), pixels(viewport.height), SURFACE_FORMAT)
            .expect("no 3D surface on this platform");
        let hz = (window.display(cx).and_then(|display| display.refresh_rate_millihertz()))
            .map_or(60.0, |millihertz| f64::from(millihertz) / 1000.0);
        let shared = render_thread::Shared {
            camera: Arc::new(Mutex::new(R::camera())),
            params: Arc::new(Mutex::new(R::sliders().iter().map(|slider| slider.default).collect())),
            frames: Arc::default(),
            message: Arc::default(),
        };
        render_thread::spawn::<R>(surface.clone(), shared.clone(), hz);
        let fps = cx.new(|cx| view::FpsLabel::new(&shared, cx));
        let sliders = (!R::sliders().is_empty())
            .then(|| cx.new(|_| slider::SliderPanel::new(R::sliders(), shared.params.clone())));
        let message = cx.new(|cx| view::MessageLabel::new(&shared, cx));
        cx.new(|_| view::Shell { title, message, surface, shared, drag_from: Arc::default(), fps, sliders })
    })
    .expect("the window did not open");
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
