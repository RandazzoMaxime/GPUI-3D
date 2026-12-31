pub mod atlas;
pub(crate) mod compositor;
pub(crate) mod compositor_thread;
pub mod dispatcher;
pub mod keyboard;
#[cfg(target_os = "macos")]
mod macos_open_urls;
#[cfg(gpui_mobile)]
pub mod mobile;
pub mod platform;
pub mod render_context;
pub mod renderer;
pub mod resize_detector;
#[cfg(not(target_family = "wasm"))]
mod single_instance;
pub mod slab;
pub mod slab_gpu;
pub(crate) mod surface_health;
pub mod surface_registry;
pub mod text_system;
#[cfg(any(gpui_mobile, test))]
pub(crate) mod touch;
#[cfg(not(target_family = "wasm"))]
mod thread_pool;
pub mod window;
#[cfg(target_os = "windows")]
pub(crate) mod windows_touchpad;

/// Re-export so the `PlatformWindow::with_winit_window` trait method can name this type
/// without pulling winit into every file that uses `platform.rs`.
pub use winit::window::Window as WinitWindow;
