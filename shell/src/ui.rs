//! What draws the UI, and so which device the engine shares.

use gpui::WgpuOptions;
#[cfg(feature = "wgpu")]
use wgpu::Backends;

/// The UI's renderer. Each variant exists with the Cargo feature of the same name.
///
/// A native variant puts no wgpu in the binary. Cargo merges features though: when
/// something else in the same build turns `wgpu` on (`cargo build --workspace`), the UI
/// goes through wgpu on that API and native engines find no device. Build one at a time.
pub enum Ui {
    /// wgpu, limited to these backends.
    #[cfg(feature = "wgpu")]
    Wgpu(Backends),
    #[cfg(feature = "vulkan")]
    Vulkan,
    #[cfg(all(feature = "dx12", windows))]
    Dx12,
    #[cfg(all(feature = "opengl", windows))]
    OpenGl,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal,
}

impl Ui {
    /// Every wgpu backend, or the ones `WGPU_BACKEND=vulkan|metal|dx12|gl` names.
    #[cfg(feature = "wgpu")]
    pub fn wgpu_from_env() -> Self {
        Self::Wgpu(Backends::from_env().filter(|b| !b.is_empty()).unwrap_or(Backends::all()))
    }

    /// For `Application::with_wgpu_options`, when you open the window yourself.
    #[cfg(feature = "wgpu")]
    pub fn options(self) -> WgpuOptions {
        let backends = match self {
            Self::Wgpu(backends) => backends,
            #[cfg(feature = "vulkan")]
            Self::Vulkan => Backends::VULKAN,
            #[cfg(all(feature = "dx12", windows))]
            Self::Dx12 => Backends::DX12,
            #[cfg(all(feature = "opengl", windows))]
            Self::OpenGl => Backends::GL,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal => Backends::METAL,
        };
        // Where OpenGL ES is also there, as on Android, it is the fallback.
        WgpuOptions { backends, preferred_backends: Backends::PRIMARY, ..Default::default() }
    }

    #[cfg(not(feature = "wgpu"))]
    pub fn options(self) -> WgpuOptions {
        WgpuOptions::default()
    }
}
