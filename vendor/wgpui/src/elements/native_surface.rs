//! GPUI-3D: native handles for an engine that draws into a [`WgpuSurfaceHandle`] with
//! Vulkan, Direct3D 12, OpenGL or Metal itself, on the UI's device and with no copy.
//!
//! They exist in native builds only. Under wgpu every handle is `None`: wgpu tracks the
//! state of its resources and cannot see what is done behind its back.

use super::WgpuSurfaceHandle;

/// The format of a 3D surface: 8-bit sRGB, so an engine writes linear colours.
pub const SURFACE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

#[cfg(not(feature = "wgpu"))]
pub use wgpu::{NativeDevice, NativeTexture};

/// Raw handles of the UI's device. See the `gpui3d-native-gpu` crate for each contract.
#[cfg(feature = "wgpu")]
#[allow(missing_docs)]
#[derive(Clone, Copy, Debug)]
pub enum NativeDevice {
    Metal { device: *mut std::ffi::c_void, queue: *mut std::ffi::c_void },
    Vulkan { instance: u64, physical_device: u64, device: u64, queue: u64, queue_family_index: u32 },
    Dx12 { device: *mut std::ffi::c_void, queue: *mut std::ffi::c_void },
    OpenGl { context: *mut std::ffi::c_void, pixel_format: i32 },
}

/// A surface texture as its API sees it. See the `gpui3d-native-gpu` crate.
#[cfg(feature = "wgpu")]
#[allow(missing_docs)]
#[derive(Clone, Copy, Debug)]
pub enum NativeTexture {
    Metal(*mut std::ffi::c_void),
    Vulkan { image: u64, view: u64 },
    Dx12(*mut std::ffi::c_void),
    OpenGl(u32),
}

/// The back buffer to draw into. Keep it until the GPU is done with the frame: it retains
/// the texture, which the compositor does not know your commands use.
pub struct NativeBackBuffer {
    /// The texture to draw into.
    pub texture: NativeTexture,
    /// Its size in pixels.
    pub size: (u32, u32),
    _retained: wgpu::TextureView,
}

// SAFETY: the raw texture is opaque and retained by `_retained`, itself `Send`.
unsafe impl Send for NativeBackBuffer {}

impl WgpuSurfaceHandle {
    /// The device and queue the UI draws with. `None` under wgpu.
    pub fn native_device(&self) -> Option<NativeDevice> {
        #[cfg(not(feature = "wgpu"))]
        return self.device().native_device();
        #[cfg(feature = "wgpu")]
        None
    }

    /// The back buffer's native texture: draw into it, then publish with
    /// [`swap_buffers`](Self::swap_buffers) and [`request_frame`](Self::request_frame).
    pub fn native_back_buffer(&self) -> Option<NativeBackBuffer> {
        let (view, size) = self.back_view_with_size()?;
        #[cfg(not(feature = "wgpu"))]
        let texture = view.texture().native(&view)?;
        #[cfg(feature = "wgpu")]
        let texture = None?;
        Some(NativeBackBuffer { texture, size, _retained: view })
    }

    /// Hold it around every `vkQueueSubmit` (a `VkQueue` is not thread-safe), and while
    /// creating an OpenGL context that shares with the UI's. Not needed elsewhere.
    pub fn native_queue_lock(&self) -> impl Drop + '_ {
        #[cfg(not(feature = "wgpu"))]
        return self.device().native_queue_lock();
        #[cfg(feature = "wgpu")]
        self.submit_guard()
    }
}

/// Clear new surface buffers, so nothing uninitialized is ever sampled and a native engine
/// finds them in the state its contract promises. wgpu does both by itself.
pub(crate) fn init_surface_textures(_device: &wgpu::Device, _textures: [&wgpu::Texture; 3]) {
    #[cfg(not(feature = "wgpu"))]
    _device.init_surface_textures(_textures);
}

/// GPUI-3D: the argument of `device().poll` that waits for the GPU, whichever crate is
/// behind the name `wgpu`.
pub fn wait_for_gpu() -> wgpu::PollType {
    wgpu::PollType::Wait { submission_index: None, timeout: None }
}
