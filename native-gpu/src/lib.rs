//! A wgpu-shaped front over native Vulkan, Direct3D 12, OpenGL and Metal.
//!
//! GPUI's renderer is written against the `wgpu` crate. A native build links this crate
//! under that name instead (`extern crate gpui3d_native_gpu as wgpu`), so the renderer runs
//! unmodified and there is no wgpu in the binary. It covers what that renderer uses and
//! nothing more: one colour target, read-only storage buffers, one linear sampler, no
//! vertex buffers, no compute. To draw your own 3D, take the native handles from
//! [`Device::native_device`] and [`Texture::native`].

#[cfg(any(
    feature = "vulkan",
    all(feature = "dx12", windows),
    all(feature = "opengl", windows),
    all(feature = "metal", target_os = "macos")
))]
mod api;
mod hal;
mod shader;

#[cfg(all(feature = "dx12", windows))]
mod d3d12;
#[cfg(all(feature = "opengl", windows))]
mod gl;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(feature = "vulkan")]
mod vulkan;

#[cfg(any(
    feature = "vulkan",
    all(feature = "dx12", windows),
    all(feature = "opengl", windows),
    all(feature = "metal", target_os = "macos")
))]
pub use api::*;
#[cfg(any(
    feature = "vulkan",
    all(feature = "dx12", windows),
    all(feature = "opengl", windows),
    all(feature = "metal", target_os = "macos")
))]
pub mod util;

/// Ce que le pilote dit de lui-même.
#[derive(Clone, Debug, Default)]
pub(crate) struct GpuSpecs {
    pub(crate) is_software_emulated: bool,
    pub(crate) device_name: String,
    pub(crate) driver_name: String,
    pub(crate) driver_info: String,
}

/// Politique de présentation d'une swapchain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PresentPolicy {
    Fifo,
    Mailbox,
    Immediate,
}

/// Raw handles of the device the UI draws with. Valid as long as the application lives.
#[derive(Clone, Copy, Debug)]
pub enum NativeDevice {
    /// The compositor's `id<MTLDevice>` and `id<MTLCommandQueue>`. Same queue, so
    /// submission order is execution order.
    Metal {
        device: *mut std::ffi::c_void,
        queue: *mut std::ffi::c_void,
    },
    /// Raw handles (`vk::Handle::as_raw`). Every submission on `queue` happens under
    /// [`Device::native_queue_lock`].
    Vulkan {
        instance: u64,
        physical_device: u64,
        device: u64,
        queue: u64,
        queue_family_index: u32,
    },
    /// Borrowed `ID3D12Device*` and the compositor's `ID3D12CommandQueue*`.
    Dx12 {
        device: *mut std::ffi::c_void,
        queue: *mut std::ffi::c_void,
    },
    /// The UI's `HGLRC`. Create a context sharing with it, under
    /// [`Device::native_queue_lock`], on a window with `pixel_format`.
    OpenGl {
        context: *mut std::ffi::c_void,
        pixel_format: i32,
    },
}

// SAFETY: poignées opaques. MTLDevice, MTLCommandQueue, ID3D12Device et ID3D12CommandQueue
// sont thread-safe ; VkQueue et HGLRC sont protégés par `native_queue_lock`.
unsafe impl Send for NativeDevice {}
unsafe impl Sync for NativeDevice {}

/// A texture as its API sees it.
///
/// Between two frames a surface texture is ready to be sampled, and must be given back so:
/// `SHADER_READ_ONLY_OPTIMAL` on Vulkan, `PIXEL_SHADER_RESOURCE |
/// NON_PIXEL_SHADER_RESOURCE` on Direct3D 12. On OpenGL, call `glFinish` before publishing.
#[derive(Clone, Copy, Debug)]
pub enum NativeTexture {
    /// `id<MTLTexture>`.
    Metal(*mut std::ffi::c_void),
    /// `VkImage` and `VkImageView`.
    Vulkan { image: u64, view: u64 },
    /// Borrowed `ID3D12Resource*`.
    Dx12(*mut std::ffi::c_void),
    /// A `GL_TEXTURE_2D` name, row 0 at the top.
    OpenGl(u32),
}

// SAFETY: poignées opaques, voir `NativeDevice`.
unsafe impl Send for NativeTexture {}
