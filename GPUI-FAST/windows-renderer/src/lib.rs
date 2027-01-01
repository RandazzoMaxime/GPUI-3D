//! The part of `gpui_renderer_d3d11` that `gpui_platform_windows` calls, drawn by
//! `gpui_renderer_wgpu`. No DirectComposition: popups stay inside their window and
//! native composition surfaces are refused.

#![cfg(windows)]

use std::num::NonZeroIsize;
use std::sync::Arc;

use anyhow::{Context as _, Result};
use gpui::{DevicePixels, GpuSpecs, PlatformAtlas, Scene, Size, WindowBackgroundAppearance, size};
use gpui_renderer_wgpu::{GpuContext, WgpuRenderer, WgpuSurfaceConfig, wgpu};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawWindowHandle, Win32WindowHandle, WindowHandle,
};
use windows::Win32::Foundation::{HMODULE, HWND, RECT};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice, ID3D11Device,
};
use windows::Win32::UI::WindowsAndMessaging::{GWLP_HINSTANCE, GetClientRect, GetWindowLongPtrW};

/// wgpu computes its own text gamma, so the platform's preferences are not used.
pub struct FontRenderingParams {
    pub gamma_ratios: [f32; 4],
    pub grayscale_enhanced_contrast: f32,
    pub subpixel_enhanced_contrast: f32,
    pub is_bgr: bool,
}

#[derive(Clone, Copy, Debug)]
struct Hwnd(NonZeroIsize);

impl HasWindowHandle for Hwnd {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let mut handle = Win32WindowHandle::new(self.0);
        // wgpu's Vulkan backend refuses a window without its module.
        // SAFETY: reads a property of a live window.
        handle.hinstance = NonZeroIsize::new(unsafe { GetWindowLongPtrW(HWND(self.0.get() as _), GWLP_HINSTANCE) });
        let raw = RawWindowHandle::Win32(handle);
        // SAFETY: the platform drops a window's renderer before the window is gone.
        Ok(unsafe { WindowHandle::borrow_raw(raw) })
    }
}

impl HasDisplayHandle for Hwnd {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Ok(DisplayHandle::windows())
    }
}

#[derive(Clone)]
pub struct D3D11Session {
    context: GpuContext,
    /// Only the frame scheduler uses it, to be woken when the GPU is removed.
    device: ID3D11Device,
}

impl D3D11Session {
    pub fn new(_disable_direct_composition: bool) -> Result<Self> {
        let mut device = None;
        // SAFETY: plain device creation; `device` outlives the call.
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                None,
            )
        }
        .context("creating the Direct3D 11 device")?;
        Ok(Self { context: GpuContext::default(), device: device.context("no Direct3D 11 device")? })
    }

    pub fn uses_direct_composition(&self) -> bool {
        false
    }

    pub fn create_renderer(&self, hwnd: HWND, _font_params: FontRenderingParams) -> Result<D3D11Renderer> {
        let window = Hwnd(NonZeroIsize::new(hwnd.0 as isize).context("null window")?);
        let mut rect = RECT::default();
        // SAFETY: `rect` is written by the call and lives past it.
        unsafe { GetClientRect(hwnd, &mut rect) }?;
        let config = WgpuSurfaceConfig {
            size: size(DevicePixels((rect.right - rect.left).max(1)), DevicePixels((rect.bottom - rect.top).max(1))),
            transparent: false,
            // Fifo would block the UI thread in `present`; frames are already paced by vsync.
            preferred_present_mode: Some(wgpu::PresentMode::Mailbox),
        };
        Ok(D3D11Renderer(WgpuRenderer::new(self.context.clone(), &window, config, None)?))
    }

    pub fn same_session(&self, other: &Self) -> bool {
        std::rc::Rc::ptr_eq(&self.context, &other.context)
    }

    // ponytail: no device-loss recovery; a lost GPU is logged and the window stops drawing.
    // `WgpuRenderer::recover` plus a forced redraw is the upgrade.
    pub fn device_monitor(
        &self,
        _on_recovered: impl Fn(&Self) + Send + 'static,
    ) -> impl FnMut() -> Result<()> + Send + 'static {
        || Ok(())
    }
}

pub struct D3D11Renderer(WgpuRenderer);

impl D3D11Renderer {
    pub fn resize(&mut self, size: Size<DevicePixels>) {
        self.0.update_drawable_size(size);
    }

    pub fn mark_drawable(&mut self) {}

    pub fn draw(&mut self, scene: &Scene, background: WindowBackgroundAppearance) -> Result<()> {
        anyhow::ensure!(!self.0.device_lost(), "GPU device lost");
        self.0.update_transparency(background != WindowBackgroundAppearance::Opaque);
        self.0.draw(scene);
        Ok(())
    }

    pub fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.0.sprite_atlas().clone()
    }

    pub fn gpu_specs(&self) -> Result<GpuSpecs> {
        self.0.gpu_specs().context("GPU released")
    }
}

pub mod fast {
    use super::*;

    pub fn device(session: &D3D11Session) -> ID3D11Device {
        session.device.clone()
    }

    pub fn release_tiles(_renderer: &mut D3D11Renderer) {}

    pub fn composes(_renderer: &D3D11Renderer) -> bool {
        false
    }

    pub fn set_swap_chain_background(_renderer: &D3D11Renderer, _color: gpui::Rgba) {}

    pub fn set_idle_flush_hook(
        _session: &D3D11Session,
        _post: impl Fn(Box<dyn FnOnce() -> bool + Send>) + Send + Sync + 'static,
    ) {
    }

    pub fn release_dynamic_texture_device() {}

    pub mod composition {
        use std::rc::Rc;

        use anyhow::{Result, bail};
        use gpui::{ComposedScene, PlatformCompositionSurface, PlatformSurfaceAttachment, WindowBackgroundAppearance};

        use crate::D3D11Renderer;

        const UNSUPPORTED: &str = "window composition needs the d3d11 renderer";

        pub fn draw_composed(_: &mut D3D11Renderer, _: ComposedScene<'_>, _: WindowBackgroundAppearance) {
            log::error!("{UNSUPPORTED}");
        }

        pub fn enable_window_composition(_: &D3D11Renderer) -> Result<()> {
            bail!(UNSUPPORTED)
        }

        pub fn create_native_surface(_: &mut D3D11Renderer) -> Result<Rc<dyn PlatformSurfaceAttachment>> {
            bail!(UNSUPPORTED)
        }

        pub fn set_composition_order(_: &mut D3D11Renderer, _: &[PlatformCompositionSurface]) -> Result<()> {
            bail!(UNSUPPORTED)
        }
    }

    pub mod device_recovery {
        use crate::{D3D11Renderer, D3D11Session};

        pub fn retry_resize(_: &mut D3D11Renderer) {}

        pub fn release_lost_device(_: &D3D11Session, _: &mut D3D11Renderer) -> anyhow::Result<()> {
            Ok(())
        }

        pub fn recover(_: &D3D11Session, _: &mut D3D11Renderer) -> bool {
            true
        }

        pub fn recovery_failed(error: anyhow::Error) -> ! {
            panic!("Device lost: {error:#}");
        }
    }

    /// Never reached: [`composes`] is false, so there is no popup host.
    pub mod popup_surface {
        use anyhow::{Result, bail};
        use gpui::Scene;
        use windows::Win32::Foundation::HWND;

        use crate::D3D11Renderer;

        pub enum Surface {}

        pub fn draw(
            _: &mut D3D11Renderer,
            _: &mut Option<Surface>,
            _: HWND,
            _: u32,
            _: u32,
            _: &Scene,
        ) -> Result<bool> {
            bail!("popup surfaces need the d3d11 renderer")
        }
    }
}
