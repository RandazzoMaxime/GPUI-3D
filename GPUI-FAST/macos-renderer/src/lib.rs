//! The part of `gpui_platform_apple::metal_renderer` that `gpui_platform_macos` calls, drawn
//! by `gpui_renderer_wgpu` on its Metal backend. No composition overlays: popups stay inside
//! their window.

#![cfg(target_os = "macos")]

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use anyhow::{Context as _, Result};
use gpui::{DevicePixels, PlatformAtlas, Scene, Size, size};
use gpui_renderer_wgpu::{GpuContext, WgpuRenderer, WgpuSurfaceConfig};
use objc2::rc::Retained;
use objc2_quartz_core::CAMetalLayer;
use raw_window_handle::{
    AppKitWindowHandle, DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle,
};

pub type Context = GpuContext;

#[derive(Clone, Copy, Debug)]
struct View(NonNull<c_void>);

// SAFETY: the pointer is only handed to wgpu, on the main thread that owns the view.
unsafe impl Send for View {}
// SAFETY: same.
unsafe impl Sync for View {}

impl HasWindowHandle for View {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        // SAFETY: the platform drops a window's renderer before the view is gone.
        Ok(unsafe { WindowHandle::borrow_raw(AppKitWindowHandle::new(self.0).into()) })
    }
}

impl HasDisplayHandle for View {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Ok(DisplayHandle::appkit())
    }
}

/// AppKit asks the view for its layer at `setWantsLayer`, before the wgpu surface can be
/// made: the layer comes first, and wgpu reuses it at [`Renderer::attach`].
pub struct Renderer {
    layer: Retained<CAMetalLayer>,
    context: GpuContext,
    wgpu: Option<WgpuRenderer>,
    transparent: bool,
    missed_present: bool,
}

pub fn new_renderer(context: Context, transparent: bool, _use_display_p3: bool) -> Result<Renderer> {
    let layer = CAMetalLayer::new();
    layer.setOpaque(!transparent);
    Ok(Renderer { layer, context, wgpu: None, transparent, missed_present: false })
}

pub fn new_overlay_renderer(_context: Context, _base: &Renderer) -> Result<Renderer> {
    anyhow::bail!("window composition needs the Metal renderer")
}

impl Renderer {
    pub fn attach(&mut self, native_view: *mut c_void, drawable: Size<DevicePixels>) -> Result<()> {
        let view = View(NonNull::new(native_view).context("null NSView")?);
        let config = WgpuSurfaceConfig {
            size: size(DevicePixels(drawable.width.0.max(1)), DevicePixels(drawable.height.0.max(1))),
            transparent: self.transparent,
            preferred_present_mode: None,
        };
        self.wgpu = Some(WgpuRenderer::new(self.context.clone(), &view, config, None)?);
        Ok(())
    }

    pub fn layer(&self) -> Option<&CAMetalLayer> {
        Some(&self.layer)
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        Retained::as_ptr(&self.layer).cast_mut()
    }

    pub fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.wgpu.as_ref().expect("renderer used before attach").sprite_atlas().clone()
    }

    pub fn presents_with_transaction(&self) -> bool {
        false
    }

    pub fn set_presents_with_transaction(&mut self, _: bool) {}

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if let Some(wgpu) = self.wgpu.as_mut() {
            wgpu.update_drawable_size(size);
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        self.transparent = transparent;
        self.layer.setOpaque(!transparent);
        if let Some(wgpu) = self.wgpu.as_mut() {
            wgpu.update_transparency(transparent);
        }
    }

    // ponytail: no device-loss recovery; `WgpuRenderer::recover` is the upgrade.
    pub fn draw(&mut self, scene: &Scene) {
        if let Some(wgpu) = self.wgpu.as_mut() {
            self.missed_present = !wgpu.draw(scene);
        }
    }

    pub fn fast_missed_present(&self) -> bool {
        self.missed_present
    }

    pub fn destroy(&self) {}
}
