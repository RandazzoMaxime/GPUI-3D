//! GPUI-3D: what Android and iOS need that desktops do not.

#[cfg(target_os = "android")]
use std::sync::OnceLock;

#[cfg(target_os = "android")]
pub use winit::platform::android::activity::AndroidApp;

#[cfg(target_os = "android")]
static ANDROID_APP: OnceLock<AndroidApp> = OnceLock::new();

/// Hand over what `android_main` received. Call it before creating an `Application`.
#[cfg(target_os = "android")]
pub fn set_android_app(app: AndroidApp) {
    if ANDROID_APP.set(app).is_err() {
        log::warn!("the Android app was already set");
    }
}

#[cfg(target_os = "android")]
pub(crate) fn with_android_app<T: 'static>(
    builder: &mut winit::event_loop::EventLoopBuilder<T>,
) -> anyhow::Result<()> {
    use anyhow::Context as _;
    use winit::platform::android::EventLoopBuilderExtAndroid as _;
    let app = ANDROID_APP.get().context("call gpui::set_android_app first, from android_main")?;
    builder.with_android_app(app.clone());
    Ok(())
}

/// How much of each edge of `window` the system covers (status bar, notch, home indicator),
/// in physical pixels: top, right, bottom, left.
#[cfg(target_os = "android")]
pub(crate) fn covered_edges(window: &winit::window::Window) -> [f32; 4] {
    let Some(rect) = ANDROID_APP.get().map(AndroidApp::content_rect) else { return [0.0; 4] };
    let size = window.inner_size();
    // Not laid out yet.
    if rect.right <= rect.left || rect.bottom <= rect.top {
        return [0.0; 4];
    }
    [rect.top, size.width as i32 - rect.right, size.height as i32 - rect.bottom, rect.left].map(|edge| edge.max(0) as f32)
}

/// See the Android version.
#[cfg(target_os = "ios")]
pub(crate) fn covered_edges(window: &winit::window::Window) -> [f32; 4] {
    // winit's inner area is the safe area, its outer area the whole screen.
    let (Ok(inner), Ok(outer)) = (window.inner_position(), window.outer_position()) else { return [0.0; 4] };
    let (safe, whole) = (window.inner_size(), window.outer_size());
    let (top, left) = (inner.y - outer.y, inner.x - outer.x);
    let right = whole.width as i32 - safe.width as i32 - left;
    let bottom = whole.height as i32 - safe.height as i32 - top;
    [top, right, bottom, left].map(|edge| edge.max(0) as f32)
}

/// wgpu tries an indirect command buffer when it opens a Metal device, ready for a failure.
/// The simulator aborts the process on that call instead of failing it, so there it is made
/// to return nothing. Devices are not concerned.
#[cfg(all(target_os = "ios", target_abi = "sim"))]
pub(crate) fn let_the_simulator_open_a_device() {
    use objc2::runtime::{AnyClass, AnyObject, Imp, Sel};
    use std::ffi::c_void;

    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut AnyObject;
    }
    unsafe extern "C-unwind" fn nothing(_: *mut AnyObject, _: Sel, _: *mut c_void, _: usize, _: usize) -> *mut AnyObject {
        std::ptr::null_mut()
    }
    type NewIcb = unsafe extern "C-unwind" fn(*mut AnyObject, Sel, *mut c_void, usize, usize) -> *mut AnyObject;

    // SAFETY: the replacement has the signature of the method, whose result may be nil. The
    // device only loads the class and lives as long as the process.
    unsafe {
        MTLCreateSystemDefaultDevice();
        let method = AnyClass::get(c"MTLSimDevice")
            .and_then(|class| class.instance_method(objc2::sel!(newIndirectCommandBufferWithDescriptor:maxCommandCount:options:)));
        if let Some(method) = method {
            method.set_implementation(std::mem::transmute::<NewIcb, Imp>(nothing));
        }
    }
}

/// The part of `font_kit::properties` the text system matches fonts with. The crate itself
/// needs fontconfig, which phones do not have.
pub(crate) mod font_kit {
    pub(crate) mod properties {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub(crate) enum Style {
            #[default]
            Normal,
            Italic,
            Oblique,
        }

        #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
        pub(crate) struct Weight(pub(crate) f32);

        #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
        pub(crate) struct Stretch(pub(crate) f32);

        impl Stretch {
            pub(crate) const ULTRA_CONDENSED: Self = Self(0.5);
            pub(crate) const EXTRA_CONDENSED: Self = Self(0.625);
            pub(crate) const CONDENSED: Self = Self(0.75);
            pub(crate) const SEMI_CONDENSED: Self = Self(0.875);
            pub(crate) const NORMAL: Self = Self(1.0);
            pub(crate) const SEMI_EXPANDED: Self = Self(1.125);
            pub(crate) const EXPANDED: Self = Self(1.25);
            pub(crate) const EXTRA_EXPANDED: Self = Self(1.5);
            pub(crate) const ULTRA_EXPANDED: Self = Self(2.0);
        }

        impl Default for Stretch {
            fn default() -> Self {
                Self::NORMAL
            }
        }

        #[derive(Clone, Copy, Debug)]
        pub(crate) struct Properties {
            pub(crate) style: Style,
            pub(crate) weight: Weight,
            pub(crate) stretch: Stretch,
        }
    }
}
