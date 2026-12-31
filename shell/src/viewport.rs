//! A 3D view to place anywhere in a GPUI layout.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui::{
    Context, Entity, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels, Point, Render,
    ScrollWheelEvent, Window, canvas, div, prelude::*, px, rgb, wgpu_surface,
};

use crate::render_thread::Shared;
use crate::slider::SliderPanel;
use crate::{Engine, OrbitCamera, SURFACE_FORMAT, Surface};

/// One running engine: its image, orbit and zoom gestures, its sliders and its message.
/// Dropping it stops the engine.
///
/// ```ignore
/// let viewport = cx.new(|cx| Viewport::new(&Engine::new::<MyEngine>("Mine"), window, cx));
/// div().flex_1().child(viewport.clone())
/// ```
pub struct Viewport {
    surface: Surface,
    pub(crate) shared: Shared,
    message: Entity<MessageLabel>,
    sliders: Option<Entity<SliderPanel>>,
    drag_from: Arc<Mutex<Option<Point<Pixels>>>>,
}

impl Viewport {
    pub fn new(engine: &Engine, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let scale = window.scale_factor();
        let viewport = window.viewport_size();
        let pixels = |length: Pixels| ((f32::from(length) * scale) as u32).max(1);
        // The element gives it its real size at the first layout.
        let surface = window
            .create_wgpu_surface(pixels(viewport.width), pixels(viewport.height), SURFACE_FORMAT)
            .expect("no 3D surface on this platform");
        let hz = (window.display(cx).and_then(|display| display.refresh_rate_millihertz()))
            .map_or(60.0, |millihertz| f64::from(millihertz) / 1000.0);
        let sliders = (engine.sliders)();
        let shared = Shared {
            camera: Arc::new(Mutex::new((engine.camera)())),
            params: Arc::new(Mutex::new(sliders.iter().map(|slider| slider.default).collect())),
            frames: Arc::default(),
            message: Arc::default(),
        };
        (engine.spawn)(surface.clone(), shared.clone(), hz);
        Self {
            message: cx.new(|cx| MessageLabel::new(&shared, cx)),
            sliders: (!sliders.is_empty()).then(|| cx.new(|_| SliderPanel::new(sliders, shared.params.clone()))),
            drag_from: Arc::default(),
            surface,
            shared,
        }
    }

    /// Drive the engine from your own controls: hide the built-in sliders and call
    /// [`Self::set_param`].
    pub fn without_sliders(mut self) -> Self {
        self.sliders = None;
        self
    }

    /// The slider at `index`, from the next frame on. No redraw of the UI is needed.
    pub fn set_param(&self, index: usize, value: f32) {
        if let Some(param) = self.shared.params.lock().unwrap().get_mut(index) {
            *param = value;
        }
    }

    pub fn param(&self, index: usize) -> Option<f32> {
        self.shared.params.lock().unwrap().get(index).copied()
    }

    pub fn camera(&self) -> OrbitCamera {
        *self.shared.camera.lock().unwrap()
    }

    pub fn set_camera(&self, camera: OrbitCamera) {
        *self.shared.camera.lock().unwrap() = camera;
    }

    pub fn surface(&self) -> &Surface {
        &self.surface
    }

    /// A small "60 fps" view, for a status bar.
    pub fn fps(&self, cx: &mut gpui::App) -> Entity<FpsLabel> {
        cx.new(|cx| FpsLabel::new(&self.shared, cx))
    }
}

impl Render for Viewport {
    /// Gestures write the shared camera with no `cx.notify()`: they cost the UI nothing.
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let (down, zoom) = (self.drag_from.clone(), self.shared.camera.clone());
        let (from, orbit) = (self.drag_from.clone(), self.shared.camera.clone());
        // Window-wide, so a drag goes on when the pointer leaves the view.
        let drag = canvas(
            |_, _, _| {},
            move |_, _, window, _| {
                let released = from.clone();
                window.on_mouse_event(move |event: &MouseMoveEvent, _, _, _| {
                    let mut from = from.lock().unwrap();
                    let Some(previous) = *from else { return };
                    if event.pressed_button != Some(MouseButton::Left) {
                        *from = None;
                        return;
                    }
                    let delta = event.position - previous;
                    orbit.lock().unwrap().orbit(f32::from(delta.x), f32::from(delta.y));
                    *from = Some(event.position);
                });
                window.on_mouse_event(move |_: &MouseUpEvent, _, _, _| *released.lock().unwrap() = None);
            },
        );
        div()
            .id("viewport")
            .size_full()
            .relative()
            .on_mouse_down(MouseButton::Left, move |event: &MouseDownEvent, _, _| {
                *down.lock().unwrap() = Some(event.position);
            })
            .on_scroll_wheel(move |event: &ScrollWheelEvent, _, _| {
                zoom.lock().unwrap().zoom(f32::from(event.delta.pixel_delta(px(16.)).y));
            })
            .child(drag.absolute().size_0())
            .child(wgpu_surface(self.surface.clone()).absolute().inset_0())
            .child(div().absolute().bottom_3().left_3().right_3().child(self.message.clone()))
            .children(self.sliders.clone().map(|panel| div().absolute().top_3().right_3().child(panel)))
    }
}

/// Call `update` on the view twice a second with the engine's side of things, until the view
/// or the engine is gone. A small view of its own: notifying it does not touch the window.
fn poll<V: 'static, T: Send + Sync + 'static>(
    source: &Arc<T>,
    cx: &mut Context<V>,
    mut update: impl FnMut(&mut V, &T, &mut Context<V>) + 'static,
) {
    let source = Arc::downgrade(source);
    cx.spawn(async move |this, cx| {
        loop {
            cx.background_executor().timer(Duration::from_millis(500)).await;
            let Some(source) = source.upgrade() else { break };
            if this.update(cx, |view, cx| update(view, &source, cx)).is_err() {
                break;
            }
        }
    })
    .detach();
}

/// See [`Viewport::fps`].
pub struct FpsLabel(String);

impl FpsLabel {
    pub(crate) fn new(shared: &Shared, cx: &mut Context<Self>) -> Self {
        let mut last = (Instant::now(), 0u64);
        poll(&shared.frames, cx, move |label: &mut Self, frames, cx| {
            let count = frames.load(Ordering::Relaxed);
            let fps = (count - last.1) as f64 / last.0.elapsed().as_secs_f64();
            last = (Instant::now(), count);
            label.0 = format!("{fps:.0} fps");
            cx.notify();
        });
        Self("… fps".into())
    }
}

impl Render for FpsLabel {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().child(self.0.clone())
    }
}

/// [`crate::Renderer::message`], over the bottom of the viewport.
pub(crate) struct MessageLabel(Option<String>);

impl MessageLabel {
    pub(crate) fn new(shared: &Shared, cx: &mut Context<Self>) -> Self {
        poll(&shared.message, cx, |label: &mut Self, message, cx| {
            let message = message.lock().unwrap().clone();
            if label.0 != message {
                label.0 = message;
                cx.notify();
            }
        });
        Self(None)
    }
}

impl Render for MessageLabel {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().children(self.0.clone().map(|message| {
            div().p_3().rounded_lg().bg(rgb(0x2a1215)).text_color(rgb(0xffb4b4)).text_xs().child(message)
        }))
    }
}
