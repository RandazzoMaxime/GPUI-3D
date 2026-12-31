//! The window's UI. Change this file to make the app yours.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui::{
    Context, Entity, FontWeight, MouseButton, MouseDownEvent, MouseMoveEvent, Pixels, Point, Render, ScrollWheelEvent,
    Window, div, prelude::*, px, rgb, wgpu_surface,
};

use crate::render_thread::Shared;
use crate::slider::SliderPanel;
use crate::{Engine, SURFACE_FORMAT, Surface, api_name};

const HINT: &str = if cfg!(any(target_os = "android", target_os = "ios")) {
    "One finger to orbit, two to zoom"
} else {
    "Drag to orbit, scroll to zoom"
};

pub(crate) struct Shell {
    title: &'static str,
    engines: Vec<Engine>,
    current: usize,
    session: Session,
    drag_from: Arc<Mutex<Option<Point<Pixels>>>>,
}

/// One running engine and the views that show it. Dropping it stops the engine.
struct Session {
    surface: Surface,
    shared: Shared,
    fps: Entity<FpsLabel>,
    message: Entity<MessageLabel>,
    sliders: Option<Entity<SliderPanel>>,
}

impl Session {
    fn start(engine: &Engine, window: &mut Window, cx: &mut Context<Shell>) -> Self {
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
            fps: cx.new(|cx| FpsLabel::new(&shared, cx)),
            message: cx.new(|cx| MessageLabel::new(&shared, cx)),
            sliders: (!sliders.is_empty()).then(|| cx.new(|_| SliderPanel::new(sliders, shared.params.clone()))),
            surface,
            shared,
        }
    }
}

impl Shell {
    pub(crate) fn new(title: &'static str, engines: Vec<Engine>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let session = Session::start(&engines[0], window, cx);
        Self { title, engines, current: 0, session, drag_from: Arc::default() }
    }

    fn header(&self) -> impl IntoElement + use<> {
        div()
            .flex()
            .items_center()
            .justify_between()
            .px_4()
            .py_3()
            .border_b_1()
            .border_color(rgb(0xe6e6ea))
            .child(div().text_xl().font_weight(FontWeight::BOLD).child(self.title))
            .child(
                div()
                    .flex()
                    .gap_4()
                    .text_sm()
                    .text_color(rgb(0x6b6b76))
                    .child(api_name(&self.session.surface))
                    .child(self.session.fps.clone()),
            )
    }

    /// One tab per engine; nothing for a single one.
    fn tabs(&self, cx: &mut Context<Self>) -> Option<impl IntoElement + use<>> {
        let tab = |index: usize| {
            let chosen = index == self.current;
            div()
                .id(("tab", index))
                .px_3()
                .py_1()
                .rounded_full()
                .cursor_pointer()
                .text_sm()
                .when(chosen, |tab| tab.bg(rgb(0x1a1a1f)).text_color(rgb(0xffffff)))
                .when(!chosen, |tab| tab.hover(|tab| tab.bg(rgb(0xf0f0f3))))
                .child(self.engines[index].name)
                .on_click(cx.listener(move |this, _, window, cx| {
                    if this.current != index {
                        this.current = index;
                        this.session = Session::start(&this.engines[index], window, cx);
                        cx.notify();
                    }
                }))
        };
        (self.engines.len() > 1)
            .then(|| div().flex().flex_wrap().gap_1().px_3().py_2().children((0..self.engines.len()).map(tab)))
    }

    /// Drags and scrolls write the shared camera, with no `cx.notify()`: a gesture costs the
    /// UI nothing.
    fn viewport(&self) -> impl IntoElement + use<> {
        let (down, zoom) = (self.drag_from.clone(), self.session.shared.camera.clone());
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
            .child(wgpu_surface(self.session.surface.clone()).absolute().inset_0())
            .child(div().absolute().bottom_3().left_3().right_3().child(self.session.message.clone()))
            .children(self.session.sliders.clone().map(|panel| div().absolute().top_3().right_3().child(panel)))
    }
}

impl Render for Shell {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let safe = window.safe_area_insets();
        let (moved, released) = (self.drag_from.clone(), self.drag_from.clone());
        let orbit = self.session.shared.camera.clone();
        div()
            .size_full()
            // A phone's status bar, notch and home indicator.
            .pt(safe.top)
            .pr(safe.right)
            .pb(safe.bottom)
            .pl(safe.left)
            .flex()
            .flex_col()
            .bg(rgb(0xffffff))
            .font_family("IBM Plex Sans")
            .text_color(rgb(0x1a1a1f))
            .on_mouse_move(move |event: &MouseMoveEvent, _, _| {
                let mut from = moved.lock().unwrap();
                if let (Some(previous), Some(MouseButton::Left)) = (*from, event.pressed_button) {
                    let delta = event.position - previous;
                    orbit.lock().unwrap().orbit(f32::from(delta.x), f32::from(delta.y));
                    *from = Some(event.position);
                } else if event.pressed_button.is_none() {
                    *from = None;
                }
            })
            .on_mouse_up(MouseButton::Left, move |_, _, _| *released.lock().unwrap() = None)
            .child(self.header())
            .children(self.tabs(cx))
            .child(div().flex_1().min_h_0().child(self.viewport()))
            .child(
                div().px_4().py_2().text_xs().text_color(rgb(0x9a9aa5)).child(HINT),
            )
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

pub(crate) struct FpsLabel(String);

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
