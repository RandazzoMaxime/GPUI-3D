//! Sliders an engine asks for, drawn over its viewport.

use std::sync::{Arc, Mutex};

use gpui::{
    Bounds, Context, Corner, Edges, FontWeight, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels,
    Point, Render, Size, Window, anchored, canvas, deferred, div, point, prelude::*, px, relative, rgb, rgba,
};

/// One tunable value of an engine. See [`crate::Renderer::sliders`].
#[derive(Clone, Copy, Debug)]
pub struct Slider {
    pub label: &'static str,
    pub min: f32,
    pub max: f32,
    pub default: f32,
}

impl Slider {
    pub const fn new(label: &'static str, min: f32, max: f32, default: f32) -> Self {
        Self { label, min, max, default }
    }

    fn value_at(&self, fraction: f32) -> f32 {
        self.min + fraction.clamp(0.0, 1.0) * (self.max - self.min)
    }

    fn fraction_of(&self, value: f32) -> f32 {
        ((value - self.min) / (self.max - self.min)).clamp(0.0, 1.0)
    }
}

/// The handle, across. The rail runs half a handle past each end of the track, so that the
/// handle never leaves it.
const HANDLE: f32 = 16.0;
/// Kept free between the panel and the edges of the window.
const MARGIN: f32 = 8.0;
const INK: u32 = 0x1a1a1f;
const ACCENT: u32 = 0x2f6fed;

/// What the pointer holds.
#[derive(Clone, Copy)]
enum Held {
    /// A handle, and how far from its centre it was caught.
    Slider { index: usize, offset: Pixels },
    /// The panel, and where in it.
    Panel { at: Point<Pixels> },
}

/// Where things were painted, to turn a pointer position into a value or a place.
#[derive(Default)]
struct Painted {
    panel: Bounds<Pixels>,
    tracks: Vec<Bounds<Pixels>>,
}

/// Its own view: dragging repaints this panel and nothing else.
pub(crate) struct SliderPanel {
    sliders: &'static [Slider],
    values: Arc<Mutex<Vec<f32>>>,
    painted: Arc<Mutex<Painted>>,
    held: Option<Held>,
    /// Top left corner in the window, once moved. Before that, the corner of the viewport.
    place: Option<Point<Pixels>>,
}

/// The nearest place to `wanted` where a panel of this size lies wholly inside the window.
fn inside(wanted: Point<Pixels>, panel: Size<Pixels>, window: Size<Pixels>, edges: Edges<Pixels>) -> Point<Pixels> {
    // A window smaller than the panel keeps its top left corner, where the handle is.
    point(
        wanted.x.min(window.width - edges.right - panel.width).max(edges.left),
        wanted.y.min(window.height - edges.bottom - panel.height).max(edges.top),
    )
}

/// What the panel stays clear of: the margin, and a phone's notch and system bars.
fn edges(window: &Window) -> Edges<Pixels> {
    let safe = window.safe_area_insets();
    let margin = px(MARGIN);
    Edges { top: safe.top + margin, right: safe.right + margin, bottom: safe.bottom + margin, left: safe.left + margin }
}

impl SliderPanel {
    pub(crate) fn new(sliders: &'static [Slider], values: Arc<Mutex<Vec<f32>>>) -> Self {
        let painted = Painted { tracks: vec![Bounds::default(); sliders.len()], ..Painted::default() };
        Self { sliders, values, painted: Arc::new(Mutex::new(painted)), held: None, place: None }
    }

    fn catch_slider(&mut self, index: usize, x: Pixels, cx: &mut Context<Self>) {
        let track = self.painted.lock().unwrap().tracks[index];
        let value = self.values.lock().unwrap()[index];
        let handle = track.origin.x + track.size.width * self.sliders[index].fraction_of(value);
        // Caught by the handle, it must not jump. Anywhere else, it comes to the pointer.
        let offset = if (x - handle).abs() <= px(HANDLE / 2.0) { x - handle } else { px(0.) };
        self.held = Some(Held::Slider { index, offset });
        self.drag_to(point(x, px(0.)), None, cx);
    }

    fn drag_to(&mut self, pointer: Point<Pixels>, window: Option<&Window>, cx: &mut Context<Self>) {
        match (self.held, window) {
            (Some(Held::Slider { index, offset }), _) => {
                let track = self.painted.lock().unwrap().tracks[index];
                let along = f32::from(pointer.x - offset - track.origin.x) / f32::from(track.size.width).max(1.0);
                self.values.lock().unwrap()[index] = self.sliders[index].value_at(along);
            }
            (Some(Held::Panel { at }), Some(window)) => {
                let size = self.painted.lock().unwrap().panel.size;
                self.place = Some(inside(pointer - at, size, window.viewport_size(), edges(window)));
            }
            _ => return,
        }
        cx.notify();
    }

    fn release(&mut self, cx: &mut Context<Self>) {
        if self.held.take().is_some() {
            cx.notify();
        }
    }

    /// The bar to move the panel by. Any empty part of the panel works too.
    fn title(&self) -> impl IntoElement + use<> {
        let dot = || div().size(px(3.)).rounded_full().bg(rgba(0x1a1a1f80));
        let column = || div().flex().flex_col().gap(px(3.)).children([dot(), dot(), dot()]);
        div()
            .flex()
            .items_center()
            .gap_2()
            .pb_2()
            .child(div().flex().gap(px(3.)).children([column(), column()]))
            .child(div().font_weight(FontWeight::SEMIBOLD).child("Controls"))
    }

    fn row(&self, index: usize, value: f32, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let slider = &self.sliders[index];
        let fraction = slider.fraction_of(value);
        let held = matches!(self.held, Some(Held::Slider { index: held, .. }) if held == index);
        let painted = self.painted.clone();
        let rail = || div().absolute().top(px(HANDLE / 2.0 - 2.0)).h(px(4.)).rounded_full();
        let handle = div()
            .absolute()
            .top_0()
            .left(relative(fraction))
            .ml(px(-HANDLE / 2.0))
            .size(px(HANDLE))
            .rounded_full()
            .bg(rgb(0xffffff))
            .border_2()
            .border_color(rgb(ACCENT))
            .shadow_sm()
            .when(held, |handle| handle.bg(rgb(ACCENT)))
            .group_hover("slider", |handle| handle.border_color(rgb(0x1d55c4)));
        div()
            .id(("slider", index))
            .group("slider")
            .flex()
            .flex_col()
            .gap_1()
            .py_1()
            // The pointer runs over the sliders when an edge holds the panel back.
            .when(!matches!(self.held, Some(Held::Panel { .. })), |row| row.cursor_pointer())
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                    cx.stop_propagation();
                    this.catch_slider(index, event.position.x, cx);
                }),
            )
            .child(div().flex().justify_between().child(slider.label).child(format!("{value:.2}")))
            .child(
                div()
                    .relative()
                    .h(px(HANDLE))
                    .child(rail().left_0().right_0().bg(rgba(0x1a1a1f38)))
                    // From one end of the handle's travel to the other.
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .bottom_0()
                            .left(px(HANDLE / 2.0))
                            .right(px(HANDLE / 2.0))
                            .child(
                                canvas(
                                    move |bounds, _, _| painted.lock().unwrap().tracks[index] = bounds,
                                    |_, _, _, _| {},
                                )
                                .absolute()
                                .inset_0(),
                            )
                            .child(rail().left(px(-HANDLE / 2.0)).right(relative(1.0 - fraction)).bg(rgb(ACCENT)))
                            .child(handle),
                    ),
            )
    }
}

impl Render for SliderPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Window-wide, so a drag goes on when the pointer leaves the panel.
        let panel = cx.entity();
        let listeners = canvas(
            |_, _, _| {},
            move |_, _, window, _| {
                let moved = panel.clone();
                window.on_mouse_event(move |event: &MouseMoveEvent, _, window, cx| {
                    moved.update(cx, |this, cx| match event.pressed_button {
                        Some(MouseButton::Left) => this.drag_to(event.position, Some(window), cx),
                        // Let go outside the window.
                        _ => this.release(cx),
                    });
                });
                window.on_mouse_event(move |_: &MouseUpEvent, _, _, cx| {
                    panel.update(cx, |this, cx| this.release(cx));
                });
            },
        );
        let values = self.values.lock().unwrap().clone();
        let painted = self.painted.clone();
        let moving = matches!(self.held, Some(Held::Panel { .. }));
        let body = div()
            .id("sliders")
            .occlude()
            .relative()
            .w(px(208.))
            .p_3()
            .rounded_lg()
            .bg(rgba(0xffffffb8))
            .backdrop_blur(px(16.))
            .border_1()
            .border_color(rgba(0xffffff90))
            .shadow_lg()
            .text_xs()
            .text_color(rgb(INK))
            .map(|body| if moving { body.cursor_grabbing() } else { body.cursor_grab() })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, _, cx| {
                    cx.stop_propagation();
                    let at = event.position - this.painted.lock().unwrap().panel.origin;
                    this.held = Some(Held::Panel { at });
                    cx.notify();
                }),
            )
            .child(
                canvas(move |bounds, _, _| painted.lock().unwrap().panel = bounds, |_, _, _, _| {})
                    .absolute()
                    .inset_0(),
            )
            .child(listeners.absolute().size_0())
            .child(self.title())
            .children((0..self.sliders.len()).map(|index| self.row(index, values[index], cx)));

        // Over the whole window, whatever is drawn after the viewport. Snapping also brings it
        // back in when the window shrinks.
        let spot = anchored().snap_to_window_with_margin(edges(window));
        let spot = match self.place {
            Some(place) => spot.position(place),
            None => spot.anchor(Corner::TopRight),
        };
        deferred(spot.child(body))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::size;

    #[test]
    fn a_track_position_and_its_value_match() {
        let slider = Slider::new("wind", -2.0, 6.0, 0.0);
        assert_eq!(slider.value_at(0.25), 0.0);
        assert_eq!(slider.fraction_of(0.0), 0.25);
        assert_eq!(slider.value_at(7.0), 6.0, "past the end stays at the end");
        assert_eq!(slider.fraction_of(-9.0), 0.0);
    }

    #[test]
    fn the_panel_never_leaves_the_window() {
        let (panel, window) = (size(px(200.), px(150.)), size(px(800.), px(600.)));
        let edges = Edges { top: px(40.), right: px(8.), bottom: px(8.), left: px(8.) };
        let at = |x: f32, y: f32| inside(point(px(x), px(y)), panel, window, edges);
        assert_eq!(at(300., 200.), point(px(300.), px(200.)), "free in the middle");
        assert_eq!(at(-900., -900.), point(px(8.), px(40.)), "under the notch");
        assert_eq!(at(9000., 9000.), point(px(592.), px(442.)));
        let tiny = size(px(100.), px(100.));
        assert_eq!(inside(point(px(50.), px(50.)), panel, tiny, edges), point(px(8.), px(40.)));
    }
}
