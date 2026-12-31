//! Sliders an engine asks for, drawn over its viewport.

use std::sync::{Arc, Mutex};

use gpui::{
    Bounds, Context, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels, Render, Window, canvas, div,
    prelude::*, px, relative, rgb, rgba,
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

/// Its own view: dragging repaints this panel and nothing else.
pub(crate) struct SliderPanel {
    sliders: &'static [Slider],
    values: Arc<Mutex<Vec<f32>>>,
    /// Where each track was painted, to turn a pointer position into a value.
    tracks: Arc<Mutex<Vec<Bounds<Pixels>>>>,
    dragging: Option<usize>,
}

impl SliderPanel {
    pub(crate) fn new(sliders: &'static [Slider], values: Arc<Mutex<Vec<f32>>>) -> Self {
        let tracks = Arc::new(Mutex::new(vec![Bounds::default(); sliders.len()]));
        Self { sliders, values, tracks, dragging: None }
    }

    fn drag_to(&mut self, x: Pixels, cx: &mut Context<Self>) {
        let Some(index) = self.dragging else { return };
        let track = self.tracks.lock().unwrap()[index];
        let fraction = f32::from(x - track.origin.x) / f32::from(track.size.width).max(1.0);
        self.values.lock().unwrap()[index] = self.sliders[index].value_at(fraction);
        cx.notify();
    }

    fn row(&self, index: usize, value: f32, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let slider = &self.sliders[index];
        let fraction = slider.fraction_of(value);
        let tracks = self.tracks.clone();
        div()
            .id(("slider", index))
            .flex()
            .flex_col()
            .gap_1()
            .py_1()
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                    cx.stop_propagation();
                    this.dragging = Some(index);
                    this.drag_to(event.position.x, cx);
                }),
            )
            .child(div().flex().justify_between().child(slider.label).child(format!("{value:.2}")))
            .child(
                div()
                    .relative()
                    .h(px(6.))
                    .rounded_full()
                    .bg(rgba(0x1a1a1f22))
                    .child(div().h_full().w(relative(fraction)).rounded_full().bg(rgb(0x2f6fed)))
                    .child(
                        canvas(move |bounds, _, _| tracks.lock().unwrap()[index] = bounds, |_, _, _, _| {})
                            .absolute()
                            .inset_0(),
                    ),
            )
    }
}

impl Render for SliderPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Window-wide, so a drag goes on when the pointer leaves the panel.
        let panel = cx.entity();
        let listeners = canvas(
            |_, _, _| {},
            move |_, _, window, _| {
                let moved = panel.clone();
                window.on_mouse_event(move |event: &MouseMoveEvent, _, _, cx| {
                    moved.update(cx, |this, cx| this.drag_to(event.position.x, cx));
                });
                window.on_mouse_event(move |_: &MouseUpEvent, _, _, cx| {
                    panel.update(cx, |this, _| this.dragging = None);
                });
            },
        );
        let values = self.values.lock().unwrap().clone();
        div()
            .id("sliders")
            .occlude()
            .w(px(200.))
            .p_3()
            .rounded_lg()
            .map(|panel| match crate::preview("glass") {
                true => panel.bg(rgba(0xffffff70)).backdrop_blur(px(16.)),
                false => panel.bg(rgba(0xffffffd8)),
            })
            .border_1()
            .border_color(rgba(0x1a1a1f18))
            .text_xs()
            .text_color(rgb(0x1a1a1f))
            .child(listeners.absolute().size_0())
            .children((0..self.sliders.len()).map(|index| self.row(index, values[index], cx)))
    }
}

#[cfg(test)]
mod tests {
    use super::Slider;

    #[test]
    fn a_track_position_and_its_value_match() {
        let slider = Slider::new("wind", -2.0, 6.0, 0.0);
        assert_eq!(slider.value_at(0.25), 0.0);
        assert_eq!(slider.fraction_of(0.0), 0.25);
        assert_eq!(slider.value_at(7.0), 6.0, "past the end stays at the end");
        assert_eq!(slider.fraction_of(-9.0), 0.0);
    }
}
