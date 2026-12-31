//! The window [`crate::run`] opens. Copy it into your app and make it yours.

use gpui::{Context, Entity, FontWeight, Render, Window, div, prelude::*, rgb};

use crate::viewport::{FpsLabel, Viewport};
use crate::{Engine, api_name};

const HINT: &str = if cfg!(any(target_os = "android", target_os = "ios")) {
    "One finger to orbit, two to zoom"
} else {
    "Drag to orbit, scroll to zoom"
};

pub(crate) struct Shell {
    title: &'static str,
    engines: Vec<Engine>,
    current: usize,
    viewport: Entity<Viewport>,
    fps: Entity<FpsLabel>,
}

impl Shell {
    pub(crate) fn new(title: &'static str, engines: Vec<Engine>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        // `GPUI3D_ENGINE=Ocean` opens a gallery on that tab.
        let asked = std::env::var("GPUI3D_ENGINE").unwrap_or_default();
        let current = engines.iter().position(|engine| engine.name.eq_ignore_ascii_case(&asked)).unwrap_or(0);
        let viewport = cx.new(|cx| Viewport::new(&engines[current], window, cx));
        let fps = viewport.update(cx, |viewport, cx| viewport.fps(cx));
        log::info!("window: {:?}, scale {}", window.viewport_size(), window.scale_factor());
        Self { title, engines, current, viewport, fps }
    }

    fn show(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        if self.current == index {
            return;
        }
        self.current = index;
        self.viewport = cx.new(|cx| Viewport::new(&self.engines[index], window, cx));
        self.fps = self.viewport.update(cx, |viewport, cx| viewport.fps(cx));
        cx.notify();
    }

    fn header(&self, cx: &Context<Self>) -> impl IntoElement + use<> {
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
                    .child(api_name(self.viewport.read(cx).surface()))
                    .child(self.fps.clone()),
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
                .on_click(cx.listener(move |this, _, window, cx| this.show(index, window, cx)))
        };
        (self.engines.len() > 1)
            .then(|| div().flex().flex_wrap().gap_1().px_3().py_2().children((0..self.engines.len()).map(tab)))
    }
}

impl Render for Shell {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let safe = window.safe_area_insets();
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
            .child(self.header(cx))
            .children(self.tabs(cx))
            .child(div().flex_1().min_h_0().child(self.viewport.clone()))
            .child(div().px_4().py_2().text_xs().text_color(rgb(0x9a9aa5)).child(HINT))
    }
}
