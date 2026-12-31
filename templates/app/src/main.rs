//! Your app: state in a struct, a view from the state, a 3D engine underneath.

mod engine;
mod ui;

use gpui3d_shell::gpui::{
    App, Application, Bounds, Context, Entity, Render, Window, WindowBounds, WindowOptions, div, prelude::*, px, rgb,
    size,
};
use gpui3d_shell::{Engine, Ui, Viewport};

/// Everything the interface shows. Change it in a listener, call `cx.notify()`, and
/// `render` runs again.
struct Home {
    viewport: Entity<Viewport>,
    shape: usize,
    spin: bool,
}

const SHAPES: [&str; 3] = ["Sphere", "Torus", "Gyroid"];

impl Home {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let viewport =
            cx.new(|cx| Viewport::new(&Engine::new::<engine::Shapes>("Shapes"), window, cx).without_sliders());
        Self { viewport, shape: 1, spin: true }
    }

    fn choose(&mut self, shape: usize, cx: &mut Context<Self>) {
        self.shape = shape;
        self.viewport.read(cx).set_param(engine::SHAPE, shape as f32);
        cx.notify();
    }

    fn toggle_spin(&mut self, cx: &mut Context<Self>) {
        self.spin = !self.spin;
        self.viewport.read(cx).set_param(engine::SPIN, f32::from(self.spin));
        cx.notify();
    }
}

impl Render for Home {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let shapes = SHAPES.iter().enumerate().map(|(index, name)| {
            ui::button(name, self.shape == index).on_click(cx.listener(move |home, _, _, cx| home.choose(index, cx)))
        });
        let spin = ui::button("Spin", self.spin).on_click(cx.listener(|home, _, _, cx| home.toggle_spin(cx)));
        div()
            .size_full()
            .flex()
            .bg(rgb(0x101014))
            .text_color(rgb(0xe8e8ee))
            .child(ui::sidebar().child(ui::title("Shape")).children(shapes).child(ui::title("Motion")).child(spin))
            .child(div().flex_1().child(self.viewport.clone()))
    }
}

fn main() {
    Application::with_wgpu_options(Ui::wgpu_from_env().options()).run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1100.), px(700.)), cx);
        let options = WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), ..Default::default() };
        cx.open_window(options, |window, cx| cx.new(|cx| Home::new(window, cx))).expect("a window");
        cx.on_window_closed(|cx, _| cx.quit()).detach();
    });
}
