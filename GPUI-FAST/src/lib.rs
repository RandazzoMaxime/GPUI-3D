//! The shell of the other variants, over GPUI Fast: the engine of `GPUI-WGPU` draws on the
//! UI's wgpu device, from its own thread, into textures the UI samples directly.

#[path = "../../shell/src/camera.rs"]
#[allow(dead_code)]
mod camera;
#[path = "../../shell/src/cube.rs"]
mod cube;

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
compile_error!("GPUI Fast draws with wgpu on Windows, Linux and macOS only");

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui::{
    App, Bounds, Context, DevicePixels, Entity, FontWeight, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    Pixels, Point, Render, ScrollEvent, TitlebarOptions, Window, WindowBounds, WindowOptions, canvas, div, prelude::*,
    px, rgb, size,
};
use gpui_renderer_wgpu::{WgpuContext, WgpuDynamicTexture, wgpu_context};

pub use camera::{FAR, FOV_Y, NEAR, OrbitCamera, Scene};
pub use cube::{CUBE_INDICES, CUBE_VERTICES};

pub const CLEAR_COLOR: [f64; 4] = [0.96, 0.96, 0.97, 1.0];

/// A 3D engine, drawing on the render thread.
pub trait Renderer: 'static {
    fn new(surface: &Surface) -> Self;

    /// Draw into the back buffer and publish it with [`Surface::present_synced_silent`].
    /// `false` when there was nothing to publish.
    fn render(&mut self, surface: &Surface, scene: &Scene) -> bool;
}

/// GPUI Fast picks the backend itself.
pub struct Ui;

impl Ui {
    pub fn wgpu_from_env() -> Self {
        Self
    }
}

#[derive(Clone)]
struct Frame {
    view: wgpu::TextureView,
    size: (u32, u32),
}

/// What the UI and the engine share: the middle buffer of three, and the gestures.
struct Shared {
    /// The last published frame, and whether the UI has yet to take it.
    ready: Mutex<(Option<Frame>, bool)>,
    /// The viewport's size in device pixels, zero before its first layout.
    size: Mutex<(u32, u32)>,
    camera: Mutex<OrbitCamera>,
    frames: AtomicU64,
    wake: async_channel::Sender<()>,
}

/// The engine's side of the swap chain. The UI never shows the back buffer.
pub struct Surface {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    format: wgpu::TextureFormat,
    back: Mutex<Option<Frame>>,
    shared: Arc<Shared>,
}

impl Surface {
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    pub fn back_view_with_size(&self) -> Option<(wgpu::TextureView, (u32, u32))> {
        let size = *self.shared.size.lock().unwrap();
        if size.0 == 0 || size.1 == 0 {
            return None;
        }
        let mut back = self.back.lock().unwrap();
        if back.as_ref().is_none_or(|frame| frame.size != size) {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("engine_frame"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            *back = Some(Frame { view: texture.create_view(&Default::default()), size });
        }
        back.as_ref().map(|frame| (frame.view.clone(), frame.size))
    }

    /// Publish the back buffer. The submission is on the UI's own queue, so ordering is enough.
    pub fn present_synced_silent(&self, _submitted: Option<wgpu::SubmissionIndex>) {
        let mut ready = self.shared.ready.lock().unwrap();
        std::mem::swap(&mut *self.back.lock().unwrap(), &mut ready.0);
        ready.1 = true;
    }
}

/// `GPUI3D_BENCH=5` draws as fast as possible for 5 s, prints the frame times and quits.
fn engine<R: Renderer>(surface: Surface, period: Duration) {
    let seconds = |name| std::env::var(name).ok().and_then(|value| value.parse::<f64>().ok());
    let bench = seconds("GPUI3D_BENCH").map(Duration::from_secs_f64);
    let frozen = seconds("GPUI3D_TIME").map(|time| time as f32);
    let mut renderer = R::new(&surface);
    let shared = surface.shared.clone();
    let mut times = Vec::new();
    let start = Instant::now();
    // The first second goes to pipelines, caches and the first layout.
    let warm = start + Duration::from_secs(1);
    let mut deadline = start;
    while bench.is_none_or(|length| warm.elapsed() < length) {
        let time = match bench {
            Some(_) => times.len() as f32 / 60.0,
            None => frozen.unwrap_or_else(|| start.elapsed().as_secs_f32()),
        };
        let scene = Scene { camera: *shared.camera.lock().unwrap(), time, params: Vec::new() };
        let frame = Instant::now();
        let drawn = renderer.render(&surface, &scene);
        if bench.is_some() {
            surface.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        }
        if drawn {
            shared.frames.fetch_add(1, Ordering::Relaxed);
            if bench.is_some() && frame > warm {
                times.push(frame.elapsed().as_secs_f64() * 1000.0);
            }
            // Full means the UI is already due to look.
            shared.wake.try_send(()).ok();
        }
        if bench.is_none() {
            // Absolute deadlines: sleeping "what is left" each frame drifts and drops frames.
            deadline = (deadline + period).max(Instant::now());
            std::thread::sleep(deadline - Instant::now());
        } else if !drawn {
            std::thread::yield_now();
        }
    }
    println!("{}", summary(times));
    std::process::exit(0);
}

/// The same line as `shell/src/render_thread.rs`, for `gpui3d-check bench`.
fn summary(mut times: Vec<f64>) -> String {
    times.sort_by(f64::total_cmp);
    let at = |share: f64| times.get((times.len() as f64 * share) as usize).copied().unwrap_or(0.0);
    let mean = times.iter().fold(0.0, |sum, time| sum + time) / times.len().max(1) as f64;
    format!(r#"{{"frames":{},"mean_ms":{mean:.4},"p50_ms":{:.4},"p99_ms":{:.4}}}"#, times.len(), at(0.5), at(0.99))
}

/// The engine's image, with orbit and zoom. Recomposing it renders no view.
struct Viewport {
    context: WgpuContext,
    shared: Arc<Shared>,
    image: Option<Rc<(WgpuDynamicTexture, (u32, u32))>>,
    front: Option<Frame>,
    drag_from: Rc<RefCell<Option<Point<Pixels>>>>,
}

impl Viewport {
    fn new<R: Renderer>(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let context = wgpu_context().expect("GPUI Fast is not drawing with wgpu: was the patch applied?");
        let (wake, woken) = async_channel::bounded(1);
        let shared = Arc::new(Shared {
            ready: Mutex::default(),
            size: Mutex::default(),
            camera: Mutex::default(),
            frames: AtomicU64::new(0),
            wake,
        });
        let surface = Surface {
            device: context.device.clone(),
            queue: context.queue.clone(),
            format: context.color_texture_format(),
            back: Mutex::default(),
            shared: shared.clone(),
        };
        let period = window.refresh_interval(cx).unwrap_or(Duration::from_micros(16_667));
        let run = move || {
            // The window would outlive the engine, and whoever measures wait for ever.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine::<R>(surface, period))).is_err() {
                std::process::exit(1);
            }
        };
        std::thread::Builder::new().name("render-3d".into()).spawn(run).expect("render-3d thread");
        cx.spawn_in(window, async move |this, cx| {
            while woken.recv().await.is_ok() {
                if this.update_in(cx, |viewport, window, cx| viewport.show_latest(window, cx)).is_err() {
                    break;
                }
            }
        })
        .detach();
        Self { context, shared, image: None, front: None, drag_from: Rc::default() }
    }

    /// Swap the front buffer for the ready one and recompose the window from its cached scene.
    fn show_latest(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        {
            let mut ready = self.shared.ready.lock().unwrap();
            if !std::mem::take(&mut ready.1) {
                return;
            }
            std::mem::swap(&mut self.front, &mut ready.0);
        }
        let Some(front) = &self.front else { return };
        if let Some(image) = self.image.as_ref().filter(|image| image.1 == front.size) {
            image.0.set_view(front.view.clone());
            image.0.render(window, |_| Ok(())).expect("recompose");
        } else {
            // A new size is a new texture in the scene, so this one frame renders the view.
            let (width, height) = front.size;
            let pixels = size(DevicePixels(width as i32), DevicePixels(height as i32));
            let texture = self.context.create_dynamic_texture(pixels).expect("viewport texture");
            texture.set_view(front.view.clone());
            self.image = Some(Rc::new((texture, front.size)));
            cx.notify();
        }
    }
}

impl Render for Viewport {
    /// Gestures write the shared camera with no `cx.notify()`: they cost the UI nothing.
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let (down, zoom) = (self.drag_from.clone(), self.shared.clone());
        let (from, orbit) = (self.drag_from.clone(), self.shared.clone());
        let (shared, image) = (self.shared.clone(), self.image.clone());
        let view = canvas(
            move |bounds, window, _| {
                let pixels = |length: Pixels| (f32::from(length) * window.scale_factor()).round() as u32;
                *shared.size.lock().unwrap() = (pixels(bounds.size.width), pixels(bounds.size.height));
            },
            move |bounds, _, window, _| {
                if let Some(image) = &image {
                    image.0.paint(window, bounds).expect("paint the 3D");
                }
                // Window-wide, so a drag goes on when the pointer leaves the view.
                let released = from.clone();
                window.on_mouse_event(move |event: &MouseMoveEvent, _, _, _| {
                    let mut from = from.borrow_mut();
                    let Some(previous) = *from else { return };
                    if event.pressed_button != Some(MouseButton::Left) {
                        *from = None;
                        return;
                    }
                    let delta = event.position - previous;
                    orbit.camera.lock().unwrap().orbit(f32::from(delta.x), f32::from(delta.y));
                    *from = Some(event.position);
                });
                window.on_mouse_event(move |_: &MouseUpEvent, _, _, _| *released.borrow_mut() = None);
            },
        );
        div()
            .id("viewport")
            .size_full()
            .on_mouse_down(MouseButton::Left, move |event: &MouseDownEvent, _, _| {
                *down.borrow_mut() = Some(event.position);
            })
            .on_scroll(move |event: &ScrollEvent, _, _| {
                zoom.camera.lock().unwrap().zoom(f32::from(event.delta.pixel_delta(px(16.)).y));
            })
            .child(view.size_full())
    }
}

/// A view of its own: notifying it does not touch the rest of the window.
struct Fps(String);

impl Fps {
    fn new(shared: Arc<Shared>, cx: &mut Context<Self>) -> Self {
        cx.spawn(async move |this, cx| {
            let mut last = (Instant::now(), 0);
            loop {
                cx.background_executor().timer(Duration::from_millis(500)).await;
                let count = shared.frames.load(Ordering::Relaxed);
                let fps = (count - last.1) as f64 / last.0.elapsed().as_secs_f64();
                last = (Instant::now(), count);
                let shown = this.update(cx, |label, cx| {
                    label.0 = format!("{fps:.0} fps");
                    cx.notify();
                });
                if shown.is_err() {
                    break;
                }
            }
        })
        .detach();
        Self("… fps".into())
    }
}

impl Render for Fps {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().child(self.0.clone())
    }
}

struct Shell {
    title: &'static str,
    api: String,
    viewport: Entity<Viewport>,
    fps: Entity<Fps>,
}

impl Render for Shell {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let header = div()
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
                    .child(self.api.clone())
                    .child(self.fps.clone()),
            );
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0xffffff))
            .font_family("IBM Plex Sans")
            .text_color(rgb(0x1a1a1f))
            .child(header)
            .child(div().flex_1().min_h_0().child(self.viewport.clone()))
            .child(div().px_4().py_2().text_xs().text_color(rgb(0x9a9aa5)).child("Drag to orbit, scroll to zoom"))
    }
}

/// Open the window and start `R` on its own thread. Returns when the app quits.
pub fn run<R: Renderer>(title: &'static str, _ui: Ui) {
    env_logger::init();
    gpui_platform::application().run(move |cx: &mut App| {
        let fonts = vec![
            include_bytes!("../../vendor/wgpui/assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf").as_slice().into(),
            include_bytes!("../../vendor/wgpui/assets/fonts/ibm-plex-sans/IBMPlexSans-Bold.ttf").as_slice().into(),
        ];
        cx.text_system().add_fonts(fonts).expect("bundled fonts");
        // `GPUI3D_SIZE=960x600`, to compare frames taken on different screens.
        let parse = |text: String| {
            let (width, height) = text.split_once('x')?;
            Some((width.parse().ok()?, height.parse().ok()?))
        };
        let (width, height) = std::env::var("GPUI3D_SIZE").ok().and_then(parse).unwrap_or((1280., 800.));
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(None, size(px(width), px(height)), cx))),
            titlebar: Some(TitlebarOptions { title: Some(title.into()), ..Default::default() }),
            ..Default::default()
        };
        let opened = cx.open_window(options, move |window, cx| {
            cx.new(|cx| {
                let viewport = cx.new(|cx| Viewport::new::<R>(window, cx));
                let shared = viewport.read(cx).shared.clone();
                let backend = viewport.read(cx).context.adapter.get_info().backend;
                let fps = cx.new(|cx| Fps::new(shared, cx));
                Shell { title, api: format!("GPUI Fast, wgpu on {backend:?}"), viewport, fps }
            })
        });
        cx.spawn(async move |_| {
            opened.await.expect("the window did not open");
        })
        .detach();
        cx.on_window_closed(|cx, _| cx.quit()).detach();
        cx.activate(true);
    });
}

#[cfg(test)]
mod tests {
    use super::summary;

    #[test]
    fn a_summary_orders_the_frames() {
        let times = (1..=100).rev().map(f64::from).collect();
        assert_eq!(summary(times), r#"{"frames":100,"mean_ms":50.5000,"p50_ms":51.0000,"p99_ms":100.0000}"#);
    }
}
