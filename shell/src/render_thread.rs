//! The engine's own thread: it draws at the display's rate and never waits for the UI.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::{NativeDevice, OrbitCamera, Renderer, Scene, Surface};

/// What the UI and the engine share. Gestures and sliders write it without notifying GPUI:
/// the next frame reads it.
#[derive(Clone)]
pub(crate) struct Shared {
    pub(crate) camera: Arc<Mutex<OrbitCamera>>,
    pub(crate) params: Arc<Mutex<Vec<f32>>>,
    pub(crate) frames: Arc<AtomicU64>,
    pub(crate) message: Arc<Mutex<Option<String>>>,
}

/// Runs until the window drops its side of `shared`.
pub(crate) fn spawn<R: Renderer>(surface: Surface, shared: Shared, hz: f64) {
    let run = move || match std::env::var("GPUI3D_BENCH").ok().and_then(|seconds| seconds.parse().ok()) {
        Some(seconds) => {
            let run = || bench::<R>(&surface, &shared, Duration::from_secs_f64(seconds));
            // The window would outlive the engine, and whoever measures wait for ever.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_err() {
                std::process::exit(1);
            }
        }
        None => draw_loop::<R>(&surface, &shared, hz),
    };
    std::thread::Builder::new().name("render-3d".into()).spawn(run).expect("render-3d thread");
}

fn scene(shared: &Shared, time: f32) -> Scene {
    Scene { camera: *shared.camera.lock().unwrap(), time, params: shared.params.lock().unwrap().clone() }
}

fn draw_loop<R: Renderer>(surface: &Surface, shared: &Shared, hz: f64) {
    let period = Duration::from_secs_f64(1.0 / hz.max(1.0));
    log::info!("engine: aiming for {hz:.0} Hz");
    let mut renderer = R::new(surface);
    // `GPUI3D_TIME=1.3` freezes the scene, to compare engines pixel by pixel.
    let frozen: Option<f32> = std::env::var("GPUI3D_TIME").ok().and_then(|time| time.parse().ok());
    let start = Instant::now();
    let mut deadline = start;
    while Arc::strong_count(&shared.frames) > 1 {
        let scene = scene(shared, frozen.unwrap_or_else(|| start.elapsed().as_secs_f32()));
        // Held across encoding, submit and publish: a window resize waits for it.
        let guard = surface.submit_guard();
        if renderer.render(surface, &scene) {
            let frames = shared.frames.fetch_add(1, Ordering::Relaxed) + 1;
            // Frame 1, 2, 4, 8...: enough to follow a start on a phone.
            if frames.is_power_of_two() {
                log::info!("engine: frame {frames} after {:.1?}", start.elapsed());
            }
        }
        drop(guard);
        *shared.message.lock().unwrap() = renderer.message();
        // Recomposes the window from its cached UI. `present_synced` would redraw it all.
        surface.request_frame();
        // Absolute deadlines: sleeping "what is left" each frame drifts and drops frames.
        deadline = (deadline + period).max(Instant::now());
        std::thread::sleep(deadline - Instant::now());
    }
}

/// `GPUI3D_BENCH=5`: draw as fast as possible for 5 s, print the frame times as JSON, quit.
/// A frame here is encoding, submitting and waiting for the GPU, with the UI composing.
fn bench<R: Renderer>(surface: &Surface, shared: &Shared, length: Duration) {
    let mut renderer = R::new(surface);
    let mut times = Vec::new();
    // The first second goes to pipelines, caches and the first layout.
    let start = Instant::now() + Duration::from_secs(1);
    while start.elapsed() < length {
        let scene = scene(shared, times.len() as f32 / 60.0);
        let frame = Instant::now();
        let guard = surface.submit_guard();
        let drawn = renderer.render(surface, &scene);
        // A native OpenGL engine ends its frame with `glFinish` on its own context. Polling would
        // wait on the UI's context, whose lock is held through vsync.
        if !matches!(surface.native_device(), Some(NativeDevice::OpenGl { .. })) {
            surface.device().poll(gpui::wait_for_gpu()).ok();
        }
        drop(guard);
        if drawn && frame > start {
            times.push(frame.elapsed().as_secs_f64() * 1000.0);
        }
        surface.request_frame();
        if !drawn {
            std::thread::yield_now();
        }
    }
    println!("{}", summary(times));
    std::process::exit(0);
}

/// `{"frames":…,"mean_ms":…,"p50_ms":…,"p99_ms":…}`
fn summary(mut times: Vec<f64>) -> String {
    times.sort_by(f64::total_cmp);
    let at = |share: f64| times.get((times.len() as f64 * share) as usize).copied().unwrap_or(0.0);
    let mean = times.iter().fold(0.0, |sum, time| sum + time) / times.len().max(1) as f64;
    format!(r#"{{"frames":{},"mean_ms":{mean:.4},"p50_ms":{:.4},"p99_ms":{:.4}}}"#, times.len(), at(0.5), at(0.99))
}

#[cfg(test)]
mod tests {
    use super::summary;

    #[test]
    fn a_summary_orders_the_frames() {
        let times = (1..=100).rev().map(f64::from).collect();
        assert_eq!(summary(times), r#"{"frames":100,"mean_ms":50.5000,"p50_ms":51.0000,"p99_ms":100.0000}"#);
        assert_eq!(summary(Vec::new()), r#"{"frames":0,"mean_ms":0.0000,"p50_ms":0.0000,"p99_ms":0.0000}"#);
    }
}
