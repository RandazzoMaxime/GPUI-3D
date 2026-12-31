//! The engine's own thread: it draws at the display's rate and never waits for the UI.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::{OrbitCamera, Renderer, Scene, Surface};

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
    let period = Duration::from_secs_f64(1.0 / hz.max(1.0));
    log::info!("engine: aiming for {hz:.0} Hz");
    let run = move || {
        let mut renderer = R::new(&surface);
        // `GPUI3D_TIME=1.3` freezes the scene, to compare engines pixel by pixel.
        let frozen: Option<f32> = std::env::var("GPUI3D_TIME").ok().and_then(|t| t.parse().ok());
        let start = Instant::now();
        let mut deadline = start;
        while Arc::strong_count(&shared.frames) > 1 {
            let scene = Scene {
                camera: *shared.camera.lock().unwrap(),
                time: frozen.unwrap_or_else(|| start.elapsed().as_secs_f32()),
                params: shared.params.lock().unwrap().clone(),
            };
            // Held across encoding, submit and publish: a window resize waits for it.
            let guard = surface.submit_guard();
            if renderer.render(&surface, &scene) {
                shared.frames.fetch_add(1, Ordering::Relaxed);
            }
            drop(guard);
            *shared.message.lock().unwrap() = renderer.message();
            // Recomposes the window from its cached UI. `present_synced` would redraw it all.
            surface.request_frame();
            // Absolute deadlines: sleeping "what is left" each frame drifts and drops frames.
            deadline = (deadline + period).max(Instant::now());
            std::thread::sleep(deadline - Instant::now());
        }
    };
    std::thread::Builder::new().name("render-3d".into()).spawn(run).expect("render-3d thread");
}
