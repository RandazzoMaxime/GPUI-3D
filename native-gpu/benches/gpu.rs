//! What each native API costs the UI, with no window.
//!
//!   cargo bench -p gpui3d-native-gpu --features vulkan     (or dx12, opengl, metal)
//!
//! Prints one JSON line per measure, the median of its runs.

#[cfg(has_backend)]
#[path = "../shared/scene.rs"]
mod scene;

#[cfg(has_backend)]
fn main() {
    use gpui3d_native_gpu as wgpu;
    use std::hint::black_box;

    const DRAWS: u32 = 1000;
    let quads: Vec<[f32; 8]> = (0..DRAWS)
        .map(|i| {
            let (x, y) = ((i % 40) as f32 / 40.0, (i / 40) as f32 / 25.0);
            [x, y, 0.02, 0.03, x, y, 0.5, 1.0]
        })
        .collect();
    let Some(scene) = scene::Quads::new(&quads) else {
        eprintln!("no GPU for this API: nothing measured");
        return;
    };
    let wait = || {
        let poll = wgpu::PollType::Wait { submission_index: None, timeout: None };
        scene.device.poll(poll).expect("the GPU finishes");
    };
    let frame = |draws: Vec<std::ops::Range<u32>>| {
        scene.queue.submit([scene.encode(draws).finish()]);
        wait();
    };

    measure("pipeline from WGSL", 20, || drop(black_box(scene::pipeline(&scene.device, scene.layout()))));
    measure("frame, 1000 draws", 200, || frame((0..DRAWS).map(|i| i..i + 1).collect()));
    measure("frame, 1000 quads in one draw", 200, || frame(std::iter::once(0..DRAWS).collect()));
    let megabyte = vec![0u8; 1 << 20];
    let buffer = scene.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("upload"),
        size: megabyte.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    measure("upload 1 MB", 200, || {
        scene.queue.write_buffer(&buffer, 0, &megabyte);
        frame(Vec::new());
    });
}

#[cfg(has_backend)]
fn measure(name: &str, runs: usize, mut run: impl FnMut()) {
    // A few for nothing: caches and allocations.
    (0..runs / 10 + 1).for_each(|_| run());
    let mut times: Vec<f64> = (0..runs)
        .map(|_| {
            let start = std::time::Instant::now();
            run();
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    times.sort_by(f64::total_cmp);
    println!(r#"{{"name":"{name}","frames":{runs},"mean_ms":{:.4}}}"#, times[runs / 2]);
}

#[cfg(not(has_backend))]
fn main() {
    eprintln!("choose an API this system has: --features vulkan, dx12, opengl or metal");
}
