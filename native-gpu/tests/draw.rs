//! Draws and reads back through each API, with no window.
//!
//!   cargo test -p gpui3d-native-gpu --features vulkan     (or dx12, opengl, metal)
//!
//! Skipped when the API finds no GPU, unless `GPUI3D_REQUIRE_GPU` is set.
#![cfg(has_backend)]

#[path = "../shared/scene.rs"]
mod scene;

use std::iter::once;

use gpui3d_native_gpu as wgpu;
use scene::{Quads, SIDE};

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

fn quad([x, y, w, h]: [f32; 4], [r, g, b, a]: [f32; 4]) -> [f32; 8] {
    [x, y, w, h, r, g, b, a]
}

/// Draw, read back, and return a function from a pixel to its colour.
fn draw(quads: &Quads, encoder: wgpu::CommandEncoder) -> impl Fn(u32, u32) -> [u8; 4] {
    let mut encoder = encoder;
    let stride = SIDE * 4;
    let buffer = quads.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: u64::from(stride * SIDE),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        quads.target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: None },
        },
        quads.target.size(),
    );
    quads.queue.submit([encoder.finish()]);
    let pixels = buffer.slice(..).get_mapped_range().expect("a readable buffer").to_vec();
    move |x, y| {
        let at = ((y * SIDE + x) * 4) as usize;
        [pixels[at], pixels[at + 1], pixels[at + 2], pixels[at + 3]]
    }
}

#[test]
fn a_quad_lands_where_webgpu_puts_it() {
    // The top left quarter: catches a flipped y axis as well as a wrong first instance.
    let Some(quads) = Quads::new(&[quad([0.0, 0.5, 1.0, 0.5], GREEN), quad([0.0, 0.0, 0.5, 0.5], RED)]) else { return };
    let pixel = draw(&quads, quads.encode(once(1..2)));
    assert_eq!(pixel(10, 10), [255, 0, 0, 255], "instance 1, at the top left");
    assert_eq!(pixel(SIDE - 10, 10), [0, 0, 255, 255], "the clear colour");
    assert_eq!(pixel(10, SIDE - 10), [0, 0, 255, 255], "instance 0 was not drawn");
}

#[test]
fn a_write_reaches_commands_recorded_before_it() {
    let Some(quads) = Quads::new(&[quad([0.0, 0.0, 1.0, 1.0], RED)]) else { return };
    let encoder = quads.encode(once(0..1));
    let green: Vec<u8> = GREEN.iter().flat_map(|value| value.to_le_bytes()).collect();
    quads.queue.write_buffer(&quads.quads, 16, &green);
    assert_eq!(draw(&quads, encoder)(100, 100), [0, 255, 0, 255], "`queue.write_*` comes before the next submit");
}

#[test]
fn half_transparent_over_the_background_blends() {
    let Some(quads) = Quads::new(&[quad([0.0, 0.0, 1.0, 1.0], [0.5, 0.0, 0.0, 0.5])]) else { return };
    let [r, g, b, a] = draw(&quads, quads.encode(once(0..1)))(50, 50);
    assert!(r.abs_diff(128) <= 1 && g == 0 && b.abs_diff(128) <= 1 && a == 255, "{:?}", [r, g, b, a]);
}
