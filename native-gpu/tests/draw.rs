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

#[test]
fn a_new_texture_is_empty() {
    let Some((device, queue)) = scene::device() else { return };
    let side = 512;
    let desc = |usage| wgpu::TextureDescriptor {
        label: Some("reused memory"),
        size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC;
    let layout = |offset| wgpu::TexelCopyBufferLayout { offset, bytes_per_row: Some(side * 4), rows_per_image: None };
    // Fill and drop a few, so the driver has dirty memory to give back.
    for _ in 0..4 {
        let dirty = device.create_texture(&desc(usage));
        queue.write_texture(dirty.as_image_copy(), &vec![0xAB; (side * side * 4) as usize], layout(0), dirty.size());
        queue.submit([device.create_command_encoder(&Default::default()).finish()]);
        device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
    }
    let fresh = device.create_texture(&desc(usage));
    // An upload to one corner must not be wiped by the clear.
    let corner = wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 };
    queue.write_texture(fresh.as_image_copy(), &[1, 2, 3, 4], layout(0), corner);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(side * side * 4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let destination = wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: layout(0) };
    encoder.copy_texture_to_buffer(fresh.as_image_copy(), destination, fresh.size());
    queue.submit([encoder.finish()]);
    let pixels = buffer.slice(..).get_mapped_range().unwrap();
    assert_eq!(pixels[..4], [1, 2, 3, 4], "the upload comes after the clear");
    assert!(pixels[4..].iter().all(|byte| *byte == 0), "left-over memory shows at the edges of images");
}

#[test]
fn a_new_buffer_is_empty_and_the_last_write_wins() {
    // Alpha comes from memory nobody wrote: 0, so the quad adds light and hides nothing.
    let Some(quads) = Quads::new(&[quad([0.0, 0.0, 1.0, 1.0], GREEN)]) else { return };
    let bytes = |values: &[f32]| values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
    quads.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
    let blank = quads.with_blank_quads();
    blank.queue.write_buffer(&blank.quads, 8, &bytes(&[1.0, 1.0, 0.25]));
    blank.queue.write_buffer(&blank.quads, 16, &bytes(&[0.5]));
    blank.queue.write_buffer(&blank.quads, 16, &bytes(&[1.0]));
    assert_eq!(draw(&blank, blank.encode(once(0..1)))(9, 9), [255, 0, 255, 255]);
}
