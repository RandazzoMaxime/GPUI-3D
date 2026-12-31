//! Volume rendering: a 3D density texture, raymarched with shadows and a clip plane.
//!
//! The volume is generated. With the `image` feature it can be a scan instead: a folder of
//! grey slices, as CT, MRI and microscopy tools export them.

use gpui3d_shell::gpu::{Gpu, PipelineSpec, bind, layout, sampler, texture};
use gpui3d_shell::{OrbitCamera, Renderer, Scene, Slider, Surface, wgpu};

pub struct Volume {
    gpu: Gpu,
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
}

impl Renderer for Volume {
    fn new(surface: &Surface) -> Self {
        let gpu = Gpu::new(surface);
        let shader = gpu.shader("volume", include_str!("volume.wgsl"));
        let bindings = layout(&gpu.device, &[texture(wgpu::TextureViewDimension::D3), sampler()]);
        let pipeline = gpu.pipeline(&PipelineSpec {
            groups: &[&bindings],
            ..PipelineSpec::new(&shader, "volume_fs", &[surface.format()])
        });
        let (size, voxels) = load_slices().unwrap_or_else(|| ([SIDE as u32; 3], nebula()));
        let volume = gpu.volume(size, &voxels);
        let linear = gpu.sampler();
        let group = bind(
            &gpu.device,
            &bindings,
            &[wgpu::BindingResource::TextureView(&volume), wgpu::BindingResource::Sampler(&linear)],
        );
        Self { gpu, pipeline, group }
    }

    fn render(&mut self, surface: &Surface, scene: &Scene) -> bool {
        let Some((back, size)) = surface.back_view_with_size() else { return false };
        self.gpu.update(scene, size);
        let mut encoder = self.gpu.encoder();
        self.gpu.fullscreen(&mut encoder, &back, &self.pipeline, Some(&self.group));
        self.gpu.publish(surface, encoder)
    }

    fn sliders() -> &'static [Slider] {
        const SLIDERS: &[Slider] = &[
            Slider::new("Density", 2.0, 60.0, 26.0),
            Slider::new("Threshold", 0.0, 0.8, 0.22),
            Slider::new("Clip plane", 0.05, 1.0, 1.0),
            Slider::new("Steps", 24.0, 256.0, 96.0),
        ];
        SLIDERS
    }

    fn camera() -> OrbitCamera {
        OrbitCamera { distance: 2.7, ..Default::default() }
    }
}

const SIDE: usize = 96;

/// A folded shell around a bright core, from a few octaves of value noise.
fn nebula() -> Vec<u8> {
    let mut voxels = Vec::with_capacity(SIDE * SIDE * SIDE);
    for z in 0..SIDE {
        for y in 0..SIDE {
            for x in 0..SIDE {
                let p = [x, y, z].map(|i| i as f32 / (SIDE - 1) as f32 * 2.0 - 1.0);
                let radius = p.iter().map(|c| c * c).sum::<f32>().sqrt();
                let noise = fbm(p.map(|c| c * 2.6 + 5.0));
                let shell = 1.0 - ((radius - 0.62 + (noise - 0.5) * 0.7).abs() * 5.0).min(1.0);
                let core = (1.0 - radius * 2.6).max(0.0);
                let edge = ((1.0 - radius) * 6.0).clamp(0.0, 1.0);
                let density = (shell * noise * 1.1 + core * 1.3) * edge;
                voxels.push((density.clamp(0.0, 1.0) * 255.0) as u8);
            }
        }
    }
    voxels
}

fn fbm(p: [f32; 3]) -> f32 {
    (0..4).map(|octave| noise(p.map(|c| c * f32::from(1u8 << octave))) * 0.5f32.powi(octave + 1)).sum::<f32>() / 0.9375
}

/// Value noise: random corners, smoothly interpolated.
fn noise(p: [f32; 3]) -> f32 {
    let cell = p.map(|c| c.floor() as i32);
    let fade = [0, 1, 2].map(|i| {
        let t = p[i] - cell[i] as f32;
        t * t * (3.0 - 2.0 * t)
    });
    (0..8)
        .map(|corner| {
            let offset = [corner & 1, corner >> 1 & 1, corner >> 2 & 1];
            let weight: f32 = (0..3).map(|i| if offset[i] == 1 { fade[i] } else { 1.0 - fade[i] }).product();
            weight * hash(cell[0] + offset[0], cell[1] + offset[1], cell[2] + offset[2])
        })
        .sum()
}

fn hash(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    h = (h ^ h >> 13).wrapping_mul(0x5bd1_e995);
    (h ^ h >> 15) as f32 / u32::MAX as f32
}

#[cfg(not(feature = "image"))]
fn load_slices() -> Option<([u32; 3], Vec<u8>)> {
    None
}

/// The folder named on the command line: its images in name order, all of one size.
#[cfg(feature = "image")]
fn load_slices() -> Option<([u32; 3], Vec<u8>)> {
    let folder = std::env::args_os().nth(1)?;
    match gpui3d_shell::slices::read(folder.as_ref()) {
        Ok(volume) => Some(volume),
        Err(error) => {
            eprintln!("{}: {error}; showing the generated volume", folder.display());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nebula_fills_its_cube_and_fades_at_the_edge() {
        let voxels = nebula();
        assert_eq!(voxels.len(), SIDE.pow(3));
        assert_eq!(voxels[0], 0, "a corner is outside the sphere");
        let centre = SIDE / 2 * (SIDE * SIDE + SIDE + 1);
        assert!(voxels[centre] > 200, "the core is bright");
    }
}
