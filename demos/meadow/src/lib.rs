//! A meadow in cel shading: wind gusts cross the hills and bend every blade of grass.
//!
//! No mesh and no texture. Each vertex shader builds its shape from the vertex and instance
//! numbers, so the whole scene is this file and `meadow.wgsl`.

use gpui3d_shell::gpu::{DEPTH_FORMAT, Gpu, PipelineSpec, Target};
use gpui3d_shell::{OrbitCamera, Renderer, Scene, Slider, Surface, wgpu};

const SAMPLES: u32 = 4;
const BLADES: u32 = 90_000;
const BLADE_VERTICES: u32 = 18;
/// `GRID² * 6` in the shader.
const GROUND_VERTICES: u32 = 96 * 96 * 6;
/// `RINGS * SLICES * 6` in the shader.
const BALL_VERTICES: u32 = 10 * 14 * 6;
/// Trees times `PUFFS`.
const PUFFS: u32 = 9 * 7;

pub struct Meadow {
    gpu: Gpu,
    ground: wgpu::RenderPipeline,
    grass: wgpu::RenderPipeline,
    trees: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    /// Multisampled colour and depth, at the size of the surface.
    targets: Option<(Target, Target)>,
}

impl Renderer for Meadow {
    fn new(surface: &Surface) -> Self {
        let gpu = Gpu::new(surface);
        let shader = gpu.shader("meadow", include_str!("meadow.wgsl"));
        let formats = [surface.format()];
        let pipeline = |vertex, fragment| {
            gpu.pipeline(&PipelineSpec {
                vertex,
                depth: true,
                samples: SAMPLES,
                ..PipelineSpec::new(&shader, fragment, &formats)
            })
        };
        Self {
            ground: pipeline("ground_vs", "ground_fs"),
            grass: pipeline("grass_vs", "grass_fs"),
            trees: pipeline("tree_vs", "tree_fs"),
            sky: pipeline("sky_vs", "sky_fs"),
            gpu,
            targets: None,
        }
    }

    fn render(&mut self, surface: &Surface, scene: &Scene) -> bool {
        let Some((back, size)) = surface.back_view_with_size() else { return false };
        let gpu = &self.gpu;
        gpu.update(scene, size);
        if self.targets.as_ref().is_none_or(|(color, _)| color.size != size) {
            self.targets = Some((
                gpu.target("meadow color", size, surface.format(), SAMPLES),
                gpu.target("meadow depth", size, DEPTH_FORMAT, SAMPLES),
            ));
        }
        let Some((color, depth)) = &self.targets else { return false };

        let mut encoder = gpu.encoder();
        {
            let mut pass = gpu.pass(&mut encoder, &[&color.view], Some(&back), Some(&depth.view));
            pass.set_pipeline(&self.trees);
            pass.draw(0..BALL_VERTICES, 0..PUFFS);
            pass.set_pipeline(&self.grass);
            pass.draw(0..BLADE_VERTICES, 0..(BLADES as f32 * scene.params[3]) as u32);
            pass.set_pipeline(&self.ground);
            pass.draw(0..GROUND_VERTICES, 0..1);
            // Last, so it only shades what nothing else covers.
            pass.set_pipeline(&self.sky);
            pass.draw(0..3, 0..1);
        }
        gpu.publish(surface, encoder)
    }

    fn sliders() -> &'static [Slider] {
        const SLIDERS: &[Slider] = &[
            Slider::new("Wind", 0.0, 1.5, 0.8),
            Slider::new("Grass height", 0.2, 1.4, 0.65),
            Slider::new("Tones", 1.0, 8.0, 3.0),
            Slider::new("Grass density", 0.05, 1.0, 1.0),
        ];
        SLIDERS
    }

    fn camera() -> OrbitCamera {
        OrbitCamera {
            yaw: 0.9,
            pitch: 0.16,
            distance: 7.5,
            target: [0.0, 1.5, 0.0],
            min_pitch: 0.06,
            max_distance: 24.0,
        }
    }
}
