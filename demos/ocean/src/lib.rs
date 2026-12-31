//! An endless ocean at sunset, in one fullscreen fragment shader and no mesh.

use gpui3d_shell::gpu::{Gpu, PipelineSpec};
use gpui3d_shell::{OrbitCamera, Renderer, Scene, Slider, Surface, wgpu};

pub struct Ocean {
    gpu: Gpu,
    pipeline: wgpu::RenderPipeline,
}

impl Renderer for Ocean {
    fn new(surface: &Surface) -> Self {
        let gpu = Gpu::new(surface);
        let shader = gpu.shader("ocean", include_str!("ocean.wgsl"));
        let pipeline = gpu.pipeline(&PipelineSpec::new(&shader, "ocean_fs", &[surface.format()]));
        Self { gpu, pipeline }
    }

    fn render(&mut self, surface: &Surface, scene: &Scene) -> bool {
        let Some((back, size)) = surface.back_view_with_size() else { return false };
        self.gpu.update(scene, size);
        let mut encoder = self.gpu.encoder();
        self.gpu.fullscreen(&mut encoder, &back, &self.pipeline, None);
        self.gpu.publish(surface, encoder)
    }

    fn sliders() -> &'static [Slider] {
        const SLIDERS: &[Slider] = &[
            Slider::new("Swell", 0.1, 2.5, 1.1),
            Slider::new("Glow in the crests", 0.0, 2.0, 1.0),
            Slider::new("Foam", 0.0, 1.0, 0.5),
        ];
        SLIDERS
    }

    fn camera() -> OrbitCamera {
        OrbitCamera {
            yaw: 0.35,
            pitch: 0.12,
            distance: 6.0,
            target: [0.0, 1.0, 0.0],
            min_pitch: 0.02,
            ..Default::default()
        }
    }
}
