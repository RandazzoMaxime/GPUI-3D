//! Your 3D engine. `new` makes the GPU resources, `render` draws one frame.
//! It runs on its own thread: nothing here can slow the interface down.

use gpui3d_shell::gpu::{Gpu, PipelineSpec};
use gpui3d_shell::{Renderer, Scene, Slider, Surface, wgpu};

/// Positions in `sliders`, for `Viewport::set_param` and `param(i)` in the shader.
pub const SHAPE: usize = 0;
pub const SPIN: usize = 1;

pub struct Shapes {
    gpu: Gpu,
    pipeline: wgpu::RenderPipeline,
}

impl Renderer for Shapes {
    fn new(surface: &Surface) -> Self {
        let gpu = Gpu::new(surface);
        let shader = gpu.shader("shapes", include_str!("engine.wgsl"));
        let pipeline = gpu.pipeline(&PipelineSpec::new(&shader, "shapes_fs", &[surface.format()]));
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
        const SLIDERS: &[Slider] = &[Slider::new("Shape", 0.0, 2.0, 1.0), Slider::new("Spin", 0.0, 1.0, 1.0)];
        SLIDERS
    }
}
