//! 200,000 stars orbiting in a compute shader, on the device that draws the UI.
//!
//! The buffer never leaves the GPU: `seed` fills it, `move_stars` steps it, and the vertex
//! shader reads it.

use gpui3d_shell::gpu::{Gpu, HDR_FORMAT, PipelineSpec, Target, bind, layout, sampler, storage, texture};
use gpui3d_shell::{OrbitCamera, Renderer, Scene, Slider, Surface, wgpu};

const STARS: u32 = 200_000;
const WORKGROUP: u32 = 256;
/// `Star` in the shaders: two `vec4<f32>`.
const STAR_BYTES: u64 = 32;

pub struct Galaxy {
    gpu: Gpu,
    step: wgpu::ComputePipeline,
    draw: wgpu::RenderPipeline,
    develop: wgpu::RenderPipeline,
    moved: wgpu::BindGroup,
    drawn: wgpu::BindGroup,
    light_layout: wgpu::BindGroupLayout,
    linear: wgpu::Sampler,
    light: Option<(Target, wgpu::BindGroup)>,
}

impl Renderer for Galaxy {
    fn new(surface: &Surface) -> Self {
        let gpu = Gpu::new(surface);
        let stars = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stars"),
            size: u64::from(STARS) * STAR_BYTES,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let write = layout(&gpu.device, &[storage(false)]);
        let read = layout(&gpu.device, &[storage(true)]);
        let light_layout = layout(&gpu.device, &[texture(wgpu::TextureViewDimension::D2), sampler()]);

        let physics = gpu.shader("galaxy physics", include_str!("galaxy.wgsl"));
        let seed = gpu.compute(&physics, "seed", &[&write]);
        let step = gpu.compute(&physics, "move_stars", &[&write]);
        let shader = gpu.shader("galaxy stars", include_str!("draw.wgsl"));
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let draw = gpu.pipeline(&PipelineSpec {
            vertex: "star_vs",
            groups: &[&read],
            blend: Some(wgpu::BlendState { color: add, alpha: add }),
            ..PipelineSpec::new(&shader, "star_fs", &[HDR_FORMAT])
        });
        let film = gpu.shader("galaxy film", include_str!("develop.wgsl"));
        let develop = gpu.pipeline(&PipelineSpec {
            groups: &[&light_layout],
            ..PipelineSpec::new(&film, "develop_fs", &[surface.format()])
        });

        let moved = bind(&gpu.device, &write, &[stars.as_entire_binding()]);
        let drawn = bind(&gpu.device, &read, &[stars.as_entire_binding()]);
        let mut encoder = gpu.encoder();
        gpu.dispatch(&mut encoder, &seed, &moved, STARS.div_ceil(WORKGROUP));
        gpu.queue.submit([encoder.finish()]);
        let linear = gpu.sampler();
        Self { gpu, step, draw, develop, moved, drawn, light_layout, linear, light: None }
    }

    fn render(&mut self, surface: &Surface, scene: &Scene) -> bool {
        let Some((back, size)) = surface.back_view_with_size() else { return false };
        let gpu = &self.gpu;
        gpu.update(scene, size);
        if self.light.as_ref().is_none_or(|(light, _)| light.size != size) {
            let light = gpu.target("light", size, HDR_FORMAT, 1);
            let resources =
                [wgpu::BindingResource::TextureView(&light.view), wgpu::BindingResource::Sampler(&self.linear)];
            let group = bind(&gpu.device, &self.light_layout, &resources);
            self.light = Some((light, group));
        }
        let Some((light, light_group)) = &self.light else { return false };

        let mut encoder = gpu.encoder();
        gpu.dispatch(&mut encoder, &self.step, &self.moved, STARS.div_ceil(WORKGROUP));
        {
            let mut pass = gpu.pass(&mut encoder, &[&light.view], None, None);
            pass.set_pipeline(&self.draw);
            pass.set_bind_group(1, &self.drawn, &[]);
            pass.draw(0..6, 0..STARS);
        }
        gpu.fullscreen(&mut encoder, &back, &self.develop, Some(light_group));
        gpu.publish(surface, encoder)
    }

    fn sliders() -> &'static [Slider] {
        const SLIDERS: &[Slider] = &[
            Slider::new("Time speed", -2.0, 3.0, 0.6),
            Slider::new("Star size", 0.8, 5.0, 1.8),
            Slider::new("Exposure", 0.05, 1.5, 0.35),
        ];
        SLIDERS
    }

    fn camera() -> OrbitCamera {
        OrbitCamera { pitch: 0.6, distance: 3.6, ..Default::default() }
    }
}
