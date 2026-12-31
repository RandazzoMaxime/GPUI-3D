//! Three effects over one scene: ambient occlusion, depth of field and bloom.
//!
//! The scene is drawn once into light, normals and depth. Every effect after that is a
//! fullscreen pass with the same four inputs, so adding one is a shader and one line in
//! `render`.

use gpui3d_shell::gpu::{
    DEPTH_FORMAT, Gpu, HDR_FORMAT, PipelineSpec, Target, bind, depth_texture, layout, sampler, texture,
};
use gpui3d_shell::{OrbitCamera, Renderer, Scene, Slider, Surface, wgpu};

/// `SLICES * RINGS * 6` and `SIDE²` in the shader.
const BALL_VERTICES: u32 = 28 * 16 * 6;
const BALLS: u32 = 13 * 13;
/// Sizes of the bloom, each half the one before.
const BLOOM_LEVELS: usize = 5;

struct Targets {
    size: (u32, u32),
    light: Target,
    normal: Target,
    depth: Target,
    ambient: Target,
    occluded: Target,
    focused: Target,
    shrunk: Vec<Target>,
    grown: Vec<Target>,
}

impl Targets {
    fn new(gpu: &Gpu, size: (u32, u32)) -> Self {
        let hdr = |label, divisor: u32| gpu.target(label, (size.0 / divisor, size.1 / divisor), HDR_FORMAT, 1);
        let chain = |label| (1..=BLOOM_LEVELS).map(|level| hdr(label, 1 << level)).collect();
        Self {
            size,
            light: hdr("light", 1),
            normal: hdr("normal", 1),
            depth: gpu.target("depth", size, DEPTH_FORMAT, 1),
            ambient: hdr("ambient", 2),
            occluded: hdr("occluded", 1),
            focused: hdr("focused", 1),
            shrunk: chain("bloom down"),
            grown: chain("bloom up"),
        }
    }
}

pub struct PostFx {
    gpu: Gpu,
    balls: wgpu::RenderPipeline,
    floor: wgpu::RenderPipeline,
    ssao: wgpu::RenderPipeline,
    occlude: wgpu::RenderPipeline,
    dof: wgpu::RenderPipeline,
    bright: wgpu::RenderPipeline,
    shrink: wgpu::RenderPipeline,
    grow: wgpu::RenderPipeline,
    finish: wgpu::RenderPipeline,
    inputs: wgpu::BindGroupLayout,
    linear: wgpu::Sampler,
    targets: Option<Targets>,
}

impl PostFx {
    /// One effect: read `image`, `extra` and the depth, write `target`.
    fn effect(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        [image, extra, depth]: [&Target; 3],
        target: &wgpu::TextureView,
    ) {
        let group = bind(
            &self.gpu.device,
            &self.inputs,
            &[
                wgpu::BindingResource::TextureView(&image.view),
                wgpu::BindingResource::TextureView(&extra.view),
                wgpu::BindingResource::TextureView(&depth.view),
                wgpu::BindingResource::Sampler(&self.linear),
            ],
        );
        self.gpu.fullscreen(encoder, target, pipeline, Some(&group));
    }

    fn draw_scene(&self, encoder: &mut wgpu::CommandEncoder, t: &Targets) {
        let mut pass = self.gpu.pass(encoder, &[&t.light.view, &t.normal.view], None, Some(&t.depth.view));
        pass.set_pipeline(&self.balls);
        pass.draw(0..BALL_VERTICES, 0..BALLS);
        pass.set_pipeline(&self.floor);
        pass.draw(0..6, 0..1);
    }

    fn bloom(&self, encoder: &mut wgpu::CommandEncoder, t: &Targets) {
        self.effect(encoder, &self.bright, [&t.focused, &t.focused, &t.depth], &t.shrunk[0].view);
        for level in 1..BLOOM_LEVELS {
            let source = &t.shrunk[level - 1];
            self.effect(encoder, &self.shrink, [source, source, &t.depth], &t.shrunk[level].view);
        }
        for level in (0..BLOOM_LEVELS - 1).rev() {
            let smaller = if level == BLOOM_LEVELS - 2 { &t.shrunk[level + 1] } else { &t.grown[level + 1] };
            self.effect(encoder, &self.grow, [smaller, &t.shrunk[level], &t.depth], &t.grown[level].view);
        }
    }
}

impl Renderer for PostFx {
    fn new(surface: &Surface) -> Self {
        let gpu = Gpu::new(surface);
        let scene = gpu.shader("postfx scene", include_str!("scene.wgsl"));
        let solid = |vertex| {
            gpu.pipeline(&PipelineSpec {
                vertex,
                depth: true,
                ..PipelineSpec::new(&scene, "scene_fs", &[HDR_FORMAT, HDR_FORMAT])
            })
        };
        let (balls, floor) = (solid("ball_vs"), solid("floor_vs"));

        let flat = || texture(wgpu::TextureViewDimension::D2);
        let inputs = layout(&gpu.device, &[flat(), flat(), depth_texture(), sampler()]);
        let effects = gpu.shader("postfx effects", include_str!("effects.wgsl"));
        let effect = |fragment, format| {
            gpu.pipeline(&PipelineSpec { groups: &[&inputs], ..PipelineSpec::new(&effects, fragment, &[format]) })
        };
        Self {
            balls,
            floor,
            ssao: effect("ssao_fs", HDR_FORMAT),
            occlude: effect("occlude_fs", HDR_FORMAT),
            dof: effect("dof_fs", HDR_FORMAT),
            bright: effect("bright_fs", HDR_FORMAT),
            shrink: effect("shrink_fs", HDR_FORMAT),
            grow: effect("grow_fs", HDR_FORMAT),
            finish: effect("final_fs", surface.format()),
            linear: gpu.sampler(),
            inputs,
            gpu,
            targets: None,
        }
    }

    fn render(&mut self, surface: &Surface, scene: &Scene) -> bool {
        let Some((back, size)) = surface.back_view_with_size() else { return false };
        self.gpu.update(scene, size);
        if self.targets.as_ref().is_none_or(|targets| targets.size != size) {
            self.targets = Some(Targets::new(&self.gpu, size));
        }
        let Some(t) = &self.targets else { return false };

        let mut encoder = self.gpu.encoder();
        self.draw_scene(&mut encoder, t);
        self.effect(&mut encoder, &self.ssao, [&t.light, &t.normal, &t.depth], &t.ambient.view);
        self.effect(&mut encoder, &self.occlude, [&t.light, &t.ambient, &t.depth], &t.occluded.view);
        self.effect(&mut encoder, &self.dof, [&t.occluded, &t.occluded, &t.depth], &t.focused.view);
        self.bloom(&mut encoder, t);
        self.effect(&mut encoder, &self.finish, [&t.focused, &t.grown[0], &t.depth], &back);
        self.gpu.publish(surface, encoder)
    }

    fn sliders() -> &'static [Slider] {
        const SLIDERS: &[Slider] = &[
            Slider::new("Ambient occlusion", 0.0, 1.0, 0.9),
            Slider::new("Focus distance", 1.5, 14.0, 5.0),
            Slider::new("Aperture", 0.0, 2.0, 0.8),
            Slider::new("Bloom", 0.0, 2.0, 0.8),
        ];
        SLIDERS
    }

    fn camera() -> OrbitCamera {
        OrbitCamera { pitch: 0.3, distance: 5.5, target: [0.0, 0.3, 0.0], min_pitch: 0.05, ..Default::default() }
    }
}
