//! What every wgpu engine rewrites: globals, pipelines, render targets, passes.
//!
//! Plain functions over plain wgpu objects: take what helps, ignore the rest.

use wgpu::util::DeviceExt as _;

use crate::{Scene, Surface};

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Most sliders a shader can read with `param(i)`.
pub const MAX_PARAMS: usize = 8;

/// Mirror of `Globals` in `prelude.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: [f32; 16],
    inv_view_proj: [f32; 16],
    view: [f32; 16],
    eye: [f32; 3],
    time: f32,
    resolution: [f32; 2],
    near: f32,
    far: f32,
    params: [f32; MAX_PARAMS],
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    globals: wgpu::Buffer,
    globals_layout: wgpu::BindGroupLayout,
    globals_group: wgpu::BindGroup,
}

/// A texture to render into, then sample.
pub struct Target {
    pub view: wgpu::TextureView,
    pub size: (u32, u32),
}

/// A pipeline over [`Gpu::shader`]. Start from [`PipelineSpec::new`] and change what differs.
pub struct PipelineSpec<'a> {
    pub shader: &'a wgpu::ShaderModule,
    pub vertex: &'a str,
    pub fragment: &'a str,
    pub formats: &'a [wgpu::TextureFormat],
    /// Layouts of `@group(1)` and up; `@group(0)` is the globals.
    pub groups: &'a [&'a wgpu::BindGroupLayout],
    pub blend: Option<wgpu::BlendState>,
    /// Depth test and write, in [`DEPTH_FORMAT`].
    pub depth: bool,
    pub samples: u32,
}

impl<'a> PipelineSpec<'a> {
    /// A fullscreen pass: no depth, no blending.
    pub fn new(shader: &'a wgpu::ShaderModule, fragment: &'a str, formats: &'a [wgpu::TextureFormat]) -> Self {
        Self { shader, vertex: "fullscreen", fragment, formats, groups: &[], blend: None, depth: false, samples: 1 }
    }
}

impl Gpu {
    pub fn new(surface: &Surface) -> Self {
        let (device, queue) = (surface.device().clone(), surface.queue().clone());
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_layout = layout(&device, &[uniform()]);
        let globals_group = bind(&device, &globals_layout, &[globals.as_entire_binding()]);
        Self { device, queue, globals, globals_layout, globals_group }
    }

    /// Send the camera, time and sliders of `scene` to the shaders.
    pub fn update(&self, scene: &Scene, (width, height): (u32, u32)) {
        let view_proj = scene.view_proj(width, height);
        let mut params = [0.0; MAX_PARAMS];
        for (slot, value) in params.iter_mut().zip(&scene.params) {
            *slot = *value;
        }
        let globals = Globals {
            view_proj: view_proj.to_cols_array(),
            inv_view_proj: view_proj.inverse().to_cols_array(),
            view: scene.view().to_cols_array(),
            eye: scene.camera.eye().to_array(),
            time: scene.time,
            resolution: [width as f32, height as f32],
            near: crate::NEAR,
            far: crate::FAR,
            params,
        };
        self.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
    }

    /// WGSL with `prelude.wgsl` in front.
    pub fn shader(&self, label: &str, source: &str) -> wgpu::ShaderModule {
        self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(with_prelude(source).into()),
        })
    }

    fn pipeline_layout(&self, groups: &[&wgpu::BindGroupLayout]) -> wgpu::PipelineLayout {
        let mut all = vec![Some(&self.globals_layout)];
        all.extend(groups.iter().map(|group| Some(*group)));
        self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &all,
            immediate_size: 0,
        })
    }

    pub fn pipeline(&self, spec: &PipelineSpec<'_>) -> wgpu::RenderPipeline {
        let targets: Vec<_> = (spec.formats.iter())
            .map(|format| {
                Some(wgpu::ColorTargetState { format: *format, blend: spec.blend, write_mask: wgpu::ColorWrites::ALL })
            })
            .collect();
        self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(spec.fragment),
            layout: Some(&self.pipeline_layout(spec.groups)),
            vertex: wgpu::VertexState {
                module: spec.shader,
                entry_point: Some(spec.vertex),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: spec.depth.then(|| wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: spec.samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: spec.shader,
                entry_point: Some(spec.fragment),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    pub fn compute(
        &self,
        shader: &wgpu::ShaderModule,
        entry: &str,
        groups: &[&wgpu::BindGroupLayout],
    ) -> wgpu::ComputePipeline {
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&self.pipeline_layout(groups)),
            module: shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    pub fn target(&self, label: &str, size: (u32, u32), format: wgpu::TextureFormat, samples: u32) -> Target {
        let size = (size.0.max(1), size.1.max(1));
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        if samples == 1 {
            usage |= wgpu::TextureUsages::TEXTURE_BINDING;
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Target { view: texture.create_view(&Default::default()), size }
    }

    /// `size³` density values, one byte each, as a filterable 3D texture.
    pub fn volume(&self, size: [u32; 3], voxels: &[u8]) -> wgpu::TextureView {
        let desc = wgpu::TextureDescriptor {
            label: Some("volume"),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: size[2] },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        self.device
            .create_texture_with_data(&self.queue, &desc, wgpu::wgt::TextureDataOrder::LayerMajor, voxels)
            .create_view(&Default::default())
    }

    /// Linear filtering, clamped to the edge.
    pub fn sampler(&self) -> wgpu::Sampler {
        self.device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        })
    }

    pub fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&Default::default())
    }

    /// Start a pass over `color`, cleared, with the globals bound.
    pub fn pass<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        color: &[&wgpu::TextureView],
        resolve: Option<&wgpu::TextureView>,
        depth: Option<&wgpu::TextureView>,
    ) -> wgpu::RenderPass<'e> {
        let attachments: Vec<_> = (color.iter())
            .map(|view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: resolve,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &attachments,
            depth_stencil_attachment: depth.map(|view| wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_bind_group(0, &self.globals_group, &[]);
        pass
    }

    /// One fullscreen pass, start to end.
    pub fn fullscreen(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        pipeline: &wgpu::RenderPipeline,
        group: Option<&wgpu::BindGroup>,
    ) {
        let mut pass = self.pass(encoder, &[target], None, None);
        pass.set_pipeline(pipeline);
        if let Some(group) = group {
            pass.set_bind_group(1, group, &[]);
        }
        pass.draw(0..3, 0..1);
    }

    pub fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        group: &wgpu::BindGroup,
        workgroups: u32,
    ) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.globals_group, &[]);
        pass.set_bind_group(1, group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Submit and publish the frame. Always `true`: the return value of `Renderer::render`.
    pub fn publish(&self, surface: &Surface, encoder: wgpu::CommandEncoder) -> bool {
        surface.present_synced_silent(self.queue.submit([encoder.finish()]));
        true
    }
}

pub fn with_prelude(source: &str) -> String {
    format!("{}\n{source}", include_str!("prelude.wgsl"))
}

// --- Bind groups: binding i is entry i, visible from every stage -----------------------------

pub fn uniform() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

pub fn storage(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

pub fn texture(view_dimension: wgpu::TextureViewDimension) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension,
        multisampled: false,
    }
}

/// A depth texture, read with `textureLoad`.
pub fn depth_texture() -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Depth,
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    }
}

pub fn sampler() -> wgpu::BindingType {
    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
}

pub fn layout(device: &wgpu::Device, bindings: &[wgpu::BindingType]) -> wgpu::BindGroupLayout {
    // A writable buffer cannot be visible from the vertex stage. `ShaderStages::all()` would
    // also name the mesh and ray tracing stages, which few GPUs have.
    let writes = (bindings.iter()).any(|binding| *binding == storage(false));
    let visibility = match writes {
        true => wgpu::ShaderStages::COMPUTE,
        false => wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
    };
    let entries: Vec<_> = (bindings.iter().enumerate())
        .map(|(binding, ty)| wgpu::BindGroupLayoutEntry { binding: binding as u32, visibility, ty: *ty, count: None })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries })
}

pub fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    resources: &[wgpu::BindingResource<'_>],
) -> wgpu::BindGroup {
    let entries: Vec<_> = (resources.iter().enumerate())
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding: binding as u32, resource: resource.clone() })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
}
