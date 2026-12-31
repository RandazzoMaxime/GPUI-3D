// Shared by the draw test and the benchmark: a device, and instanced quads in a texture.
use gpui3d_native_gpu as wgpu;
use wgpu::util::DeviceExt as _;

pub const SIDE: u32 = 256;

const SHADER: &str = "
struct Quad { rect: vec4<f32>, color: vec4<f32> }
@group(0) @binding(0) var<storage, read> quads: array<Quad>;
struct Out { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> }
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Out {
    let corner = vec2<f32>(f32(v & 1u), f32(v >> 1u));
    let p = quads[i].rect.xy + corner * quads[i].rect.zw;
    return Out(vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), quads[i].color);
}
@fragment fn fs(in: Out) -> @location(0) vec4<f32> { return in.color; }";

pub struct Quads {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    #[allow(dead_code)] // The benchmark does not write to it.
    pub quads: wgpu::Buffer,
    pub target: wgpu::Texture,
    layout: wgpu::BindGroupLayout,
    group: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
}

/// `None` without a GPU for this API, which is an error when `GPUI3D_REQUIRE_GPU` is set.
pub fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all())).into_iter().next();
    if let Some(reason) = instance.unavailable() {
        assert!(std::env::var_os("GPUI3D_REQUIRE_GPU").is_none(), "no GPU for this API: {reason}");
        eprintln!("no GPU for this API: {reason}");
    }
    let adapter = adapter?;
    let info = adapter.get_info();
    eprintln!("{:?}: {} ({})", info.backend, info.name, info.driver);
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

pub fn pipeline(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("quads"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("quads"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl Quads {
    /// Each quad is x, y, width, height (0..1, y down), then a colour.
    pub fn new(quads: &[[f32; 8]]) -> Option<Self> {
        let (device, queue) = device()?;
        let bytes: Vec<u8> = quads.iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
        let quads = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quads"),
            contents: &bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        Some(Self::with_buffer(device, queue, quads))
    }

    /// The same scene over a buffer nobody wrote to.
    #[allow(dead_code)] // The benchmark has no use for it.
    pub fn with_blank_quads(self) -> Self {
        let quads = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("blank"),
            size: self.quads.size(),
            usage: self.quads.usage(),
            mapped_at_creation: false,
        });
        let (device, queue) = (self.device.clone(), self.queue.clone());
        // Free the old memory first: the driver may hand the same back.
        drop(self);
        Self::with_buffer(device, queue, quads)
    }

    fn with_buffer(device: wgpu::Device, queue: wgpu::Queue, quads: wgpu::Buffer) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: quads.as_entire_binding() }],
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("target"),
            size: wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let pipeline = pipeline(&device, &layout);
        Self { device, queue, quads, target, layout, group, pipeline }
    }

    #[allow(dead_code)] // The test makes no second pipeline.
    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// Clear, then one draw per instance range.
    pub fn encode(&self, draws: impl IntoIterator<Item = std::ops::Range<u32>>) -> wgpu::CommandEncoder {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let view = self.target.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 1.0, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        for instances in draws {
            pass.draw(0..4, instances);
        }
        drop(pass);
        encoder
    }
}
