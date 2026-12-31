//! The wgpu-shaped types, over the one backend compiled in.

use std::future::{Future, ready};
use std::ops::{Deref, Range, RangeBounds};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

pub use naga;
use parking_lot::Mutex;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
pub use wgpu_types::{
    AdapterInfo, AddressMode, Backend, BackendOptions, Backends, BindGroupLayoutEntry, BindingType, BlendState,
    BufferBindingType, BufferUsages, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT, Color, ColorTargetState,
    ColorWrites, CompositeAlphaMode, DeviceLostReason, DeviceType, DynamicOffset, ExperimentalFeatures, Extent3d,
    Features, FilterMode, InstanceDescriptor, InstanceFlags, Limits, MapMode, MemoryBudgetThresholds, MultisampleState,
    Origin3d, PollError, PollStatus, PowerPreference, PresentMode, PrimitiveState, PrimitiveTopology,
    SamplerBindingType, ShaderStages, SurfaceCapabilities, SurfaceColorSpace, TexelCopyBufferLayout, TextureAspect,
    TextureComponentSwizzle, TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureViewDimension,
};

use crate::hal::{self, Gpu};
use crate::shader;
use crate::{GpuSpecs, NativeDevice, NativeTexture, PresentPolicy};

#[cfg(all(feature = "metal", target_os = "macos"))]
type Native = crate::metal::MetalGpu;
#[cfg(all(feature = "dx12", windows))]
type Native = crate::d3d12::D3d12Gpu;
#[cfg(all(feature = "vulkan", not(all(feature = "metal", target_os = "macos")), not(all(feature = "dx12", windows))))]
type Native = crate::vulkan::VulkanGpu;
#[cfg(all(feature = "opengl", windows, not(feature = "dx12"), not(feature = "vulkan")))]
type Native = crate::gl::GlGpu;

pub type Label<'a> = Option<&'a str>;
pub type DeviceDescriptor<'a> = wgpu_types::DeviceDescriptor<Label<'a>>;
pub type SamplerDescriptor<'a> = wgpu_types::SamplerDescriptor<Label<'a>>;
pub type CommandEncoderDescriptor<'a> = wgpu_types::CommandEncoderDescriptor<Label<'a>>;
pub type BufferDescriptor<'a> = wgpu_types::BufferDescriptor<Label<'a>>;
pub type TextureDescriptor<'a> = wgpu_types::TextureDescriptor<Label<'a>, &'a [TextureFormat]>;
pub type SurfaceConfiguration = wgpu_types::SurfaceConfiguration<Vec<TextureFormat>>;
pub type PollType = wgpu_types::PollType<SubmissionIndex>;
pub type Operations<V> = wgpu_types::Operations<V>;
pub type TexelCopyTextureInfo<'a> = wgpu_types::TexelCopyTextureInfo<&'a Texture>;
pub type TexelCopyBufferInfo<'a> = wgpu_types::TexelCopyBufferInfo<&'a Buffer>;
pub use wgpu_types::{LoadOp, StoreOp};

/// Never raised: a native call that fails logs or panics where it happens.
#[derive(Debug)]
pub struct Error(String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug)]
pub enum ErrorFilter {
    Validation,
    OutOfMemory,
    Internal,
}

/// There is one adapter: nothing to choose.
#[derive(Clone, Debug, Default)]
pub struct RequestAdapterOptions {}

/// See [`Error`].
pub struct ErrorScopeGuard(());

impl ErrorScopeGuard {
    pub fn pop(self) -> impl Future<Output = Option<Error>> {
        ready(None)
    }
}

// --- Instance, adapter, device ----------------------------------------------------------

/// The native device, opened on first use and shared by everything made from the instance.
#[derive(Clone)]
pub struct Instance {
    gpu: Arc<OnceLock<Result<Native, String>>>,
}

impl Instance {
    pub fn new(_desc: InstanceDescriptor) -> Self {
        Self { gpu: Arc::default() }
    }

    fn gpu(&self) -> Result<Native, Error> {
        self.gpu.get_or_init(|| Native::open().map_err(|error| format!("{error:#}"))).clone().map_err(Error)
    }

    /// Why there is no adapter, when there is none.
    pub fn unavailable(&self) -> Option<String> {
        self.gpu().err().map(|error| error.to_string())
    }

    /// The one adapter this build can use, or none (the reason is logged).
    pub fn enumerate_adapters(&self, _backends: Backends) -> impl Future<Output = Vec<Adapter>> {
        ready(match self.gpu() {
            Ok(gpu) => vec![Adapter { gpu }],
            Err(error) => {
                log::error!("{:?}: {error}", Native::BACKEND);
                Vec::new()
            }
        })
    }

    pub fn request_adapter(&self, _options: &RequestAdapterOptions) -> impl Future<Output = Result<Adapter, Error>> {
        ready(self.gpu().map(|gpu| Adapter { gpu }))
    }

    pub fn create_surface<'window>(
        &self,
        window: impl HasWindowHandle + HasDisplayHandle + Send + Sync + 'window,
    ) -> Result<Surface<'window>, Error> {
        Ok(Surface { gpu: self.gpu()?, window: Box::new(window), swapchain: Mutex::new(None) })
    }
}

#[derive(Clone)]
pub struct Adapter {
    gpu: Native,
}

impl Adapter {
    pub fn get_info(&self) -> AdapterInfo {
        let GpuSpecs { is_software_emulated, device_name, driver_name, driver_info } = self.gpu.gpu_specs();
        let kind = if is_software_emulated { DeviceType::Cpu } else { DeviceType::Other };
        let mut info = AdapterInfo::new(kind, Native::BACKEND);
        info.name = device_name;
        info.driver = driver_name;
        info.driver_info = driver_info;
        info
    }

    /// None: the renderer asks for nothing a native build does not do by construction.
    pub fn features(&self) -> Features {
        Features::empty()
    }

    pub fn limits(&self) -> Limits {
        Limits { min_uniform_buffer_offset_alignment: self.gpu.min_uniform_offset_alignment(), ..Limits::default() }
    }

    pub fn is_surface_supported(&self, _surface: &Surface<'_>) -> bool {
        true
    }

    pub fn request_device(&self, _desc: &DeviceDescriptor<'_>) -> impl Future<Output = Result<(Device, Queue), Error>> {
        let device = Device { gpu: self.gpu.clone(), limits: Arc::new(self.limits()) };
        ready(Ok((device, Queue { gpu: self.gpu.clone(), submissions: Arc::default() })))
    }
}

#[derive(Clone)]
pub struct Device {
    gpu: Native,
    limits: Arc<Limits>,
}

/// Clones are the same device; devices of two adapters are not.
impl PartialEq for Device {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.limits, &other.limits)
    }
}

impl Device {
    pub fn limits(&self) -> Limits {
        (*self.limits).clone()
    }

    pub fn features(&self) -> Features {
        Features::empty()
    }

    /// `Wait` waits for everything submitted. `Poll` has nothing to drive: each backend
    /// reclaims what the GPU finished at its next submission, and a readback is complete
    /// when `submit` returns.
    pub fn poll(&self, poll: PollType) -> Result<PollStatus, PollError> {
        if !matches!(poll, PollType::Poll) {
            self.gpu.wait();
        }
        Ok(PollStatus::QueueEmpty)
    }

    pub fn push_error_scope(&self, _filter: ErrorFilter) -> ErrorScopeGuard {
        ErrorScopeGuard(())
    }

    pub fn on_uncaptured_error(&self, _handler: Arc<dyn Fn(Error) + Send + Sync>) {}

    pub fn set_device_lost_callback(&self, _callback: impl Fn(DeviceLostReason, String) + Send + 'static) {}

    pub fn destroy(&self) {}

    pub fn create_buffer(&self, desc: &BufferDescriptor<'_>) -> Buffer {
        // Lisible par le CPU : seules les relectures de texture y écrivent.
        let storage = if desc.usage.contains(BufferUsages::MAP_READ) {
            Storage::Readback(Arc::new(Mutex::new(vec![0; desc.size as usize].into())))
        } else {
            Storage::Gpu(self.gpu.create_buffer(desc.label.unwrap_or(""), desc.size, buffer_usage(desc.usage)))
        };
        Buffer { storage, size: desc.size, usage: desc.usage }
    }

    pub(crate) fn buffer_with(&self, label: Label<'_>, contents: &[u8], usage: BufferUsages) -> Buffer {
        let buffer = self.gpu.create_buffer_init(label.unwrap_or(""), contents, buffer_usage(usage));
        Buffer { size: Native::buffer_size(&buffer), storage: Storage::Gpu(buffer), usage }
    }

    pub fn create_texture(&self, desc: &TextureDescriptor<'_>) -> Texture {
        let format = Native::format(desc.format)
            .unwrap_or_else(|| panic!("{:?} is not a format native backends handle", desc.format));
        let (width, height) = (desc.size.width.max(1), desc.size.height.max(1));
        let raw = self.gpu.create_texture(desc.label.unwrap_or(""), width, height, format, texture_usage(desc.usage));
        Texture { image: Image::Texture(raw), width, height, format: desc.format, usage: desc.usage }
    }

    /// Every sampler is linear and clamps to the edge, the only one the renderer asks for.
    pub fn create_sampler(&self, desc: &SamplerDescriptor<'_>) -> Sampler {
        Sampler(Arc::new(self.gpu.create_linear_sampler(desc.label.unwrap_or(""))))
    }

    pub fn create_shader_module(&self, desc: ShaderModuleDescriptor<'_>) -> ShaderModule {
        let ShaderSource::Wgsl(source) = &desc.source;
        ShaderModule(Arc::new(shader::ShaderModule::new(desc.label.unwrap_or("shader"), source)))
    }

    pub fn create_bind_group_layout(&self, desc: &BindGroupLayoutDescriptor<'_>) -> BindGroupLayout {
        let entries: Vec<_> = desc.entries.iter().map(layout_entry).collect();
        BindGroupLayout(Arc::new(self.gpu.create_bind_group_layout(desc.label.unwrap_or(""), &entries)))
    }

    pub fn create_bind_group(&self, desc: &BindGroupDescriptor<'_>) -> BindGroup {
        let entries: Vec<_> = (desc.entries.iter())
            .map(|entry| hal::BindEntry {
                binding: entry.binding,
                resource: match &entry.resource {
                    BindingResource::Buffer(binding) => hal::BindResource::Buffer {
                        buffer: binding.buffer.gpu(),
                        offset: binding.offset,
                        size: binding.size.map(u64::from),
                    },
                    BindingResource::TextureView(view) => hal::BindResource::Texture(view.raw()),
                    BindingResource::Sampler(sampler) => hal::BindResource::Sampler(sampler.0.as_ref()),
                },
            })
            .collect();
        BindGroup(self.gpu.create_bind_group(desc.label.unwrap_or(""), &desc.layout.0, &entries))
    }

    pub fn create_pipeline_layout(&self, desc: &PipelineLayoutDescriptor<'_>) -> PipelineLayout {
        PipelineLayout(desc.bind_group_layouts.iter().flatten().map(|layout| layout.0.clone()).collect())
    }

    pub fn create_render_pipeline(&self, desc: &RenderPipelineDescriptor<'_>) -> RenderPipeline {
        let label = desc.label.unwrap_or("pipeline");
        let fragment = desc.fragment.as_ref().unwrap_or_else(|| panic!("{label}: no fragment stage"));
        let target =
            (fragment.targets.first().and_then(Option::as_ref)).unwrap_or_else(|| panic!("{label}: no colour target"));
        let layouts: Vec<_> = desc.layout.iter().flat_map(|layout| layout.0.iter().map(Arc::as_ref)).collect();
        RenderPipeline(self.gpu.create_pipeline(&hal::PipelineDesc {
            label,
            shader: &desc.vertex.module.0,
            vertex_entry: desc.vertex.entry_point.unwrap_or("vs_main"),
            fragment_entry: fragment.entry_point.unwrap_or("fs_main"),
            topology: match desc.primitive.topology {
                PrimitiveTopology::TriangleStrip => hal::Topology::TriangleStrip,
                _ => hal::Topology::TriangleList,
            },
            layouts: &layouts,
            format: Native::format(target.format).unwrap_or_else(|| panic!("{label}: format {:?}", target.format)),
            blend: match target.blend {
                Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING) => hal::Blend::PremultipliedAlpha,
                _ => hal::Blend::Alpha,
            },
        }))
    }

    pub fn create_command_encoder(&self, desc: &CommandEncoderDescriptor<'_>) -> CommandEncoder {
        CommandEncoder { raw: self.gpu.create_encoder(desc.label.unwrap_or("")), readbacks: Vec::new() }
    }

    /// Clear the buffers of a surface an outside engine draws into, and leave them in the
    /// state [`NativeTexture`] promises.
    pub fn init_surface_textures(&self, textures: [&Texture; 3]) {
        self.gpu.init_external_textures(textures.map(Texture::raw));
    }

    /// The device and queue the UI draws with.
    pub fn native_device(&self) -> Option<NativeDevice> {
        self.gpu.native_device()
    }

    /// Hold this around every submission on the shared `VkQueue`, and while creating a
    /// context that shares with the UI's on OpenGL. The compositor takes it too.
    pub fn native_queue_lock(&self) -> parking_lot::MutexGuard<'_, ()> {
        self.gpu.queue_lock()
    }
}

// --- Resources ----------------------------------------------------------------------------

type HostMemory = Arc<Mutex<Arc<[u8]>>>;

#[derive(Clone)]
enum Storage {
    Gpu(<Native as Gpu>::Buffer),
    Readback(HostMemory),
}

#[derive(Clone)]
pub struct Buffer {
    storage: Storage,
    size: u64,
    usage: BufferUsages,
}

impl Buffer {
    fn gpu(&self) -> &<Native as Gpu>::Buffer {
        match &self.storage {
            Storage::Gpu(buffer) => buffer,
            Storage::Readback(_) => panic!("a MAP_READ buffer only receives texture copies"),
        }
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn usage(&self) -> BufferUsages {
        self.usage
    }

    pub fn as_entire_binding(&self) -> BindingResource<'_> {
        BindingResource::Buffer(BufferBinding { buffer: self, offset: 0, size: None })
    }

    pub fn slice(&self, range: impl RangeBounds<u64>) -> BufferSlice<'_> {
        use std::ops::Bound::{Excluded, Included, Unbounded};
        let start = match range.start_bound() {
            Included(start) => *start,
            Excluded(start) => start + 1,
            Unbounded => 0,
        };
        let end = match range.end_bound() {
            Included(end) => end + 1,
            Excluded(end) => *end,
            Unbounded => self.size,
        };
        BufferSlice { buffer: self, range: start as usize..end as usize }
    }

    pub fn unmap(&self) {}
}

#[derive(Clone)]
pub struct BufferSlice<'a> {
    buffer: &'a Buffer,
    range: Range<usize>,
}

impl BufferSlice<'_> {
    pub fn map_async(&self, _mode: MapMode, callback: impl FnOnce(Result<(), Error>) + Send + 'static) {
        callback(match self.buffer.storage {
            Storage::Readback(_) => Ok(()),
            Storage::Gpu(_) => Err(Error("the buffer is not MAP_READ".into())),
        });
    }

    pub fn get_mapped_range(&self) -> Result<BufferView, Error> {
        match &self.buffer.storage {
            Storage::Readback(memory) => Ok(BufferView { bytes: memory.lock().clone(), range: self.range.clone() }),
            Storage::Gpu(_) => Err(Error("the buffer is not MAP_READ".into())),
        }
    }
}

pub struct BufferView {
    bytes: Arc<[u8]>,
    range: Range<usize>,
}

impl Deref for BufferView {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes[self.range.clone()]
    }
}

/// An acquired swapchain image: a copy fills it, then it is presented.
type Frame = Arc<Mutex<Option<<Native as Gpu>::Frame>>>;

#[derive(Clone)]
enum Image {
    Texture(<Native as Gpu>::Texture),
    Frame(Frame),
}

#[derive(Clone)]
pub struct Texture {
    image: Image,
    width: u32,
    height: u32,
    format: TextureFormat,
    usage: TextureUsages,
}

impl Texture {
    fn raw(&self) -> &<Native as Gpu>::Texture {
        match &self.image {
            Image::Texture(texture) => texture,
            Image::Frame(_) => panic!("a swapchain image only receives a full copy"),
        }
    }

    pub fn create_view(&self, _desc: &TextureViewDescriptor<'_>) -> TextureView {
        TextureView { raw: Native::create_view(self.raw()), texture: self.clone() }
    }

    pub fn as_image_copy(&self) -> TexelCopyTextureInfo<'_> {
        TexelCopyTextureInfo { texture: self, mip_level: 0, origin: Origin3d::ZERO, aspect: TextureAspect::All }
    }

    pub fn destroy(&self) {}

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn size(&self) -> Extent3d {
        Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 }
    }

    pub fn depth_or_array_layers(&self) -> u32 {
        1
    }

    pub fn mip_level_count(&self) -> u32 {
        1
    }

    pub fn format(&self) -> TextureFormat {
        self.format
    }

    pub fn usage(&self) -> TextureUsages {
        self.usage
    }

    /// This texture for an outside engine, seen through `view`.
    pub fn native(&self, view: &TextureView) -> Option<NativeTexture> {
        Native::native_texture(self.raw(), &view.raw)
    }
}

#[derive(Clone)]
pub struct TextureView {
    raw: <Native as Gpu>::TextureView,
    texture: Texture,
}

impl TextureView {
    fn raw(&self) -> &<Native as Gpu>::TextureView {
        &self.raw
    }

    pub fn texture(&self) -> &Texture {
        &self.texture
    }
}

/// Views keep the format of their texture: `format` is there for the shape only.
#[derive(Clone, Debug, Default)]
pub struct TextureViewDescriptor<'a> {
    pub label: Label<'a>,
    pub format: Option<TextureFormat>,
    pub dimension: Option<TextureViewDimension>,
    pub usage: Option<TextureUsages>,
    pub aspect: TextureAspect,
    pub base_mip_level: u32,
    pub mip_level_count: Option<u32>,
    pub base_array_layer: u32,
    pub array_layer_count: Option<u32>,
    pub swizzle: TextureComponentSwizzle,
}

#[derive(Clone)]
pub struct Sampler(Arc<<Native as Gpu>::Sampler>);
#[derive(Clone)]
pub struct ShaderModule(Arc<shader::ShaderModule>);
#[derive(Clone)]
pub struct BindGroupLayout(Arc<<Native as Gpu>::BindGroupLayout>);
#[derive(Clone)]
pub struct BindGroup(<Native as Gpu>::BindGroup);
pub struct PipelineLayout(Vec<Arc<<Native as Gpu>::BindGroupLayout>>);
pub struct RenderPipeline(<Native as Gpu>::Pipeline);

pub struct ShaderModuleDescriptor<'a> {
    pub label: Label<'a>,
    pub source: ShaderSource<'a>,
}

pub enum ShaderSource<'a> {
    Wgsl(std::borrow::Cow<'a, str>),
}

pub struct BindGroupLayoutDescriptor<'a> {
    pub label: Label<'a>,
    pub entries: &'a [BindGroupLayoutEntry],
}

pub struct BindGroupDescriptor<'a> {
    pub label: Label<'a>,
    pub layout: &'a BindGroupLayout,
    pub entries: &'a [BindGroupEntry<'a>],
}

#[derive(Clone)]
pub struct BindGroupEntry<'a> {
    pub binding: u32,
    pub resource: BindingResource<'a>,
}

#[derive(Clone)]
pub enum BindingResource<'a> {
    Buffer(BufferBinding<'a>),
    TextureView(&'a TextureView),
    Sampler(&'a Sampler),
}

#[derive(Clone)]
pub struct BufferBinding<'a> {
    pub buffer: &'a Buffer,
    pub offset: u64,
    pub size: Option<std::num::NonZeroU64>,
}

pub struct PipelineLayoutDescriptor<'a> {
    pub label: Label<'a>,
    pub bind_group_layouts: &'a [Option<&'a BindGroupLayout>],
    pub immediate_size: u32,
}

#[derive(Clone, Debug, Default)]
pub struct PipelineCompilationOptions<'a>(std::marker::PhantomData<&'a ()>);

pub struct VertexState<'a> {
    pub module: &'a ShaderModule,
    pub entry_point: Option<&'a str>,
    pub compilation_options: PipelineCompilationOptions<'a>,
    /// Always empty: the renderer reads its instances from storage buffers.
    pub buffers: &'a [std::convert::Infallible],
}

pub struct FragmentState<'a> {
    pub module: &'a ShaderModule,
    pub entry_point: Option<&'a str>,
    pub compilation_options: PipelineCompilationOptions<'a>,
    pub targets: &'a [Option<ColorTargetState>],
}

pub struct RenderPipelineDescriptor<'a> {
    pub label: Label<'a>,
    pub layout: Option<&'a PipelineLayout>,
    pub vertex: VertexState<'a>,
    pub primitive: PrimitiveState,
    pub depth_stencil: Option<std::convert::Infallible>,
    pub multisample: MultisampleState,
    pub fragment: Option<FragmentState<'a>>,
    pub multiview_mask: Option<std::num::NonZeroU32>,
    pub cache: Option<std::convert::Infallible>,
}

// --- Commands -------------------------------------------------------------------------------

/// A texture copy into host memory, done right after the submission it was recorded in.
struct Readback {
    texture: Texture,
    origin: Origin3d,
    size: Extent3d,
    memory: HostMemory,
    layout: TexelCopyBufferLayout,
}

pub struct CommandEncoder {
    raw: <Native as Gpu>::Encoder,
    readbacks: Vec<Readback>,
}

pub struct CommandBuffer(CommandEncoder);

pub struct RenderPassColorAttachment<'a> {
    pub view: &'a TextureView,
    pub depth_slice: Option<u32>,
    pub resolve_target: Option<&'a TextureView>,
    pub ops: Operations<Color>,
}

#[derive(Default)]
pub struct RenderPassDescriptor<'a> {
    pub label: Label<'a>,
    pub color_attachments: &'a [Option<RenderPassColorAttachment<'a>>],
    pub depth_stencil_attachment: Option<std::convert::Infallible>,
    pub timestamp_writes: Option<std::convert::Infallible>,
    pub occlusion_query_set: Option<std::convert::Infallible>,
    pub multiview_mask: Option<std::num::NonZeroU32>,
}

impl CommandEncoder {
    pub fn begin_render_pass<'encoder>(&'encoder mut self, desc: &RenderPassDescriptor<'_>) -> RenderPass<'encoder> {
        let color = (desc.color_attachments.first().and_then(Option::as_ref)).expect("a pass has a colour target");
        RenderPass(Native::begin_pass(
            &mut self.raw,
            &hal::PassDesc {
                target: color.view.raw(),
                load: match color.ops.load {
                    LoadOp::Clear(Color { r, g, b, a }) => hal::LoadOp::Clear([r, g, b, a]),
                    _ => hal::LoadOp::Load,
                },
            },
        ))
    }

    pub fn copy_buffer_to_buffer(
        &mut self,
        source: &Buffer,
        source_offset: u64,
        destination: &Buffer,
        destination_offset: u64,
        size: impl Into<Option<u64>>,
    ) {
        let size = size.into().unwrap_or(source.size - source_offset);
        Native::copy_buffer_to_buffer(
            &mut self.raw,
            source.gpu(),
            source_offset,
            destination.gpu(),
            destination_offset,
            size,
        );
    }

    /// Copies start at the origin of both textures: the renderer's own always do.
    pub fn copy_texture_to_texture(
        &mut self,
        source: TexelCopyTextureInfo<'_>,
        destination: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        if source.origin != Origin3d::ZERO || destination.origin != Origin3d::ZERO {
            log::error!("native backends copy textures from their origin only; copy skipped");
            return;
        }
        match &destination.texture.image {
            Image::Texture(target) => {
                Native::copy_texture_to_texture(&mut self.raw, source.texture.raw(), target, size.width, size.height);
            }
            Image::Frame(frame) => {
                if let Some(frame) = frame.lock().as_ref() {
                    Native::copy_texture_to_frame(&mut self.raw, source.texture.raw(), frame);
                }
            }
        }
    }

    pub fn copy_texture_to_buffer(
        &mut self,
        source: TexelCopyTextureInfo<'_>,
        destination: TexelCopyBufferInfo<'_>,
        size: Extent3d,
    ) {
        let Storage::Readback(memory) = &destination.buffer.storage else {
            panic!("a texture is read back into a MAP_READ buffer");
        };
        self.readbacks.push(Readback {
            texture: source.texture.clone(),
            origin: source.origin,
            size,
            memory: memory.clone(),
            layout: destination.layout,
        });
    }

    /// The renderer uploads its atlas with [`Queue::write_texture`].
    pub fn copy_buffer_to_texture(
        &mut self,
        _source: TexelCopyBufferInfo<'_>,
        _destination: TexelCopyTextureInfo<'_>,
        _size: Extent3d,
    ) {
        log::error!("native backends upload textures through the queue; copy skipped");
    }

    pub fn finish(self) -> CommandBuffer {
        CommandBuffer(self)
    }
}

pub struct RenderPass<'encoder>(<Native as Gpu>::Pass<'encoder>);

impl RenderPass<'_> {
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        Native::set_pipeline(&mut self.0, &pipeline.0);
    }

    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[DynamicOffset],
    ) {
        if let Some(group) = group.into() {
            Native::set_bind_group(&mut self.0, index, &group.0, offsets);
        }
    }

    pub fn set_viewport(&mut self, x: f32, y: f32, width: f32, height: f32, _min_depth: f32, _max_depth: f32) {
        Native::set_viewport(&mut self.0, x, y, width, height);
    }

    pub fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
        Native::set_scissor_rect(&mut self.0, x, y, width, height);
    }

    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        Native::draw(&mut self.0, vertices, instances);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmissionIndex(u64);

#[derive(Clone)]
pub struct Queue {
    gpu: Native,
    submissions: Arc<AtomicU64>,
}

impl Queue {
    pub fn write_buffer(&self, buffer: &Buffer, offset: u64, data: &[u8]) {
        self.gpu.write_buffer(buffer.gpu(), offset, data);
    }

    pub fn write_texture(
        &self,
        destination: TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: TexelCopyBufferLayout,
        size: Extent3d,
    ) {
        let texture = destination.texture;
        let pixel = bytes_per_pixel(texture.format);
        let row = (size.width * pixel) as usize;
        let stride = layout.bytes_per_row.map_or(row, |stride| stride as usize);
        let data = &data[layout.offset as usize..];
        let packed: Vec<u8>;
        let data = if stride == row {
            &data[..row * size.height as usize]
        } else {
            packed = data.chunks(stride).take(size.height as usize).flat_map(|line| &line[..row]).copied().collect();
            &packed
        };
        let origin = (destination.origin.x, destination.origin.y);
        self.gpu.write_texture(texture.raw(), origin, (size.width, size.height), pixel, data);
    }

    pub fn submit(&self, commands: impl IntoIterator<Item = CommandBuffer>) -> Option<SubmissionIndex> {
        for CommandBuffer(encoder) in commands {
            self.gpu.submit(encoder.raw);
            for readback in encoder.readbacks {
                self.read_back(readback);
            }
        }
        Some(SubmissionIndex(self.submissions.fetch_add(1, Ordering::Relaxed) + 1))
    }

    fn read_back(&self, readback: Readback) {
        let Some(pixels) = self.gpu.read_texture(readback.texture.raw()) else {
            log::error!("{:?} cannot read a texture back; the capture is black", Native::BACKEND);
            return;
        };
        let pixel = bytes_per_pixel(readback.texture.format) as usize;
        let source_stride = readback.texture.width as usize * pixel;
        let row = readback.size.width as usize * pixel;
        let stride = readback.layout.bytes_per_row.map_or(row, |stride| stride as usize);
        let mut memory = readback.memory.lock();
        let mut bytes = memory.to_vec();
        for line in 0..readback.size.height as usize {
            let from = (readback.origin.y as usize + line) * source_stride + readback.origin.x as usize * pixel;
            let to = readback.layout.offset as usize + line * stride;
            bytes[to..to + row].copy_from_slice(&pixels[from..from + row]);
        }
        *memory = bytes.into();
    }

    pub fn present(&self, frame: SurfaceTexture) {
        if let Image::Frame(frame) = &frame.texture.image
            && let Some(frame) = frame.lock().take()
        {
            self.gpu.present(frame);
        }
    }
}

// --- Presentation -----------------------------------------------------------------------------

trait WindowTarget: HasWindowHandle + HasDisplayHandle + Send + Sync {}
impl<T: HasWindowHandle + HasDisplayHandle + Send + Sync> WindowTarget for T {}

struct Swapchain {
    raw: <Native as Gpu>::Swapchain,
    format: TextureFormat,
    size: (u32, u32),
}

/// A window to present to. Its swapchain is made when first needed, so two surfaces can
/// name one window as long as only one presents.
pub struct Surface<'window> {
    gpu: Native,
    // Avant `window` : la swapchain se détruit pendant que la fenêtre vit encore.
    swapchain: Mutex<Option<Swapchain>>,
    window: Box<dyn WindowTarget + 'window>,
}

// SAFETY: la swapchain n'est touchée que sous son verrou ; les objets fenêtre qu'elle
// référence (HWND, HDC, CAMetalLayer) acceptent la présentation depuis un autre fil.
unsafe impl Send for Surface<'_> {}
unsafe impl Sync for Surface<'_> {}

impl Surface<'_> {
    fn with_swapchain<R>(&self, size: (u32, u32), f: impl FnOnce(&mut Swapchain) -> R) -> Option<R> {
        let mut slot = self.swapchain.lock();
        if slot.is_none() {
            let made = (|| {
                let window = self.window.window_handle().map_err(no_handle)?.as_raw();
                let display = self.window.display_handle().map_err(no_handle)?.as_raw();
                self.gpu.create_swapchain(window, display, size.0.max(1), size.1.max(1))
            })();
            match made {
                Ok(raw) => *slot = Some(Swapchain { format: Native::swapchain_format(&raw), raw, size }),
                Err(error) => log::error!("no swapchain for the window: {error:#}"),
            }
        }
        slot.as_mut().map(f)
    }

    /// The layer behind a Metal surface, once it has a swapchain.
    #[cfg(target_os = "macos")]
    pub fn metal_layer(&self) -> Option<objc2::rc::Retained<objc2_quartz_core::CAMetalLayer>> {
        self.swapchain.lock().as_ref().and_then(|swapchain| Native::metal_layer(&swapchain.raw))
    }

    /// Empty when the window cannot be presented to.
    pub fn get_capabilities(&self, _adapter: &Adapter) -> SurfaceCapabilities {
        self.with_swapchain((1, 1), |swapchain| SurfaceCapabilities {
            formats: vec![swapchain.format],
            present_modes: (self.gpu.supported_present_modes(&swapchain.raw).into_iter())
                .map(|mode| match mode {
                    PresentPolicy::Fifo => PresentMode::Fifo,
                    PresentPolicy::Mailbox => PresentMode::Mailbox,
                    PresentPolicy::Immediate => PresentMode::Immediate,
                })
                .collect(),
            alpha_modes: vec![if Native::swapchain_premultiplied(&swapchain.raw) {
                CompositeAlphaMode::PreMultiplied
            } else {
                CompositeAlphaMode::Opaque
            }],
            ..Default::default()
        })
        .unwrap_or_default()
    }

    pub fn configure(&self, _device: &Device, config: &SurfaceConfiguration) {
        let policy = match config.present_mode {
            PresentMode::Mailbox => PresentPolicy::Mailbox,
            PresentMode::Immediate => PresentPolicy::Immediate,
            _ => PresentPolicy::Fifo,
        };
        let (width, height) = (config.width.max(1), config.height.max(1));
        self.with_swapchain((width, height), |swapchain| {
            self.gpu.configure_swapchain(&mut swapchain.raw, width, height, policy);
            swapchain.size = (width, height);
        });
    }

    pub fn get_current_texture(&self) -> CurrentSurfaceTexture {
        let mut slot = self.swapchain.lock();
        let Some(swapchain) = slot.as_mut() else { return CurrentSurfaceTexture::Outdated };
        match self.gpu.acquire(&mut swapchain.raw) {
            hal::Acquire::Frame(frame) => CurrentSurfaceTexture::Success(SurfaceTexture {
                texture: Texture {
                    image: Image::Frame(Arc::new(Mutex::new(Some(frame)))),
                    width: swapchain.size.0,
                    height: swapchain.size.1,
                    format: swapchain.format,
                    usage: TextureUsages::COPY_DST,
                },
            }),
            hal::Acquire::Outdated => CurrentSurfaceTexture::Outdated,
            hal::Acquire::Skip(reason) => {
                log::debug!("frame skipped: {reason}");
                CurrentSurfaceTexture::Timeout
            }
        }
    }
}

pub struct SurfaceTexture {
    pub texture: Texture,
}

/// Same outcomes as wgpu; a native build only makes the first, `Timeout` and `Outdated`.
pub enum CurrentSurfaceTexture {
    Success(SurfaceTexture),
    Suboptimal(SurfaceTexture),
    Timeout,
    Occluded,
    Outdated,
    Lost,
    Validation,
}

impl std::fmt::Debug for CurrentSurfaceTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Success(_) => "Success",
            Self::Suboptimal(_) => "Suboptimal",
            Self::Timeout => "Timeout",
            Self::Occluded => "Occluded",
            Self::Outdated => "Outdated",
            Self::Lost => "Lost",
            Self::Validation => "Validation",
        })
    }
}

// --- Conversions --------------------------------------------------------------------------------

fn no_handle(error: raw_window_handle::HandleError) -> anyhow::Error {
    anyhow::anyhow!("the window has no native handle: {error}")
}

fn bytes_per_pixel(format: TextureFormat) -> u32 {
    format.block_copy_size(None).unwrap_or(4)
}

fn buffer_usage(usage: BufferUsages) -> hal::BufferUsage {
    [
        (BufferUsages::UNIFORM, hal::BufferUsage::UNIFORM),
        (BufferUsages::STORAGE, hal::BufferUsage::STORAGE),
        (BufferUsages::VERTEX, hal::BufferUsage::VERTEX),
        (BufferUsages::COPY_SRC, hal::BufferUsage::COPY_SRC),
    ]
    .into_iter()
    .filter(|(flag, _)| usage.contains(*flag))
    .fold(hal::BufferUsage::COPY_DST, |all, (_, flag)| all | flag)
}

fn texture_usage(usage: TextureUsages) -> hal::TextureUsage {
    [
        (TextureUsages::RENDER_ATTACHMENT, hal::TextureUsage::RENDER_TARGET),
        (TextureUsages::TEXTURE_BINDING, hal::TextureUsage::SAMPLED),
        (TextureUsages::COPY_SRC, hal::TextureUsage::COPY_SRC),
    ]
    .into_iter()
    .filter(|(flag, _)| usage.contains(*flag))
    .fold(hal::TextureUsage::COPY_DST, |all, (_, flag)| all | flag)
}

fn layout_entry(entry: &BindGroupLayoutEntry) -> hal::LayoutEntry {
    hal::LayoutEntry {
        binding: entry.binding,
        visibility: match (
            entry.visibility.contains(ShaderStages::VERTEX),
            entry.visibility.contains(ShaderStages::FRAGMENT),
        ) {
            (true, true) => hal::ShaderStages::VertexFragment,
            (true, false) => hal::ShaderStages::Vertex,
            _ => hal::ShaderStages::Fragment,
        },
        kind: match entry.ty {
            BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset, min_binding_size } => {
                hal::BindingKind::Uniform {
                    dynamic_offset: has_dynamic_offset,
                    min_size: min_binding_size.map(u64::from),
                }
            }
            BindingType::Buffer { .. } => hal::BindingKind::Storage,
            BindingType::Texture { .. } => hal::BindingKind::Texture,
            BindingType::Sampler(_) => hal::BindingKind::Sampler,
            ref other => panic!("{other:?} is not a binding native backends handle"),
        },
    }
}
