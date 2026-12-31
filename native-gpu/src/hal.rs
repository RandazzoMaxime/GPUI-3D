//! Couche GPU interne : ce que chaque API native doit savoir faire.
//!
//! La façade (`api.rs`) est écrite sur [`Gpu`] ; chaque API en fournit une
//! implémentation (Vulkan, D3D12, OpenGL, Metal). La forme reprend le
//! sous-ensemble de wgpu que le renderer de l'UI utilise : pas de vertex/index buffer (les
//! instances sont lues en storage buffer), un seul type de draw, des uniforms dont un à
//! offset dynamique, des textures 2D échantillonnées en linéaire, des passes clear/load
//! et des copies.
//!
//! Chaque API ignore une partie de ces descriptions (OpenGL n'a pas de layout, D3D12 pas
//! d'usage de buffer), d'où l'`allow(dead_code)`.
//!
//! Contrats communs à toutes les implémentations :
//! - `write_buffer` / `write_texture` prennent effet avant les commandes du prochain
//!   `submit`, même enregistrées plus tôt dans l'encodeur (sémantique `queue.write_*`).
//! - `draw` : `vertex_index` et `instance_index` incluent le premier sommet / la première
//!   instance de la plage.
//! - Espace clip WebGPU : Y vers le haut, `@builtin(position)` en pixels depuis le coin
//!   haut-gauche, profondeur 0..1.

#![allow(dead_code)]

use std::ops::{BitOr, Range};

use wgpu_types::TextureFormat;

use crate::shader::ShaderModule;
use crate::{GpuSpecs, NativeDevice, NativeTexture, PresentPolicy};

/// Usages d'un buffer (combinables par `|`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferUsage(u8);

impl BufferUsage {
    pub(crate) const UNIFORM: Self = Self(1);
    pub(crate) const STORAGE: Self = Self(1 << 1);
    pub(crate) const VERTEX: Self = Self(1 << 2);
    pub(crate) const COPY_SRC: Self = Self(1 << 3);
    pub(crate) const COPY_DST: Self = Self(1 << 4);

    /// D3D12 ignore les usages de buffer.
    pub(crate) fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for BufferUsage {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Usages d'une texture (combinables par `|`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureUsage(u8);

impl TextureUsage {
    pub(crate) const RENDER_TARGET: Self = Self(1);
    pub(crate) const SAMPLED: Self = Self(1 << 1);
    pub(crate) const COPY_SRC: Self = Self(1 << 2);
    pub(crate) const COPY_DST: Self = Self(1 << 3);

    /// OpenGL ignore les usages de texture.
    pub(crate) fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for TextureUsage {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShaderStages {
    Vertex,
    Fragment,
    VertexFragment,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BindingKind {
    /// `min_size` : taille liée par draw quand `dynamic_offset` (sinon le buffer entier).
    Uniform { dynamic_offset: bool, min_size: Option<u64> },
    /// Lecture seule.
    Storage,
    /// `texture_2d<f32>` filtrable.
    Texture,
    /// Sampler filtrant.
    Sampler,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LayoutEntry {
    pub(crate) binding: u32,
    /// D3D12 rend tout visible de tous les étages.
    pub(crate) visibility: ShaderStages,
    pub(crate) kind: BindingKind,
}

pub(crate) enum BindResource<'a, G: Gpu> {
    /// `size: None` = jusqu'à la fin du buffer. Metal lie un buffer par son seul début.
    Buffer {
        buffer: &'a G::Buffer,
        offset: u64,
        size: Option<u64>,
    },
    Texture(&'a G::TextureView),
    /// D3D12 n'a qu'un sampler, dans son tas.
    Sampler(&'a G::Sampler),
}

pub(crate) struct BindEntry<'a, G: Gpu> {
    pub(crate) binding: u32,
    pub(crate) resource: BindResource<'a, G>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Topology {
    TriangleList,
    TriangleStrip,
}

/// Mélange de l'unique cible couleur.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Blend {
    Alpha,
    PremultipliedAlpha,
}

pub(crate) struct PipelineDesc<'a, G: Gpu> {
    pub(crate) label: &'a str,
    pub(crate) shader: &'a ShaderModule,
    pub(crate) vertex_entry: &'a str,
    pub(crate) fragment_entry: &'a str,
    pub(crate) topology: Topology,
    /// Un layout par groupe, dans l'ordre des `@group`. OpenGL lie par points fixes et
    /// n'a pas d'objet pipeline lié au format : il ignore ces deux champs.
    pub(crate) layouts: &'a [&'a G::BindGroupLayout],
    pub(crate) format: G::Format,
    pub(crate) blend: Blend,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum LoadOp {
    Clear([f64; 4]),
    Load,
}

pub(crate) struct PassDesc<'a, G: Gpu> {
    pub(crate) target: &'a G::TextureView,
    pub(crate) load: LoadOp,
}

/// Résultat d'une acquisition d'image de swapchain.
pub(crate) enum Acquire<F> {
    Frame(F),
    /// Swapchain à reconfigurer (taille, perte, validation), puis réessayer.
    Outdated,
    /// Trame à sauter (délai, fenêtre masquée). OpenGL présente toujours.
    Skip(&'static str),
}

pub(crate) trait Gpu: Sized + Send + Sync + 'static {
    type Format: Copy + PartialEq + std::fmt::Debug + Send + Sync;
    type Buffer: Clone + Send + Sync;
    type Texture: Clone + Send + Sync + 'static;
    type TextureView: Clone + Send + Sync + 'static;
    type Sampler: Send + Sync;
    type BindGroupLayout: Send + Sync;
    type BindGroup: Clone + Send + Sync;
    type Pipeline: Send + Sync;
    type Encoder;
    type Pass<'a>;
    type Swapchain;
    /// Presented from whichever thread drew it.
    type Frame: Send;

    /// API que cette implémentation parle.
    const BACKEND: wgpu_types::Backend;

    /// Ouvre le device sur le GPU le plus performant.
    fn open() -> anyhow::Result<Self>;
    /// `None` : format que cette API ne gère pas ici.
    fn format(format: TextureFormat) -> Option<Self::Format>;
    fn gpu_specs(&self) -> GpuSpecs;
    fn min_uniform_offset_alignment(&self) -> u32;

    /// Rempli de zéros, comme wgpu : le renderer compte dessus pour ce qu'il n'écrit pas.
    fn create_buffer(&self, label: &str, size: u64, usage: BufferUsage) -> Self::Buffer;
    fn create_buffer_init(&self, label: &str, contents: &[u8], usage: BufferUsage) -> Self::Buffer;
    fn buffer_size(buffer: &Self::Buffer) -> u64;
    fn write_buffer(&self, buffer: &Self::Buffer, offset: u64, data: &[u8]);

    /// Remplie de zéros : le filtrage lit au bord d'une image les texels voisins de l'atlas.
    fn create_texture(
        &self,
        label: &str,
        width: u32,
        height: u32,
        format: Self::Format,
        usage: TextureUsage,
    ) -> Self::Texture;
    fn create_view(texture: &Self::Texture) -> Self::TextureView;
    /// `data` : lignes jointives de `width * bytes_per_pixel` octets.
    fn write_texture(
        &self,
        texture: &Self::Texture,
        origin: (u32, u32),
        size: (u32, u32),
        bytes_per_pixel: u32,
        data: &[u8],
    );
    /// Filtrage linéaire, bords clampés, sans mip.
    fn create_linear_sampler(&self, label: &str) -> Self::Sampler;

    fn create_bind_group_layout(&self, label: &str, entries: &[LayoutEntry]) -> Self::BindGroupLayout;
    fn create_bind_group(
        &self,
        label: &str,
        layout: &Self::BindGroupLayout,
        entries: &[BindEntry<'_, Self>],
    ) -> Self::BindGroup;
    fn create_pipeline(&self, desc: &PipelineDesc<'_, Self>) -> Self::Pipeline;

    fn create_encoder(&self, label: &str) -> Self::Encoder;
    fn begin_pass<'a>(encoder: &'a mut Self::Encoder, desc: &PassDesc<'_, Self>) -> Self::Pass<'a>;
    fn set_pipeline(pass: &mut Self::Pass<'_>, pipeline: &Self::Pipeline);
    fn set_bind_group(pass: &mut Self::Pass<'_>, index: u32, group: &Self::BindGroup, dynamic_offsets: &[u32]);
    fn set_viewport(pass: &mut Self::Pass<'_>, x: f32, y: f32, width: f32, height: f32);
    fn set_scissor_rect(pass: &mut Self::Pass<'_>, x: u32, y: u32, width: u32, height: u32);
    fn draw(pass: &mut Self::Pass<'_>, vertices: Range<u32>, instances: Range<u32>);
    fn copy_buffer_to_buffer(
        encoder: &mut Self::Encoder,
        source: &Self::Buffer,
        source_offset: u64,
        destination: &Self::Buffer,
        destination_offset: u64,
        size: u64,
    );
    /// Copie de `width`×`height` depuis l'origine, textures de même format.
    fn copy_texture_to_texture(
        encoder: &mut Self::Encoder,
        source: &Self::Texture,
        destination: &Self::Texture,
        width: u32,
        height: u32,
    );

    /// Surface de présentation d'une fenêtre : format non sRGB (les shaders écrivent
    /// déjà du sRGB), alpha prémultiplié si disponible. Non configurée : l'appelant
    /// enchaîne sur [`Gpu::configure_swapchain`].
    fn create_swapchain(
        &self,
        window: raw_window_handle::RawWindowHandle,
        display: raw_window_handle::RawDisplayHandle,
        width: u32,
        height: u32,
    ) -> anyhow::Result<Self::Swapchain>;
    fn swapchain_format(swapchain: &Self::Swapchain) -> TextureFormat;
    fn swapchain_premultiplied(swapchain: &Self::Swapchain) -> bool;
    fn supported_present_modes(&self, swapchain: &Self::Swapchain) -> Vec<PresentPolicy>;
    /// Reconfigure à `width`×`height` et `present_mode` (supporté, vérifié par l'appelant).
    fn configure_swapchain(
        &self,
        swapchain: &mut Self::Swapchain,
        width: u32,
        height: u32,
        present_mode: PresentPolicy,
    );
    fn acquire(&self, swapchain: &mut Self::Swapchain) -> Acquire<Self::Frame>;
    /// Copie `source` (même format et taille que la swapchain) dans l'image acquise.
    fn copy_texture_to_frame(encoder: &mut Self::Encoder, source: &Self::Texture, frame: &Self::Frame);
    fn submit(&self, encoder: Self::Encoder);
    fn present(&self, frame: Self::Frame);

    /// Attend que le GPU ait fini tout ce qui a été soumis.
    fn wait(&self);

    /// Efface les tampons d'une surface 3D et les laisse dans l'état « échantillonné »
    /// que les moteurs externes attendent entre deux trames.
    fn init_external_textures(&self, textures: [&Self::Texture; 3]);

    /// Verrou de la queue partagée avec les moteurs 3D natifs : l'implémentation le prend
    /// autour de ses propres accès à la queue, un moteur autour de ses soumissions.
    fn queue_lock(&self) -> parking_lot::MutexGuard<'_, ()>;
    /// Poignées natives du device et de la queue (`None` : API sans interop native).
    fn native_device(&self) -> Option<NativeDevice>;
    fn native_texture(texture: &Self::Texture, view: &Self::TextureView) -> Option<NativeTexture>;

    #[cfg(target_os = "macos")]
    fn metal_layer(_swapchain: &Self::Swapchain) -> Option<objc2::rc::Retained<objc2_quartz_core::CAMetalLayer>> {
        None
    }

    /// Pixels de `texture`, lignes jointives, relus en bloquant après la dernière
    /// soumission (captures, tests). `None` : relecture non prise en charge.
    fn read_texture(&self, _texture: &Self::Texture) -> Option<Vec<u8>> {
        None
    }
}
