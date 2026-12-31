//! WGSL vers le langage de chaque API, par naga, à la création du pipeline.
//!
//! Liaisons fixes : `@group(g) @binding(b)` donne le descriptor set `g` / binding `b`
//! (Vulkan), l'espace `g` / registre `b` (D3D12), et l'emplacement
//! `g * BINDING_STRIDE + b` de sa classe (OpenGL, Metal).

use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};

pub(crate) struct ShaderModule {
    #[cfg_attr(not(any(feature = "metal", feature = "dx12")), allow(dead_code))]
    pub(crate) label: String,
    module: naga::Module,
    info: ModuleInfo,
}

#[cfg(any(feature = "opengl", feature = "metal"))]
pub(crate) const BINDING_STRIDE: u32 = 4;

impl ShaderModule {
    /// Panique sur un WGSL invalide, comme wgpu sans gestionnaire d'erreur.
    pub(crate) fn new(label: &str, source: &str) -> Self {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{label} : {}", error.emit_to_string(source)));
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|error| panic!("{label} : {}", error.emit_to_string(source)));
        Self { label: label.to_owned(), module, info }
    }

    /// Réglages de wgpu-hal : SPIR-V 1.6 (Vulkan 1.3), accès bornés, Y retourné par le
    /// viewport et non par le shader.
    #[cfg(feature = "vulkan")]
    pub(crate) fn spirv(&self) -> Vec<u32> {
        use naga::back::spv;
        use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};
        let options = spv::Options {
            lang_version: (1, 6),
            flags: spv::WriterFlags::LABEL_VARYINGS | spv::WriterFlags::FORCE_POINT_SIZE,
            bounds_check_policies: BoundsCheckPolicies {
                index: BoundsCheckPolicy::Restrict,
                buffer: BoundsCheckPolicy::Restrict,
                image_load: BoundsCheckPolicy::Restrict,
                binding_array: BoundsCheckPolicy::Unchecked,
            },
            force_loop_bounding: true,
            ..spv::Options::default()
        };
        spv::write_vec(&self.module, &self.info, &options, None)
            .unwrap_or_else(|error| panic!("{} vers SPIR-V : {error:?}", self.label))
    }

    /// Un source GLSL 4.50 par point d'entrée ; Y retourné dans le vertex shader.
    #[cfg(feature = "opengl")]
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn glsl(&self, entry: &str) -> String {
        use naga::back::glsl;
        let mut binding_map = glsl::BindingMap::default();
        for (_, global) in self.module.global_variables.iter() {
            let Some(binding) = &global.binding else { continue };
            let slot = binding.group * BINDING_STRIDE + binding.binding;
            binding_map.insert(*binding, u8::try_from(slot).expect("point de liaison GL"));
        }
        let options = glsl::Options {
            version: glsl::Version::Desktop(450),
            writer_flags: glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
            binding_map,
            zero_initialize_workgroup_memory: false,
        };
        let stage = self.stage(entry);
        let pipeline = glsl::PipelineOptions { shader_stage: stage, entry_point: entry.to_owned(), multiview: None };
        let mut source = String::new();
        glsl::Writer::new(&mut source, &self.module, &self.info, &options, &pipeline, Default::default())
            .and_then(|mut writer| writer.write())
            .unwrap_or_else(|error| panic!("{}::{entry} vers GLSL : {error:?}", self.label));
        source
    }

    /// MSL 2.4 : le source et le nom traduit de chaque point d'entrée demandé.
    #[cfg(feature = "metal")]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn msl(&self, entries: [&str; 2]) -> (String, [String; 2]) {
        use naga::back::msl;
        let mut resources = msl::BindingMap::default();
        for (_, global) in self.module.global_variables.iter() {
            let Some(binding) = &global.binding else { continue };
            let slot = u8::try_from(binding.group * BINDING_STRIDE + binding.binding).expect("emplacement Metal");
            let mut target = msl::BindTarget::default();
            match self.module.types[global.ty].inner {
                naga::TypeInner::Image { .. } => target.texture = Some(slot),
                naga::TypeInner::Sampler { .. } => target.sampler = Some(msl::BindSamplerTarget::Resource(slot)),
                _ => target.buffer = Some(slot),
            }
            resources.insert(*binding, target);
        }
        let per_entry_point_map = (self.module.entry_points.iter())
            .map(|entry| {
                let resources = msl::EntryPointResources {
                    resources: resources.clone(),
                    sizes_buffer: Some(SIZES_BUFFER_SLOT as u8),
                    ..Default::default()
                };
                (entry.name.clone(), resources)
            })
            .collect();
        let options = msl::Options {
            lang_version: (2, 4),
            per_entry_point_map,
            fake_missing_bindings: false,
            ..Default::default()
        };
        let (source, translation) =
            msl::write_string(&self.module, &self.info, &options, &msl::PipelineOptions::default())
                .unwrap_or_else(|error| panic!("{} vers MSL : {error:?}", self.label));
        let names = entries.map(|entry| {
            let index = self.index(entry);
            translation.entry_point_names[index]
                .clone()
                .unwrap_or_else(|error| panic!("{}::{entry} : {error:?}", self.label))
        });
        (source, names)
    }

    /// HLSL SM 5.1 : le source et le nom traduit du point d'entrée.
    #[cfg(feature = "dx12")]
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn hlsl(&self, entry: &str) -> (String, String) {
        use naga::back::hlsl;
        let target = |space: u8, register: u32| hlsl::BindTarget { space, register, ..Default::default() };
        let mut binding_map = hlsl::BindingMap::default();
        let mut sampler_buffer_binding_map = hlsl::SamplerIndexBufferBindingMap::default();
        for (_, global) in self.module.global_variables.iter() {
            let Some(binding) = &global.binding else { continue };
            binding_map.insert(*binding, target(binding.group as u8, binding.binding));
            if matches!(self.module.types[global.ty].inner, naga::TypeInner::Sampler { .. }) {
                sampler_buffer_binding_map.insert(
                    hlsl::SamplerIndexBufferKey { group: binding.group },
                    target(binding.group as u8, SAMPLER_INDEX_REGISTER),
                );
            }
        }
        let options = hlsl::Options {
            shader_model: hlsl::ShaderModel::V5_1,
            binding_map,
            fake_missing_bindings: false,
            special_constants_binding: Some(target(SPECIAL_CONSTANTS_SPACE as u8, 0)),
            sampler_heap_target: hlsl::SamplerHeapBindTargets {
                standard_samplers: target(SAMPLER_HEAP_SPACE as u8, 0),
                comparison_samplers: target(SAMPLER_HEAP_SPACE as u8 + 1, 0),
            },
            sampler_buffer_binding_map,
            restrict_indexing: true,
            force_loop_bounding: true,
            ..Default::default()
        };
        let mut source = String::new();
        let pipeline = hlsl::PipelineOptions::default();
        let reflection = hlsl::Writer::new(&mut source, &options, &pipeline)
            .write(&self.module, &self.info, None)
            .unwrap_or_else(|error| panic!("{} vers HLSL : {error:?}", self.label));
        let name = reflection.entry_point_names[self.index(entry)]
            .clone()
            .unwrap_or_else(|error| panic!("{}::{entry} : {error:?}", self.label));
        (source, name)
    }

    #[cfg(any(feature = "dx12", feature = "opengl", feature = "metal"))]
    fn index(&self, entry: &str) -> usize {
        (self.module.entry_points.iter())
            .position(|candidate| candidate.name == entry)
            .unwrap_or_else(|| panic!("{} : pas de point d'entrée {entry}", self.label))
    }

    #[cfg(feature = "opengl")]
    fn stage(&self, entry: &str) -> naga::ShaderStage {
        self.module.entry_points[self.index(entry)].stage
    }
}

/// Emplacement réservé au tampon des tailles que naga déclare (jamais lu ici).
#[cfg(feature = "metal")]
pub(crate) const SIZES_BUFFER_SLOT: usize = 30;

#[cfg(feature = "dx12")]
pub(crate) const SAMPLER_HEAP_SPACE: u32 = 100;
#[cfg(feature = "dx12")]
pub(crate) const SPECIAL_CONSTANTS_SPACE: u32 = 102;
#[cfg(feature = "dx12")]
pub(crate) const SAMPLER_INDEX_REGISTER: u32 = 64;

#[cfg(test)]
mod tests {
    use super::ShaderModule;

    const WGSL: &str = "
        struct Params { tint: vec4<f32> }
        @group(0) @binding(0) var<uniform> params: Params;
        @group(1) @binding(0) var<storage, read> points: array<vec4<f32>>;
        @group(2) @binding(0) var image: texture_2d<f32>;
        @group(2) @binding(1) var linear: sampler;
        @vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> @builtin(position) vec4<f32> {
            return points[v + i];
        }
        @fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
            return params.tint * textureSample(image, linear, p.xy);
        }";

    #[test]
    fn the_wgsl_translates_to_every_api() {
        let module = ShaderModule::new("test", WGSL);
        #[cfg(feature = "vulkan")]
        assert_eq!(module.spirv()[0], 0x0723_0203, "nombre magique SPIR-V");
        #[cfg(feature = "opengl")]
        {
            assert!(module.glsl("vs").contains("naga_vs_first_instance"));
            assert!(module.glsl("fs").contains("binding = 8"), "groupe 2, binding 0");
        }
        #[cfg(feature = "metal")]
        {
            let (source, names) = module.msl(["vs", "fs"]);
            assert!(names.iter().all(|name| source.contains(name.as_str())));
            assert!(source.contains("[[texture(8)]]"), "groupe 2, binding 0");
        }
        #[cfg(feature = "dx12")]
        {
            let (source, name) = module.hlsl("fs");
            assert!(source.contains(&name) && source.contains("space2"));
        }
        let _ = module;
    }

    #[test]
    #[should_panic(expected = "test")]
    fn invalid_wgsl_names_the_shader() {
        ShaderModule::new("test", "fn broken( {");
    }
}
