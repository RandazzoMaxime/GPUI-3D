//! A shader playground: one WGSL file, reloaded each time it is saved.
//!
//! An error keeps the last good shader running and shows over the viewport.

use std::path::PathBuf;
use std::sync::LazyLock;
use std::time::{Instant, SystemTime};

use gpui3d_shell::gpu::{Gpu, MAX_PARAMS, PipelineSpec, with_prelude};
use gpui3d_shell::{OrbitCamera, Renderer, Scene, Slider, Surface, wgpu};

const START: &str = include_str!("start.wgsl");
/// How often the file is looked at.
const CHECK_EVERY_MS: u128 = 200;

/// The file named on the command line.
static FILE: LazyLock<Option<PathBuf>> = LazyLock::new(|| std::env::args_os().nth(1).map(PathBuf::from));

pub struct Playground {
    gpu: Gpu,
    pipeline: Option<wgpu::RenderPipeline>,
    message: Option<String>,
    checked: Instant,
    /// When the file loaded last was saved.
    saved: Option<SystemTime>,
}

impl Playground {
    fn load(&mut self, surface: &Surface, source: &str) {
        match compile(&self.gpu, surface.format(), source) {
            Ok(pipeline) => (self.pipeline, self.message) = (Some(pipeline), None),
            Err(error) => self.message = Some(error),
        }
    }

    fn reload_if_saved(&mut self, surface: &Surface) {
        if self.checked.elapsed().as_millis() < CHECK_EVERY_MS {
            return;
        }
        self.checked = Instant::now();
        let Some(path) = FILE.as_ref() else { return };
        let saved = path.metadata().and_then(|metadata| metadata.modified()).ok();
        // Gone for a moment while an editor replaces it: wait for the new one.
        if saved.is_none() || saved == self.saved {
            return;
        }
        match std::fs::read_to_string(path) {
            Ok(source) => self.load(surface, &source),
            Err(error) => self.message = Some(format!("{}: {error}", path.display())),
        }
        self.saved = saved;
    }
}

/// The pipeline, or what is wrong with the shader.
fn compile(gpu: &Gpu, format: wgpu::TextureFormat, source: &str) -> Result<wgpu::RenderPipeline, String> {
    let errors = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = gpu.shader("playground", source);
    // The compiler counts from the top of the prelude; the user counts from their first line.
    let prelude = with_prelude("").lines().count() as u32;
    let problems: Vec<String> = (pollster::block_on(shader.get_compilation_info()).messages.into_iter())
        .filter(|message| message.message_type == wgpu::CompilationMessageType::Error)
        .map(|message| match message.location {
            Some(at) => format!("line {}: {}", at.line_number.saturating_sub(prelude), message.message),
            None => message.message,
        })
        .collect();
    if !problems.is_empty() {
        drop(errors);
        return Err(problems.join("\n"));
    }
    let pipeline = gpu.pipeline(&PipelineSpec::new(&shader, "main_fs", &[format]));
    match pollster::block_on(errors.pop()) {
        None => Ok(pipeline),
        Some(error) => Err(error.to_string()),
    }
}

/// `//@ slider Name min max start`, one per line. A malformed line is skipped.
fn read_sliders(source: &str) -> Vec<Slider> {
    let parse = |line: &str| {
        let mut words = line.trim().strip_prefix("//@ slider ")?.split_whitespace().rev();
        let mut number = || words.next()?.parse::<f32>().ok();
        let (default, max, min) = (number()?, number()?, number()?);
        let name = words.rev().collect::<Vec<_>>().join(" ");
        (max > min && !name.is_empty()).then(|| Slider::new(name.leak(), min, max, default.clamp(min, max)))
    };
    source.lines().filter_map(parse).take(MAX_PARAMS).collect()
}

impl Renderer for Playground {
    fn new(surface: &Surface) -> Self {
        let mut playground =
            Self { gpu: Gpu::new(surface), pipeline: None, message: None, checked: Instant::now(), saved: None };
        match FILE.as_ref().map(std::fs::read_to_string) {
            Some(Ok(source)) => playground.load(surface, &source),
            Some(Err(error)) => playground.message = Some(error.to_string()),
            None => playground.load(surface, START),
        }
        playground
    }

    fn render(&mut self, surface: &Surface, scene: &Scene) -> bool {
        self.reload_if_saved(surface);
        let Some((back, size)) = surface.back_view_with_size() else { return false };
        let Some(pipeline) = &self.pipeline else { return false };
        self.gpu.update(scene, size);
        let mut encoder = self.gpu.encoder();
        self.gpu.fullscreen(&mut encoder, &back, pipeline, None);
        self.gpu.publish(surface, encoder)
    }

    fn message(&self) -> Option<String> {
        self.message.clone()
    }

    fn sliders() -> &'static [Slider] {
        static SLIDERS: LazyLock<Vec<Slider>> = LazyLock::new(|| {
            let file = FILE.as_ref().and_then(|path| std::fs::read_to_string(path).ok());
            read_sliders(file.as_deref().unwrap_or(START))
        });
        &SLIDERS
    }

    fn camera() -> OrbitCamera {
        OrbitCamera::default()
    }
}

#[cfg(test)]
mod tests {
    use super::read_sliders;

    #[test]
    fn sliders_come_from_the_comments() {
        let source =
            "//@ slider Wave height 0 2 0.5\n//@ slider Broken 0 x 1\n//@ slider Empty 1 1 1\n// slider No 0 1 0";
        let sliders = read_sliders(source);
        assert_eq!(sliders.len(), 1, "malformed lines and empty ranges are skipped");
        assert_eq!(sliders[0].label, "Wave height");
        assert_eq!((sliders[0].min, sliders[0].max, sliders[0].default), (0.0, 2.0, 0.5));
    }
}
