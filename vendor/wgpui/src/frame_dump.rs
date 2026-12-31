//! GPUI-3D: `GPUI_FRAME_DUMP=frame.png` writes what the window shows, read back from the GPU.
//!
//! It checks a backend where the screen cannot be captured (a CI runner, SSH), so it goes
//! through every step of a real frame but the display itself.

use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Reading back stalls the GPU: often enough to catch a scene, not every frame.
const EVERY: Duration = Duration::from_millis(500);

#[derive(Default)]
pub(crate) struct FrameDump {
    last: Option<Instant>,
}

impl FrameDump {
    /// The file to write now, if dumps are on and one is due.
    pub(crate) fn due(&mut self) -> Option<&'static Path> {
        static PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
        let path = PATH.get_or_init(|| std::env::var_os("GPUI_FRAME_DUMP").map(Into::into)).as_deref()?;
        if self.last.is_some_and(|last| last.elapsed() < EVERY) {
            return None;
        }
        self.last = Some(Instant::now());
        Some(path)
    }
}

/// Written aside then renamed: a reader never sees half a file.
pub(crate) fn write(path: &Path, width: u32, height: u32, rgba: Vec<u8>) {
    let Some(mut frame) = image::RgbaImage::from_raw(width, height, rgba) else {
        log::error!("GPUI_FRAME_DUMP: the GPU returned no pixels");
        return;
    };
    // The window is opaque whatever the blend left in alpha.
    frame.pixels_mut().for_each(|pixel| pixel[3] = 255);
    let partial = path.with_extension("partial.png");
    if let Err(error) = frame.save(&partial).map_err(anyhow::Error::from).and_then(|()| Ok(std::fs::rename(&partial, path)?)) {
        log::error!("GPUI_FRAME_DUMP: {}: {error}", path.display());
    }
}
