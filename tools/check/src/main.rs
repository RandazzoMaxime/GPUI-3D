//! Checks and measures the apps of this repository, on any system and with no screen.
//!
//!   gpui3d-check shot <exe> <out.png>        run it, keep its frame, fail if it drew nothing
//!   gpui3d-check picture <a.png>             fail if a screenshot shows no 3D
//!   gpui3d-check diff <a.png> <b.png>        fail if two backends drew different frames
//!   gpui3d-check bench <exe> <name> <out>    append {"name":…,"mean_ms":…} to a JSON-lines file

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, String>;

/// Fits the small screens of virtual machines.
const SIZE: &str = "960x600";
/// A software GPU on a busy runner takes its time.
const PATIENCE: Duration = Duration::from_secs(90);
/// After the first frame with 3D, for the layout to settle.
const SETTLE: Duration = Duration::from_secs(2);
/// Largest difference of a channel that is rounding, not a bug.
const ROUNDING: u8 = 2;
/// Share of pixels allowed past it: the edges of triangles.
const EDGES: f64 = 0.002;
/// The header names the API and shows the frame rate, which differ by design.
const HEADER: f64 = 0.10;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let outcome = match words[..] {
        ["shot", exe, out] => shot(exe, Path::new(out)),
        ["picture", path] => picture(Path::new(path)),
        ["diff", a, b] => diff(Path::new(a), Path::new(b)),
        ["bench", exe, name, out] => bench(exe, name, Path::new(out)),
        _ => {
            Err("usage: gpui3d-check shot <exe> <out.png> | picture <png> | diff <a> <b> | bench <exe> <name> <out>"
                .into())
        }
    };
    match outcome {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn shot(exe: &str, out: &Path) -> Result<String> {
    std::fs::remove_file(out).ok();
    let mut app = Command::new(exe)
        .env("GPUI_FRAME_DUMP", out)
        .env("GPUI3D_TIME", "4")
        .env("GPUI3D_SIZE", SIZE)
        .spawn()
        .map_err(|error| format!("{exe}: {error}"))?;
    let started = Instant::now();
    let mut seen = None;
    let outcome = loop {
        if let Some(status) = app.try_wait().map_err(|error| error.to_string())? {
            break Err(format!("{exe} stopped by itself: {status}"));
        }
        // The interface comes first, the 3D when its pipelines are ready.
        let now = if out.exists() { picture(out) } else { Err(format!("{exe} wrote no frame")) };
        match now {
            Ok(_) if seen.get_or_insert_with(Instant::now).elapsed() > SETTLE => break Ok(()),
            Err(error) if started.elapsed() > PATIENCE => break Err(error),
            _ => std::thread::sleep(Duration::from_millis(300)),
        }
    };
    app.kill().ok();
    app.wait().ok();
    outcome?;
    picture(out)
}

fn picture(out: &Path) -> Result<String> {
    let frame = open(out)?;
    let colours = distinct_colours(&frame);
    // A window with its UI but no 3D has a few dozen: background, text and its antialiasing.
    // Mostly one colour: a splash screen, or an interface around nothing.
    let background = commonest_share(&frame);
    if colours < 150 || background > 0.93 {
        return Err(format!(
            "{}: {colours} colours, {:.0} % of one: the 3D is missing",
            out.display(),
            background * 100.0
        ));
    }
    // The app fills the screen. A little black is a system bar.
    let black = |row: image::buffer::Pixels<image::Rgb<u8>>| row.filter(|pixel| pixel.0 == [0; 3]).count();
    // Most of the row, not all: the home indicator lies across it.
    let empty = frame.rows().rev().take_while(|row| black(row.clone()) * 2 > frame.width() as usize).count();
    if empty * 12 > frame.height() as usize {
        return Err(format!("{}: the window stops {empty} pixels above the bottom", out.display()));
    }
    Ok(format!("{}: {}x{}, {colours} colours", out.display(), frame.width(), frame.height()))
}

fn open(path: &Path) -> Result<image::RgbImage> {
    Ok(image::open(path).map_err(|error| format!("{}: {error}", path.display()))?.into_rgb8())
}

/// Below the header.
fn distinct_colours(frame: &image::RgbImage) -> usize {
    let from = (f64::from(frame.height()) * HEADER) as u32;
    let colours: std::collections::HashSet<_> =
        frame.rows().skip(from as usize).flatten().map(|pixel| pixel.0).collect();
    colours.len()
}

/// The share of the commonest colour, below the header.
fn commonest_share(frame: &image::RgbImage) -> f64 {
    let from = (f64::from(frame.height()) * HEADER) as usize;
    let mut counts = std::collections::HashMap::new();
    let mut total = 0u32;
    for pixel in frame.rows().skip(from).flatten() {
        *counts.entry(pixel.0).or_insert(0u32) += 1;
        total += 1;
    }
    f64::from(counts.values().max().copied().unwrap_or(0)) / f64::from(total.max(1))
}

fn diff(a: &Path, b: &Path) -> Result<String> {
    let (one, two) = (open(a)?, open(b)?);
    if one.dimensions() != two.dimensions() {
        return Err(format!("sizes differ: {:?} and {:?}", one.dimensions(), two.dimensions()));
    }
    let (worst, share) = difference(&one, &two);
    let report = format!("largest difference {worst}/255, {:.3} % of pixels past {ROUNDING}", share * 100.0);
    if share > EDGES { Err(report) } else { Ok(report) }
}

/// The largest channel difference, and the share of pixels past [`ROUNDING`].
fn difference(one: &image::RgbImage, two: &image::RgbImage) -> (u8, f64) {
    let from = (f64::from(one.height()) * HEADER) as usize;
    let (mut worst, mut past, mut total) = (0, 0u64, 0u64);
    for (a, b) in one.rows().skip(from).flatten().zip(two.rows().skip(from).flatten()) {
        let gap = (0..3).map(|channel| a[channel].abs_diff(b[channel])).max().unwrap_or(0);
        worst = worst.max(gap);
        past += u64::from(gap > ROUNDING);
        total += 1;
    }
    (worst, past as f64 / total.max(1) as f64)
}

fn bench(exe: &str, name: &str, out: &Path) -> Result<String> {
    let run = Command::new(exe)
        .env("GPUI3D_BENCH", "6")
        .env("GPUI3D_SIZE", SIZE)
        .stderr(Stdio::inherit())
        .output()
        .map_err(|error| format!("{exe}: {error}"))?;
    let text = String::from_utf8_lossy(&run.stdout);
    let result = (text.lines().rev().find_map(|line| line.trim().strip_prefix('{')))
        .ok_or_else(|| format!("{exe} printed no result ({})", run.status))?;
    if result.starts_with("\"frames\":0,") {
        return Err(format!("{exe} drew no frame"));
    }
    let line = format!("{{\"name\":\"{name}\",{result}");
    let mut file = (std::fs::OpenOptions::new().create(true).append(true).open(out))
        .map_err(|error| format!("{}: {error}", out.display()))?;
    writeln!(file, "{line}").map_err(|error| error.to_string())?;
    Ok(line)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn a_difference_is_seen_below_the_header_only() {
        let plain = RgbImage::from_pixel(10, 100, Rgb([50, 50, 50]));
        let mut other = plain.clone();
        other.put_pixel(3, 2, Rgb([255, 0, 0]));
        assert_eq!(difference(&plain, &other), (0, 0.0), "the header is not compared");
        other.put_pixel(3, 50, Rgb([52, 50, 50]));
        assert_eq!(difference(&plain, &other), (2, 0.0), "rounding");
        other.put_pixel(3, 51, Rgb([90, 50, 50]));
        assert_eq!(difference(&plain, &other), (40, 1.0 / 900.0));
    }

    #[test]
    fn a_flat_frame_has_one_colour() {
        assert_eq!(distinct_colours(&RgbImage::new(8, 8)), 1);
    }
}
