//! A volume from a folder of images: one grey slice per file, in name order.

use std::path::{Path, PathBuf};

/// Width, height and slice count, then one byte per voxel, slice after slice.
pub fn read(folder: &Path) -> Result<([u32; 3], Vec<u8>), String> {
    let entries = std::fs::read_dir(folder).map_err(|error| error.to_string())?;
    let mut files: Vec<PathBuf> = (entries.filter_map(Result::ok).map(|entry| entry.path()))
        .filter(|path| image::ImageFormat::from_path(path).is_ok())
        .collect();
    files.sort();
    let mut voxels = Vec::new();
    let mut size = None;
    for file in &files {
        let slice = image::open(file).map_err(|error| format!("{}: {error}", file.display()))?.into_luma8();
        let expected = *size.get_or_insert(slice.dimensions());
        if slice.dimensions() != expected {
            return Err(format!("{} is {:?}, the slices before are {expected:?}", file.display(), slice.dimensions()));
        }
        voxels.extend_from_slice(slice.as_raw());
    }
    let (width, height) = size.ok_or("no image in this folder")?;
    Ok(([width, height, files.len() as u32], voxels))
}

#[cfg(test)]
mod tests {
    use super::read;

    fn folder(name: &str, slices: &[(&str, u32, u8)]) -> std::path::PathBuf {
        let folder = std::env::temp_dir().join(format!("gpui3d-slices-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for (file, side, grey) in slices {
            image::GrayImage::from_pixel(*side, *side, image::Luma([*grey])).save(folder.join(file)).unwrap();
        }
        std::fs::write(folder.join("notes.txt"), "not a slice").unwrap();
        folder
    }

    #[test]
    fn slices_stack_in_name_order() {
        let folder = folder("order", &[("b.png", 2, 20), ("a.png", 2, 10)]);
        let (size, voxels) = read(&folder).unwrap();
        assert_eq!(size, [2, 2, 2]);
        assert_eq!(voxels, [10, 10, 10, 10, 20, 20, 20, 20]);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn slices_of_two_sizes_are_refused() {
        let folder = folder("sizes", &[("a.png", 2, 0), ("b.png", 3, 0)]);
        assert!(read(&folder).unwrap_err().contains("b.png"));
        std::fs::remove_dir_all(folder).unwrap();
    }
}
