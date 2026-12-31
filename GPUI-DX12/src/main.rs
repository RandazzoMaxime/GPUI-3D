#[cfg(windows)]
mod dx12_cube;

#[cfg(windows)]
fn main() {
    gpui3d_shell::run::<dx12_cube::Dx12Cube>("GPUI-3D", gpui3d_shell::Ui::Dx12);
}

#[cfg(not(windows))]
fn main() {
    eprintln!("GPUI-DX12 needs Windows: use GPUI-WGPU or GPUI-VULKAN elsewhere.");
}
