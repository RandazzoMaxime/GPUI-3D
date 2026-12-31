//! `cfg(has_backend)`: at least one API of this build exists on the target.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(has_backend)");
    let feature = |name: &str| std::env::var_os(format!("CARGO_FEATURE_{name}")).is_some();
    let on = |os: &str| std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|target| target == os);
    let windows = on("windows") && (feature("DX12") || feature("OPENGL"));
    let macos = on("macos") && feature("METAL");
    if feature("VULKAN") || windows || macos {
        println!("cargo::rustc-cfg=has_backend");
    }
}
