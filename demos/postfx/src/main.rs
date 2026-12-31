fn main() {
    gpui3d_shell::run::<demo_postfx::PostFx>("Post-processing", gpui3d_shell::Ui::wgpu_from_env());
}
