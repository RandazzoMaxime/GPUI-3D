fn main() {
    gpui3d_shell::run::<demo_playground::Playground>("Shader playground", gpui3d_shell::Ui::wgpu_from_env());
}
