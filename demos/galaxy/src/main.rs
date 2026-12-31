fn main() {
    gpui3d_shell::run::<demo_galaxy::Galaxy>("Galaxy", gpui3d_shell::Ui::wgpu_from_env());
}
