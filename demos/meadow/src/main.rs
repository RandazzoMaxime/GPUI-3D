fn main() {
    gpui3d_shell::run::<demo_meadow::Meadow>("Meadow", gpui3d_shell::Ui::wgpu_from_env());
}
