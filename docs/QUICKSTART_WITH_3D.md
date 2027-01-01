# Quickstart with 3D

Three ways in, from the fastest.

## 1. Look at it (one command)

```bash
git clone https://github.com/RandazzoMaxime/GPUI-3D && cd GPUI-3D
cargo run --release -p demo-gallery
```

Stable Rust and a GPU driver are enough on Windows. macOS also needs the Xcode command line
tools; Linux needs
`sudo apt install libasound2-dev libfontconfig-dev libwayland-dev libx11-xcb-dev libxkbcommon-dev`.

## 2. Start a new app (30 seconds)

```bash
cargo install cargo-generate
cargo generate RandazzoMaxime/GPUI-3D templates/app --name my-app
cd my-app && cargo run
```

Or copy [`templates/app`](../templates/app). It has one file per concern:

| File | What you change |
|---|---|
| `main.rs` | The state of your app and the view made from it |
| `ui.rs` | Components: functions from properties to elements |
| `engine.rs` | The 3D engine, on its own thread |
| `engine.wgsl` | Its shader |

## 3. Add 3D to an app you have

**Dependency.** GPUI comes with it. Replace your own `gpui` dependency, so there is one:

```toml
[dependencies]
gpui3d-shell = { git = "https://github.com/RandazzoMaxime/GPUI-3D", features = ["wgpu"] }
```

Then `use gpui3d_shell::gpui::*` where you had `use gpui::*`. This is WGPUI, a fork of GPUI
close to its API but not identical: see [UPSTREAM.md](UPSTREAM.md).

**Engine.** `new` makes the GPU resources, `render` draws one frame:

```rust
use gpui3d_shell::{Renderer, Scene, Surface, gpu::{Gpu, PipelineSpec}, wgpu};

struct MyEngine { gpu: Gpu, pipeline: wgpu::RenderPipeline }

impl Renderer for MyEngine {
    fn new(surface: &Surface) -> Self {
        let gpu = Gpu::new(surface);
        let shader = gpu.shader("mine", "
            @fragment fn fs(in: Fullscreen) -> @location(0) vec4<f32> {
                return vec4<f32>(ray_dir(in.uv) * 0.5 + 0.5, 1.0);
            }");
        let pipeline = gpu.pipeline(&PipelineSpec::new(&shader, "fs", &[surface.format()]));
        Self { gpu, pipeline }
    }

    fn render(&mut self, surface: &Surface, scene: &Scene) -> bool {
        let Some((back, size)) = surface.back_view_with_size() else { return false };
        self.gpu.update(scene, size);
        let mut encoder = self.gpu.encoder();
        self.gpu.fullscreen(&mut encoder, &back, &self.pipeline, None);
        self.gpu.publish(surface, encoder)
    }
}
```

`gpu` is a convenience. `surface.device()` and `surface.queue()` are plain wgpu: bring the
renderer you already have, draw into `back`, publish with `present_synced_silent`.

**View.** A `Viewport` goes where any element goes:

```rust
use gpui3d_shell::{Engine, Viewport};

// Once, where you create your view:
let viewport = cx.new(|cx| Viewport::new(&Engine::new::<MyEngine>("Mine"), window, cx));

// In render():
div().size_full().flex().child(sidebar).child(div().flex_1().child(self.viewport.clone()))
```

**Controls.** Declare values with `Renderer::sliders`; the viewport shows them in a
glass panel to drag anywhere in the window. To drive them from your own UI, add
`.without_sliders()` and call `viewport.read(cx).set_param(0, 0.5)`.

## Going native

For a binary with no wgpu, start from the folder of an API (`GPUI-VULKAN`, `GPUI-DX12`,
`GPUI-OPENGL`, `GPUI-METAL`): the engine then speaks that API directly. Read the
[rules per API](ARCHITECTURE.md#rules-per-api) first. Most apps should use wgpu.

## Before you build on it

- The engine can use everything wgpu has. The *native* UI renderer covers GPUI's needs only.
- [What is and is not tested](TROUBLESHOOTING.md#what-is-and-is-not-tested) says where you
  would be the first.
- No crate here is on crates.io: depend on a commit (`rev = "..."`) and update when you choose.
