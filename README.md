# GPUI-3D

**A GPUI interface on top, your real-time 3D engine underneath.** One GPU device, no copies, and
the interface is never redrawn for a 3D frame. Windows, macOS, Linux, Android, iOS.

[![Meadow](docs/screenshots/demo-meadow.jpg)](demos/meadow)

| [Ocean](demos/ocean) | [Post-processing](demos/postfx) | [Volume](demos/volume) |
|---|---|---|
| ![Ocean](docs/screenshots/demo-ocean.jpg) | ![Post-processing](docs/screenshots/demo-postfx.jpg) | ![Volume](docs/screenshots/demo-volume.jpg) |
| **[Galaxy](demos/galaxy)** | **[Shader playground](demos/playground)** | **[The starter cube](GPUI-WGPU)** |
| ![Galaxy](docs/screenshots/demo-galaxy.jpg) | ![Playground](docs/screenshots/demo-playground.jpg) | ![Cube](docs/screenshots/wgpu.png) |

```bash
git clone https://github.com/RandazzoMaxime/GPUI-3D && cd GPUI-3D
cargo run --release -p demo-gallery
```

## Start your own

```bash
cargo generate RandazzoMaxime/GPUI-3D templates/app --name my-app
```

An app with state, components, a 3D engine and its shader, one file each. To add 3D to a GPUI
app you already have, it is one dependency and one element: see the
**[quickstart](docs/QUICKSTART_WITH_3D.md)**.

```rust
let viewport = cx.new(|cx| Viewport::new(&Engine::new::<MyEngine>("Mine"), window, cx));
```

## Choose what draws

| Variant | Your engine speaks | wgpu in the binary | Systems |
|---|---|---|---|
| [`GPUI-WGPU`](GPUI-WGPU/src/main.rs) | wgpu | yes | all |
| [`GPUI-VULKAN`](GPUI-VULKAN/src/main.rs) | Vulkan 1.3 | no | Windows, Linux |
| [`GPUI-DX12`](GPUI-DX12/src/dx12_cube.rs) | Direct3D 12 | no | Windows |
| [`GPUI-OPENGL`](GPUI-OPENGL/src/opengl_cube.rs) | OpenGL 4.5 | no | Windows |
| [`GPUI-METAL`](GPUI-METAL/src/metal_cube.rs) | Metal | no | macOS |

Take wgpu unless you have a reason not to. The native variants are for an engine that already
speaks its API: the interface then draws through that API too, on the same device. Run one at a
time: `cargo run --release -p gpui-vulkan`.

### GPUI Fast (optional)

[`GPUI-FAST`](GPUI-FAST/src/lib.rs) draws the interface with
[GPUI Fast](https://github.com/longbridge/gpui-fast) instead of the repository's GPUI, on Windows
and Linux. The engine file is `GPUI-WGPU`'s, unchanged, on the interface's wgpu device. It is a
separate workspace: a script fetches a pinned GPUI Fast and applies
[a small patch](tools/gpui-fast.patch) (wgpu on Windows, and swapping a texture's view).

```bash
bash tools/gpui-fast.sh
cargo run --release --manifest-path GPUI-FAST/Cargo.toml
```

It is the starter cube only: no sliders, gallery or frame dumps. On Windows, popups stay inside
their window, and a lost GPU stops the drawing.

## How it works

- GPUI creates the GPU device and your engine draws on it, into a triple-buffered surface the
  interface composes directly.
- Your engine has its own thread. It publishes a frame and wakes the window, which recomposes
  from its cached scene.
- GPUI stays close to upstream: native APIs plug in under wgpu's own names, so an update is
  [one script](docs/UPSTREAM.md).

| Read | For |
|---|---|
| [Quickstart](docs/QUICKSTART_WITH_3D.md) | A new app, or 3D in the one you have |
| [Architecture](docs/ARCHITECTURE.md) | Threads, buffers, fences, the rules of each API |
| [Troubleshooting and performance](docs/TROUBLESHOOTING.md) | Errors, environment variables, measures, what is tested |
| [Phones](docs/MOBILE.md) | Android and iOS builds |
| [Upstream](docs/UPSTREAM.md) | Which GPUI this is, and how to update it |

## Contributing

From a fork, by pull request: see [CONTRIBUTING.md](CONTRIBUTING.md). A demo is a good first one.

## License

[0BSD](LICENSE): reuse it for anything, credit welcome and never required. `vendor/wgpui` is
Apache-2.0. The demos [credit](demos/README.md#credits) the shader authors they build on. Details in
[NOTICE](NOTICE).
