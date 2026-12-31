# Volume rendering

A 3D density texture raymarched with absorption, soft shadows and a clip plane.

![Volume rendering](../../docs/screenshots/demo-volume.jpg)

```bash
cargo run --release -p demo-volume
```

## In your app

```toml
[dependencies]
gpui3d-shell = { git = "https://github.com/RandazzoMaxime/GPUI-3D", features = ["wgpu"] }
```

Copy `src/lib.rs` and its `.wgsl` into your project, then place it in your layout:

```rust
let viewport = cx.new(|cx| Viewport::new(&Engine::new::<Volume>("Volume rendering"), window, cx));
```

Show a scan instead of the generated nebula: a folder of grey PNG, JPEG or TIFF slices, as CT, MRI and microscopy tools export them.

```bash
cargo run --release -p demo-volume --features image -- path/to/slices
```

What to keep for your app: `Gpu::volume` uploads the voxels, `slices::read` loads a folder, and `transfer` in the shader turns density into colour. Change that function first: it is where a bone becomes white and skin becomes clear.
