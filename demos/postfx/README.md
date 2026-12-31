# Post-processing

Ambient occlusion, depth of field and bloom over one scene drawn in HDR.

![Post-processing](../../docs/screenshots/demo-postfx.jpg)

```bash
cargo run --release -p demo-postfx
```

## In your app

```toml
[dependencies]
gpui3d-shell = { git = "https://github.com/RandazzoMaxime/GPUI-3D", features = ["wgpu"] }
```

Copy `src/lib.rs` and its `.wgsl` into your project, then place it in your layout:

```rust
let viewport = cx.new(|cx| Viewport::new(&Engine::new::<PostFx>("Post-processing"), window, cx));
```

What to keep for your app: `effects.wgsl` reads light, normals and depth, and knows nothing about the scene. Replace `draw_scene` with your own drawing into those three targets, and every effect works on it.

To add an effect, write a fragment function in `effects.wgsl`, make its pipeline with `effect("name_fs", HDR_FORMAT)`, and call `self.effect(...)` between two others in `render`.
