# Galaxy

200,000 stars moved by a compute shader, on the device that draws the UI.

![Galaxy](../../docs/screenshots/demo-galaxy.jpg)

```bash
cargo run --release -p demo-galaxy
```

## In your app

```toml
[dependencies]
gpui3d-shell = { git = "https://github.com/RandazzoMaxime/GPUI-3D", features = ["wgpu"] }
```

Copy `src/lib.rs` and its `.wgsl` into your project, then place it in your layout:

```rust
let viewport = cx.new(|cx| Viewport::new(&Engine::new::<Galaxy>("Galaxy"), window, cx));
```

What to keep for your app: the pattern. One storage buffer, written by `move_stars` and read by `star_vs`, that never comes back to the CPU. Swap `gravity` for your forces and you have smoke, crowds or sensor points.

Additive light goes to an HDR target first: stars add up without clipping, then `develop.wgsl` brings the sum to the screen.
