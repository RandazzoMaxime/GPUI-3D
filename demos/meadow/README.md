# Meadow

A windy field in cel shading: 90,000 blades of grass, gusts that cross the hills, no mesh and no texture.

![Meadow](../../docs/screenshots/demo-meadow.jpg)

```bash
cargo run --release -p demo-meadow
```

## In your app

```toml
[dependencies]
gpui3d-shell = { git = "https://github.com/RandazzoMaxime/GPUI-3D", features = ["wgpu"] }
```

Copy `src/lib.rs` and its `.wgsl` into your project, then place it in your layout:

```rust
let viewport = cx.new(|cx| Viewport::new(&Engine::new::<Meadow>("Meadow"), window, cx));
```

What to keep for your app: `grass_vs` builds a blade from its instance number and bends it with `gust`. Give it your own `hill` function, or sample your terrain there, and the grass follows. `toon` turns any light into flat steps.

On a small GPU, lower "Grass density" first.

## Credits

Its random numbers come from Dave Hoskins' [Hash without Sine](https://www.shadertoy.com/view/4djSRW) (MIT).
