# Ocean

An endless sea at sunset in a single fragment shader.

![Ocean](../../docs/screenshots/demo-ocean.jpg)

```bash
cargo run --release -p demo-ocean
```

## In your app

```toml
[dependencies]
gpui3d-shell = { git = "https://github.com/RandazzoMaxime/GPUI-3D", features = ["wgpu"] }
```

Copy `src/lib.rs` and its `.wgsl` into your project, then place it in your layout:

```rust
let viewport = cx.new(|cx| Viewport::new(&Engine::new::<Ocean>("Ocean"), window, cx));
```

What to keep for your app: it is the smallest engine here, one pipeline and one draw. Start from it when your idea is a fullscreen shader.

## Credits

The waves are adapted from afl_ext's [Very fast procedural ocean](https://www.shadertoy.com/view/MdXyzX) (MIT). The
colours come out through Krzysztof Narkowicz's [ACES curve](https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/).
