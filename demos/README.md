# Demos

| | |
|---|---|
| [![Meadow](../docs/screenshots/demo-meadow.jpg)](meadow) **[Meadow](meadow)**: wind and grass in cel shading | [![Ocean](../docs/screenshots/demo-ocean.jpg)](ocean) **[Ocean](ocean)**: a sea in one shader |
| [![Post-processing](../docs/screenshots/demo-postfx.jpg)](postfx) **[Post-processing](postfx)**: occlusion, focus, bloom | [![Volume](../docs/screenshots/demo-volume.jpg)](volume) **[Volume](volume)**: a cloud, or your CT scan |
| [![Galaxy](../docs/screenshots/demo-galaxy.jpg)](galaxy) **[Galaxy](galaxy)**: 200,000 stars in compute | [![Playground](../docs/screenshots/demo-playground.jpg)](playground) **[Playground](playground)**: your WGSL, live |

All of them behind tabs, on a computer or a [phone](../docs/MOBILE.md):

```bash
cargo run --release -p demo-gallery
```

Each demo is a crate with one dependency, a `lib.rs` you can copy, and its shaders. They run on
every system wgpu runs on. Add `GPUI_3D_FEATURES=glass` for panels that blur the 3D behind them.

## Credits

These shaders stand on other people's work: afl_ext (ocean waves), Dave Hoskins (random numbers),
Inigo Quilez (domain warping), Evan Wallace (contour lines), Dennis Gustafsson (depth of field) and
Krzysztof Narkowicz (tone mapping). Links and licenses are in [NOTICE](../NOTICE). Something
missing? Open an issue.
