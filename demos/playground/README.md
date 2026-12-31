# Shader playground

Edit a WGSL file, save, and the window follows. Errors show over the image, at your line numbers, and the last good shader keeps running.

![Shader playground](../../docs/screenshots/demo-playground.jpg)

```bash
cp demos/playground/src/start.wgsl my.wgsl
cargo run --release -p demo-playground -- my.wgsl
```

Your file needs one function, `main_fs`. Everything in [`prelude.wgsl`](../../shell/src/prelude.wgsl) is in scope: camera, time, resolution, noise, tone mapping. A comment makes a slider, read in the shader with `param(0)`, `param(1)` and so on:

```wgsl
//@ slider Speed 0 3 0.6
```

Sliders are read when the program starts; the rest of the file is live.

What to keep for your app: `compile` turns a shader into a pipeline or a readable message, without a panic.

## Credits

The starting shader builds on Inigo Quilez's [Domain warping](https://iquilezles.org/articles/warp/) (MIT) and Evan
Wallace's [anti-aliased lines](https://madebyevan.com/shaders/grid/) (CC0).
