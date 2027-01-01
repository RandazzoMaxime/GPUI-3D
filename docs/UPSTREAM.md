# The GPUI underneath, and keeping it current

```mermaid
flowchart LR
    zed["zed-industries/zed · GPUI"] --> ce["gpui-ce/gpui-ce · community fork"]
    ce --> wgpui["Far-Beyond-Pulsar/WGPUI · winit + wgpu everywhere"]
    wgpui -->|"vendor/wgpui/UPSTREAM"| here["this repository"]
```

`vendor/wgpui` is a copy of WGPUI at the commit in `vendor/wgpui/UPSTREAM`, plus a patch of a
few hundred lines. We follow WGPUI and not Zed directly because Zed's GPUI has one renderer
and one windowing layer per system: there is no single GPU device to share with an engine.

## Update

```bash
tools/sync-upstream.sh           # or a commit
cargo test --workspace
(cd vendor/wgpui && cp ../../Cargo.lock . && cargo test --lib --no-default-features --features font-kit,vulkan,test-support)
tools/gpu-check.sh               # draws with every API and compares
```

The script merges three ways and leaves conflicts in the files.

## Our patch

Every change is marked `GPUI-3D` in the source.

| Where | What |
|---|---|
| `Cargo.toml`, `src/gpui.rs` | wgpu is optional; a native build puts `native-gpu` under its name |
| `src/elements/native_surface.rs` | Native handles of a surface |
| `src/platform/cross/surface_registry.rs` | New surface buffers are cleared for native engines |
| `src/platform/cross/render_context.rs` | Features no UI shader uses are optional on phones and native builds; `GPUI_BASELINE_LIMITS` |
| `src/platform/cross/renderer.rs`, `src/frame_dump.rs` | `GPUI_FRAME_DUMP`; the layer of a native Metal surface |
| `src/platform/cross/renderer.rs`, `shaders/slab_transform.wgsl` | Text uses 4 bind groups, not 5: most phones stop at 4 |
| `src/platform/cross/renderer.rs`, `shaders/backdrop_blur.wgsl` | A wide `backdrop_blur` (radius 8 and up) is made on a frame a quarter of the size, in three passes |
| `shaders/quads.wgsl`, `shaders/shadows.wgsl` | Geometry stops at the content mask; a plain solid quad is drawn without reading its instance per pixel |
| `src/platform/cross/{mobile,touch}.rs`, `build.rs` | Phones: touch, safe area, no desktop services |
| `src/platform/cross/{platform,window}.rs`, `src/platform.rs`, `src/window.rs` | Where those are called; a phone's window is its whole screen |

Removed: upstream's CI and editor settings, its wasm demo, its dylib wrapper. Something that
belongs to every WGPUI user should go there first, as a pull request.
