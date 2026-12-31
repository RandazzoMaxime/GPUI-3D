# Architecture

What happens between your engine and the screen, and the rules each API imposes. To get
something running first, read [QUICKSTART_WITH_3D.md](QUICKSTART_WITH_3D.md).

## Layers

```mermaid
flowchart TD
    app["Your GPUI app"] --> viewport["shell/ · Viewport, sliders, render thread"]
    engine["Your 3D engine"] -->|draws into a surface| viewport
    viewport --> gpui["vendor/wgpui · GPUI, almost pristine upstream"]
    gpui -->|"feature wgpu"| wgpu["wgpu"]
    gpui -->|"vulkan, dx12, opengl or metal"| native["native-gpu/ · the same types, no wgpu"]
    wgpu --> gpu[("One GPU device")]
    native --> gpu
    engine -->|"wgpu, or native handles"| gpu
```

- **`shell/`** is what you use: `Viewport` (a 3D view for any layout), `Renderer` (the trait
  an engine implements), `gpu` (helpers for wgpu engines), `run` (a ready-made window).
- **`vendor/wgpui/`** is [WGPUI](https://github.com/Far-Beyond-Pulsar/WGPUI), a fork of GPUI
  on winit and wgpu. Our patch on it is small and listed in [UPSTREAM.md](UPSTREAM.md).
- **`native-gpu/`** has the four native backends behind types that carry wgpu's names.

### Why a wgpu-shaped crate

GPUI's renderer is written against `wgpu`. A native build adds one line to GPUI's root:

```rust
extern crate gpui3d_native_gpu as wgpu;
```

From there the renderer compiles unmodified against Vulkan, Direct3D 12, OpenGL or Metal.
The alternative, a renderer of our own, cost 12,000 lines of difference with upstream and had
to be redone at every update. `native-gpu` covers what that renderer uses and nothing more:
one colour target, read-only storage buffers, one linear sampler, no vertex buffer, no
compute. It is not a replacement for wgpu in your engine.

What a native binary still contains: `wgpu-types` (plain enums and structs) and `naga` (which
translates the UI's WGSL at startup).

## Threads

```mermaid
sequenceDiagram
    participant E as render-3d thread
    participant S as Surface (3 buffers)
    participant U as UI thread
    participant G as GPU queue
    loop every display period
        E->>S: back_view_with_size()
        E->>G: submit(3D frame)
        E->>S: present_synced_silent() swaps rendering and ready
        E-->>U: request_frame() wakes the window
        Note over E: sleeps until the next deadline
    end
    U->>S: takes the newest ready buffer
    U->>G: submit(cached UI + surface), present
```

The engine never waits for the UI and the UI never waits for the engine. A gesture writes the
shared camera under a mutex and notifies nobody: the next 3D frame reads it, and no GPUI view
renders. `request_frame` recomposes the window from its cached scene. `present_synced` would
ask for a full redraw of the UI instead, once per 3D frame.

`submit_guard()` is the one lock an engine must hold, from encoding to publishing. It is a
read guard, so engines do not block each other. A window resize takes the write side, because
reconfiguring a swapchain needs an idle queue. The shell holds it for you.

## Three buffers, not two

```mermaid
stateDiagram-v2
    direction LR
    rendering --> ready: engine publishes
    ready --> rendering: engine takes back the older one
    ready --> display: UI composes
    display --> ready: UI gives back the one it showed
```

With two buffers, the engine would have to wait while the UI reads the other one: a 3D frame
that is late would stall on the display, and a slow UI frame would stall the engine. With a
third, each side always finds a free buffer. The swap is one atomic exchange of indices.

The cost is one more texture (8 MB at 1080p). There is no added latency: the UI takes the
newest frame, and a frame the UI had no time to show is replaced, not queued.

## Rules per API

wgpu does all of this itself. The table is for a native engine that gets its device from
`Surface::native_device()` and its texture from `native_back_buffer()`.

| | Order with the compositor | The texture arrives and leaves as | Lock | Before `swap_buffers()` |
|---|---|---|---|---|
| **Vulkan** | Same `VkQueue`: submission order, plus your subpass dependencies | `SHADER_READ_ONLY_OPTIMAL` | `native_queue_lock()` around every `vkQueueSubmit` | `vkQueueSubmit` |
| **Direct3D 12** | Same `ID3D12CommandQueue`: submission order | `PIXEL_SHADER_RESOURCE \| NON_PIXEL_SHADER_RESOURCE` | none, the queue is thread-safe | `ExecuteCommandLists` |
| **OpenGL** | None between two contexts | nothing to declare | `native_queue_lock()` while creating your shared context | `glFinish` |
| **Metal** | Same `MTLCommandQueue`, tracked textures | nothing to declare | none | `commit` |

Keep the `NativeBackBuffer` until your fence says the GPU is done with the frame: it retains
a texture the compositor does not know you use, and a resize may drop its own reference.

### Fences and the swapchain

```mermaid
sequenceDiagram
    participant C as CPU
    participant Q as Queue
    participant P as Display
    C->>P: acquire image i (semaphore A)
    C->>Q: submit, wait A, signal R(i) and timeline n
    C->>P: present image i, wait R(i)
    Note over C,Q: timeline >= n: buffers, textures and staging of that frame are free
```

| | What tells the CPU a frame is done | Swapchain | Images |
|---|---|---|---|
| **Vulkan** | A timeline semaphore; resources wait in a queue of `Arc`s until it passes their number | One acquire semaphore per frame in flight, one release semaphore per image | 3 or more |
| **Direct3D 12** | An `ID3D12Fence`, same scheme | Flip-discard, paced by its waitable object; `ResizeBuffers` after the queue is idle | 3 |
| **OpenGL** | `glFinish` after each presentation | `SwapBuffers` | the driver's |
| **Metal** | Command buffers retain what they use | `CAMetalLayer`, `nextDrawable` | 3 |

Three promises `native-gpu` keeps on every API, because the renderer counts on wgpu's:

- `write_buffer` and `write_texture` take effect before the commands of the next `submit`,
  even commands recorded earlier. Each backend stages writes and runs them in a list of their
  own, just before the main one.
- New buffers and textures are filled with zeros. The renderer leaves some of them unwritten
  on purpose, and filtering reads past the edge of an image.
- `vertex_index` and `instance_index` include the first vertex and first instance. Direct3D 12
  needs root constants for that, OpenGL a uniform.

OpenGL has one more constraint: a context is current on one thread at a time. Every GL access
is a *section* (lock, make current, work, release), and passes are recorded in memory then
replayed at `submit`, so a frame costs two sections.

## Shaders

The UI's WGSL goes through naga when a pipeline is created.

| | Translated to | `@group(g) @binding(b)` becomes | Clip space |
|---|---|---|---|
| **Vulkan** | SPIR-V 1.6 | set `g`, binding `b` | viewport of negative height |
| **Direct3D 12** | HLSL 5.1, then DXBC by FXC (`d3dcompiler_47`, part of Windows) | space `g`, register `b` | as WebGPU |
| **OpenGL** | GLSL 4.50 | point `4g + b` of its class | naga flips y, so does the final blit |
| **Metal** | MSL 2.4 | slot `4g + b` of its class; 30 is naga's | as WebGPU |

## Debug layers

| | Turn it on | Where it writes |
|---|---|---|
| wgpu | On in debug builds; `WGPU_VALIDATION=1` in release | `RUST_LOG=warn`, or a panic |
| Vulkan | `VK_LOADER_LAYERS_ENABLE='*validation'` with the Vulkan SDK installed | stdout |
| Direct3D 12 | `GPUI_D3D12_DEBUG=1`, with "Graphics Tools" from Windows' optional features | stderr |
| OpenGL | `GPUI_GL_DEBUG=1` | stderr |
| Metal | `MTL_DEBUG_LAYER=1` | stderr |

## Phones

winit gives Android and iOS the same event loop as desktops. What the fork adds is in
[MOBILE.md](MOBILE.md): touches become mouse and scroll events, and the swapchain is dropped
when Android takes the window back, then made again.

## How it is checked

CI runs each variant on its own system, reads the frame back from the GPU
(`GPUI_FRAME_DUMP`), and compares backends pixel by pixel with `gpui3d-check`: a native
renderer must draw what wgpu draws. Text of a different API name in the header is left out;
anything else that differs by more than 2/255 on more than 0.2 % of the pixels fails the job.
Hosted machines have no GPU, so this runs on software drivers. `tools/gpu-check.sh` does the
same on yours.

`native-gpu/tests/draw.rs` checks the promises above on each API, with no window. Upstream's own
renderer tests run on the native Vulkan backend too.

## Adding a backend

1. Implement `Gpu` (`native-gpu/src/hal.rs`) in a new module, behind a Cargo feature.
2. Add its shader translation to `shader.rs`, and its place in `api.rs` (`type Native`).
3. Pass the feature through `vendor/wgpui/Cargo.toml` and `shell/Cargo.toml`, add it to `Ui`.
4. `cargo test -p gpui3d-native-gpu --features <api>`, then compare a frame with wgpu's.
