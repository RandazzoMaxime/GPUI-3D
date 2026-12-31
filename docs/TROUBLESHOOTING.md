# Troubleshooting and performance

## It does not start

| You see | Do |
|---|---|
| `no GPU to draw with: ...` | The rest of the line says which GPU was found and what it lacks. In a virtual machine or a container, install a software driver (`mesa-vulkan-drivers`). |
| The same, but the GPU works elsewhere | Look at `VK_ICD_FILENAMES` and `VK_DRIVER_FILES`: a stale path there hides every Vulkan driver. Unset them. |
| `build this variant alone` | Two variants were built together, and Cargo merged their features. Use `cargo run -p gpui-vulkan`, not `--workspace`. |
| `no GPU for this API` with Direct3D 12 | A machine with no GPU: `GPUI_D3D12_WARP=1` accepts Windows' software renderer. |
| `cannot find -lxkbcommon`, `fontconfig` or `wayland` on Linux | `sudo apt install libasound2-dev libfontconfig-dev libwayland-dev libx11-xcb-dev libxkbcommon-dev` |
| Two versions of `wgpu` in one build, types that do not match | Use `gpui3d_shell::wgpu` and `gpui3d_shell::gpui` instead of your own dependencies. |

## It draws wrong

| You see | It is |
|---|---|
| Colours too dark or washed out | The surface is sRGB: write linear colours from your shader, the GPU encodes them. |
| The 3D view is black and the UI fine | `render` returned `false`, or did not publish. Check `present_synced_silent` (wgpu) or `swap_buffers` (native). |
| The image upside down (OpenGL) | `glClipControl(GL_UPPER_LEFT, GL_ZERO_TO_ONE)`: row 0 is at the top, as on every other API. |
| Tearing or half-drawn frames (OpenGL) | `glFinish` before `swap_buffers()`: two contexts do not order their commands. |
| Black pixels here and there | A NaN in your shader. The usual sources are `pow` of a negative, `normalize` of zero and `sin` of a very large number. |

Compare with another API before you search: `GPUI3D_TIME=1.3` freezes the scene, and
`gpui3d-check diff a.png b.png` says whether the two differ.

## It is slow

1. **Release build.** Debug builds already optimize the libraries, not your engine.
2. **Read the frame rate in the header.** It counts engine frames. If it is the display's
   rate, the engine is fine and the cost is in the UI.
3. **`GPUI3D_BENCH=5 cargo run --release -p <variant>`** draws without a limit for 5 seconds
   and prints the frame times, GPU included.
4. **Never `cx.notify()` per 3D frame.** It renders the GPUI view again. Use `set_param` and
   the shared camera, which touch no view.
5. **Is the GPU the one you think?** `RUST_LOG=info` names it. On a laptop the integrated one
   may own the display.

### Measured

`GPUI3D_BENCH=6`, the cube with the whole window composed around it, 960 x 600, release build,
4-core virtual machine, Linux, llvmpipe (**software** rendering):

| | Mean frame | 99th percentile |
|---|---|---|
| Vulkan, native | 0.58 ms | 0.99 ms |
| Vulkan, wgpu | 0.85 ms | 1.37 ms |

Medians of three runs. The scene has almost nothing to draw, so most of a frame is
overhead: expect the gap to shrink as the engine does more.

A real GPU changes every number; `tools/gpu-check.sh` prints yours. The history per commit
and per API is on the benchmark page (see `.github/workflows/bench.yml`).

## Environment variables

| Variable | Effect |
|---|---|
| `GPUI3D_TIME=1.3` | Freezes the scene at that second. |
| `GPUI3D_SIZE=960x600` | Size of the window. |
| `GPUI3D_BENCH=5` | Draws without a limit for 5 s, prints JSON, quits. |
| `GPUI_BASELINE_LIMITS=1` | wgpu only: the limits every phone meets, on your desktop. |
| `GPUI_FRAME_DUMP=frame.png` | Writes what the window shows, twice a second, read back from the GPU. |
| `GPUI_3D_FEATURES=glass` | Panels blur the 3D behind them. |
| `WGPU_BACKEND=vulkan\|dx12\|metal\|gl` | The API under wgpu. |
| `GPUI_PRESENT_MODE=fifo\|mailbox\|immediate` | How frames reach the display. |
| `GPUI_D3D12_DEBUG=1`, `GPUI_GL_DEBUG=1`, `MTL_DEBUG_LAYER=1` | Debug layers. |
| `GPUI_D3D12_WARP=1` | Direct3D 12 in software. |
| `RUST_LOG=info` | GPUI's own messages, once your `main` installs a logger. |

## What is and is not tested

Every row runs in CI, on **software or virtual** GPUs. "Compared" means pixel by pixel.

| System | API | Checked on every push |
|---|---|---|
| Linux | Vulkan | Native compared with wgpu; the six demos and the gallery under a phone's limits; GPUI's own tests on the native renderer |
| Windows | Direct3D 12 | Native compared with wgpu |
| Windows | OpenGL, Vulkan | Native compared with native Direct3D 12 |
| macOS | Metal | Native compared with wgpu |
| Android | wgpu on Vulkan | The gallery on its shader playground, in an emulator: starts, leaves the screen and comes back unchanged, a finger moves a slider |
| iPhone, iPad | wgpu on Metal | The gallery on its shader playground, in a simulator: starts and draws. The build for a real device compiles |

**Not tested:** a real graphics card (the `gpu` job is ready but needs a runner), a real phone
or how fast the heavier demos run on one,
Wayland, two GPUs in one machine, HDR displays.


- OpenGL uses WGL: Windows only.
- When the GPU is lost (a driver reset or update), a wgpu build makes a new device and goes on.
  A native build stops.
- Text input on Android goes through NativeActivity: hardware keys work, the on-screen
  keyboard does not compose text.
- Backdrop blur looks slightly different on Vulkan (premultiplied window) and on the others
  (opaque window), under wgpu as well.
