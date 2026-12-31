# Contributing

This repository accepts contributions **from forks only**.

## What to do

1. [Fork](https://github.com/RandazzoMaxime/GPUI-3D/fork) the repository.
2. Create a branch **on your fork** (never on this repository).
3. Open a pull request against `main`.
4. Wait for the maintainer to review and merge.

By opening a pull request, you license your contribution under [0BSD](LICENSE), same as the original GPUI-3D code.

## Before you open it

```bash
cargo fmt
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

These are what CI runs first. Then it draws with every API and compares the frames. If your
change touches drawing and you have a GPU, `tools/gpu-check.sh` does the same on your machine.

## A new demo

Copy `demos/ocean` (one shader) or `demos/galaxy` (compute), rename the crate, add it to
`demos/gallery` and write its README: a screenshot, how to run it, and what someone else can
take from it. Keep it to the one dependency, and generate its assets.

## Where things go

| | |
|---|---|
| `shell/` | The viewport, its helpers, the ready-made window |
| `demos/` | One crate per demo |
| `templates/app/` | What `cargo generate` copies |
| `native-gpu/` | The native backends |
| `vendor/wgpui/` | Upstream GPUI. Keep changes here rare and marked `GPUI-3D` |

## What GitHub blocks on this repository

A ruleset is active on every branch. Only the owner can:

- create a branch here
- push commits here
- merge a pull request

Everyone else works on a fork and opens a PR. That is the whole workflow.
