# Third-party material linked by the MLX engine on macOS

The `mlx` feature of `gravel-sys` (macOS only) links static libraries that `tools/macos/build-mlx.sh` builds from pinned,
checksummed sources. None of their code is copied into this repository; the declarations in `crates/gravel-sys/src/mlx/ffi.rs`
are written from mlx-c's headers. A binary built with the feature contains:

| Project | Version | Licence | Text |
|---|---|---|---|
| MLX, Copyright © 2023 Apple Inc. | v0.32.4 | MIT | `MLX-MIT.txt` |
| mlx-c, Copyright (c) 2023 ml-explore | v0.8.0 | MIT | `mlx-c-MIT.txt` |
| metal-cpp, Apple Inc. | 26 (`metal-cpp_26.zip`) | Apache-2.0 | `metal-cpp-Apache-2.0.txt` |
| nlohmann/json, Copyright (c) 2013-2022 Niels Lohmann | v3.11.3 | MIT | `nlohmann-json-MIT.txt` |
| {fmt}, Copyright (c) 2012 - present, Victor Zverovich and {fmt} contributors | 12.1.0 | MIT | `fmt-MIT.txt` |
