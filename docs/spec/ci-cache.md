# Build caching in CI

`.github/workflows/release.yml` checks and tests every push to main and builds, packs and publishes a release for every
tag `v*`; `.github/workflows/windows.yml` checks and tests the Windows build when started by hand. This page records where
the time of a run goes, what the workflows cache, and the risk that the owner accepted for releases.

The owner decided on 2026-12-16 to cache everything in the release pipeline, tags included, after hearing the risk below.
(An earlier decision of the same day, caches for main only and none for tags, is replaced.)

## Where the time goes

Run 49646395763 on 0157f4d (push to main, 9 min 20 s in all, when pushes to main still built the release), from the
step times and the time stamps of cargo's `Compiling` lines in its log:

| Step | Time | Of it |
|---|---|---|
| Install the tools | 28 s | apt, CUDA packages |
| Install Rust and the stubs | 8 s | |
| Format | 2 s | |
| Lint (`clippy --all-targets`) | 1:36 | nvcc in `gravel-kernels/build.rs`: 90 s (21:02:20 to 21:03:50) |
| Test | 3:48 | compile 2:01, of it nvcc 97 s (21:03:57 to 21:05:34); the tests 1:46 |
| Build (`--release -p gravel`) | 2:43 | nvcc 97 s (21:07:54 to 21:09:31); the workspace and the fat LTO link after it 55 s |
| Pack | 10 s | |

So the downloads are not the cost. The kernels are compiled three times per run, about 4 min 44 s in all, and each time
everything that depends on `gravel-kernels` waits for them. The dependencies take about 30 to 55 s per step, mostly while
nvcc runs beside them on the same four cores.

Why three times: cargo runs a build script once per profile and per way it was compiled. Clippy compiles the workspace's
build scripts itself (`RUSTC_WORKSPACE_WRAPPER`), so `cargo test` compiles and runs `build.rs` again, and the release
profile does it a third time. None of that can be shared through cargo without changing how the lint, the tests or the
release are built, which is out of scope: the profiles stay as they are.

## Why caching `target/` alone is not enough

`build.rs` prints `cargo:rerun-if-changed` for `kernels/nvidia/`, `src/params.rs`, `src/params/` and `build.rs`. Cargo
decides those by modification times, and a fresh checkout gives every file the time of the checkout, newer than any
restored fingerprint. So with a restored `target/` the build script still runs, and all of nvcc with it. The same holds
for every crate of the workspace: only the dependencies from crates.io, which cargo fingerprints by version, are reused.
Setting the checkout's times from git history would make cargo trust times instead of contents, and a commit dated
before the cached build could then be skipped: not done.

## The design

Three caches, all through `actions/cache/restore` and `actions/cache/save` (GitHub's own action, pinned by commit):
the cubins, the compiled dependencies in `target/`, and the crates' sources (`$CARGO_HOME/registry/index` and `cache`).
Every run restores them, on main, on a tag and on any other ref; only runs on main save them (see "Saving").

### The cubins: `tools/ci/nvcc-cache.sh`

The workflow puts a small shim named `nvcc` first on `PATH` (and points `GRAVEL_NVCC_LEGACY` at a second one for
the CUDA 12 compiler), which runs `tools/ci/nvcc-cache.sh REAL_NVCC ARGUMENTS...`. `build.rs` is unchanged: it finds
`nvcc` on `PATH` first, as it always does. For a compile to a cubin the script hashes:

- its own format version,
- `REAL_NVCC --version` and the host compiler's `gcc --version` and `g++ --version`,
- `NVCC_PREPEND_FLAGS`, `NVCC_APPEND_FLAGS` and `NVCC_CCBIN`,
- the arguments, without the output file and with each include directory replaced by a placeholder,
- the source as nvcc's device pass preprocesses it for that target (`nvcc --cubin -arch=... -E`), without the line
  markers, which only carry paths.

The preprocessed source holds every header it includes, from `kernels/nvidia/`, the generated `gravel_params.h` and
CUDA, after every `#if` on `__CUDA_ARCH__`: nothing that decides the cubin's bytes can change without changing the key,
also when `build.rs` or the layout of the sources changes, so the cache needs no list of inputs to keep up to date. A hit
copies the stored cubin, a miss runs nvcc and stores what it wrote, and anything that is not a compile to a cubin
(`--version`, for one) goes straight to nvcc.

Measured here (CUDA 13.5, `moe`, `gdn` and `dense` for `sm_80` and `sm_120a`): a cubin's bytes do not depend on the
directory it is written to or on where `gravel_params.h` lies, and preprocessing takes about 0.05 to 0.15 s where a
compile takes 0.8 to 2 s.

Because the key is the content, this cache helps even within one run: the lint compiles the cubins, and the test build
(and on a tag the release build) takes them from the cache. The actions cache entry is keyed by the tools (below) and a hash of
`kernels/nvidia/**`, `build.rs`, `src/params*` and the script, and restores the newest entry of the same tools when that
misses: an entry that no longer matches is simply never hit. Before a new entry is saved, the cubins that this run did
not use are deleted, so it holds only the current ones, some tens of MB.

### On Windows

`build.rs` can start only an `.exe` there, so the shim is `tools/ci/nvcc-shim.c`, which the job compiles with MSVC's `cl`
(about 100 lines, no dependencies). It reads the real nvcc from a `.target` file beside it and runs the same
`nvcc-cache.sh` through Git Bash, with `MSYS_NO_PATHCONV=1` so that Git Bash leaves Windows paths alone. On Windows the
host compiler in the key is `cl`, by the banner it prints with its version. Starting programs is slow there, so the script
works out the compilers' versions once per job and compiler. The Windows release job and `windows.yml` have the same tools
key, so the release job finds the cubins that `windows.yml` compiled on main; `windows.yml` leaves out the `sm_60` and
`sm_70` variants (`GRAVEL_CUDA_ARCHS`), so those are compiled in the release job.

### The dependencies: `target/`

`target/` is restored by a key of the kind of build (`linux-dev` for the lint and tests in the container, `check` for
`windows.yml`), the tools and `Cargo.lock`, without a fallback to other keys, so an entry never
gathers the dependencies of older lock files. Before it is saved, `tools/ci/prune-target.sh` deletes everything of the workspace's own
crates (`build/gravel*`, the uplifted `gravel*` and `libgravel_*` files, `examples/`, `incremental/`): they are
rebuilt in every run anyway, and the test programs are most of the size. `CARGO_INCREMENTAL=0` keeps cargo from writing
incremental data that nobody reads.

### The key of the tools

`tools/ci/tools-key.sh`: a hash of `uname -sm`, the runner image (`ImageOS`, `ImageVersion`), `/etc/os-release` and,
in the Linux container, the versions of the installed CUDA, compiler, C library and binutils packages (`dpkg-query`), on
Windows the banner of `cl` and the `INCLUDE` and `LIB` paths (which name the MSVC and SDK versions), `nvcc --version`,
`rustc -vV`, `cargo -V` and `rust-toolchain.toml`. A new image, a CUDA or compiler update, or a new toolchain gives new
keys, so nothing built by an older tool is reused. CUDA 12's nvcc is left out because every cubin's own key has its
compiler's version; a new runner image (about weekly) starts new caches.

### Saving

The entries are saved at the end of the job, only when every step passed, only when the exact key missed, and only by
runs on main. GitHub lets a run restore the caches of its own ref and of the default branch, so an entry that a tag or
another branch saved could be restored by nothing else. One consequence: since pushes to main no longer build the
release, no run on main compiles the release profile's dependencies, and a tag compiles them from nothing (its cubins
and its lint and test dependencies still come from the caches). In the
container, `actions/cache` needs `tar`, which the image has, and uses `zstd`, which the workflow installs (otherwise it
falls back to gzip). GitHub keeps 10 GB of caches per repository and evicts entries unused for a week; one target entry
and a few cubin entries stay far below that.

## Release tags use the caches: the risk the owner accepted

A tag run restores the entries that runs on main saved, and its release build takes cubins from the cache. Anything
wrong in such an entry then reaches the published binaries: a cubin stored under a key that does not describe it (a bug in
the script, an input it does not hash), or an entry written by a run whose workflow or build scripts were changed to
write something else, since anything that can push to main can write the caches that a release reads. The kernels of a
release would then not be what the pinned CUDA compilers make of the tagged sources. Building releases from nothing
avoids this at the cost of a few minutes per release; the owner chose the caches on 2026-12-16, knowing this. What limits
the risk: the cubin key is the preprocessed source, the compiler versions and the arguments; the tools key changes with
any tool; only main writes caches; a tag's summary says how many cubins came from the cache (a line in the run summary
and a notice); and a release can always be rebuilt from nothing by deleting the caches first (repository settings,
Actions, Caches), which is the owner's to do.

## Local dry run

The three cargo commands of the job, run here in the job's order with the shim in front of CUDA 13.5's nvcc, all six
variants (140 cubins), on throttled E-cores with LTO off, so the times only compare the runs with one another:

| Run | Lint | Test build | Release build | nvcc |
|---|---|---|---|---|
| Nothing cached | 115 s | 54 s | 92 s | 140 misses, then 140 hits twice |
| Pruned `target/`, touched sources, same `CARGO_HOME` with the crates' sources extracted again | 11 s | 33 s | 41 s | 140 hits three times |

In the second run cargo compiled only the 10 crates of the workspace. The cubins that the lint got from nvcc and those
that the release build got from the cache were byte for byte the same. With a different `CARGO_HOME` path, every
dependency was compiled again, because the path of their sources is part of their fingerprint; in the container it is
always `/github/home/.cargo`. Pruned, `target/` was 1.1 GB, 253 MB as zstd (with LTO off; the release profile's fat LTO
changes what the dependencies emit, so the real entry can differ), and the cubins 36 MB, 4.2 MB as zstd.

## What only a real run can show

The workflows themselves cannot be run here, and the Windows shim was only checked for syntax against stand-in headers.
The first two runs on main after this lands should show, in the run summary, all cubins compiled by nvcc in the lint and
taken from the cache in the test build of the first run, and all taken from the cache in the second, with the
dependencies and the crates' sources restored and only the `gravel*` crates compiled. A run of `windows.yml` on main
shows the same for Windows and is the first test of `nvcc-shim.c`; it should run, by hand, before the next tag. A tag's
summary should then show its cubins from the cache, except those of `sm_60` and `sm_70` in the Windows release job.
