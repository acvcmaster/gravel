# Gravel on Windows

Milestone `w1/windows` (owner, 2026-12-15): Gravel builds and runs natively on Windows 10 and 11, x86-64, with the MSVC
toolchain. Everything else stays the same: one model shape, one quantization, the same NVIDIA kernel variants as on
Linux (`docs/spec/gpu-archs.md`). The operating system is a platform layer, not a new target in the sense of
`AGENTS.md`. Linux behaves exactly as before.

**Status: compiled for Windows, the platform code run under Wine, and the tests that need no card run once on GitHub's
`windows-latest` (2026-12-16, below). Never run on a Windows machine of ours, never with a
card on Windows.** The list of what has only been compiled is at the end.

## Design

All code that differs between the two systems lives in the two crates that may hold `unsafe`:

| Where | What |
|---|---|
| `gravel-sys/src/platform/{linux,windows}/` | memory, files, the direct-read ring, rotational disks, signals, stdout, shared libraries |
| `gravel-sys/src/platform/records.rs` | Windows byte layouts and decisions in plain Rust, tested on Linux too |
| `gravel-cpu/src/platform/{linux,windows}.rs` | the CPU census, thread affinity, futex waits |
| `gravel-cpu/src/platform/records.rs` | parsing of `GetLogicalProcessorInformationEx` and the census made from it, tested on Linux too |

Each side has the same items with the same signatures, and `platform/mod.rs` picks one with `cfg`. The crates above call
one API and have no `cfg(windows)` of their own, apart from tests that need a Linux path (`/dev/shm`, a symbolic link,
sysfs). Other operating systems fail to compile with a message.

New safe APIs that the higher crates use instead of `std::os::unix` and `libc`:

- `gravel_sys::file`: `read_exact_at` and `write_all_at` (positional), `UnbufferedFile` (direct reads from several
  threads), `DIRECT_ALIGN`, `path_identity` and `file_identity`, `link_count`, `allocated_bytes`, `free_bytes`,
  `rename_no_replace`.
- `gravel_sys::host_memory::available_bytes`.
- `gravel_sys::signals`: `Signals`, `INTERRUPT`, `TERMINATE`, `HANG_UP`.
- `gravel_sys::stdout::wait_until_reader_gone`.
- `gravel_cpu::Census`, `Topology::from_census`, `CpuChoice::resolve_with`.

Dependencies: `windows-sys` 0.101 (MIT or Apache-2.0, Microsoft) on Windows only, in `gravel-sys` and `gravel-cpu`.
`libc`, `rustix` and `signal-hook` are now Linux-only dependencies of `gravel-sys` (and `libc` of `gravel-cpu`); `gravel`,
`gravel-model` and `gravel-core` no longer depend on them. `gravel-model` now depends on `gravel-sys`. `windows-sys` links
through `raw-dylib`, so it needs no import libraries.

## What each part does on Windows

| Linux | Windows | Differences |
|---|---|---|
| `io_uring` with `O_DIRECT`, fixed files, registered buffers (`PageReader`) | One I/O completion port; files opened with `FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED`; one `OVERLAPPED` per page buffer at a fixed address; `GetQueuedCompletionStatusEx` in batches of 64, with timeout 0 to poll and `INFINITE` to block | Both `UringMode`s run alike (a port has no submitting thread, so the single-issuer refusal does not exist). A read that fails at once is delivered as a failed completion instead of stopping the reader. `ReadStatus::Failed` carries a Win32 error code. The logical sector size must divide 4096, or `DirectFile::open` refuses with `SectorSize` |
| `O_DIRECT` + `pread` from several threads (expert and table loading) | `UnbufferedFile`: `FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED`, one event per read, waited with `GetOverlappedResult` | Overlapped, because Windows runs one read at a time on a synchronous handle |
| `pread`/`pwrite` | `seek_read`/`seek_write` in a loop | Moves the handle's cursor, which nothing uses |
| Rotational disk from sysfs (`queue/rotational`, partitions, `slaves`) | Volume of the path (`GetVolumePathNameW`, `GetVolumeNameForVolumeMountPointW`, or `\\.\X:` for a drive letter without one), `IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS`, then `IOCTL_STORAGE_QUERY_PROPERTY` with `StorageDeviceSeekPenaltyProperty` on each `\\.\PhysicalDriveN` | Same rule: any disk with a seek penalty refuses (`Rotational`, names `PhysicalDriveN`); a disk that does not answer, a network drive, a RAM disk or an optical drive refuses as `UnknownDevice` |
| `mmap` + `MAP_NORESERVE`, `MADV_HUGEPAGE` | `VirtualAlloc(MEM_RESERVE)` of the size plus 2 MiB, then `MEM_COMMIT` of the aligned range | Windows has no overcommit: committed bytes count against RAM plus page file (RAM only where touched), so a table larger than both is refused. No large pages (they need `SeLockMemoryPrivilege`) |
| `MemAvailable` | The smaller of `ullAvailPhys` and `ullAvailPageFile` of `GlobalMemoryStatusEx` | Both include droppable cache. Every allocation is committed in full on Windows, so the RAM plans (`RamPlan`, `--ngram-table ram`, `--expert-ram`) also need that much commit charge left, and refuse with the numbers otherwise instead of failing with error 1455 |
| `RLIMIT_MEMLOCK` | `u64::MAX` (no limit) | The CUDA driver's pinning and overlapped reads are not counted against a per-process limit on Windows, so the memlock check of `gravel doctor` always passes |
| sysfs topology: `cpu_core`, `thread_siblings_list`, `cpuinfo_max_freq` | `GetLogicalProcessorInformationEx(RelationProcessorCore)`; CPU number = `64 * group + bit`; P-cores = cores of the highest `EfficiencyClass` when classes differ | Same rule, same code after the census (`Topology::from_census`): never core 0, never E-cores, swap threads on second threads. No per-core maximum frequency, so all P-cores count as equally fast and go by number. Only the calling thread's processor group counts (all of a machine with up to 64 logical CPUs) |
| `sched_setaffinity` | `SetThreadGroupAffinity` | A thread started later does not inherit it (only `confine_current_thread` relied on that, for itself). A list that spans two groups is refused |
| `futex` | `WaitOnAddress`, `WakeByAddressSingle`/`WakeByAddressAll` | A wake of more than one wakes all, which the pool's loop allows |
| `SIGINT`, `SIGTERM`, `SIGHUP` (`signal-hook`) | `SetConsoleCtrlHandler`: Ctrl+C and Ctrl+Break → `INTERRUPT` (2), closing the console → `HANG_UP` (1), log-off and shutdown → `TERMINATE` (15) | The numbers are Linux's, so exit codes are the same (130, 143). For the last three, Windows ends the process about 5 s after the event; the handler holds it 4 s so that the command can stop |
| `poll` on stdout for a vanished reader | Not available | `wait_until_reader_gone` returns false at once; a closed pipe is noticed at the next write |
| `dlopen("libcuda.so.1")`, `dlopen("libnvidia-ml.so.1")` (p6's `dynamic_api!`) | `LoadLibraryExW("nvcuda.dll")`, `nvml.dll`, then `C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll`, searching only the system directory for bare names | Same macro; only `Library` and the file lists are per platform (`platform/*/library.rs`) |
| `nvcc` on `PATH`, then `/opt/cuda/bin/nvcc` | `nvcc` on `PATH`, then `%CUDA_PATH%\bin\nvcc.exe` | `nvcc` needs `cl.exe` on Windows |
| `DirectFile::read_exact_at` (s1) with `pread` | the overlapped read of `UnbufferedFile`, whose event has its low bit set so that no completion port sees it | |
| `renameat2(RENAME_NOREPLACE)` | `MoveFileExW` without `MOVEFILE_REPLACE_EXISTING` | Both refuse to replace atomically |
| `st_dev`/`st_ino`, `st_nlink`, `st_blocks`, `fstatvfs` | `GetFileInformationByHandle` (volume serial, file index, links), `FileStandardInfo.AllocationSize`, `GetDiskFreeSpaceExW` on the file's final path | |
| Sector size (not checked; `EINVAL` on misaligned reads) | `FileStorageInfo.LogicalBytesPerSector`, or `GetDiskFreeSpaceW` where that is missing | |

Decisions made without measuring (nothing on Windows was measured): IOCP rather than IoRing (IoRing needs Windows 11 and
has no registered-file advantage over a port for 4 KiB reads that would justify two code paths; it can be added behind the
same `Ring` interface later); batches of 64 completions per call; `FILE_SKIP_SET_EVENT_ON_HANDLE` but not
`FILE_SKIP_COMPLETION_PORT_ON_SUCCESS` (every read posts a packet, which keeps one completion path); one event per
`UnbufferedFile` read.

## What was checked, and how to repeat it

Evidence and scripts: `models/artifacts/2026-12-15/w1/`.

### Gate A: check and clippy for `x86_64-pc-windows-msvc` (the main target)

```sh
cd /path/to/gravel
source models/artifacts/2026-12-15/w1/msvc-env.sh
cargo check --workspace --all-targets --target x86_64-pc-windows-msvc
cargo clippy --workspace --all-targets --target x86_64-pc-windows-msvc -- -D warnings
```

Both clean. `msvc-env.sh` exists because `ring` (under `rustls`) compiles C in its build script and `cc` accepts only
`cl.exe` or `clang-cl` for MSVC targets. Without Microsoft's headers that cannot compile, so the script puts in a stand-in
that writes empty objects. `check` and `clippy` never link, so this is enough, but **`ring`'s C code is not compiled for
MSVC by Gate A**. Gate C compiles and links it for the GNU target.

### Gate B: Linux, unchanged

Full build, `cargo test --no-fail-fast`, clippy and fmt, and `answer_bits` on card 0 with the four hashes (see the report of
the milestone for the run).

### Gate C: the tests run on Windows APIs, under Wine, for `x86_64-pc-windows-gnu`

Tools, both downloaded once and only used here: llvm-mingw 20261202 (ucrt, x86_64 Linux host) in
`models/toolchains/llvm-mingw/`, and Wine from Proton Experimental (experimental-11.0-20261203b) in `/opt/proton`
(read-only), with the prefix `models/wine-prefix` (Windows 10.0.19045).

```sh
rustup target add x86_64-pc-windows-gnu
source models/artifacts/2026-12-15/w1/gnu-env.sh   # linker, C compiler, runner = wine-runner.sh
cargo test --workspace --target x86_64-pc-windows-gnu --no-fail-fast -- \
  --skip direct_io::tests::rotational_refusal --skip ngram::
```

The same as one script, with its output: `models/artifacts/2026-12-15/w1/gate-c.sh` and `gate-c.txt`. Inside
`cpu-job.sh` the whole run takes longer than the queue's 30 minutes the first time (it builds everything for the GNU
target); run it again, or one crate at a time with `-p`.

`gnu-env.sh` also needs `models/toolchains/gnu-shims/` (`libgcc_eh.a` is a copy of llvm-mingw's `libunwind.a`, `libgcc.a`
an empty archive; Rust's GNU target asks for both). `wine-runner.sh` runs each test binary with the prefix and
`WINEDEBUG=-all`. The two skips are the disk check, see below.

What Gate C ran for real on Wine's implementation of the Windows API: the IOCP ring with unbuffered overlapped reads (all
`direct_io::tests::page_reader` tests: random batches, a full queue, polling only, blocking collection 2,000 times, dropping
with reads in flight, foreign slots), `UnbufferedFile` from four threads, positional reads and writes, file identities,
link counts, allocation size, free bytes, the no-replace rename, `VirtualAlloc` reservation and commit with 2 MiB alignment,
`GlobalMemoryStatusEx`, `LoadLibraryExW` and `GetProcAddress`, the console handler, `GetLogicalProcessorInformationEx`,
`GetThreadGroupAffinity` and `SetThreadGroupAffinity`, `WaitOnAddress` in the worker pool, and every test of the higher
crates that needs no card. Result on f09a13b plus the last test fix: 1,258 passed, 0 failed, 239 ignored (`gate-c.txt` and
`gate-c-sys.txt` in the evidence directory).

**Answers that are only Wine's**, not evidence about Windows:

- The disk check: Wine maps the Linux file system as drive `Z:`, which has no volume name, and opening `\\.\Z:` is denied,
  so every file there is refused as `UnknownDevice`. That is the right refusal for a disk that does not answer, but it means
  the seek-penalty query never ran on a real disk. `rotational_refusal` and the n-gram tests (which open the table through
  `DirectFile::open`) are skipped for that reason, as Linux CI skips them on an unknown disk.
- The topology: Wine builds the core records from Linux's view and reports `EfficiencyClass` as Wine chooses; the tests
  that check the hybrid layout use recorded byte buffers (`gravel-cpu/src/platform/records.rs`), not Wine's answer.
- `FileStorageInfo` is not implemented by Wine; the sector size came from the `GetDiskFreeSpaceW` fallback.
- Wine has no CUDA: nothing that opens a card ran.

Tests that are ignored on Windows (with the reason in the attribute), because they test something only Linux has or
assume Linux file semantics:

| Test | Why |
|---|---|
| `gravel` `image::...::refuses_what_is_not_an_image_file` | reads `/dev/zero` |
| `gravel` `doctor::...::keeps_the_other_options_where_they_exist`, `quotes_only_what_needs_it` | Unix paths, which Windows makes absolute with a drive |
| `gravel` `tests/complete.rs` `is_130_when_interrupted` | sends `SIGINT` with `kill` |
| `gravel` `tests/complete.rs` `is_0_when_the_reader_leaves_...` | Windows cannot wait for a pipe's reader to leave |
| `gravel` `remote::...::explains_a_request_that_is_too_large` | see below |
| `gravel-model` `partial::...::rejects_a_file_replaced_...`, `refuses_a_replaced_partial_file_...`, `convert::...::counts_only_the_blocks_a_stale_partial_file_has` | under Wine a removed file that is still open keeps its name until the last handle closes (classic Windows semantics); Windows 10 1903 and later use POSIX deletion on NTFS, where they may pass. The last also needs a sparse file from `set_len`, which NTFS allocates. Unverified on NTFS |
| `gravel-server` `search::https::...::refuses_broken_and_oversized_answers` | hangs under Wine: the test's stand-in server writes 3 MiB, the client closes, and the write never ends. Unverified on Windows |
| `gravel-sys` `direct_io::...::refuses_tmpfs_...`, `a_failed_submission_stops_the_reader`, and the real-disk tests | Linux paths and `io_uring`'s single issuer (not compiled on Windows) |

Differences that Gate C found, for a real machine to confirm:

- **Oversized requests to a remote server**: the client of `gravel chat --remote` may report a reset connection instead
  of the server's 413. The server answers and then closes while the client is still sending; on Windows the reset discards
  the answer that the client has not read yet. Not fixed (it is in `gravel-server`/`gravel` remote code).
- **The partial file of a conversion**, as in the table above: if Windows keeps a removed open file's name, a stale
  partial file can be taken for the current one. Only matters when two conversions race on one output.
- Directories cannot be flushed on Windows without write access; `gravel_sys::file::sync_directory` does nothing there and
  the rename writes through instead (`MOVEFILE_WRITE_THROUGH`).

## Building and running on a Windows machine (for the owner)

1. A recent NVIDIA driver with Blackwell support (it installs `nvcuda.dll` and `nvml.dll` in `System32`).
2. Visual Studio Build Tools 2022 or later with "Desktop development with C++" (MSVC and the Windows SDK; Microsoft's
   licence applies).
3. The CUDA toolkit 13.5, the version the kernels are tested with (it sets `CUDA_PATH`). Only `nvcc` and its headers are
   needed to build. For Pascal and Volta also the nvcc of CUDA 12.9 (its installer sets `CUDA_PATH_V12_9`, which the build finds);
   without it, build with `GRAVEL_CUDA_ARCHS` naming the other variants (`gpu-archs.md`).
4. [rustup](https://rustup.rs), default host `x86_64-pc-windows-msvc`; the repository's `rust-toolchain.toml` picks the
   toolchain.
5. Open "x64 Native Tools Command Prompt for VS", so that `nvcc` finds `cl.exe`, and in the repository:

   ```bat
   cargo build --release
   cargo test --no-fail-fast
   cargo clippy --all-targets -- -D warnings
   cargo test --release -- --ignored   :: GPU and checkpoint tests, with a card and the pack
   target\release\gravel.exe doctor --pack D:\packs\qwen4-35b-a3b.v2.gravel
   target\release\gravel.exe serve --pack D:\packs\qwen4-35b-a3b.v2.gravel
   ```

   Keep the pack on an NVMe drive formatted with NTFS (4 KiB or 512-byte sectors). `gravel doctor` shows what the disk
   check found and the CPU layout chosen.
6. Worth checking first on a real machine: `gravel doctor` (disk check, CPU layout, RAM), `answer_bits` on the card against
   the Linux hashes of the same card, and Ctrl+C in `gravel chat` and `gravel serve`.

The CI job `.github/workflows/windows.yml` runs format, check, clippy and the tests that need no card on `windows-latest`.
It runs only when started by hand (`workflow_dispatch`), never on a push, so nothing Windows runs on GitHub before a tag.
It has not run yet. It installs `nvcc` the same way as the release job (below).

## nvcc on the Windows runners

NVIDIA publishes no network installer for CUDA 13.4 or later (13.5.0 gave 404 in the release run of v0.1.0; 13.0.0 and
12.9.1 still exist). Both Windows jobs therefore take NVIDIA's redistributable archives instead, as listed in
`https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.5.0.json`: `cuda_nvcc`, `cuda_crt`, `libnvvm` and
`cuda_cudart`, all 13.5.37, the version of the Linux job's compiler. Each archive's path and sha256 are written in the
workflow (`CUDA_ARCHIVES`); the step downloads each, checks it with `sha256sum -c` before unpacking it with `7z`, merges the
four into one folder in `RUNNER_TEMP` (`bin/nvcc.exe`, `nvvm/bin/cicc.exe`, `include/crt/`, `include/cuda_runtime.h`), sets
`CUDA_PATH` and `PATH`, and fails unless `nvcc --version` says `release 13.5, V13.5.37`. `cuda_cudart` is needed only for
its headers: nvcc includes `cuda_runtime.h` in every unit, and without it a unit fails with `cuda_runtime.h: No such file`.

Checked here (2026-12-16): the four sha256 match the JSON and the downloaded files; the merged layout is the one above;
the extracted `nvcc.exe --version` run under Wine reports `release 13.5, V13.5.37`; the step itself ran on Linux with
stand-ins for `cygpath` and `7z` and with nvcc under Wine, and refused a wrong expected version. The Linux archives of the
same four parts give cubins identical to the system's CUDA 13.5.37 (`moe`, `dense`, `gdn` for `sm_80` and `sm_120a`).
Not checked: a Windows build of the kernels with these archives and
`cl.exe`.

## Release archive (owner, 2026-12-15)

Each release tag also builds a Windows archive: the job `windows` in `.github/workflows/release.yml`, on `windows-latest`.
It repeats the Linux job's check that the tag is the version in `Cargo.toml` and is on `main`, installs `nvcc` and the CUDA
runtime headers of the pinned CUDA 13.5.37 from NVIDIA's archives (above; nothing else of the toolkit), puts MSVC on `PATH` through `vcvars64.bat`, installs
the toolchain of `rust-toolchain.toml`, runs `cargo build --locked --release --target x86_64-pc-windows-msvc -p gravel` (all ten kernel variants, as on Linux,
`sm_60` and `sm_70` with the nvcc of CUDA 12.9.86 that it also takes from NVIDIA's archives, `gpu-archs.md`;
`nvcc` calls `cl.exe` for each), and
packs with `tools/release/package-windows.sh` (Git Bash). The publish job waits for both archives and uploads both.

- Archive: `gravel-v<version>-x86_64-pc-windows-msvc.zip` (the `v` as in the Linux name) with `gravel.exe`, `README.md`,
  `LICENSE`, `QUICK-START.txt` (`tools/release/windows-quick-start.txt`), `notices/`, `gravel.example.toml` if it exists
  and `SHA256SUMS` (every other file of the archive, for `sha256sum -c` after unpacking), and `gravel-v<version>-x86_64-pc-windows-msvc.zip.sha256` beside it, in `sha256sum` form like the Linux one. Entries are
  sorted and dated at the commit, so the same files give the same zip.
- Licences: `notices/` as in the Linux archive, and `notices/crates.txt` made by `tools/release/licenses.py` for the Windows
  target (new optional argument), which lists `windows-sys` and `windows-link` (MIT or Apache-2.0) with their texts instead
  of `libc`, `rustix` and `signal-hook`. Nothing from the CUDA toolkit or Microsoft is redistributed.
- C runtime: linked statically (`-C target-feature=+crt-static` through `CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS`),
  so `gravel.exe` needs no `vcruntime140.dll`. At run time it needs only the NVIDIA driver's `nvcuda.dll` (and `nvml.dll`
  for sensors).
- Checked here: `actionlint` 1.7.12 (no shellcheck installed) passes on both workflows, and `package-windows.sh` ran on Linux
  with a stand-in binary (`GRAVEL_EXE`): layout, notices with the `windows-sys` texts, and `sha256sum -c` were right.
  The first release run (v0.1.0) stopped at the CUDA network installer, which no longer exists for 13.5 (404); the
  archives replaced it. Past that step the job has never run, so `vcvars64`, the MSVC build, the static CRT and the
  upload are all untested.

## The first run on real Windows (2026-12-16)

`windows.yml`, started by hand on `windows-latest` (main f56eb4f): nvcc from the archives, MSVC, format, check and clippy
passed; 15 tests in 5 programs failed. Wine had hidden all of them. The disk reported itself as an SSD, so the tests that
read from it (`direct_io::`, `ngram::`) ran too. Causes and fixes (branch `w3/windows-tests`):

- **Resumable streams** (10 tests in `gravel-server` and `gravel`, and `--resume` for users): the stream id was read from
  `/dev/urandom`, which Wine maps to the Linux file and Windows does not have. Now `gravel_sys::random::fill`:
  `/dev/urandom` on Linux as before, `ProcessPrng` on Windows (as the standard library uses).
- **Web assets** (`web::tests::assets`): Git on Windows checks text out with CRLF (`core.autocrlf`), so the sources hashed
  differently. `.gitattributes` now checks out every text file with LF on every system; `notices/Qwen4-Apache-2.0.txt` keeps
  its CRLF byte for byte, and images and safetensors are binary. Checked with a clone made with `core.autocrlf=true`: 14
  CRLF web sources before, none after.
- **Held partial file** (`partial::tests::claim`): the code is right; the test read the file that another handle had
  locked, and Windows locks are mandatory (error 33). It now checks the length everywhere and the bytes on Linux only.
- **Table in RAM** (`ngram::ram::tests::load_table::reaches_the_last_row`, error 1455): `HostMemory` commits the whole
  20.5 GB table on Windows, which has no overcommit, and this test maps all of it to fill one piece. The real path
  (`--ngram-table ram`) touches all of it anyway, but was checked against free RAM only, so with too little commit charge
  left it would also have failed with 1455 instead of a refusal. `host_memory::available_bytes` on Windows is now the
  smaller of `ullAvailPhys` and `ullAvailPageFile`, so every RAM plan refuses with the numbers. The test needs overcommit
  and is ignored on Windows with that reason.
- **Queue depth probe** (`ngram::ssd::tests::probe`): the refusal of 65,536 reads comes from `io_uring` (at most 32,768
  entries) and the locked-memory limit; overlapped reads on Windows have neither and really can keep that many in flight.
  The test is Linux-only, with that reason; the setting's own cap (32,768) applies on both.

## The second run on real Windows (2026-12-16)

`windows.yml` on main dc3447b: 14 of the 15 failures were gone. One test failed and eight were slow (branch
`w4/windows-ngram`):

- **`ngram::ssd::tests::collect_rows::works_when_the_queue_and_the_cache_are_far_smaller_than_the_window`, timeout of
  60 s, and seven slow n-gram tests.** Not the overlapped reads. The slow and failing tests are exactly the seven that write
  rows into the 20.5 GB test table (`Table::fill`, and `reaches_the_last_row`, ignored on Windows); those that only create
  it (`set_len`) passed at once. NTFS keeps a valid data length: a write past it first fills everything below it with zeros
  on disk, gigabytes per test, and the reads of the tests beside it wait behind those writes. The same tests, run under
  Wine with the disk check bypassed for the experiment (uncommitted), passed in 1.84 s, all 21 `ngram::` tests, including
  the one with a queue of 16. The test table is now made sparse first (new `gravel_sys::file::make_sparse`:
  `FSCTL_SET_SPARSE` on Windows, nothing on Linux, whose files are sparse already), with a test that a 4 GiB sparse file
  with 3 bytes written takes under 16 MiB. The engine's own files are not affected: the converter writes the pack in
  order and only rewrites its header at 0.
- **`pool::tests::run::wakes_every_parked_worker_every_time`, over 60 s (gravel-cpu took 240 s).** Not the wakeups. The
  test's rendezvous waited by spinning, 6 threads on the runner's 4 cores, so a spinning thread kept the one it waited for
  off its core for a time slice per round. Measured here, 6 threads on 2 cores: 52.98 s spinning, 1.31 s yielding; 0.50 s
  either way on 8 cores. The rendezvous now yields (`std::thread::yield_now`). The pool's own code already yields after
  its spin.

## Only compiled, never run on Windows

- Everything with a card: the CUDA driver through `nvcuda.dll`, NVML through `nvml.dll`, pinned memory registered with
  `cuMemHostRegister` on `VirtualAlloc` memory. (The kernels were built by `nvcc` with `cl.exe` in `windows.yml`, but
  never loaded.)
- The `SectorSize` refusal; `FileStorageInfo`. (The seek-penalty query, the disk extents and the `\\.\PhysicalDriveN` handles, and the
  direct reads, ran on the runner's virtual disk in the test run of 2026-12-16.)
- `GetLogicalProcessorInformationEx` on a real hybrid CPU, and affinity on a machine with more than one processor group.
- Console events from a real console (Ctrl+C, closing the window, log-off): only the handler function was called directly.
- The `gravel` binary itself on Windows (chat, serve, convert, doctor, bench). The MSVC link and `ring` compiled by MSVC
  ran only as part of the tests of `windows.yml` (2026-12-16, above), which ran once; the `windows` release job has not.
- Speed of any of it.
