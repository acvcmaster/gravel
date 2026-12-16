#!/usr/bin/env bash
# Prints a hash of everything outside the repository that the cached builds depend on (docs/spec/ci-cache.md): the
# system and its image, the C and C++ compilers, the CUDA compiler on PATH, the Windows SDK and Rust. Every cache key starts with
# it, so a change to any of them starts new caches and nothing that an older tool built is reused. Run it after the tools
# are installed and before the nvcc shims go in front of the compilers.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
{
  uname -sm
  # The runner's image; in the Linux container, the container's system below says more.
  echo "image ${ImageOS-} ${ImageVersion-}"
  if [ -r /etc/os-release ]; then cat /etc/os-release; fi
  if command -v dpkg-query > /dev/null; then
    dpkg-query -W -f '${Package} ${Version}\n' |
      grep -E '^(cuda-|libnvvm|libnvptx|gcc|g\+\+|cpp|libc6|libc-dev|libstdc\+\+|libgcc|binutils)' || true
  fi
  # On Windows: the MSVC compiler, which prints its version with its usage, and the SDK and tool versions in its paths.
  if command -v cl > /dev/null; then
    cl 2>&1 || true
    echo "INCLUDE=${INCLUDE-}"
    echo "LIB=${LIB-}"
  fi
  # The nvcc on PATH. Not CUDA 12's, which only some jobs install: every cubin's own key has its compiler's version, so
  # the Windows release job can share the cubins of windows.yml, which leaves CUDA 12 out.
  if command -v nvcc > /dev/null; then nvcc --version; fi
  rustc -vV
  cargo -V
  cat rust-toolchain.toml
} | tr -d '\r' | sha256sum | cut -c1-20
