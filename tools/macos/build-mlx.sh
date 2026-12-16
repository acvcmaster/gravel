#!/bin/bash
# Builds MLX and its C API, mlx-c, from pinned sources into a prefix that the `mlx` feature of gravel-sys links
# (docs/spec/macos.md). macOS on Apple Silicon only, with Xcode and its Metal toolchain (`xcrun metal`) and CMake.
#
#   tools/macos/build-mlx.sh [PREFIX]      default PREFIX: target/mlx/<pinned versions>
#
# Every download is checked against the sha256 written here before it is unpacked, and CMake is pointed at the
# unpacked copies, so nothing else is fetched. Prints the prefix to pass as GRAVEL_MLX_PREFIX.
set -euo pipefail

MLX_C_VERSION=0.8.0
MLX_VERSION=0.32.4
# The pinned sources: URL, sha256, the file name, and the FetchContent name that CMake would otherwise download.
SOURCES=(
  "https://github.com/ml-explore/mlx-c/archive/refs/tags/v${MLX_C_VERSION}.tar.gz ea6251d37968ec3a7975982d2eb38b008ee2a6bfa75bee1132cae178a39765e2 mlx-c.tar.gz -"
  "https://github.com/ml-explore/mlx/archive/refs/tags/v${MLX_VERSION}.tar.gz 0276db8d7bf1af8db6d4ae25c7c550abea4d5b3b6a16207610a5d4a0c19fe1a0 mlx.tar.gz MLX"
  "https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip 4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4 metal-cpp.zip METAL_CPP"
  "https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d json.tar.xz JSON"
  "https://github.com/fmtlib/fmt/archive/refs/tags/12.1.0.tar.gz ea7de4299689e12b6dddd392f9896f08fb0777ac7168897a244a6d6085043fea fmt.tar.gz FMT"
)

[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || { echo "macOS on Apple Silicon only" >&2; exit 1; }
xcrun -f metal > /dev/null || { echo "xcrun metal is missing: install Xcode and its Metal toolchain" >&2; exit 1; }

root=$(cd "$(dirname "$0")/../.." && pwd)
prefix=${1:-$root/target/mlx/mlx-c-$MLX_C_VERSION-mlx-$MLX_VERSION}
work=$prefix.build
rm -rf "$work"
mkdir -p "$work/downloads" "$work/sources" "$prefix"

# Make runs its own path again, which breaks when Xcode lives under a path with a space ("/Volumes/NVMe 2TB/..."):
# use it through a link without one.
ln -s "$(xcode-select -p)" "$work/developer"
make_program=$work/developer/usr/bin/make

overrides=()
for entry in "${SOURCES[@]}"; do
  read -r url sum file fetch <<< "$entry"
  curl -fsSL --retry 5 -o "$work/downloads/$file" "$url"
  echo "$sum  $work/downloads/$file" | shasum -a 256 -c - > /dev/null \
    || { echo "sha256 mismatch for $url" >&2; exit 1; }
  dir=$work/sources/${file%%.*}
  mkdir -p "$dir"
  case $file in
    *.zip) unzip -q "$work/downloads/$file" -d "$dir.tmp" ;;
    *) mkdir -p "$dir.tmp"; tar -xf "$work/downloads/$file" -C "$dir.tmp" ;;
  esac
  # Each archive holds one top folder.
  rmdir "$dir"
  mv "$dir.tmp"/* "$dir"
  rmdir "$dir.tmp"
  [ "$fetch" = - ] || overrides+=("-DFETCHCONTENT_SOURCE_DIR_${fetch}=$dir")
done

cmake -S "$work/sources/mlx-c" -B "$work/build" -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_MAKE_PROGRAM="$make_program" \
  -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=14.4 \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DMLX_C_BUILD_EXAMPLES=OFF \
  -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_BENCHMARKS=OFF \
  -DMLX_BUILD_PYTHON_BINDINGS=OFF -DMLX_BUILD_GGUF=OFF -DMLX_BUILD_SAFETENSORS=OFF \
  -DMLX_USE_CCACHE=OFF \
  "${overrides[@]}" > "$work/cmake.log"
cmake --build "$work/build" -j "$(sysctl -n hw.perflevel0.physicalcpu)" > "$work/build.log"
cmake --install "$work/build" > "$work/install.log"
# The static MLX library and its shaders, which CMake leaves in the build tree.
cp "$work/build/_deps/mlx-build/libmlx.a" "$prefix/lib/" 2>/dev/null || true
find "$work/build" -name mlx.metallib -exec cp {} "$prefix/lib/" \;
ls "$prefix/lib"
echo "GRAVEL_MLX_PREFIX=$prefix"
