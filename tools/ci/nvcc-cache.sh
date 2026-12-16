#!/usr/bin/env bash
# Stands in for nvcc in the builds on GitHub, on Linux and, through nvcc-shim.c, on Windows (docs/spec/ci-cache.md). Usage:
#   nvcc-cache.sh REAL_NVCC ARGUMENTS...
# A compile to a cubin (--cubin, -o FILE, one .cu source) is looked up in GRAVEL_NVCC_CACHE by a hash of what decides its
# bytes: this script's format, the output of `REAL_NVCC --version` and the versions of the host compilers (gcc and g++,
# or cl on Windows), nvcc's variables of the environment, the arguments without the output and include paths, and the
# source as nvcc's device pass preprocesses it for that target, with the line markers left out. A hit copies the stored
# cubin; a miss runs nvcc and stores what it wrote. Everything else, and anything this script cannot hash, goes straight
# to nvcc. Every lookup adds a line to GRAVEL_NVCC_CACHE.log, which the workflow counts.
set -euo pipefail

real=$1
shift
cache=${GRAVEL_NVCC_CACHE:?GRAVEL_NVCC_CACHE names the directory of the cubins}
log=$cache.log

all=("$@")
cubin=false
output=""
sources=0
source=""
# The arguments that the preprocessing run gets: all but -o and its file.
preprocess=()
# The arguments that go into the hash: all but the output, and include directories by their place only, because their
# files reach the hash through the preprocessed source.
keyed=()
while [ $# -gt 0 ]; do
  argument=$1
  shift
  case $argument in
    -o)
      output=${1-}
      shift || true
      continue
      ;;
    -I)
      preprocess+=("$argument" "${1-}")
      keyed+=(-I)
      shift || true
      continue
      ;;
    -I*)
      preprocess+=("$argument")
      keyed+=(-I)
      continue
      ;;
    --cubin | -cubin) cubin=true ;;
    *.cu)
      sources=$((sources + 1))
      source=$argument
      ;;
  esac
  preprocess+=("$argument")
  keyed+=("$argument")
done

if ! $cubin || [ -z "$output" ] || [ "$sources" -ne 1 ]; then
  exec "$real" "${all[@]}"
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if ! "$real" "${preprocess[@]}" -E > "$work/source.ii" 2> /dev/null; then
  echo "uncached $source" >> "$log"
  "$real" "${all[@]}"
  exit 0
fi

# The versions of the compilers, worked out once per job and compiler, because starting programs is slow on Windows.
tools=$cache.tools/$(printf '%s' "$real" | sha256sum | cut -c1-16)
if [ ! -f "$tools" ]; then
  mkdir -p "${tools%/*}"
  {
    "$real" --version
    for host in gcc g++; do
      if command -v "$host" > /dev/null; then "$host" --version; fi
    done
    # cl prints its version only with its usage, on stderr.
    if command -v cl > /dev/null; then cl 2>&1 || true; fi
  } > "$tools.$$"
  mv "$tools.$$" "$tools"
fi

key=$(
  {
    echo "gravel nvcc cache 2"
    cat "$tools"
    printf '%s\n' "NVCC_PREPEND_FLAGS=${NVCC_PREPEND_FLAGS-}" "NVCC_APPEND_FLAGS=${NVCC_APPEND_FLAGS-}" "NVCC_CCBIN=${NVCC_CCBIN-}"
    printf '%s\n' "${keyed[@]}"
    grep -Ev '^# [0-9]+ "|^#line ' "$work/source.ii" || true
  } | sha256sum
)
key=${key%% *}
entry=$cache/${key:0:2}/$key.cubin

if [ -f "$entry" ]; then
  cp "$entry" "$output"
  # The workflow keeps only the entries that this run touched.
  touch "$entry"
  echo "hit $key $source" >> "$log"
  exit 0
fi

"$real" "${all[@]}"
# A store that fails costs the next run a compile, nothing more.
if mkdir -p "${entry%/*}" && cp "$output" "$entry.$$"; then
  mv "$entry.$$" "$entry" || rm -f "$entry.$$"
fi

echo "miss $key $source" >> "$log"
