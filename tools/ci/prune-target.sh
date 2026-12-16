#!/usr/bin/env bash
# Deletes from target/ everything that cargo built of the workspace's own crates, before target/ is saved as a cache
# (docs/spec/ci-cache.md): they are compiled again in every run, because a checkout makes their sources newer than any
# saved fingerprint, and their test programs are most of the size. What stays is the dependencies from crates.io.
# Works for target/<profile>/ and target/<triple>/<profile>/, on Linux and in Git Bash.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ -d target ] || exit 0
# target/<profile>/build/<crate>/<hash>/ and target/<triple>/<profile>/build/<crate>/<hash>/
find target -mindepth 3 -maxdepth 4 -type d -path '*/build/*' \( -name gravel -o -name 'gravel-*' \) -prune -exec rm -rf {} +
find target -mindepth 2 -maxdepth 3 -type d \( -name incremental -o -name examples \) -prune -exec rm -rf {} +
# The programs and libraries that cargo copies up: gravel, gravel.exe, gravel.pdb, gravel.d, libgravel_core.rlib, ...
find target -mindepth 2 -maxdepth 3 -type f \( -name gravel -o -name 'gravel.*' -o -name 'gravel_*' -o -name 'libgravel_*' \) -delete
