#!/usr/bin/env bash
# Writes the text of a release: what was added and fixed since the last one, from the titles of the commits.
#   notes.sh TAG
set -euo pipefail
tag=$1
before=$(git describe --tags --abbrev=0 --match 'v*' "$tag^" 2>/dev/null || true)
list() { git log --no-merges --format='%s' "$before..$tag" | sed -nE "s/^$1(\([^)]*\))?!?: /- /p"; }

if [ -z "$before" ]; then
  echo "The first release. [README.md](https://github.com/acvcmaster/gravel/blob/$tag/README.md) says what works and what does not yet."
else
  for kind in "feat:Added" "perf:Faster" "fix:Fixed"; do
    lines=$(list "${kind%%:*}")
    [ -z "$lines" ] || printf '### %s\n\n%s\n\n' "${kind#*:}" "$lines"
  done
  echo "[Every change since $before](https://github.com/acvcmaster/gravel/compare/$before...$tag)"
fi
cat <<TEXT

### Install

Linux on x86-64, glibc 2.35 or later, an NVIDIA Blackwell card and its driver. CUDA itself is not needed.

\`\`\`sh
sha256sum -c gravel-$tag-x86_64-linux.tar.gz.sha256
tar -xzf gravel-$tag-x86_64-linux.tar.gz
./gravel-$tag-x86_64-linux/gravel doctor
\`\`\`
TEXT
