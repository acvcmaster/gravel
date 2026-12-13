#!/usr/bin/env bash
# Packs target/release/gravel with its licences into dist/, with a checksum beside it. Build first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
version=$(tools/release/version.sh check)
name=gravel-v$version-x86_64-linux
found=$(target/release/gravel --version)
[ "$found" = "gravel $version" ] || { echo "package: the binary says \"$found\", not \"gravel $version\"" >&2; exit 1; }

rm -rf dist
mkdir -p "dist/$name"
# The line tables, which the binary keeps for traces of panics, would be most of it.
strip --strip-debug -o "dist/$name/gravel" target/release/gravel
cp README.md LICENSE "dist/$name/"
cp -r notices "dist/$name/"
python3 tools/release/licenses.py "dist/$name/notices/crates.txt"
if [ -f docs/gravel.example.toml ]; then cp docs/gravel.example.toml "dist/$name/"; fi

# The same files give the same archive.
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$(git log -1 --format=%ct)" -C dist -cf - "$name" | gzip -9n > "dist/$name.tar.gz"
rm -r "dist/${name:?}"
(cd dist && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
ls -l dist
