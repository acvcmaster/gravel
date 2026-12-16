#!/usr/bin/env bash
# Packs the Windows binary with its licences and a SHA256SUMS of its files into dist/, as a zip with a checksum beside it
# in the form of the Linux archive's. Build first: cargo build --locked --release --target x86_64-pc-windows-msvc -p gravel.
# Runs in Git Bash on the Windows runner. GRAVEL_EXE points at another binary, to check the layout without Windows.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
target=x86_64-pc-windows-msvc
version=$(tools/release/version.sh check)
name=gravel-v$version-$target
exe=${GRAVEL_EXE:-target/$target/release/gravel.exe}
found=$("$exe" --version | tr -d '\r')
[ "$found" = "gravel $version" ] || { echo "package: the binary says \"$found\", not \"gravel $version\"" >&2; exit 1; }
python=$(command -v python3 || command -v python)

mkdir -p dist
rm -rf "dist/${name:?}" "dist/$name.zip" "dist/$name.zip.sha256"
mkdir -p "dist/$name"
cp "$exe" "dist/$name/gravel.exe"
cp README.md LICENSE "dist/$name/"
cp tools/release/windows-quick-start.txt "dist/$name/QUICK-START.txt"
cp -r notices "dist/$name/"
"$python" tools/release/licenses.py "dist/$name/notices/crates.txt" "$target"
if [ -f docs/gravel.example.toml ]; then cp docs/gravel.example.toml "dist/$name/"; fi
# SHA256SUMS inside the archive lists every other file in it, so an unpacked copy can be checked with sha256sum -c.
(cd "dist/$name" && find . -type f ! -name SHA256SUMS | sed 's#^\./##' | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS)

# The same files give the same archive: sorted names and the time of the commit.
"$python" - "dist" "$name" "$(git log -1 --format=%ct)" <<'PY'
import os, sys, time, zipfile
root, name, stamp = sys.argv[1], sys.argv[2], int(sys.argv[3])
when = time.gmtime(max(stamp, 315532800))[:6]
paths = []
for folder, _, files in os.walk(os.path.join(root, name)):
    paths += [os.path.join(folder, file) for file in files]
with zipfile.ZipFile(os.path.join(root, name + ".zip"), "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
    for path in sorted(paths, key=lambda path: os.path.relpath(path, root).replace(os.sep, "/")):
        entry = zipfile.ZipInfo(os.path.relpath(path, root).replace(os.sep, "/"), when)
        entry.compress_type = zipfile.ZIP_DEFLATED
        entry.external_attr = 0o644 << 16
        with open(path, "rb") as source:
            archive.writestr(entry, source.read())
PY
rm -r "dist/${name:?}"
(cd dist && sha256sum "$name.zip" > "$name.zip.sha256")
ls -l dist
