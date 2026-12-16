#!/usr/bin/env python3
"""Writes the licences of every crate that is linked into the `gravel` binary, for the archive of a release.

    licenses.py OUTPUT [TARGET]

TARGET is the Rust target of the binary, x86_64-unknown-linux-gnu by default; the Windows archive passes x86_64-pc-windows-msvc, whose
binary links windows-sys instead of libc and rustix.
The texts are the files that each crate ships. Nothing is downloaded beyond what the build already has. It fails if a crate has no
licence expression. A crate that ships no text is listed with its expression, authors and repository.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

TARGET = sys.argv[2] if len(sys.argv) > 2 else "x86_64-unknown-linux-gnu"
NAMES = re.compile(r"^(licen[cs]e|copying|notice|copyright|unlicense)", re.IGNORECASE)


def metadata():
    """What cargo knows of the packages for the target, from the lock file."""
    command = ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", TARGET]
    return json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)


def linked(data):
    """The packages that the binary is built of: normal dependencies only, without those of build scripts and tests."""
    nodes = {node["id"]: node for node in data["resolve"]["nodes"]}
    packages = {package["id"]: package for package in data["packages"]}
    start = next(package["id"] for package in data["packages"] if package["name"] == "gravel" and package["source"] is None)
    seen, waiting = set(), [start]
    while waiting:
        current = waiting.pop()
        if current in seen:
            continue
        seen.add(current)
        for dependency in nodes[current]["deps"]:
            if any(kind["kind"] is None for kind in dependency["dep_kinds"]):
                waiting.append(dependency["pkg"])
    found = [packages[name] for name in seen if packages[name]["source"] is not None]
    return sorted(found, key=lambda package: (package["name"], package["version"]))


def texts(package):
    """The licence files of a package."""
    folder = Path(package["manifest_path"]).parent
    files = sorted(path for path in folder.iterdir() if path.is_file() and NAMES.match(path.name))
    return [path.read_text(encoding="utf-8", errors="replace").strip() for path in files]


def main():
    packages = linked(metadata())
    unknown = [package["name"] for package in packages if not package["license"] and not package["license_file"]]
    if unknown:
        sys.exit(f"licenses: no licence is given by {', '.join(unknown)}")

    parts, by_text = [], {}
    parts.append("Crates that are part of the gravel binary, and their licences\n")
    for package in packages:
        name = f"{package['name']} {package['version']}"
        parts.append(f"- {name}: {package['license'] or package['license_file']}, {package['repository'] or 'no repository given'}")
        found = texts(package)
        for text in found:
            by_text.setdefault(text, []).append(name)
        if not found:
            authors = ", ".join(package["authors"]) or "no authors given"
            parts.append(f"  (ships no licence text; authors: {authors})")
    for text, names in by_text.items():
        parts.append(f"\n{'=' * 100}\n{', '.join(names)}\n{'=' * 100}\n\n{text}")
    Path(sys.argv[1]).write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"{len(packages)} crates, {len(by_text)} different texts")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main()
