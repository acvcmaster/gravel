"""Prunes target/ and the crates' downloads before they are saved as caches (docs/spec/ci-cache.md).

Usage, from anywhere in the repository, after the builds of the job:
    prune-target.py REGISTRY "CARGO ARGUMENTS" ["CARGO ARGUMENTS" ...]

Each CARGO ARGUMENTS is one cargo command of the job, such as "clippy --locked --all-targets". It is run again with
--message-format=json; everything is fresh by then, so nothing is compiled, and cargo still names every unit that the
command uses. Then this deletes:
- from target/, every unit directory build/<crate>/<hash>/ that none of the commands used, so that the dependencies of
  older lock files do not pile up in an entry that is restored and saved again;
- everything of the workspace's own crates (build/gravel*, the copied-up gravel* and libgravel_* files, examples/ and
  incremental/): a checkout makes their sources newer than any saved fingerprint, so they are compiled in every run, and
  their test programs are most of the size;
- from REGISTRY/cache, every .crate file of a version that Cargo.lock does not name.
If a command fails or names nothing, only the workspace's crates are deleted. Runs with the Python 3.10 of the Linux
container and with the Python of the Windows runner.
"""

import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
# cargo's own variable, which the workflows do not set; a local test does.
TARGET = pathlib.Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target")


def used_units(commands):
    """Returns the unit directories build/<crate>/<hash> that the cargo commands use, or None if one fails."""
    units = set()
    for command in commands:
        words = shlex.split(command)
        argv = ["cargo", words[0], "--message-format=json", *words[1:]]
        result = subprocess.run(argv, cwd=ROOT, stdout=subprocess.PIPE, check=False)
        if result.returncode != 0:
            print(f"prune-target: {' '.join(argv)} failed; keeping every dependency", file=sys.stderr)
            return None

        for line in result.stdout.decode("utf-8", "replace").splitlines():
            if not line.startswith("{"):
                continue

            message = json.loads(line)
            paths = list(message.get("filenames") or [])
            paths += [message[key] for key in ("executable", "out_dir") if message.get(key)]
            units.update(filter(None, map(unit_of, paths)))

    return units or None


def unit_of(path):
    """Returns the directory build/<crate>/<hash> under target/ that holds `path`, or None."""
    parts = pathlib.Path(path).resolve().parts
    base = len(TARGET.resolve().parts)
    if parts[:base] != TARGET.resolve().parts:
        return None

    rest = parts[base:]
    if "build" not in rest:
        return None

    at = rest.index("build")
    if len(rest) < at + 3:
        return None

    return pathlib.Path(*parts[: base + at + 3])


def build_directories():
    """Returns target/<profile>/build and target/<triple>/<profile>/build."""
    return [path for pattern in ("*/build", "*/*/build") for path in TARGET.glob(pattern) if path.is_dir()]


def is_workspace(name):
    """Returns whether a crate or file name is one of the workspace's own."""
    return name == "gravel" or name.startswith(("gravel-", "gravel.", "gravel_", "libgravel_"))


def prune_target(units):
    """Deletes the workspace's crates and, when `units` is known, the unit directories not in it."""
    if not TARGET.is_dir():
        return

    if units is not None and (any(TARGET.glob("*/deps")) or any(TARGET.glob("*/*/deps"))):
        print("prune-target: target/ has the older layout with deps/; keeping every dependency", file=sys.stderr)
        units = None

    removed = 0
    for build in build_directories():
        for crate in [path for path in build.iterdir() if path.is_dir()]:
            if is_workspace(crate.name):
                shutil.rmtree(crate)
                continue

            if units is None:
                continue

            for unit in [path for path in crate.iterdir() if path.is_dir()]:
                if unit.resolve() not in units:
                    shutil.rmtree(unit)
                    removed += 1

            if not any(crate.iterdir()):
                crate.rmdir()

    for profile in [path.parent for path in build_directories()]:
        for item in profile.iterdir():
            if item.is_dir() and item.name in ("examples", "incremental"):
                shutil.rmtree(item)
            elif item.is_file() and is_workspace(item.name):
                item.unlink()

    print(f"prune-target: removed the workspace's crates and {removed} unused unit directories")


def prune_registry(registry):
    """Deletes the downloaded .crate files of versions that Cargo.lock does not name."""
    lock = (ROOT / "Cargo.lock").read_text(encoding="utf-8")
    named = {
        f"{name}-{version}.crate"
        for name, version in re.findall(r'^name = "([^"]+)"\nversion = "([^"]+)"', lock, flags=re.MULTILINE)
    }
    removed = 0
    for crate in pathlib.Path(registry).glob("cache/*/*.crate"):
        if crate.name not in named:
            crate.unlink()
            removed += 1

    print(f"prune-target: removed {removed} .crate files that Cargo.lock does not name")


def main():
    """Prunes target/ and the registry as the module's documentation says."""
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2

    prune_target(used_units(sys.argv[2:]))
    prune_registry(sys.argv[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
