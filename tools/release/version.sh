#!/usr/bin/env bash
# The version of Gravel. It is in one place, `[workspace.package]` of Cargo.toml, and a release has the tag v<version>.
#   version.sh show            prints it
#   version.sh check [TAG]     fails if Cargo.lock has another one, or TAG is not v<version>
#   version.sh set X.Y.Z       writes it into Cargo.toml and Cargo.lock
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

show() { awk -F'"' '/^\[/ {inside = ($0 == "[workspace.package]")} inside && /^version *=/ {print $2; exit}' Cargo.toml; }

fail() { echo "version: $1" >&2; exit 1; }

# Every crate of the workspace takes the version of the workspace, and Cargo.lock repeats it for each.
check() {
  local version crates locked
  version=$(show)
  valid "$version" || fail "Cargo.toml has \"$version\", which is no version like 1.2.3 or 1.2.3-rc.1"
  for crate in crates/*/Cargo.toml; do
    grep -q '^version\.workspace = true$' "$crate" || fail "$crate does not take its version from the workspace"
  done
  crates=$(find crates -mindepth 2 -maxdepth 2 -name Cargo.toml | wc -l)
  locked=$(awk -F'"' -v version="$version" '/^name = "gravel(-|")/ {ours = 1; next} ours && /^version = / {if ($2 == version) n++; ours = 0} END {print n + 0}' Cargo.lock)
  [ "$locked" = "$crates" ] || fail "Cargo.lock has version $version for $locked of $crates crates: run tools/release/version.sh set $version"
  if [ -n "${1:-}" ] && [ "$1" != "v$version" ]; then
    fail "the tag is $1, but Cargo.toml has version $version, whose tag is v$version"
  fi
  echo "$version"
}

valid() { [[ $1 =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$ ]]; }

set_version() {
  valid "$1" || fail "\"$1\" is no version like 1.2.3 or 1.2.3-rc.1"
  local new
  new=$(mktemp)
  awk -v version="$1" '/^\[/ {inside = ($0 == "[workspace.package]")} inside && /^version *=/ {$0 = "version = \"" version "\""; inside = 0} {print}' Cargo.toml > "$new"
  cat "$new" > Cargo.toml
  awk -v version="$1" '/^name = "gravel(-|")/ {ours = 1} ours && /^version = / {$0 = "version = \"" version "\""; ours = 0} {print}' Cargo.lock > "$new"
  cat "$new" > Cargo.lock
  rm "$new"
  check
}

case ${1:-} in
  show) show ;;
  check) check "${2:-}" ;;
  set) [ $# = 2 ] || fail "which version?"; set_version "$2" ;;
  *) sed -n '2,5s/^# \{0,1\}//p' "${BASH_SOURCE[0]}" >&2; exit 2 ;;
esac
