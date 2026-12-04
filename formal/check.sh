#!/usr/bin/env bash
# Compile every file of StatsLabFormal against an already built Mathlib v4.33.1,
# without lake and without downloads.  Usage:
#   MATHLIB_PACKAGES=/path/to/workspace/.lake/packages formal/check.sh [file.lean ...]
# The packages directory must hold mathlib, batteries, aesop, Qq, ... each with
# .lake/build/lib/lean.  Each file is compiled on its own and its .olean is written to
# .build/, which is on LEAN_PATH, so a file may import an earlier one (alphabetical
# order: StatsLabFormal.GaussianMoments imports StatsLabFormal.CubaturePlane).
set -u
cd "$(dirname "$0")"
PKG="${MATHLIB_PACKAGES:?set MATHLIB_PACKAGES to a .lake/packages directory with a built Mathlib v4.33.1}"
LP=""
for p in "$PKG"/*; do
  d="$p/.lake/build/lib/lean"
  [ -d "$d" ] || continue
  if command -v cygpath >/dev/null 2>&1; then d="$(cygpath -w "$d")"; sep=";"; else sep=":"; fi
  LP="${LP:+$LP$sep}$d"
done
mkdir -p .build/StatsLabFormal
BD=".build"
if command -v cygpath >/dev/null 2>&1; then BD="$(cygpath -w "$PWD/.build")"; sep=";"; else BD="$PWD/.build"; sep=":"; fi
LP="$BD$sep$LP"
files=("$@")
[ ${#files[@]} -eq 0 ] && files=(StatsLabFormal/*.lean)
status=0
for f in "${files[@]}"; do
  echo "== $f"
  out=".build/${f%.lean}.olean"
  if LEAN_PATH="$LP" lean -o "$out" "$f"; then echo "OK $f"; else echo "FAILED $f"; status=1; fi
done
exit $status
