#!/usr/bin/env bash
# Checks the one rule of the box's system call that no test of the box can observe: that the asm of
# `sys::call` declares the vector registers a system call may disturb.
#
# This is a source check because the falsification probe of it is invisible to every test: drop the eight
# `out("v8")` .. `out("v15")` operands and every run of the test suite still answers correctly, because
# Linux does keep the low 128 bits of v8 to v15 across `svc`. What the declaration is for is the whole `z`
# register family: built for a core with SVE2, the compiler may hold a vector's upper lanes in z8 to z15
# across the call, and the kernel discards them. A program that loses those lanes prints a wrong line only
# on the input that happens to put live lanes there, which no fixed fixture reproduces on demand.
#
# Usage: clobbers.sh [path to src/sys.rs]
set -euo pipefail
src=${1:-"$(dirname "$0")/../src/sys.rs"}
if [[ ! -r "$src" ]]; then
  echo "FAIL: $src is not readable" >&2
  exit 1
fi
missing=
for r in 8 9 10 11 12 13 14 15; do
  if ! grep -q "out(\"v$r\")" "$src"; then
    missing+=" v$r"
  fi
done
if [[ -n "$missing" ]]; then
  echo "FAIL: $src declares no clobber for$missing: a vector the compiler keeps in those registers" \
       "across a system call loses the lanes the kernel discards" >&2
  exit 1
fi
if ! grep -q 'clobber_abi("C")' "$src"; then
  echo "FAIL: $src names no clobber_abi(\"C\"), so the caller-saved registers are undeclared too" >&2
  exit 1
fi
echo "ok: $src declares the eight v8-v15 clobbers and clobber_abi(\"C\")"
