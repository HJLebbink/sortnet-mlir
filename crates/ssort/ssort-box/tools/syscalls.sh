#!/usr/bin/env bash
# Lists every `svc` instruction of a built program, with the instruction that last set x8 before it. That
# instruction holds the system call number, so each line must show a constant.
# Usage: syscalls.sh <program>      (on any AArch64 Linux host with objdump)
set -euo pipefail
objdump -d --no-show-raw-insn "$1" | awk '
  /\t(mov|ldr|orr|movz|add)[ \t]+[wx]8,/ {x8=$0}
  /\tsvc/ {sub(/^.*:\t/,"",x8); print "svc <- " x8; x8="?"}' | sort | uniq -c
