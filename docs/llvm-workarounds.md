# LLVM workarounds

The dialect works around two places where LLVM lowers vector code slower than
LLVM could. LLVM 23.1.3 has both problems, and LLVM 23.1.6 and the main branch
of LLVM still need both workarounds. Check each workaround at every new LLVM
release, and remove a workaround once LLVM no longer needs the workaround.

## The AVX-512 permute in `--sortnet-to-vector`

**The problem.** LLVM lowers some shuffles of 8-bit and 16-bit values slowly:
the shuffles that move a value between the two 128-bit halves of a 256-bit
register. For such a shuffle LLVM emits a two-source permute and a blend.

**The workaround.** `cargo xtask gen` sets the pass option `avx512-permute` at
the AVX-512 feature set. The pass then calls `llvm.x86.avx512.permvar.*` for
the slow shuffles, which gives `vpermw` or `vpermb`. The option also permutes
16-bit values in a 512-bit register as bytes. `vpermb` takes one
micro-operation on port 5. `vpermw` takes two micro-operations, and one of the
two runs on port 0 beside the minimum and the maximum. The intrinsic takes the
register and the index as vectors of one integer type, so a layer of `f16` or
`bf16` values reaches the intrinsic through a bitcast and comes back as floats.

**The check.**

1. Generate without the option.
2. Search the AVX-512 listings for `vpermi2w`, `vpermt2w`, `vpermi2b` and
   `vpermt2b`, and the listings of the 16-bit sorts of 17 to 32 values for
   `vpermw`.

If the search finds no instruction and no row of
`generated/instruction-counts.md` gets slower, delete the option and
`buildAvx512Permute` in `dialect/lib/Workarounds.h`, with the calls of
`buildAvx512Permute` in the two lowering paths. To check that the cast of a
16-bit float is worth the two instructions of the cast, model the two 16-bit
float feature sets with and without the option. If the option gains nothing
for the 16-bit floats, keep 16-bit floats out of `buildAvx512Permute`.

## The hidden select masks in `--sortnet-to-vector`

**The problem.** Some layers keep the minimum in one 256-bit half of a 512-bit
register and the maximum in the other half. LLVM lowers the select of such a
layer as a shuffle of 128-bit lanes (`vshufi64x2`), so the masked maximum
cannot absorb the select, and each such register costs one more instruction.
Every AVX-512 sort of more than one register has one such layer. The cause in
LLVM is the order of the tries in `lowerV8I64Shuffle` in
`X86ISelLowering.cpp`: `lowerV8I64Shuffle` tries `lowerV4X128Shuffle` before
`lowerShuffleAsBlend`.

**The workaround.** At the AVX-512 feature set, `cargo xtask gen` sets the pass
option `avx512-hide-mask`. The pass then passes the masks of such layers
through an empty inline assembly statement, which hides the value of a mask
from LLVM.

**The check.**

1. Generate without the option.
2. Search the AVX-512 listings for `vshufi64x2` with the immediate 228.

If the search finds no instruction and no row of
`generated/instruction-counts.md` gets slower, delete the option,
`findHalfSplits` and `hideHalfMasks` in `dialect/lib/Workarounds.h`, and
`dialect/lib/MaskPolicy.h`. Both lowering paths ask the policy of
`MaskPolicy.h`, so remove the two calls as well.
