# LLVM workarounds

The dialect works around three places where LLVM lowers vector code slower than
LLVM could. LLVM 23.1.8, the newest release of `tools/mlir/llvm-releases.txt`,
still needs every workaround. Check each workaround at every new LLVM release,
and remove a workaround once LLVM no longer needs the workaround.

**The quick check.** For the first two workarounds, the quick form of the check
lowers one network with `--sortnet-to-vector` and the conversion passes to the
LLVM dialect, without the order pass, and compiles the result with the `llc`
flags of the AVX-512 feature set. The pass runs with each answer of the option,
and `llvm-mca` models each listing on Sapphire Rapids. The tables below give the result at LLVM 23.1.8 for
the dialect at commit `d6a7a9a`. The full check of each section decides the
removal of a workaround.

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
`generated/instruction-counts.md` gets slower, delete the option, and in
`dialect/lib/Workarounds.h` the functions `keepsDoublewords` and
`buildAvx512Permute` and the argument `permute` of `shuffle`. To check that the
cast of a 16-bit float is worth the two instructions of the cast, model the two
16-bit float feature sets with and without the option. If the option gains
nothing for the 16-bit floats, keep 16-bit floats out of `buildAvx512Permute`.

**The quick check at LLVM 23.1.8.** A two-source permute is one of `vpermi2w`,
`vpermt2w`, `vpermi2b` and `vpermt2b`.

| Sort | `avx512-permute` | Two-source permutes | `vpermw` | Cycles per call |
| --- | --- | --: | --: | --: |
| 16 values of `u16` | `shuffle` | 6 | 1 | 24.45 |
| 16 values of `u16` | `intrinsic` | 0 | 7 | 17.29 |
| 32 values of `u16` | `shuffle` | 0 | 10 | 39.71 |
| 32 values of `u16` | `intrinsic` | 0 | 0 | 29.73 |
| 32 values of `u8` | `shuffle` | 10 | 0 | 36.21 |
| 32 values of `u8` | `intrinsic` | 0 | 0 | 23.03 |

For the sorts of 64 values of `u16` and of 64 values of `u8`, both answers give
equal listings.

## The hidden select masks in `--sortnet-to-vector`

**The problem.** Some layers keep the minimum in one 256-bit half of a 512-bit
register and the maximum in the other half. LLVM lowers the select of such a
layer as a shuffle of 128-bit lanes (`vshufi64x2`), so the masked maximum
cannot absorb the select, and each such register costs one more instruction.
Every AVX-512 sort of more than one register has one such layer. LLVM writes
the shuffle in `lowerV8I64Shuffle` in `X86ISelLowering.cpp`, which tries
`lowerV4X128Shuffle` before `lowerShuffleAsBlend`. The order of the two tries is
not the whole cause: an LLVM without the first try for a blend still writes the
shuffle.

**The workaround.** At the AVX-512 feature set, `cargo xtask gen` sets the pass
option `avx512-hide-mask`. The pass then passes the masks of such layers
through an empty inline assembly statement, which hides the value of a mask
from LLVM.

**The check.**

1. Generate without the option.
2. Search the AVX-512 listings for `vshufi64x2` with the immediate 228.

If the search finds no instruction and no row of
`generated/instruction-counts.md` gets slower, delete the option,
`hiddenHalfMask` and `hideHalfMasks` in `dialect/lib/Workarounds.h`, and
`splitLanes`, `halfSplits` and `prefersMaximum` in `dialect/lib/MaskPolicy.h`.
Both lowering paths ask the policy of `MaskPolicy.h`, so remove the calls as
well.

**The quick check at LLVM 23.1.8.** Every row runs with
`avx512-permute=intrinsic`.

| Sort | `avx512-hide-mask` | `vshufi64x2` with 228 | Cycles per call |
| --- | --- | --: | --: |
| 32 values of `u32` | `written` | 2 | 58.16 |
| 32 values of `u32` | `hidden` | 0 | 56.97 |
| 128 values of `u32` | `written` | 7 | 471.37 |
| 128 values of `u32` | `hidden` | 0 | 469.34 |
| 128 values of `u64` | `written` | 40 | 1404.33 |
| 128 values of `u64` | `hidden` | 15 | 1381.34 |

The listings that `cargo xtask gen` writes at commit `d6a7a9a` hold no
`vshufi64x2` with the immediate 228 in the sorts of 128 values of `u32` and of
`u64`.

## The compare of `f64` in `--sortnet-to-vector`

**The problem.** A layer of `f64` values takes `arith.minnumf` and
`arith.maxnumf` with the `nnan` flag, which says that no value is a NaN. While
LLVM splits a wide vector into registers, LLVM can lose the flag. LLVM then adds
a compare (`vcmpunordpd`) and a blend to the maximum, to handle a NaN that never
comes. LLVM also keeps the maximum of a value with the same value, such as
`vmaxpd ymm0, ymm0, ymm0`, which changes nothing. A layer asks for such a
maximum at a position without a partner.

**The workaround.** The whole-vector lowering leaves the split to LLVM. For
registers of 256 and 512 bits, and for a network that leaves a position without
a partner in some layer, the lowering builds the minimum as `a < b ? a : b` and
the maximum as `a > b ? a : b` (`selected` in `dialect/lib/Facets.h`). `vminpd`
and `vmaxpd` compute exactly the two selects, so the code needs no flag.
`selectsDoubles` in `dialect/lib/Targets.h` names the widths. Three groups keep
the flag:

- **Registers of 128 bits.** LLVM writes longer code for the select on Arm.
- **The tracked lowering.** Every op of the tracked lowering fits in one
  register, so LLVM splits nothing.
- **A network that pairs every position in every layer.** LLVM leaves no
  useless instruction there.

**The check.**

1. Let `selectsDoubles` answer false at every width, and generate.
2. Search the AVX2 and AVX-512 listings of `n64` for `vcmpunordpd`, and for a
   `vminpd` or a `vmaxpd` whose two sources are one register.

If the search finds no instruction and no row of
`generated/instruction-counts.md` gets slower, delete `selectsDoubles` and
`selected`, with the member `selects` of `ElementKind` and the arguments that
hand over the answer.
