# The modelled cost of the stable key-value form

The page prices the stable key-value form next to the carried form (design
decision D18). The stable form packs the key and the position of each pair into
one word, sorts the words, and moves the values to the sorted positions. The
page covers the packable pairs of key and value type, in every size and at
every CPU feature set that builds the pairs. No row is a measured time: every
cycle count comes from `llvm-mca`.

## Result

- At AVX-512 the final move is cheaper as a tree of two-register permutes than
  as a gather in 52 of 65 cells. The gather wins only when the move needs four
  or more value registers: `u32` values at 4, 8 and 16 registers, and `u64`
  values at 4, 8, 16 and 32.
- The stage text cannot write the permute tree with `arith` and `vector`
  operations, because `vector.shuffle` of MLIR takes no dynamic mask. The
  tree needs `llvm` dialect operations. The gather is the only move that the
  plain stage text can hold.
- The AVX-512 listing therefore holds the tree, written in `llvm` dialect
  operations. The other four feature sets hold the gather.
- Over the 144 gather cells at AVX2, SSE4.2, NEON and SVE2, the stable listing
  has 24 % more instructions than the carried listing on average (AVX2 40 %,
  SSE4.2 23 %, NEON 17 %, SVE2 17 %).
- Few cells cost within 10 percent of the carried form. The section "Cells
  within 10 percent of the carried form" lists the cells.
- The move must mask the index to the position field. A test of the generator
  checks the mask, because a passing stability run does not prove that the mask
  exists.
- The stable promise holds: `u16` keys with `u16` values at 16 keys, AVX-512,
  gave no key order, tie order or lost value failure on all 65,536 inputs of 16
  keys of 0 and 1, with both moves.

## The index of the move must be masked

The packed word is `(key << keybits) | position`. The move must read the
position alone. The stage text masks the packed word with one `arith.andi`:

```mlir
%posmask    = arith.constant dense<N-1> : vector<N x wt>  // wt is the packed type
%lowidx     = arith.andi %sorted_packed, %posmask : vector<N x wt>
%low_sorted = arith.index_cast %lowidx : vector<N x wt> to vector<N x index>
```

Without the mask, the index still holds the key in the high half and reads out
of bounds. The table shows `u16` keys with `u16` values at AVX-512, except for
the last row, which is `u8` keys with `u16` values. The stability check fails
65,519 of 65,536 inputs at 16 keys when the move is missing, so the check
detects a missing move.

| Listing                              | Instructions / modelled cycles | Stability check                          |
| ------------------------------------ | ------------------------------ | ---------------------------------------- |
| gather, 16 keys, unmasked            | 116 / 51.76                    | the first call crashes (SIGSEGV)         |
| gather, 16 keys, masked              | 117 / 55.29                    | no failure on all 65,536 inputs          |
| tree, 16 keys, unmasked              | 63 / 24.65                     | 65,519 tie order failures, with no crash |
| tree, 16 keys, masked                | 64 / 24.70                     | no failure on all 65,536 inputs          |
| gather, 64 keys, unmasked            | 431 / 225.50                   | no failure on 256 trials                 |
| gather, 64 keys, masked              | 436 / 222.60                   | no failure on 256 trials                 |
| tree, 64 keys, unmasked              | 246 / 143.43                   | no failure on 256 trials                 |
| tree, 64 keys, masked                | 249 / 145.42                   | no failure on 256 trials                 |
| gather, `u8` keys, 32 keys, unmasked | 194 / 125.83                   | 1,637 tie order failures                 |

An unmasked move passes at 64 keys and fails at 16 keys. The low bits of the
packed word are the position, so a lowering that keeps only enough low bits
computes the right answer by chance. At 16 keys the gather becomes scalar reads
through the full index, which reads `(key << 16) | position`. An out-of-bounds
read that returns the wanted value is still out of bounds.

The listings of the generator behave differently for the tree at 16 keys.
Without the mask in the generated stage text, the tree of `u16` keys with `u16`
values passes all 65,536 inputs, because the index cast to 16 bits returns the
position. The 65,519 failures of the cell appear when the whole move is
missing. So the tie check does not detect a missing mask in the cell, and the
generator test that looks for the mask is the only guard. The row "tree, 16
keys, unmasked" of the table comes from a prototype listing, not from a
generated listing.

The mask costs 1 to 5 instructions and at most 2.9 modelled cycles per cell.
The largest case is `u16` keys with `u16` values at 64 keys with the tree: 246
to 249 instructions, 143.43 to 145.42 cycles. Every cost table of the page
includes the mask.

## How to read the tables

- Carried rows come from `generated/instruction-counts.md`.
- A stable row is one listing that packs, sorts, unpacks and moves. No column is
  a sum of separately measured pieces.
- S/C is the stable cycle count divided by the carried cycle count.
- AVX-512 rows use the tree. The other four feature sets use the gather.
- `llvm-mca` has no model for SSE4.2, so the SSE4.2 rows give instruction
  counts only.
- No listing spills a register to the stack (0 stores and 0 loads in all 204
  cells).

## Complete cost table

### AVX-512

| pair    | keys | carried instr | carried cyc | stable instr | stable cyc |  S/C | move |
| ------- | ---: | ------------: | ----------: | -----------: | ---------: | ---: | ---- |
| u8+u8   |   16 |            75 |       20.24 |           51 |      21.86 | 1.08 | tree |
| u8+u8   |   32 |           103 |       35.53 |           91 |      35.42 | 1.00 | tree |
| u8+u8   |   64 |           140 |       75.20 |          152 |     113.88 | 1.51 | tree |
| u8+u8   |  128 |           321 |      187.38 |          371 |     294.54 | 1.57 | tree |
| u8+u8   |  256 |           749 |      455.35 |          842 |     663.29 | 1.46 | tree |
| u8+u16  |   16 |            74 |       25.00 |           50 |      22.01 | 0.88 | tree |
| u8+u16  |   32 |           112 |       44.54 |           90 |      34.70 | 0.78 | tree |
| u8+u16  |   64 |           215 |      122.76 |          155 |     114.77 | 0.93 | tree |
| u8+u16  |  128 |           517 |      290.37 |          338 |     246.48 | 0.85 | tree |
| u8+u16  |  256 |          1225 |      694.36 |          823 |     576.43 | 0.83 | tree |
| i8+u8   |   16 |            75 |       20.24 |           51 |      21.86 | 1.08 | tree |
| i8+u8   |   32 |           103 |       35.53 |           91 |      35.42 | 1.00 | tree |
| i8+u8   |   64 |           140 |       75.20 |          152 |     113.88 | 1.51 | tree |
| i8+u8   |  128 |           321 |      187.38 |          371 |     294.54 | 1.57 | tree |
| i8+u8   |  256 |           749 |      455.35 |          842 |     663.29 | 1.46 | tree |
| i8+u16  |   16 |            74 |       25.00 |           50 |      22.01 | 0.88 | tree |
| i8+u16  |   32 |           112 |       44.54 |           90 |      34.70 | 0.78 | tree |
| i8+u16  |   64 |           215 |      122.76 |          155 |     114.77 | 0.93 | tree |
| i8+u16  |  128 |           517 |      290.37 |          338 |     246.48 | 0.85 | tree |
| i8+u16  |  256 |          1225 |      694.36 |          823 |     576.43 | 0.83 | tree |
| u16+u16 |   16 |            77 |       25.12 |           64 |      24.70 | 0.98 | tree |
| u16+u16 |   32 |           111 |       55.08 |          117 |      61.29 | 1.11 | tree |
| u16+u16 |   64 |           257 |      148.46 |          249 |     145.42 | 0.98 | tree |
| u16+u16 |  128 |           573 |      292.30 |          575 |     329.61 | 1.13 | tree |
| u16+u16 |  256 |          1289 |      650.34 |         1361 |     864.33 | 1.33 | tree |
| i16+u16 |   16 |            77 |       25.12 |           64 |      24.70 | 0.98 | tree |
| i16+u16 |   32 |           111 |       55.08 |          117 |      61.29 | 1.11 | tree |
| i16+u16 |   64 |           257 |      148.46 |          249 |     145.42 | 0.98 | tree |
| i16+u16 |  128 |           573 |      292.30 |          575 |     329.61 | 1.13 | tree |
| i16+u16 |  256 |          1289 |      650.34 |         1361 |     864.33 | 1.33 | tree |
| u32+u8  |   16 |            71 |       26.75 |           79 |      60.03 | 2.24 | tree |
| u32+u8  |   32 |           176 |       91.36 |          170 |     147.37 | 1.61 | tree |
| u32+u8  |   64 |           418 |      167.50 |          377 |     338.34 | 2.02 | tree |
| u32+u8  |  128 |           991 |      373.51 |          919 |     787.29 | 2.11 | tree |
| u32+u8  |  256 |          2803 |      903.75 |         2309 |    1802.33 | 1.99 | tree |
| u32+u32 |   16 |            86 |       36.35 |           79 |      59.03 | 1.62 | tree |
| u32+u32 |   32 |           179 |       95.32 |          175 |     144.74 | 1.52 | tree |
| u32+u32 |   64 |           403 |      210.29 |          407 |     339.23 | 1.61 | tree |
| u32+u32 |  128 |           967 |      482.43 |         1024 |     816.28 | 1.69 | tree |
| u32+u32 |  256 |          2660 |     1174.50 |         2904 |    1987.28 | 1.69 | tree |
| i32+u8  |   16 |            71 |       26.75 |           79 |      60.03 | 2.24 | tree |
| i32+u8  |   32 |           176 |       91.36 |          170 |     147.37 | 1.61 | tree |
| i32+u8  |   64 |           418 |      167.50 |          377 |     338.34 | 2.02 | tree |
| i32+u8  |  128 |           991 |      373.51 |          919 |     787.29 | 2.11 | tree |
| i32+u8  |  256 |          2803 |      903.75 |         2309 |    1802.33 | 1.99 | tree |
| i32+u32 |   16 |            86 |       36.35 |           79 |      59.03 | 1.62 | tree |
| i32+u32 |   32 |           179 |       95.32 |          175 |     144.74 | 1.52 | tree |
| i32+u32 |   64 |           403 |      210.29 |          407 |     339.23 | 1.61 | tree |
| i32+u32 |  128 |           967 |      482.43 |         1024 |     816.28 | 1.69 | tree |
| i32+u32 |  256 |          2660 |     1174.50 |         2904 |    1987.28 | 1.69 | tree |
| f32+u8  |   16 |            83 |       28.00 |           89 |      60.60 | 2.16 | tree |
| f32+u8  |   32 |           188 |       94.38 |          188 |     146.50 | 1.55 | tree |
| f32+u8  |   64 |           442 |      173.53 |          412 |     332.51 | 1.92 | tree |
| f32+u8  |  128 |          1040 |      388.49 |          986 |     786.52 | 2.02 | tree |
| f32+u8  |  256 |          2911 |      944.65 |         2509 |    1803.66 | 1.91 | tree |
| f32+u32 |   16 |            92 |       36.37 |           89 |      59.58 | 1.64 | tree |
| f32+u32 |   32 |           191 |       98.33 |          193 |     145.38 | 1.48 | tree |
| f32+u32 |   64 |           427 |      217.33 |          442 |     335.39 | 1.54 | tree |
| f32+u32 |  128 |          1017 |      510.34 |         1093 |     816.49 | 1.60 | tree |
| f32+u32 |  256 |          2757 |     1226.43 |         3079 |    2003.62 | 1.63 | tree |

### AVX2

| pair    | keys | carried instr | carried cyc | stable instr | stable cyc |  S/C | move   |
| ------- | ---: | ------------: | ----------: | -----------: | ---------: | ---: | ------ |
| u8+u8   |   16 |            86 |       33.99 |          103 |      49.89 | 1.47 | gather |
| u8+u8   |   32 |           124 |       52.98 |          228 |      98.75 | 1.86 | gather |
| u8+u8   |   64 |           303 |      133.32 |          495 |     188.59 | 1.41 | gather |
| u8+u16  |   16 |           109 |       45.01 |          109 |      51.19 | 1.14 | gather |
| u8+u16  |   32 |           230 |      101.52 |          240 |     103.57 | 1.02 | gather |
| u8+u16  |   64 |           589 |      267.30 |          506 |     197.48 | 0.74 | gather |
| i8+u8   |   16 |            86 |       33.99 |          103 |      49.89 | 1.47 | gather |
| i8+u8   |   32 |           124 |       52.98 |          228 |      98.75 | 1.86 | gather |
| i8+u8   |   64 |           303 |      133.32 |          495 |     188.59 | 1.41 | gather |
| i8+u16  |   16 |           109 |       45.01 |          109 |      51.19 | 1.14 | gather |
| i8+u16  |   32 |           230 |      101.52 |          240 |     103.57 | 1.02 | gather |
| i8+u16  |   64 |           589 |      267.30 |          506 |     197.48 | 0.74 | gather |
| u16+u16 |   16 |            80 |       32.16 |          134 |      54.59 | 1.70 | gather |
| u16+u16 |   32 |           216 |       86.31 |          307 |     122.51 | 1.42 | gather |
| u16+u16 |   64 |           465 |      202.32 |          633 |     241.48 | 1.19 | gather |
| i16+u16 |   16 |            80 |       32.16 |          134 |      54.59 | 1.70 | gather |
| i16+u16 |   32 |           216 |       86.31 |          307 |     122.51 | 1.42 | gather |
| i16+u16 |   64 |           465 |      212.30 |          633 |     241.48 | 1.14 | gather |
| u32+u8  |   16 |           170 |       60.29 |          288 |     155.64 | 2.58 | gather |
| u32+u8  |   32 |           403 |      141.42 |          566 |     290.73 | 2.06 | gather |
| u32+u8  |   64 |          1436 |      511.34 |         1537 |     701.61 | 1.37 | gather |
| u32+u32 |   16 |           138 |       55.29 |          278 |     153.34 | 2.77 | gather |
| u32+u32 |   32 |           354 |      150.31 |          578 |     287.54 | 1.91 | gather |
| u32+u32 |   64 |           930 |      342.84 |         1540 |     700.38 | 2.04 | gather |
| i32+u8  |   16 |           170 |       60.29 |          213 |     134.73 | 2.23 | gather |
| i32+u8  |   32 |           403 |      141.42 |          419 |     269.68 | 1.91 | gather |
| i32+u8  |   64 |          1355 |      503.99 |         1172 |     618.65 | 1.23 | gather |
| i32+u32 |   16 |           138 |       55.29 |          219 |     131.48 | 2.38 | gather |
| i32+u32 |   32 |           354 |      150.31 |          429 |     262.52 | 1.75 | gather |
| i32+u32 |   64 |           911 |      341.63 |         1179 |     613.46 | 1.80 | gather |
| f32+u8  |   16 |           182 |       65.46 |          304 |     166.60 | 2.55 | gather |
| f32+u8  |   32 |           427 |      151.32 |          590 |     301.77 | 1.99 | gather |
| f32+u8  |   64 |          1396 |      489.46 |         1617 |     725.63 | 1.48 | gather |
| f32+u32 |   16 |           150 |       58.99 |          296 |     168.33 | 2.85 | gather |
| f32+u32 |   32 |           380 |      161.32 |          602 |     301.55 | 1.87 | gather |
| f32+u32 |   64 |           953 |      355.39 |         1638 |     717.49 | 2.02 | gather |

### SSE4.2

| pair    | keys | carried instr | carried cyc | stable instr | stable cyc | S/C | move   |
| ------- | ---: | ------------: | ----------: | -----------: | ---------: | --: | ------ |
| u8+u8   |   16 |           119 |             |          174 |        n/a | n/a | gather |
| u8+u8   |   32 |           319 |             |          417 |        n/a | n/a | gather |
| u8+u8   |   64 |           796 |             |          915 |        n/a | n/a | gather |
| u8+u16  |   16 |           217 |             |          184 |        n/a | n/a | gather |
| u8+u16  |   32 |           540 |             |          435 |        n/a | n/a | gather |
| u8+u16  |   64 |          1601 |             |          955 |        n/a | n/a | gather |
| i8+u8   |   16 |           119 |             |          174 |        n/a | n/a | gather |
| i8+u8   |   32 |           319 |             |          417 |        n/a | n/a | gather |
| i8+u8   |   64 |           796 |             |          915 |        n/a | n/a | gather |
| i8+u16  |   16 |           217 |             |          184 |        n/a | n/a | gather |
| i8+u16  |   32 |           540 |             |          435 |        n/a | n/a | gather |
| i8+u16  |   64 |          1601 |             |          955 |        n/a | n/a | gather |
| u16+u16 |   16 |           204 |             |          217 |        n/a | n/a | gather |
| u16+u16 |   32 |           538 |             |          497 |        n/a | n/a | gather |
| u16+u16 |   64 |          1239 |             |         1321 |        n/a | n/a | gather |
| i16+u16 |   16 |           204 |             |          217 |        n/a | n/a | gather |
| i16+u16 |   32 |           538 |             |          497 |        n/a | n/a | gather |
| i16+u16 |   64 |          1326 |             |         1321 |        n/a | n/a | gather |
| u32+u8  |   16 |           248 |             |          453 |        n/a | n/a | gather |
| u32+u8  |   32 |           939 |             |         1309 |        n/a | n/a | gather |
| u32+u8  |   64 |          2704 |             |         3863 |        n/a | n/a | gather |
| u32+u32 |   16 |           296 |             |          461 |        n/a | n/a | gather |
| u32+u32 |   32 |           734 |             |         1343 |        n/a | n/a | gather |
| u32+u32 |   64 |          2225 |             |         3914 |        n/a | n/a | gather |
| i32+u8  |   16 |           248 |             |          334 |        n/a | n/a | gather |
| i32+u8  |   32 |          1005 |             |          948 |        n/a | n/a | gather |
| i32+u8  |   64 |          2881 |             |         2839 |        n/a | n/a | gather |
| i32+u32 |   16 |           296 |             |          346 |        n/a | n/a | gather |
| i32+u32 |   32 |           799 |             |          967 |        n/a | n/a | gather |
| i32+u32 |   64 |          2383 |             |         2894 |        n/a | n/a | gather |
| f32+u8  |   16 |           280 |             |          487 |        n/a | n/a | gather |
| f32+u8  |   32 |          1069 |             |         1390 |        n/a | n/a | gather |
| f32+u8  |   64 |          3018 |             |         3997 |        n/a | n/a | gather |
| f32+u32 |   16 |           328 |             |          497 |        n/a | n/a | gather |
| f32+u32 |   32 |           863 |             |         1409 |        n/a | n/a | gather |
| f32+u32 |   64 |          2526 |             |         4042 |        n/a | n/a | gather |

### NEON

| pair    | keys | carried instr | carried cyc | stable instr | stable cyc |  S/C | move   |
| ------- | ---: | ------------: | ----------: | -----------: | ---------: | ---: | ------ |
| u8+u8   |   16 |           103 |       18.97 |          128 |      80.63 | 4.25 | gather |
| u8+u8   |   32 |           204 |       50.97 |          297 |     115.64 | 2.27 | gather |
| u8+u8   |   64 |           512 |      128.20 |          603 |     190.64 | 1.49 | gather |
| u8+u16  |   16 |           136 |       33.71 |          137 |      81.44 | 2.42 | gather |
| u8+u16  |   32 |           374 |       96.28 |          312 |     117.47 | 1.22 | gather |
| u8+u16  |   64 |          1000 |      251.14 |          634 |     175.45 | 0.70 | gather |
| i8+u8   |   16 |           103 |       18.97 |          128 |      80.63 | 4.25 | gather |
| i8+u8   |   32 |           204 |       50.97 |          297 |     115.64 | 2.27 | gather |
| i8+u8   |   64 |           512 |      128.20 |          603 |     190.64 | 1.49 | gather |
| i8+u16  |   16 |           136 |       33.71 |          137 |      81.44 | 2.42 | gather |
| i8+u16  |   32 |           374 |       96.28 |          312 |     117.47 | 1.22 | gather |
| i8+u16  |   64 |          1000 |      251.14 |          634 |     175.45 | 0.70 | gather |
| u16+u16 |   16 |           137 |       34.08 |          178 |      70.46 | 2.07 | gather |
| u16+u16 |   32 |           359 |       89.44 |          369 |     110.45 | 1.23 | gather |
| u16+u16 |   64 |           782 |      195.13 |          862 |     219.31 | 1.12 | gather |
| i16+u16 |   16 |           137 |       34.08 |          178 |      70.46 | 2.07 | gather |
| i16+u16 |   32 |           359 |       89.44 |          369 |     110.45 | 1.23 | gather |
| i16+u16 |   64 |           782 |      195.13 |          862 |     219.31 | 1.12 | gather |
| u32+u8  |   16 |           208 |       50.23 |          270 |      82.61 | 1.64 | gather |
| u32+u8  |   32 |           609 |      151.66 |          721 |     183.08 | 1.21 | gather |
| u32+u8  |   64 |          1894 |      438.90 |         2166 |     541.37 | 1.23 | gather |
| u32+u32 |   16 |           234 |       58.15 |          282 |      85.21 | 1.47 | gather |
| u32+u32 |   32 |           512 |      127.63 |          747 |     185.23 | 1.45 | gather |
| u32+u32 |   64 |          1694 |      390.68 |         2236 |     532.29 | 1.36 | gather |
| i32+u8  |   16 |           208 |       50.23 |          270 |      82.61 | 1.64 | gather |
| i32+u8  |   32 |           609 |      151.66 |          721 |     183.08 | 1.21 | gather |
| i32+u8  |   64 |          1894 |      438.90 |         2166 |     541.37 | 1.23 | gather |
| i32+u32 |   16 |           234 |       58.15 |          282 |      85.21 | 1.47 | gather |
| i32+u32 |   32 |           512 |      127.63 |          747 |     185.23 | 1.45 | gather |
| i32+u32 |   64 |          1694 |      390.68 |         2236 |     532.29 | 1.36 | gather |
| f32+u8  |   16 |           232 |       56.22 |          294 |      91.29 | 1.62 | gather |
| f32+u8  |   32 |           663 |      164.86 |          774 |     198.57 | 1.20 | gather |
| f32+u8  |   64 |          2010 |      466.38 |         2292 |     563.41 | 1.21 | gather |
| f32+u32 |   16 |           257 |       63.92 |          306 |      90.25 | 1.41 | gather |
| f32+u32 |   32 |           565 |      140.63 |          796 |     196.69 | 1.40 | gather |
| f32+u32 |   64 |          1771 |      413.17 |         2365 |     561.01 | 1.36 | gather |

### SVE2

| pair    | keys | carried instr | carried cyc | stable instr | stable cyc |  S/C | move   |
| ------- | ---: | ------------: | ----------: | -----------: | ---------: | ---: | ------ |
| u8+u8   |   16 |           103 |       18.97 |          128 |      80.63 | 4.25 | gather |
| u8+u8   |   32 |           204 |       50.97 |          297 |     115.64 | 2.27 | gather |
| u8+u8   |   64 |           512 |      128.20 |          603 |     190.64 | 1.49 | gather |
| u8+u16  |   16 |           136 |       33.71 |          137 |      81.44 | 2.42 | gather |
| u8+u16  |   32 |           374 |       96.28 |          312 |     117.47 | 1.22 | gather |
| u8+u16  |   64 |          1000 |      251.14 |          634 |     175.45 | 0.70 | gather |
| i8+u8   |   16 |           103 |       18.97 |          128 |      80.63 | 4.25 | gather |
| i8+u8   |   32 |           204 |       50.97 |          297 |     115.64 | 2.27 | gather |
| i8+u8   |   64 |           512 |      128.20 |          603 |     190.64 | 1.49 | gather |
| i8+u16  |   16 |           136 |       33.71 |          137 |      81.44 | 2.42 | gather |
| i8+u16  |   32 |           374 |       96.28 |          312 |     117.47 | 1.22 | gather |
| i8+u16  |   64 |          1000 |      251.14 |          634 |     175.45 | 0.70 | gather |
| u16+u16 |   16 |           137 |       34.08 |          178 |      70.46 | 2.07 | gather |
| u16+u16 |   32 |           359 |       89.44 |          369 |     110.45 | 1.23 | gather |
| u16+u16 |   64 |           782 |      195.13 |          862 |     219.31 | 1.12 | gather |
| i16+u16 |   16 |           137 |       34.08 |          178 |      70.46 | 2.07 | gather |
| i16+u16 |   32 |           359 |       89.44 |          369 |     110.45 | 1.23 | gather |
| i16+u16 |   64 |           782 |      195.13 |          862 |     219.31 | 1.12 | gather |
| u32+u8  |   16 |           208 |       50.23 |          270 |      82.61 | 1.64 | gather |
| u32+u8  |   32 |           609 |      151.66 |          721 |     183.08 | 1.21 | gather |
| u32+u8  |   64 |          1894 |      438.90 |         2166 |     541.37 | 1.23 | gather |
| u32+u32 |   16 |           234 |       58.15 |          282 |      85.21 | 1.47 | gather |
| u32+u32 |   32 |           512 |      127.63 |          747 |     185.23 | 1.45 | gather |
| u32+u32 |   64 |          1694 |      390.68 |         2236 |     532.29 | 1.36 | gather |
| i32+u8  |   16 |           208 |       50.23 |          270 |      82.61 | 1.64 | gather |
| i32+u8  |   32 |           609 |      151.66 |          721 |     183.08 | 1.21 | gather |
| i32+u8  |   64 |          1894 |      438.90 |         2166 |     541.37 | 1.23 | gather |
| i32+u32 |   16 |           234 |       58.15 |          282 |      85.21 | 1.47 | gather |
| i32+u32 |   32 |           512 |      127.63 |          747 |     185.23 | 1.45 | gather |
| i32+u32 |   64 |          1694 |      390.68 |         2236 |     532.29 | 1.36 | gather |
| f32+u8  |   16 |           232 |       56.22 |          294 |      91.29 | 1.62 | gather |
| f32+u8  |   32 |           663 |      164.86 |          774 |     198.57 | 1.20 | gather |
| f32+u8  |   64 |          2010 |      466.38 |         2292 |     563.41 | 1.21 | gather |
| f32+u32 |   16 |           257 |       63.92 |          306 |      90.25 | 1.41 | gather |
| f32+u32 |   32 |           565 |      140.63 |          796 |     196.69 | 1.40 | gather |
| f32+u32 |   64 |          1771 |      413.17 |         2365 |     561.01 | 1.36 | gather |

## Both moves at AVX-512

The tree has fewer cycles than the gather in 52 of the 65 cells of the table.
The last column is tree cycles over gather cycles.

| pair       | keys | carried instr/cyc | gather instr | gather cyc | tree instr | tree cyc | tree/gather cyc |
| ---------- | ---: | ----------------: | -----------: | ---------: | ---------: | -------: | --------------: |
| u8+u8      |   16 |        75 / 20.24 |           94 |      49.95 |         51 |    21.86 |            0.44 |
| u8+u8      |   32 |       103 / 35.53 |          186 |     111.83 |         91 |    35.42 |            0.32 |
| u8+u8      |   64 |       140 / 75.20 |          332 |     232.72 |        152 |   113.88 |            0.49 |
| u8+u8      |  128 |      321 / 187.38 |          672 |     404.62 |        371 |   294.54 |            0.73 |
| u8+u8      |  256 |      749 / 455.35 |         1478 |     792.70 |        842 |   663.29 |            0.84 |
| u8+u16     |   16 |        74 / 25.00 |           98 |      51.81 |         50 |    22.01 |            0.42 |
| u8+u16     |   32 |       112 / 44.54 |          194 |     125.83 |         90 |    34.70 |            0.28 |
| u8+u16     |   64 |      215 / 122.76 |          348 |     241.51 |        155 |   114.77 |            0.48 |
| u8+u16     |  128 |      517 / 290.37 |          704 |     419.36 |        338 |   246.48 |            0.59 |
| u8+u16     |  256 |     1225 / 694.36 |         1545 |     826.55 |        823 |   576.43 |            0.70 |
| i8+u8      |   16 |        75 / 20.24 |           94 |      49.95 |         51 |    21.86 |            0.44 |
| i8+u8      |   32 |       103 / 35.53 |          186 |     111.83 |         91 |    35.42 |            0.32 |
| i8+u8      |   64 |       140 / 75.20 |          332 |     232.72 |        152 |   113.88 |            0.49 |
| i8+u8      |  128 |      321 / 187.38 |          672 |     404.62 |        371 |   294.54 |            0.73 |
| i8+u8      |  256 |      749 / 455.35 |         1478 |     792.70 |        842 |   663.29 |            0.84 |
| i8+u16     |   16 |        74 / 25.00 |           98 |      51.81 |         50 |    22.01 |            0.42 |
| i8+u16     |   32 |       112 / 44.54 |          194 |     125.83 |         90 |    34.70 |            0.28 |
| i8+u16     |   64 |      215 / 122.76 |          348 |     241.51 |        155 |   114.77 |            0.48 |
| i8+u16     |  128 |      517 / 290.37 |          704 |     419.36 |        338 |   246.48 |            0.59 |
| i8+u16     |  256 |     1225 / 694.36 |         1545 |     826.55 |        823 |   576.43 |            0.70 |
| u16+u16    |   16 |        77 / 25.12 |          117 |      55.29 |         64 |    24.70 |            0.45 |
| u16+u16    |   32 |       111 / 55.08 |          213 |     122.60 |        117 |    61.29 |            0.50 |
| u16+u16    |   64 |      257 / 148.46 |          436 |     222.60 |        249 |   145.42 |            0.65 |
| u16+u16    |  128 |      573 / 292.30 |          923 |     484.47 |        575 |   329.61 |            0.68 |
| u16+u16    |  256 |     1289 / 650.34 |         2044 |    1062.55 |       1361 |   864.33 |            0.81 |
| i16+u16    |   16 |        77 / 25.12 |          117 |      55.29 |         64 |    24.70 |            0.45 |
| i16+u16    |   32 |       111 / 55.08 |          213 |     122.60 |        117 |    61.29 |            0.50 |
| i16+u16    |   64 |      257 / 148.46 |          436 |     222.60 |        249 |   145.42 |            0.65 |
| i16+u16    |  128 |      573 / 292.30 |          923 |     484.47 |        575 |   329.61 |            0.68 |
| i16+u16    |  256 |     1289 / 650.34 |         2044 |    1062.55 |       1361 |   864.33 |            0.81 |
| u32+u8     |   16 |        71 / 26.75 |          119 |      78.86 |         79 |    60.03 |            0.76 |
| u32+u8     |   32 |       176 / 91.36 |          250 |     171.66 |        170 |   147.37 |            0.86 |
| u32+u8     |   64 |      418 / 167.50 |          537 |     374.71 |        377 |   338.34 |            0.90 |
| u32+u8     |  128 |      991 / 373.51 |         1217 |     864.64 |        919 |   787.29 |            0.91 |
| u32+u8     |  256 |     2803 / 903.75 |         2968 |    1967.59 |       2309 |  1802.33 |            0.92 |
| u32+u32    |   16 |        86 / 36.35 |           81 |      60.29 |         79 |    59.03 |            0.98 |
| u32+u32    |   32 |       179 / 95.32 |          181 |     145.59 |        175 |   144.74 |            0.99 |
| u32+u32    |   64 |      403 / 210.29 |          400 |     338.41 |        407 |   339.23 |            1.00 |
| u32+u32    |  128 |      967 / 482.43 |          947 |     783.59 |       1024 |   816.28 |            1.04 |
| u32+u32    |  256 |    2660 / 1174.50 |         2379 |    1787.56 |       2904 |  1987.28 |            1.11 |
| i32+u8     |   16 |        71 / 26.75 |          119 |      78.86 |         79 |    60.03 |            0.76 |
| i32+u8     |   32 |       176 / 91.36 |          250 |     171.66 |        170 |   147.37 |            0.86 |
| i32+u8     |   64 |      418 / 167.50 |          537 |     374.71 |        377 |   338.34 |            0.90 |
| i32+u8     |  128 |      991 / 373.51 |         1217 |     864.64 |        919 |   787.29 |            0.91 |
| i32+u8     |  256 |     2803 / 903.75 |         2968 |    1967.59 |       2309 |  1802.33 |            0.92 |
| i32+u32    |   16 |        86 / 36.35 |           81 |      60.29 |         79 |    59.03 |            0.98 |
| i32+u32    |   32 |       179 / 95.32 |          181 |     145.59 |        175 |   144.74 |            0.99 |
| i32+u32    |   64 |      403 / 210.29 |          400 |     338.41 |        407 |   339.23 |            1.00 |
| i32+u32    |  128 |      967 / 482.43 |          947 |     783.59 |       1024 |   816.28 |            1.04 |
| i32+u32    |  256 |    2660 / 1174.50 |         2379 |    1787.56 |       2904 |  1987.28 |            1.11 |
| f32+u8     |   16 |        83 / 28.00 |          129 |      81.83 |         89 |    60.60 |            0.74 |
| f32+u8     |   32 |       188 / 94.38 |          268 |     181.66 |        188 |   146.50 |            0.81 |
| f32+u8     |   64 |      442 / 173.53 |          572 |     388.69 |        412 |   332.51 |            0.86 |
| f32+u8     |  128 |     1040 / 388.49 |         1283 |     886.72 |        986 |   786.52 |            0.89 |
| f32+u8     |  256 |     2911 / 944.65 |         3179 |    2002.67 |       2509 |  1803.66 |            0.90 |
| f32+u32    |   16 |        92 / 36.37 |           90 |      60.81 |         89 |    59.58 |            0.98 |
| f32+u32    |   32 |       191 / 98.33 |          199 |     144.67 |        193 |   145.38 |            1.00 |
| f32+u32    |   64 |      427 / 217.33 |          435 |     337.60 |        442 |   335.39 |            0.99 |
| f32+u32    |  128 |     1017 / 510.34 |         1014 |     784.82 |       1093 |   816.49 |            1.04 |
| f32+u32    |  256 |    2757 / 1226.43 |         2557 |    1826.61 |       3079 |  2003.62 |            1.10 |
| u32+u64 \* |   16 |                 / |           86 |      61.22 |         82 |    58.93 |            0.96 |
| u32+u64 \* |   32 |                 / |          181 |     141.09 |        196 |   160.21 |            1.14 |
| u32+u64 \* |   64 |                 / |          400 |     336.42 |        495 |   373.19 |            1.11 |
| u32+u64 \* |  128 |                 / |          947 |     779.51 |       1518 |   982.27 |            1.26 |
| u32+u64 \* |  256 |                 / |         2393 |    1787.59 |       5070 |  2718.33 |            1.52 |

## Descending twins

The table prices ten cells in descending order, next to the ascending twin of
each cell. Both sides use the gather, so the table shows the effect of the
order on the network and not on the move. The last column is the stable cycles
of the descending cell minus the stable cycles of the ascending cell.

| pair    | keys | feature set | carried asc instr/cyc | carried desc instr/cyc | stable asc instr/cyc | stable desc instr/cyc | delta cyc (stable) |
| ------- | ---: | ----------- | --------------------- | ---------------------- | -------------------- | --------------------- | -----------------: |
| u8+u8   |   16 | AVX-512     | 75 / 20.24            | 75 / 20.24             | 94 / 49.95           | 94 / 49.95            |              +0.00 |
| u8+u16  |   64 | AVX-512     | 215 / 122.76          | 215 / 122.76           | 348 / 241.51         | 348 / 231.51          |             -10.00 |
| u16+u16 |   32 | AVX-512     | 111 / 55.08           | 111 / 55.08            | 213 / 122.60         | 213 / 122.60          |              +0.00 |
| u32+u32 |   16 | AVX-512     | 86 / 36.35            | 86 / 36.35             | 81 / 60.29           | 81 / 60.31            |              +0.02 |
| u32+u8  |   64 | AVX-512     | 418 / 167.50          | 419 / 167.50           | 537 / 374.71         | 539 / 374.71          |              +0.00 |
| i32+u32 |  128 | AVX-512     | 967 / 482.43          | 970 / 483.43           | 947 / 783.59         | 947 / 783.59          |              +0.00 |
| f32+u32 |   32 | AVX-512     | 191 / 98.33           | 191 / 97.34            | 199 / 144.67         | 199 / 145.67          |              +1.00 |
| i16+u16 |   16 | AVX2        | 80 / 32.16            | 80 / 32.16             | 134 / 54.59          | 134 / 54.59           |              +0.00 |
| u32+u32 |   64 | AVX2        | 930 / 342.84          | 941 / 343.27           | 1540 / 700.38        | 1529 / 694.44         |              -5.94 |
| u8+u8   |   32 | NEON        | 204 / 50.97           | 204 / 50.97            | 297 / 115.64         | 298 / 115.63          |              -0.01 |

## Cells within 10 percent of the carried form

A cell counts when the stable form costs at most 10 % more than the carried
form, which is an S/C of at most 1.10. The test uses cycles at AVX-512, AVX2,
NEON and SVE2, and instruction counts at SSE4.2.

| Feature set                 | Cells | At most 1.10 | Over 1.10 |
| --------------------------- | ----: | -----------: | --------: |
| AVX-512                     |    60 |           18 |        42 |
| AVX2                        |    36 |            4 |        32 |
| SSE4.2 (instruction counts) |    36 |           14 |        22 |
| NEON                        |    36 |            2 |        34 |
| SVE2                        |    36 |            2 |        34 |

The cells that count, as pair and keys (S/C):

- AVX-512: `u8`+`u8` and `i8`+`u8` at 16 (1.08) and 32 (1.00). `u8`+`u16` and
  `i8`+`u16` at 16 (0.88), 32 (0.78), 64 (0.93), 128 (0.85) and 256 (0.83).
  `u16`+`u16` and `i16`+`u16` at 16 and 64 (0.98).
- AVX2: `u8`+`u16` and `i8`+`u16` at 32 (1.02) and 64 (0.74).
- SSE4.2, instruction counts: `u8`+`u16` and `i8`+`u16` at 16 (0.85), 32 (0.81)
  and 64 (0.60). `u16`+`u16` and `i16`+`u16` at 16 (1.06) and 32 (0.92). `u16`+`u16`
  at 64 (1.07) and `i16`+`u16` at 64 (1.00). `i32`+`u8` at 32 (0.94) and 64 (0.99).
- NEON and SVE2: `u8`+`u16` and `i8`+`u16` at 64 (0.70).

At AVX-512, 14 of the 18 cells have `u16` values. One 512-bit register holds 32
`u16` lanes, so each leaf of the tree is a one-register permute. The other four
cells are `u8`+`u8` and `i8`+`u8` at 16 and 32 keys, which also fit one register.
No pair with `u32` or `u64` values counts at any feature set. At AVX2, NEON and
SVE2 the cells count because the carried form is expensive at the three feature
sets, not because the stable form is cheap.

## Size

Each function writes 4 files: the stage text, the text after the lowering to the
`llvm` dialect, the LLVM IR and the assembly. The three report files are one
file each, whatever the number of functions.

A stable function exists for each packable pair, each size of the feature set,
and each order. SVE2 adds no function, because SVE2 runs the NEON listing for
every packable pair.

| Feature set | Pairs |         Sizes | Orders |     Functions |     Files |
| ----------- | ----: | ------------: | -----: | ------------: | --------: |
| AVX-512     |    12 | 5 (16 to 256) |      2 |           120 |       480 |
| AVX2        |    12 |  3 (16 to 64) |      2 |            72 |       288 |
| SSE4.2      |    12 |             3 |      2 |            72 |       288 |
| NEON        |    12 |             3 |      2 |            72 |       288 |
| SVE2        |     0 |               |        |             0 |         0 |
| Total       |       |               |        |           336 |     1,344 |

The stable functions need no separate network text: `sortnet.apply` takes a
network by length, so a stable function uses the network of the plain sort of
the size.

The packable pairs are `u8`+`u8`, `u8`+`u16`, `i8`+`u8`, `i8`+`u16`,
`u16`+`u16`, `i16`+`u16`, `u32`+`u8`, `u32`+`u32`, `i32`+`u8`, `i32`+`u32`,
`f32`+`u8` and `f32`+`u32`. A pair with a `u64` key has no stable form.

## What the page does not settle

- Cycles are modelled. The clock may rank some cells differently (design decision
  D22).
- The SSE4.2 rows have no cycle estimate.
- The tree was swept in ascending order only. The descending twins compare the
  gather.
