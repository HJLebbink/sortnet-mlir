# Sorting network data

Each file defines one network as a list of layers of compare-exchange
operations (CEs). The files are the only source of network data of the
project.

## File format

The files use the format of Bert Dobbelaere's
[list of sorting networks](https://bertdobbelaere.github.io/sorting_networks_extended.html),
so a network from the list can be pasted in unchanged.

```text
# Sorting network for 4 inputs, 5 CEs, 3 layers.
[(0,2),(1,3)]
[(0,1),(2,3)]
[(1,2)]
```

- A line that starts with `#` is a comment. The first comment states the
  number of inputs, CEs and layers.
- Every other line is one layer: a list of pairs `(i,j)`.
- In every pair `i < j`, and both `i` and `j` are below the number of inputs.
- Within one layer, no input appears twice, so the CEs of a layer are
  independent and can run in any order. The layers run in file order.
- After a CE, for an ascending sort, position `i` holds the smaller value and
  position `j` holds the larger value.

The file name gives the kind and the number of inputs: `sort-016.txt` sorts 16
inputs. A name with a lowercase word after the digits, `sort-006-masks.txt`, is
a second network of one size (see "Second networks of a size").

The `cargo xtask network` commands also write networks that promise nothing,
such as four copies of a 4-input sorter side by side. The header of such a
network starts with `# Network for` instead of `# Sorting network for`. Such a
network is not part of `data/`, which holds only sorting networks.

`cargo xtask network select` writes a selection network, which moves the largest
values onto fixed positions in any order. The file of a selection network is
named `select-NNN.txt`, and the header starts with `# Selection network for`.
The line after the header names the positions, such as
`# Outputs 504,505,506,507,508,509,510,511 hold the 8 largest values, in any order.`

## Networks

| File                  | Inputs | CEs  | Layers |
| --------------------- | ------ | ---- | ------ |
| `sort-002.txt`        | 2      | 1    | 1      |
| `sort-004.txt`        | 4      | 5    | 3      |
| `sort-006.txt`        | 6      | 12   | 5      |
| `sort-006-masks.txt`  | 6      | 15   | 5      |
| `sort-008.txt`        | 8      | 19   | 6      |
| `sort-010.txt`        | 10     | 31   | 7      |
| `sort-012.txt`        | 12     | 40   | 8      |
| `sort-016.txt`        | 16     | 61   | 9      |
| `sort-017.txt`        | 17     | 74   | 10     |
| `sort-020.txt`        | 20     | 93   | 11     |
| `sort-024.txt`        | 24     | 122  | 12     |
| `sort-026.txt`        | 26     | 141  | 13     |
| `sort-028.txt`        | 28     | 159  | 13     |
| `sort-032.txt`        | 32     | 185  | 14     |
| `sort-034.txt`        | 34     | 213  | 15     |
| `sort-040.txt`        | 40     | 269  | 16     |
| `sort-044.txt`        | 44     | 311  | 17     |
| `sort-048.txt`        | 48     | 347  | 18     |
| `sort-052.txt`        | 52     | 407  | 19     |
| `sort-056.txt`        | 56     | 438  | 20     |
| `sort-056-layers.txt` | 56     | 455  | 19     |
| `sort-064.txt`        | 64     | 525  | 20     |
| `sort-128.txt`        | 128    | 1435 | 27     |

For some input counts, Dobbelaere lists two networks: one network with the
fewest CEs and one network with the fewest layers. `sort-016.txt` is the
9-layer network with 61 CEs, and the 10-layer network has 60 CEs. Fewer layers
means a shorter chain of dependent vector instructions. Every file except
`sort-056.txt` holds the network with the fewest layers that the list gives for
the size. `sort-056.txt` holds the network with the fewest CEs, and
`sort-056-layers.txt` holds the network with the fewest layers.

`sort-128.txt` is two copies of the 64-input sorter followed by a Batcher
odd-even merge.

## Second networks of a size

A size may have a second network. The file of a second network has the plain
name and one lowercase word after the digits, and the word says what the
network optimizes. The generator reads `sort-NNN.txt` as the first network of a
size, and offers a file with a word as a second candidate. `llvm-mca`, the tool
that models the cycles of a listing, keeps the second candidate only where the
model rates the listing of the second candidate faster.

`data/` holds two second networks: `sort-006-masks.txt` and
`sort-056-layers.txt`.

**`sort-006-masks.txt`.** `sort-006.txt` has 12 CEs in 5 layers and needs four
different select masks. `sort-006-masks.txt` has 15 CEs in 5 layers and needs
two select masks. Writing a mask costs one operation on the busiest port of the
CPU, and a compare inside a layer costs nothing extra. So the second network is
faster for six values of 64 bits at AVX-512: `llvm-mca` models 17.38 cycles a
call instead of 19.34 cycles, and a timed run took 10.5 % less time. The
generator offers `sort-006-masks.txt` for no other sort. The comments in the
file give the reason, the measurements, the origin and the proof in full.

**`sort-056-layers.txt`.** `sort-056.txt` has 438 CEs in 20 layers, and
`sort-056-layers.txt` has 455 CEs in 19 layers. A layer is one shuffle, one
minimum, one maximum and one select. The extra compares therefore cost nothing
inside a layer, and one layer fewer saves one whole group of four instructions.
The generator offers the second network at every sort of 56 values that has
`data/sort-056.txt` as a candidate, and `llvm-mca` keeps the cheaper listing.
The model rates the second network faster than `sort-056.txt` at every such
sort. The matrix network of design decision D1 is cheaper still at most of the
sorts, so `llvm-mca` keeps `sort-056-layers.txt` only for the ascending and the
descending sort of 56 values of 8 bits at AVX-512. `llvm-mca` keeps
`sort-056.txt` for no sort. The comments in the file give the reason, the
origin and the checks in full, and `generated/selection.md` holds the modelled
cycles.

## Origin

Every sorting network except two comes from Bert Dobbelaere's list. Each file
from the list keeps the layers as the list gives the layers. The two other
files are `sort-128.txt`, built as the section "Networks" describes, and
`sort-006-masks.txt`, found by a search of the project.

## Verification

The test suite checks every file with the zero-one principle: a network sorts
every input if and only if the network sorts every input made of 0s and 1s. Run
the checks with `cargo test -p sortnet-network`. The tests are in
`crates/tools/sortnet-network/tests/data_files.rs`.

| Networks                 | Check                                                                                    |
| ------------------------ | ---------------------------------------------------------------------------------------- |
| `sort-002` to `sort-032` | All `2^n` inputs of 0s and 1s. The check proves the networks correct.                    |
| `sort-034` to `sort-128` | `2^26` random inputs of 0s and 1s, drawn at 13 densities of 1s from 1/128 to 127/128     |
| `sort-034` to `sort-128` | 100,000 random integer inputs                                                            |
| All                      | Each file reads back to the exact text of the file                                       |

The random checks cannot prove a network correct. The networks above 32 inputs
rest on the source of each network: Dobbelaere's list, and for `sort-128.txt`
the construction from two 64-input sorters and a Batcher merge.
