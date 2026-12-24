# Candidate search results

`cargo xtask search` times the candidates of every sort function and stores the
rows here, one file per processor (design decision D22). A candidate is a
network in one ordering method, asked to stand at one of three addresses.
`cargo xtask gen` reads the files, and a timing
is the first key of the ranking that picks the candidate. The memory trips and
the `llvm-mca` model decide where no timing does. The two commands answer to
two machines: the search needs a processor whose time is worth reading, and
`cargo xtask gen` needs only the toolchain that models the candidates.

| File              | Contents                                                                                                                                                                                                                                                                        |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `<processor>.csv` | One row per candidate of a function at a CPU feature set and in a form that the processor ran, for example `xeon-w5-2455x.csv`. `cargo xtask search` names the file for the core type that ran the timing, as the results files of [`../bench/README.md`](../bench/README.md) do, so an AArch64 run writes a file of the core it timed, such as the Cortex-X925 of this machine. Commit the file to keep the winners. |

## What a run writes

`cargo xtask search` lowers the candidates through the same stages, the same
flags and the same cache as `cargo xtask gen`, so the listings it times are
the listings that `gen` writes. The run times a form only where more than one
candidate can be called in it, and then only what the file cannot answer for:

- A function at a feature set and in a form that the file does not name is
  timed, and its rows are added.
- A function at a feature set and in a form whose `fingerprint` no longer
  matches the candidate listings is timed again, and its rows are replaced.
- Every other triple keeps its rows as they stand, byte for byte, so a run
  over three functions leaves the rows of the other thousand untouched.

`--all` times every triple again, and `--filter <regex>` limits the run to the
functions whose symbol matches the regular expression. The run stops before the
first timing when the file of another processor holds a triple of the run,
because `gen` accepts one timing per triple. The winner of a timing is the
candidate that takes the least time per call. A candidate counts as equally fast
when the candidate stays within five per cent, or within one processor cycle, of
the winner, and among the equally fast candidates
the fewest memory trips of design decision D5 decide, then the modelled cycles
of `llvm-mca` (design decision D9). Where the file holds no fresh timing, the
static rule stays: fewest trips, then modelled cycles.

The search builds the timing program in 8 layouts and runs every build twice, as
the benchmark does (design decision D9). The time of a candidate is the middle of
the 16 processes. A row of an earlier method keeps the time until `--all` times
the row again, because the `fingerprint` covers the listings and not the method.

The program that times is `crates/tools/sortnet-select`. It assembles every
candidate of a function under a name of its own and calls them in the
throughput mode of the benchmark, so the candidates of one function meet the
same slow phase of the machine. Each candidate is a network times an ordering
method times an alignment. The ordering methods are the plain listing, the
ordered one, the ordered one with the overlap that
[`../docs/design.md`](../docs/design.md) describes, and the pinned listing. The
alignments are 16, 32 and 64 bytes, which is the ask that the line in front of
the label of the listing carries, and the program assembles the three asks of
one listing as three functions of its own. The widest ask is the one a build of
the program cannot move, so a narrower ask has to be five per cent faster than
the widest one to take the function. The run times every candidate of
every form that the
library calls: the aligned form, the pointer form of the drop-in sort, the multi
form and the parts form. Each form keeps a winner of its own, because a form calls
the code differently and the fastest listing of one is not the fastest of
another. The listings stand in `generated/select/`
while the run times, and `cargo xtask gen` empties the two files again.

The run times the listing of every CPU feature set the processor has: the
x86-64 listings under the System V convention, and the AArch64 listings of
NEON and SVE2 under the C convention that `cargo xtask gen` documents. The
timing program assembles either with `global_asm!`; a machine of another
processor builds the program with no candidate in it, a search run on such a
machine says that it timed nothing, skips the lowering of the candidates, and
changes no file. `--core <n>` pins the timing process to one core, as
`cargo xtask bench` does; without it the timing takes the core that
`cargo xtask bench` pins to.

## Columns of `<processor>.csv`

Each row is one candidate network of a function at one CPU feature set, in one
of the four forms, under one ordering method and at one alignment.

| Column        | Meaning                                                                                                                                                                                                                 |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `function`    | The symbol of the function, such as `sortnet_sort_u32_17_asc`                                                                                                                                                           |
| `feature_set` | The CPU feature set whose listing the row timed, such as `avx512` or `sve2`                                                                                                                                             |
| `form`        | The form whose listing the row timed: `aligned`, `ptr` of the drop-in sort, `multi`, or `parts`                                                                                                                          |
| `candidate`   | The index of the candidate, in the order of the candidates of the generator                                                                                                                                             |
| `method`      | The ordering method of the listing that the row timed: `plain`, `ordered`, `pinned`, or `overlap` of the ordered listing that shares its registers between the passes                                                    |
| `align`       | The start, in bytes, that the timed listing was asked to stand at: `16`, `32`, or `64`                                                                                                                                  |
| `min_ns`      | The time of the listing in the throughput mode, in nanoseconds per sort: the middle over 16 processes, where each process gives the fastest of 160 repetitions. A reading that the code cannot have taken is replaced by the middle of the lowest quarter of the repetitions |
| `kept`        | `yes` for the candidate that the generator keeps, empty for the other candidates                                                                                                                                        |
| `fingerprint` | A hash of the listings of all candidates of the function at the feature set and in the form, and of the alignment each of them was asked to stand at                                                                     |
| `network`     | The candidate network in words, such as `data/sort-017.txt`, for the reader                                                                                                                                             |

## When a timed winner stops counting

A row tells which candidate won the timing of one set of candidate listings,
and the `fingerprint` column holds the hash of those listings. `cargo xtask gen`
compares the hash with the listings it lowered and:

- keeps the timed winner while the hash matches,
- keeps the timed network, and not the timed position in the list, when the
  listings changed but the candidates stayed the same networks in the same
  order: a change that keeps the networks, such as another order of the steps,
  moves the time of every candidate alike, so the timed network still beats
  the choice of the model until the next timing,
- lets the model choose where the networks themselves changed.

`cargo xtask gen` warns about the winners that no longer match their
fingerprint and names this command as the way to time them again. A stale
winner keeps the timed network and loses the timed ordering method, because
the ordering methods are exactly what a change of the listings moves. The four
rules are `Timed::winner` and `Timed::stale_winners` of
[`../xtask/src/select.rs`](../xtask/src/select.rs), and `MARGIN` and `rank` of
[`../xtask/src/cost.rs`](../xtask/src/cost.rs).
