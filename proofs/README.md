# Lean proofs of the x86 listings

The program `check` proves that a generated x86 function gives the right answer for every input.
`check` reads the assembly listing of the function: the text of the instructions in `generated/asm/`.

`check` is written in Lean, a language for programs and for proofs about programs. Lean has checked a
theorem about `check`: a listing that passes gives the right answer. The crate
`crates/tools/sortnet-prove` proves every CPU listing too, but no theorem covers the Rust code of the
crate. Design decision D31 in [`docs/design.md`](../docs/design.md) says why the project has both.

## What is proved

`check` proves every AVX2, SSE4.2 and AVX-512 listing that works on integer keys without carried
values:

| Function                         | The proof covers                                                       |
| -------------------------------- | ---------------------------------------------------------------------- |
| Sort of one aligned array        | Every input                                                            |
| Sort of an array in two parts    | Every input, at any address                                            |
| Sort in the pointer form         | Every input, at any address, and every length that the listing accepts |
| Merge of two sorted arrays       | Every pair of sorted arrays                                            |
| Top-k selection                  | Every input, and in the pointer form every length                      |
| Sort or selection of many arrays | Every input, every count of arrays, and every stride without overlap   |

For each function, the theorem says four things:

1. The function returns.
2. The answer holds the keys of the caller in order. The answer of a selection holds the `k` last keys
   of the order.
3. Every other byte of the caller stays unchanged.
4. Every register that the calling convention keeps holds the value from before the call.

The proof does not cover floats, key-value functions, Arm listings or the Rust code around a call. The
crate `sortnet-prove` proves every listing of floats, of key-value functions and of Arm, and the tests of
the project cover the Rust code.

`check` also proves the sorting networks in `data/`.

## What a reader has to trust

The theorem holds for the machine that the files below describe. A wrong line in a trusted file makes
the theorem speak of another machine or of another promise. Lean cannot see such a fault.

| File                         | Content                                                         | Trusted                    |
| ---------------------------- | --------------------------------------------------------------- | -------------------------- |
| `SortnetProofs/Machine.lean` | The machine: registers, memory, and the effect of a step        | Yes                        |
| `SortnetProofs/X86.lean`     | The meaning of each x86 instruction                             | Yes                        |
| `SortnetProofs/Text.lean`    | The reader of the assembly text                                 | Yes                        |
| `SortnetProofs/Claims.lean`  | The state before a call, and the promise of each function       | Yes                        |
| `SortnetProofs/Check.lean`   | The check of one call, and the theorem                          | The statement alone        |
| `SortnetProofs/Loop.lean`    | The check of a function for many arrays, and the theorem        | The statement alone        |
| `Main.lean`                  | The program `check`                                             | Yes                        |
| `SortnetProofs/Search.lean`, `SortnetProofs/Schedule.lean` | The search for the network behind a listing. A wrong network makes the check fail | No |
| The other files of `SortnetProofs/` | The steps of the proofs                                  | No                         |

The statement of a theorem includes each definition that the statement uses, such as `Alike` in
`Simulation.lean` and `Stands` in `Symbolic.lean`.

A reader also trusts the kernel of Lean, which checks the theorems, and the compiler of Lean, which
builds `check`.

Two programs test the trusted files against a real run:

- `check table <file>` compares `X86.lean` with a processor. The file holds the registers and the
  memory before and after each instruction. The repository does not hold the program that writes the file.
- `RunLoop.lean` runs whole functions for many arrays on the machine, and compares each answer with a
  sort of Lean.

## Build and run

The file `lean-toolchain` names the version of Lean, and `elan` installs the version. The proofs need no
other library. `cargo test` does not need Lean.

Run the commands in the folder `proofs/`. The listings come from `cargo xtask fetch`.

```sh
lake build                       # check the theorems and build `check`
lake exe check ../data/sort-016.txt
lake exe check ../generated/asm/avx2/sortnet_sort_u32_16_asc_avx2.s
lake exe check @listings.txt     # one file name on each line
lake env lean --run RunLoop.lean ../generated/asm
```

`check` names each listing without a proof, and returns 0 when every listing is proved.

`lake build` prints the axioms behind each main theorem: `propext`, `Classical.choice` and `Quot.sound`,
the three axioms of Lean's own library. A theorem with a gap would name `sorryAx`.

The name of a function says what the function promises. A sort in two parts and a sort in the pointer
form need the promise in words, behind the name of the file in a list:

```text
../generated/asm/avx2/sortnet_sort_u32_24_asc_parts_avx2.s sort u32 24 asc parts 16
../generated/asm/avx512/sortnet_sort_u32_16_asc_ptr_avx512.s sort u32 16 asc ptr 9
```

The number behind `parts` is the count of the keys in the first array. The number behind `ptr` is the
least length that the function accepts. The comment of `callsOf` in `Main.lean` lists every form.

## A new instruction

`X86.lean` turns an instruction into a list of effects, and the theorem holds for every list of effects.
A new instruction therefore needs a new line in `X86.lean` and no new proof. A listing with an
instruction that `X86.lean` does not name never passes.
