# Development

The page says what a build needs, how the tools find the LLVM toolchain, and
which commands generate, test and time the code.

## Requirements

- Rust, at the version that `rust-toolchain.toml` pins.
- CMake and Ninja.
- An LLVM and MLIR toolchain, as the next section describes.
- On Windows: PowerShell, and Visual Studio 18 (MSVC 14.51) for the headers and
  the libraries of the system.

Building and testing the Rust code needs no LLVM once `generated/` exists.

## The LLVM toolchain

### What the project needs from the toolchain

| Need      | Detail                                                                                    |
| --------- | ----------------------------------------------------------------------------------------- |
| Release   | A release that `tools/mlir/llvm-releases.txt` names                                       |
| Projects  | `clang`, `lld` and `mlir`                                                                 |
| Targets   | X86, AArch64 and NVPTX                                                                    |
| Tools     | `mlir-opt`, `mlir-translate`, `llc`, `llvm-mca`, `FileCheck` and `clang-format` in `bin`  |
| Libraries | The static LLVM and MLIR libraries, with `MLIRConfig.cmake`, for the build of the dialect |
| Windows   | A build with clang-cl against the static C runtime (`/MT`), as the dialect is built       |
| Linux     | A published release of LLVM serves. The route is verified on arm64 Linux                  |

The [LLVM documentation](https://llvm.org/docs/CMake.html) explains how to build
LLVM from source with CMake.

### Which toolchain a run uses

`tools/mlir/llvm-releases.txt` lists the LLVM releases that the project has run
on, and a run takes the newest listed release that the machine holds. Both
routes to the tools read the list: `xtask/src/toolchain.rs` for cargo, and
`tools/mlir/env.ps1` for PowerShell. One release stands on a line, newest
first. A blank line and a line whose first non-blank character is `#` hold no
release.

- **A run looks for a release in the home folder,** in the folder
  `LLVM-<release>`: `%USERPROFILE%\LLVM-<release>` on Windows and
  `~/LLVM-<release>` on Linux.
- **A run never takes a folder outside the list.** A build of some other
  release on the machine cannot change what a run uses.
- **A release is installed when the tools of the release are present.** The
  cargo route looks for the six tools of the table above in
  `LLVM-<release>/bin`. `env.ps1` looks for `mlir-opt.exe`, and then for the
  `MLIRConfig.cmake` that CMake needs.
- **A named folder wins over the list.** The `--llvm-root <folder>` option of a
  `cargo xtask` command, and the `-LlvmRoot <folder>` parameter of `env.ps1`,
  name one folder, which a run uses whatever the list holds. `cargo xtask`
  hands the chosen folder to `env.ps1` when `cargo xtask` starts the script to
  build the dialect, so one option decides both routes.
- **A run that finds no release says what the run looked for.** The message
  names the folders, the option that names a folder, and
  `docs/development.md`.
- **A shell script asks the finder.** `cargo xtask toolchain` prints the folder
  that the cargo route picks, so a script joins `bin/<tool>` to the answer and
  names no release.

Known limitation: `env.ps1` checks fewer files than the cargo route. With two
releases on the list, a newer release that misses a tool passes `env.ps1` and
fails the cargo route, and the two routes then use different releases.

### The scripts

| Script                                              | Purpose                                                                                                                                                         |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tools/mlir/env.ps1 -LlvmRoot <folder>`             | Loads the MSVC x64 environment, puts the LLVM tools on `PATH`, names `tools/mlir/clang-cl.cmake` as the CMake toolchain file, and sets `CMAKE_PREFIX_PATH`. Dot-source the script. Without `-LlvmRoot` the script takes the newest accepted release |
| `tools/mlir/clang-cl.cmake`                         | The CMake toolchain file: `clang-cl`, `lld-link`, `llvm-lib` and the static C runtime                                                                           |
| `tools/mlir/build-filecheck.ps1 -LlvmSource <tree>` | Builds `FileCheck.exe` from the LLVM source tree and installs `FileCheck.exe` into the `bin` folder of the toolchain                                            |
| `tools/mlir/filecheck/CMakeLists.txt`               | The CMake project that `build-filecheck.ps1` runs                                                                                                               |

An install of LLVM that was built without the LLVM test utilities holds no
`FileCheck.exe`, and the MLIR tests need `FileCheck.exe`.
`build-filecheck.ps1` compiles the one source file of the tool against the
installed `LLVMFileCheck.lib`, which takes about 15 seconds. Run the script
once per toolchain.

### What the dialect code assumes

- **No RTTI.** LLVM builds without run-time type information by default, so the
  dialect code cannot use `dynamic_cast` or `typeid`. The dialect code uses
  LLVM's `isa`, `cast` and `dyn_cast`.
- **Assertions may be off.** In a release build of LLVM, misuse of the MLIR API
  in a pass can go undetected. `mlir-opt` still runs the IR verifier after
  every pass.
- **C++17 at least.** The LLVM headers need C++17, and a CMake project sets
  `CMAKE_CXX_STANDARD`.
- **Warnings are errors.** The dialect builds with `LLVM_ENABLE_WERROR`
  (`dialect/CMakeLists.txt`), and the LLVM and MLIR headers count as system
  headers. A new compiler release can add a warning that stops the build.
- **On Windows, clang-cl and lld-link build the dialect,** with the static C
  runtime. A toolchain whose libraries use another runtime fails to link.

### Building the dialect by hand

`cargo xtask gen` and `cargo xtask test-mlir` build the dialect without a
separate step. To build the dialect by hand on Windows:

```powershell
. tools\mlir\env.ps1
cmake -G Ninja -S dialect -DCMAKE_BUILD_TYPE=Release `
  -B target\dialect-sortnet-mlir
cmake --build target\dialect-sortnet-mlir
```

`env.ps1` names `tools/mlir/clang-cl.cmake` in `CMAKE_TOOLCHAIN_FILE`, which
CMake reads from the environment, so the commands need no extra option. The
dialect builds in `dialect-<name of the workspace folder>` in the cargo target
folder, so two worktrees that share one target folder keep separate build
folders. The cache of `cargo xtask gen` sits beside the build folder, in
`gen-cache`. `cargo clean` removes both folders. Several worktrees share one
cache when each run names the same folder with `--gen-cache <folder>`.

On Linux, no PowerShell takes part. The two `cargo xtask` commands configure the
dialect with CMake and Ninja, with the `clang` and the `clang++` of the release
folder and with `MLIR_DIR` and `LLVM_DIR` in the `lib/cmake` folder of the
release folder.

### Moving to a new LLVM release

1. Install the new release in `LLVM-<release>` of the home folder, with the
   contents of the table above.
2. Run the project on the new release. Add `--llvm-root <the new folder>` to
   every `cargo xtask` command, delete the build folder of the dialect,
   rebuild, and run all tests. The build folder must go, because CMake caches
   `MLIR_DIR` and `LLVM_DIR`. Fix compile errors from MLIR API changes first.
3. Put the new release on the first line of `tools/mlir/llvm-releases.txt`, and
   check that `cargo xtask toolchain` and a session that dot-sources `env.ps1`
   name one folder.

## First build and tests

Almost nothing in `generated/` is checked in, so a fresh clone fetches or
generates the files once before `cargo build`.

**Without LLVM:** `cargo xtask fetch` downloads the files that
`tools/generated-files.txt` names. The command needs `git`, `curl` and `tar`.
Run the command again after each `git pull`. A checkout without
`tools/generated-files.txt` has no published files and needs the toolchain.
The command replaces the whole folder `generated/`. The published files leave
out the stage files of `generated/mlir/` and the table
`generated/gpu-counts.md`, which no build and no test reads.

```sh
cargo xtask fetch                        # download the generated files
cargo test --workspace                   # the Rust tests and the execution checks
```

**With LLVM,** for a change of the dialect, the generator or a network. In
PowerShell on Windows:

```powershell
. tools\mlir\env.ps1                     # load the toolchain into the session
cargo xtask gen                          # build the dialect, generate the sort functions
cargo test --workspace                   # the Rust tests and the execution checks
cargo xtask test-mlir                    # the MLIR tests, the C++ format check, the routing check and the batch check
```

On Linux, `cargo xtask gen` and `cargo xtask test-mlir` find the toolchain
without `env.ps1`, so the first line is not needed. A Windows toolchain without
`FileCheck.exe` needs `tools\mlir\build-filecheck.ps1` once, before the MLIR
tests (see "The scripts").

### Publishing the generated files

A change that alters a published file of `generated/` needs a new archive, or a
clone fetches the files of the earlier code. `cargo xtask gen` warns when the
published files of `generated/` differ from the archive.

1. Run `cargo xtask archive`. The command packs `generated/` without
   `generated/mlir/` and `generated/gpu-counts.md`, and writes the digest into
   `tools/generated-files.txt`.
2. Commit `tools/generated-files.txt` with the change.
3. Upload the archive with the `gh release upload` command that
   `cargo xtask archive` prints. The first upload needs the release:
   `gh release create generated-files --prerelease --title "Generated files"`.
4. Push the commit.

## Commands

| Command                                                        | Effect                                                                |
| -------------------------------------------------------------- | --------------------------------------------------------------------- |
| `cargo xtask gen`                                              | Generate every function, with the listing, the bindings and the counts |
| `cargo xtask gen --filter u32_16 --feature-set avx512`         | Generate a part only; `--filter` is a regular expression over symbols |
| `cargo xtask fetch`                                            | Download the published generated files; needs no LLVM                 |
| `cargo xtask archive`                                          | Pack the generated files for `cargo xtask fetch` and write the digest |
| `cargo xtask search`                                           | Time the candidate networks and write `search/<cpu>.csv`; `cargo xtask gen` reads the file and times nothing |
| `cargo xtask test-mlir`                                        | Build the dialect, run the FileCheck tests of `dialect/test/`, check the routing limits of the generator against the pass, and check that a tool writes for many functions in one run what the tool writes for each function alone |
| `cargo xtask bench`                                            | Time every sort function and write the tables of `README.md`          |
| `cargo xtask bench --compare`                                  | Print every row that moved by 3 % or more against the last commit     |
| `cargo xtask bench --readme`                                   | Write the tables of `README.md` from the stored results               |
| `cargo xtask bench --against <folder>`                         | Compare the drop-in sort of the repository with another checkout; `--against .` shows the noise of the machine |
| `cargo xtask lower <network> --element u32`                    | Lower one network file and print the counts at every feature set      |
| `cargo xtask network matrix data/sort-016.txt --lanes 8`       | Build a matrix network of 16 registers of 8 lanes                     |
| `cargo xtask network select --registers 32 --lanes 16 --top 8` | Build a selection network: the 8 largest of 512 values                |
| `cargo xtask network batcher --left 4 --right 4`               | Build Batcher's odd-even merge of two sorted parts                    |
| `cargo xtask network parallel data/sort-004.txt --copies 16`   | Place copies of a network side by side                                |
| `cargo xtask network merge-split <network> --merge <merge>`    | Turn every compare of a network into a merge of two sorted blocks     |
| `cargo xtask network serial <first> <second>`                  | Run networks one after another on one set of inputs                   |
| `cargo xtask network draw data/sort-016.txt --out sort16.svg`  | Draw a network as an SVG image; `--lanes` marks the registers         |
| `cargo xtask toolchain`                                        | Print the toolchain folder that a run uses                            |
| `cargo xtask package`                                          | Build the crates.io package from a clean checkout                     |

The `network` commands read and write the text format of
[data/README.md](../data/README.md), read standard input when no file is named,
and need no LLVM. `cargo xtask <command> --help` lists every option.
