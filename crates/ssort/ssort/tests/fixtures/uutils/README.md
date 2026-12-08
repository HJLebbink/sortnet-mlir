# Input files of the `sort` tests of uutils

The folder holds the input files that `tests/by-util/test_sort.rs` of uutils coreutils gives
to `sort`. `tests/uutils_sort.rs` of the `ssort` package reads the files, so that the `sort`
of uutils and `ssort` sort equal bytes.

Source: <https://github.com/uutils/coreutils>, `sort` 0.10.0, commit `28b6856d`, directory
`tests/by-util/fixtures/sort/`. The files are unmodified.

The folder holds only the inputs. The `.expected` files of uutils are not copied: the run of
uutils `sort` is the expected result, so a comparison has no file of expectations that could
drift.

uutils coreutils is free and open source software under the MIT licence. `LICENSE` in the
folder is the licence text of the uutils repository.
