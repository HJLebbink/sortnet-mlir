# `ssort`

`ssort` sorts the lines of a text file and writes the result. `ssort` is a
drop-in replacement for the `sort` of uutils coreutils 0.10.0: `ssort` takes
the options of uutils `sort`, writes the result of uutils `sort`, and takes
less time. A script that calls uutils `sort` can call `ssort` instead. uutils
`sort` is the reference for every behavior on the page, and the page calls
uutils `sort` "the reference". Run `ssort --help` to see every option with the
text of the help.

`ssort` runs on Linux. The license is MIT.

## Three promises

1. `ssort` offers the options of the reference. The two help screens list
   equal long options and equal short letters.
2. `ssort` writes the output of the reference for every specified case: equal
   bytes on standard output, an equal file for `-o`, and an equal exit status.
   The exit status is 0 for success, 1 for a line out of order, a failed write
   or a missing option value, and 2 for another error.
3. `ssort` takes less time than the reference on every case of the benchmark
   `ssort-bench`. See the section "Speed".

## Build and run

Build the program in the release profile. Run the command from the repository
root:

```sh
cargo build --release -p ssort
```

The binary is `target/release/ssort`, unless `CARGO_TARGET_DIR` or
`build.target-dir` names another folder. The examples below call the binary by
the path `target/release/ssort`. The usage is:

```text
ssort [OPTION]... [FILE]...
```

With no FILE, or when FILE is `-`, `ssort` reads standard input. Without `-o`,
`ssort` writes the sorted text to standard output. `--version` and `--help`
answer without sorting:

```sh
$ target/release/ssort --version
ssort 0.1.0
$ target/release/ssort --help
Write the sorted concatenation of all FILEs to standard output
...
```

### The options

The two tables below name every option of `ssort --help`, each with the letter
and the long name. The first table holds the options that say how two lines
compare. The help screen names the group "Ordering options". A key of `-k` may
carry the letters of the ordering options, as `-k3,3n` does.

| Letter | Long name | Effect |
| --- | --- | --- |
| `-b` | `--ignore-leading-blanks` | Skip the blanks at the start of a key |
| `-d` | `--dictionary-order` | Compare blanks, letters and digits only |
| `-f` | `--ignore-case` | Compare lower case letters as upper case letters |
| `-g` | `--general-numeric-sort` | Compare numbers, with signs, decimals and exponents |
| `-i` | `--ignore-nonprinting` | Compare printable characters only |
| `-M` | `--month-sort` | Compare month names: unknown < JAN < ... < DEC |
| `-h` | `--human-numeric-sort` | Compare sizes with a suffix, such as 2K and 1G |
| `-n` | `--numeric-sort` | Compare whole and decimal numbers |
| `-R` | `--random-sort` | Shuffle the lines, with equal keys together |
| `-r` | `--reverse` | Write the result in reverse order |
| `-V` | `--version-sort` | Compare version numbers inside text |
|  | `--random-source=F` | Take the random bytes of `-R` from F |
|  | `--sort=WORD` | Name the order by a word: `general-numeric`, `human-numeric`, `month`, `numeric`, `version` or `random` |

The second table holds every other option:

| Letter | Long name | Effect |
| --- | --- | --- |
| `-c` | `--check=WORD` | Check that the input is sorted; report the first line out of order, or nothing with `quiet` or `silent` |
| `-C` | `--check-silent` | Check that the input is sorted, and report nothing |
| `-k` | `--key=KEYDEF` | Compare a part of the line: `F[.C][OPTS][,F[.C][OPTS]]` |
| `-m` | `--merge` | Merge files that are sorted already |
| `-o` | `--output=FILE` | Write the result to FILE |
| `-s` | `--stable` | Keep the input order of lines with equal keys |
| `-S` | `--buffer-size=SIZE` | The memory that one part of the input is sorted in |
| `-t` | `--field-separator=SEP` | The character between two fields |
| `-T` | `--temporary-directory=DIR` | A folder for temporary files |
| `-u` | `--unique` | Write only the first of the lines with equal keys |
| `-z` | `--zero-terminated` | Lines end with a zero byte, not with a newline |
|  | `--batch-size=NMERGE` | Merge at most NMERGE files at once |
|  | `--compress-program=PROG` | Compress temporary files with PROG, and read the files with `PROG -d` |
|  | `--debug` | Mark the part of each line that is compared |
|  | `--files0-from=F` | Read the file names, each ended by a zero byte, from F |
|  | `--parallel=N` | The count of sorts that run at once |
|  | `--help` | Print the help |
|  | `--version` | Print the version |

`-h` and `-V` name an order, so `--help` and `--version` have no short letter.
Every letter has the meaning that the letter has in the reference.

### An example with `-n`

`-n` compares the whole and decimal numbers at the start of the lines, so
`9` precedes `10`. Without `-n`, `ssort` compares lines byte by byte, and
`10` precedes `9`.

```sh
$ printf '10\n9\n20\n1\n' | target/release/ssort -n
1
9
10
20
```

### An example with `-k` and `-t`

A key is the part of the line that `ssort` compares. `-t` names the byte that
separates the fields, and `-k` names the field or fields to compare.
`-k2,2` takes the second field alone and compares the bytes of the field:

```sh
$ printf 'x,banana,30\nx,cherry,5\nx,apple,10\n' |
  target/release/ssort -t, -k2,2
x,apple,10
x,banana,30
x,cherry,5
```

The third field holds a number. `-k3,3n` compares the third field as a number,
and the smallest number comes first:

```sh
$ printf 'x,banana,30\nx,cherry,5\nx,apple,10\n' |
  target/release/ssort -t, -k3,3n
x,cherry,5
x,apple,10
x,banana,30
```

### An example with `-m`

`-m` merges files that are sorted already. `-m` does not sort: a merge only
picks the next line from the fronts of the files. The merged result matches
the result of the reference.

```sh
$ printf 'apple\ncherry\n' > a.txt
$ printf 'banana\nzebra\n' > b.txt
$ target/release/ssort -m a.txt b.txt
apple
banana
cherry
zebra
```

### An example with `-S` and `-T`

An input larger than memory is sorted in runs. A run is one piece of the
input that `ssort` sorts in memory and writes to a temporary file before the
next run starts. `-S` names the bytes of line text that one run holds, and
`-T` names a folder for the temporary files. The example writes an input of
200,000 lines, sorts the input in runs of 256 KiB, and shows the first lines
of the result:

```sh
$ LC_ALL=C awk 'BEGIN{for(n=1;n<=200000;n++) printf "row%07d %d\n",
  n, (n*7919)%1000003}' > big.txt
$ mkdir -p tmp
$ target/release/ssort -S 256K -T tmp big.txt > sorted.txt
$ LC_ALL=C head -3 sorted.txt
row0000001 7919
row0000002 15838
row0000003 23757
```

`tmp` is empty when the run ends: `ssort` deletes the temporary files, also
when a signal ends the run.

## Threads and memory

### Threads

A run without `--parallel` starts one thread for every 8 KiB of input, never
more than eight threads and never more than the CPUs that the process may run
on. An input whose size is not known before the read, such as standard input
behind a pipe, starts all the threads that the run may have.
`--parallel=N` asks for `N` threads, at most 256.

### The size of `-S`

`-S` names the bytes of line text that one run holds. `-S` accepts the
suffixes of the reference:

| Suffix | Meaning |
| --- | --- |
| none | Kilobytes |
| `b` | Bytes: `150b` is 150 bytes, and `1kb` is one kilobyte |
| `k`, `K` | Multiply by 1024 |
| `m`, `M` | Multiply by 1024² |
| `g`, `G` | Multiply by 1024³ |
| `t`, `T` | Multiply by 1024⁴ |
| `P`, `E`, `Z`, `Y`, `R`, `Q` | Multiply by the next powers of 1024, in the order of the letters |
| `%` | A part of the memory of the machine. The reference divides the number by 100 first, and `ssort` does too, so `-S 50%` names no byte at all and `-S 100%` names the whole memory |

Digits behind `0x`, `0b` or a leading `0` are hexadecimal, binary or octal.

- **Without `-S`,** `ssort` picks a size between 512 KiB and 1 GiB from the
  size of the inputs and the free memory of the machine. A run then holds at
  least 8 MiB, which is the lower bound of the reference for an automatic
  size.
- **With `-S`,** the named size is the size that one run holds for line text.
  Above 512 MiB `ssort` halves the size, as the reference does, and `ssort`
  keeps the size under 1 GiB.

### Temporary files

`-T DIR` puts the temporary files in `DIR`. The option may stand several
times, and the runs share the folders by turns. Without `-T`, the temporary
folder of the system takes the files. `--batch-size=NMERGE` caps the inputs
that a merge holds open at once. The smallest value is 2, and `ssort` refuses
a smaller number with the words of the reference. `--compress-program=PROG`
writes a temporary file through `PROG` and reads the file back with `PROG -d`.

### Peak memory, measured

The commands below sort one file of 1,000,000 lines, 17.9 MB of text, with
`LC_ALL=C`. `uusort` is the binary of the reference. `/usr/bin/time -v` reports
the peak resident set, the largest amount of memory that the process held at
one time. Each number is the largest of three runs of one command, on an Arm
Cortex-X925 and on an Intel Core i9-11900K:

| Case | Processor | `ssort` peak | Reference peak |
| --- | --- | --- | --- |
| The whole input in memory, default threads | Arm Cortex-X925 | 20,484 KiB | 44,764 KiB |
| The whole input in memory, default threads | Intel Core i9-11900K | 21,208 KiB | 50,008 KiB |
| An external sort with `-S 1M -T tmp` | Arm Cortex-X925 | 11,288 KiB | 8,668 KiB |
| An external sort with `-S 1M -T tmp` | Intel Core i9-11900K | 12,772 KiB | 13,764 KiB |

- **The whole input in memory.** On both processors `ssort` peaks at less than
  half of the memory of the reference.
- **The external sort.** Both programs get the small buffer of `-S 1M`. The
  reference peaks lower on the Arm Cortex-X925, and `ssort` peaks lower on the
  Intel Core i9-11900K.
- **A second measurement.** The median of ten runs of each command on the Arm
  Cortex-X925 confirms both rows: 20,460 KiB against 44,700 KiB for the first
  case, and 11,184 KiB against 8,668 KiB for the second case. Each median is
  within 1 % of the number in the table.

The first case does not sort. The first field of every line of `huge.txt`
counts up, so the file is in order before the run begins. An input in order is
the output: `ssort` writes the bytes of the input and builds no table of
lines. The workloads of the next section sort lines that stand in no order,
and the memory of the two programs is closer for such lines.

```sh
$ LC_ALL=C awk 'BEGIN{for(n=1;n<=1000000;n++) printf "row%07d %d\n",
  n, (n*7919)%1000003}' > huge.txt
$ /usr/bin/time -v target/release/ssort huge.txt > /dev/null
$ /usr/bin/time -v target/release/ssort -S 1M -T tmp huge.txt > /dev/null
$ /usr/bin/time -v uusort huge.txt > /dev/null
$ /usr/bin/time -v uusort -S 1M -T tmp huge.txt > /dev/null
```

### The workloads, measured

The two tables below measure the main workloads: a plain sort, `-n`, `-r`,
`-u`, `-k 2,2`, `-f`, `-V`, `-s`, `-s` with a key, `-c`, `-m` of three sorted
files, an external sort with `-S 1M -T tmp`, and the external sort with
`--compress-program=gzip`.

- **The number.** Each number is the peak resident set that `/usr/bin/time -v`
  reports: the median of ten runs of one command on an Arm Cortex-X925, taken
  as two passes of five runs.
- **The spread.** The mean gap between the two passes of a row is 100 KiB, and
  91 of the 104 pairs of medians differ by less than 1 %. The largest gap,
  1,768 KiB, is on the row that runs `gzip`. A peak of resident memory does not
  depend on the load of the machine, so a quiet machine gives equal numbers.
- **The columns.** `Threads` reads `1` for a run with `--parallel=1` and
  `default` for a run without the option. The `Change` column compares `ssort`
  with the reference: `11.6 % more` means that `ssort` holds 11.6 % more
  memory. `Why` names the causes listed under the tables.

One file of 340,000 lines and 51,741,180 bytes is the input of every workload.
The average line holds 151 bytes, the shortest line 91 bytes and the longest
line 203 bytes. 250,000 of the lines are distinct, so `-u` has work to do. The
lines stand in no order. `awk` draws each line from the number of the line, so
the command writes an equal file on every run:

```sh
$ LC_ALL=C awk 'BEGIN{
    a="abcdefghijklmnopqrstuvwxyz"; s=20261210
    for(i=0;i<512;i++){ s=(s*16807)%2147483647; soup=soup substr(a,s%26+1,1) }
    for(n=1;n<=340000;n++){
      k=(n*7919)%250000
      line=sprintf("%s%06d %d pkg%d-%d.%d.%d", (k%2)?"Item":"item", k,
        (k*104729)%10000000, k%20, (k*7)%10, (k*13)%100, (k*17)%1000)
      for(w=8+k%13;w>0;w--)
        line=line " " substr(soup,(k*7+w*13)%480,3+(k*31+w*17)%10)
      print line
    }
  }' > big.txt
```

The `-c` row checks a sorted file of the lines, and the `-m` row merges three
files that each hold every third line of the sorted file. The reference wrote
the four files. Both programs accept each of the four files with `-c`, and a
merge of the three parts gives the sorted file back byte for byte. For every
workload, locale and thread count, the two programs also wrote equal bytes and
ended with equal exit statuses, so each row compares two programs that did
equal work.

Each row ran the pair of commands below with the options of the row, in the
locale of the table, and with `--parallel=1` where `Threads` reads `1`:

```sh
$ LC_ALL=C /usr/bin/time -v target/release/ssort -k 2,2 big.txt > /dev/null
$ LC_ALL=C /usr/bin/time -v uusort -k 2,2 big.txt > /dev/null
$ LC_ALL=en_US.UTF-8 /usr/bin/time -v target/release/ssort --parallel=1 \
    -S 1M --compress-program=gzip -T tmp big.txt > /dev/null
```

Where the options name `tmp`, both programs took one folder that was empty
before the run. The `-c` row names the sorted file where the commands name
`big.txt`, and the `-m` row names the three parts.

In the `C` locale:

| Workload | Options | Threads | `ssort` | Reference | Change | Why |
| --- | --- | --- | --- | --- | --- | --- |
| plain |  | 1 | 69,304 KiB | 62,094 KiB | 11.6 % more | 1 |
| plain |  | default | 73,092 KiB | 62,228 KiB | 17.5 % more | 1, 8 |
| numeric | `-n` | 1 | 125,256 KiB | 78,096 KiB | 60.4 % more | 1, 2 |
| numeric | `-n` | default | 130,206 KiB | 78,212 KiB | 66.5 % more | 1, 2, 8 |
| reverse | `-r` | 1 | 69,278 KiB | 62,098 KiB | 11.6 % more | 1 |
| reverse | `-r` | default | 72,960 KiB | 62,236 KiB | 17.2 % more | 1, 8 |
| unique | `-u` | 1 | 69,304 KiB | 69,884 KiB | 0.8 % less |  |
| unique | `-u` | default | 72,808 KiB | 69,356 KiB | 5.0 % more | 1, 8 |
| key 2,2 | `-k 2,2` | 1 | 128,118 KiB | 67,508 KiB | 89.8 % more | 1, 2 |
| key 2,2 | `-k 2,2` | default | 130,866 KiB | 67,548 KiB | 93.7 % more | 1, 2, 8 |
| ignore-case | `-f` | 1 | 175,656 KiB | 62,072 KiB | 183.0 % more | 1, 2, 4 |
| ignore-case | `-f` | default | 178,324 KiB | 62,236 KiB | 186.5 % more | 1, 2, 4, 8 |
| version | `-V` | 1 | 80,086 KiB | 62,044 KiB | 29.1 % more | 1, 5 |
| version | `-V` | default | 80,652 KiB | 62,234 KiB | 29.6 % more | 1, 5, 8 |
| stable | `-s` | 1 | 69,296 KiB | 69,944 KiB | 0.9 % less |  |
| stable | `-s` | default | 73,000 KiB | 69,468 KiB | 5.1 % more | 1, 8 |
| stable key | `-s -k 2,2` | 1 | 77,842 KiB | 75,274 KiB | 3.4 % more | 1 |
| stable key | `-s -k 2,2` | default | 80,186 KiB | 74,708 KiB | 7.3 % more | 1, 8 |
| check | `-c` | 1 | 3,096 KiB | 3,888 KiB | 20.4 % less |  |
| check | `-c` | default | 3,032 KiB | 4,056 KiB | 25.2 % less |  |
| merge | `-m` | 1 | 4,476 KiB | 3,542 KiB | 26.4 % more | 6 |
| merge | `-m` | default | 4,432 KiB | 3,868 KiB | 14.6 % more | 6, 8 |
| external | `-S 1M -T tmp` | 1 | 11,268 KiB | 6,044 KiB | 86.4 % more | 1, 2, 6 |
| external | `-S 1M -T tmp` | default | 11,418 KiB | 6,204 KiB | 84.0 % more | 1, 2, 6, 8 |
| external compressed | `-S 1M --compress-program=gzip -T tmp` | 1 | 29,416 KiB | 6,104 KiB | 381.9 % more | 1, 2, 6, 7 |
| external compressed | `-S 1M --compress-program=gzip -T tmp` | default | 29,432 KiB | 6,236 KiB | 372.0 % more | 1, 2, 6, 7, 8 |

In the `en_US.UTF-8` locale:

| Workload | Options | Threads | `ssort` | Reference | Change | Why |
| --- | --- | --- | --- | --- | --- | --- |
| plain |  | 1 | 188,004 KiB | 126,268 KiB | 48.9 % more | 1, 2, 3 |
| plain |  | default | 190,052 KiB | 126,652 KiB | 50.1 % more | 1, 2, 3, 8 |
| numeric | `-n` | 1 | 125,444 KiB | 78,108 KiB | 60.6 % more | 1, 2 |
| numeric | `-n` | default | 130,304 KiB | 78,316 KiB | 66.4 % more | 1, 2, 8 |
| reverse | `-r` | 1 | 188,014 KiB | 126,380 KiB | 48.8 % more | 1, 2, 3 |
| reverse | `-r` | default | 190,086 KiB | 126,684 KiB | 50.0 % more | 1, 2, 3, 8 |
| unique | `-u` | 1 | 188,004 KiB | 134,220 KiB | 40.1 % more | 1, 2, 3 |
| unique | `-u` | default | 190,264 KiB | 133,802 KiB | 42.2 % more | 1, 2, 3, 8 |
| key 2,2 | `-k 2,2` | 1 | 131,524 KiB | 67,538 KiB | 94.7 % more | 1, 2, 3 |
| key 2,2 | `-k 2,2` | default | 134,170 KiB | 67,708 KiB | 98.2 % more | 1, 2, 3, 8 |
| ignore-case | `-f` | 1 | 175,848 KiB | 62,140 KiB | 183.0 % more | 1, 2, 4 |
| ignore-case | `-f` | default | 178,264 KiB | 62,426 KiB | 185.6 % more | 1, 2, 4, 8 |
| version | `-V` | 1 | 80,250 KiB | 62,106 KiB | 29.2 % more | 1, 5 |
| version | `-V` | default | 80,662 KiB | 62,346 KiB | 29.4 % more | 1, 5, 8 |
| stable | `-s` | 1 | 188,002 KiB | 134,284 KiB | 40.0 % more | 1, 2, 3 |
| stable | `-s` | default | 190,202 KiB | 133,760 KiB | 42.2 % more | 1, 2, 3, 8 |
| stable key | `-s -k 2,2` | 1 | 81,284 KiB | 75,228 KiB | 8.1 % more | 1, 3 |
| stable key | `-s -k 2,2` | default | 83,642 KiB | 74,888 KiB | 11.7 % more | 1, 3, 8 |
| check | `-c` | 1 | 3,384 KiB | 3,864 KiB | 12.4 % less |  |
| check | `-c` | default | 3,384 KiB | 4,346 KiB | 22.1 % less |  |
| merge | `-m` | 1 | 7,694 KiB | 3,676 KiB | 109.3 % more | 2, 6 |
| merge | `-m` | default | 7,704 KiB | 3,900 KiB | 97.5 % more | 2, 6, 8 |
| external | `-S 1M -T tmp` | 1 | 31,080 KiB | 8,858 KiB | 250.9 % more | 1, 2, 3, 6 |
| external | `-S 1M -T tmp` | default | 31,290 KiB | 9,012 KiB | 247.2 % more | 1, 2, 3, 6, 8 |
| external compressed | `-S 1M --compress-program=gzip -T tmp` | 1 | 31,296 KiB | 8,796 KiB | 255.8 % more | 1, 2, 3, 6, 7 |
| external compressed | `-S 1M --compress-program=gzip -T tmp` | default | 29,778 KiB | 9,014 KiB | 230.4 % more | 1, 2, 3, 6, 7, 8 |

Both programs hold the input in memory before sorting. `main` of `ssort` reads
every input into one buffer, and the reference fills one chunk of the
automatic buffer with the bytes of the input. The causes below say what
`ssort` holds beyond the copy of the input.

1. **The tables of the sort.** `lines::split` asks every thread of the split
   for the line ends of the part of the thread, and keeps the line ends.
   `lines::split` then fills a table of 16-byte line slices, and
   `sorted_positions` adds a position of 8 bytes for each line. The reference
   keeps one entry of 24 bytes per line, the `Line` of `sort.rs`, beside the
   chunk. The kept line ends cost 5 MiB for the measured file.
2. **A copy of the line inside the key.** `Keyed::append` writes the whole
   line behind the key bytes whenever the order needs the last-resort compare
   of the whole lines. `Options::whole_line` decides when the order needs the
   compare. `-s` and `-u` switch the copy off in the `C` locale, and a
   collating locale keeps the copy for every line. The pair `-k 2,2` and
   `-s -k 2,2` measures the copy: 128,118 KiB against 77,842 KiB, a difference
   of about the size of the input.
3. **The collation sort key of the locale.** In `en_US.UTF-8` the order of
   two lines comes from the collation data, so `lines::build` holds a sort key
   for every line, in front of the copy of cause 2.
4. **The folded copy that `-f` compares.** `-f` builds a key that holds the
   line with the lower-case letters folded to upper case, and cause 2 adds the
   line once more. The text then stands three times in memory: 175,656 KiB
   against the 69,304 KiB of the plain sort.
5. **The entries of `-V`.** `version_positions` gives every line an entry that
   carries the runs of digits and of text that the version compare walks.
6. **The buffers of the merge cursors.** A cursor of a merge holds two buffers
   of 64 KiB, which `FileCursor::open` allocates whole. The buffers of a merge
   therefore grow with the count of runs that the merge opens at once.
   `-S 1M` makes one run for each 1 MiB of input text.
7. **The reader thread of a decompressed run.** `Ahead::start` gives each
   compressed input a separate thread. The thread fills whole 64 KiB buffers
   and may hand two buffers over before the merge takes the buffers, which is
   the constant `AHEAD` of `feeder.rs`. One merge of equal runs costs
   29,416 KiB with `gzip` and 11,268 KiB without `gzip`.
8. **The writer threads.** A run with the default threads fills the pieces of
   the result on as many workers as the run has threads. Each worker holds a
   piece of 256 KiB, the constant `PIECE_BYTES` of `lines.rs`, and two scanned
   parts ahead of the write. The writer threads explain the step from the `1`
   row to the `default` row of a workload.

The rows with an empty `Why` cell are the rows where `ssort` holds less. The
`-c` run reads the input in pieces and writes nothing, so the run holds little
in both programs. `-u` and `-s` in the `C` locale build no key at all.

## Locales

A locale is the language and the writing conventions that a run sorts under.
`ssort` reads the environment variables of the table. A higher row wins over a
lower row.

| Variable | Names |
| --- | --- |
| `LC_ALL` | Every locale part at once |
| `LC_COLLATE` | The collation, the ordering rules of the language |
| `LC_NUMERIC` | The decimal point and the thousands separator of a number |
| `LC_TIME` | The month names that `-M` compares |
| `LANG` | The fallback behind the other four variables |

A plain `C` run compares bytes and costs nothing beyond three environment
lookups. The order of a UTF-8 locale does not come from the C library of the
machine. The order comes from the collation data of the `icu_collator` crate,
which the reference uses too, with the settings of the reference: shifted
alternate handling and quaternary strength. So one locale name gives one order
in both programs, whatever the machine holds for the locale name.

One input sorts differently in the two locales:

```sh
$ printf 'é\ne\nE\na\nA\nz\n' | LC_ALL=C target/release/ssort
A
E
a
e
z
é
$ printf 'é\ne\nE\na\nA\nz\n' | LC_ALL=en_US.UTF-8 target/release/ssort
a
A
e
E
é
z
```

`LC_NUMERIC` decides which byte splits a number. `-n` in a German locale reads
`1,5` as one and a half. `-n` in the `C` locale does not:

```sh
$ printf '1,5\n1.5\n2,5\n' | LC_ALL=de_DE.UTF-8 target/release/ssort -n
1,5
2,5
1.5
```

`LC_CTYPE` changes nothing in `ssort`: a run reads no character classes from
the C library, and the line texts pass through as bytes.

## Differences from the reference

Both programs answer alike on every case that the options specify, except for
the cases of the table below. Some rows are choices of `ssort`. Other rows are
cases where the reference gives no single order of the lines, and `ssort`
gives one order.

| Case | The reference | `ssort` | Reason |
| --- | --- | --- | --- |
| `-n` in a locale with a decimal comma (`de_DE`, `es_ES`, `fr_FR`, `ru_RU`), or `-n` with `-k`, where three lines have no order among the three | leaves the lines where the walk of the comparisons of the reference put the lines | leaves the lines where the walk of `ssort` put the lines, which is another place | both programs compare two lines that read as `C` floats by the floats first, so the order of `-n` is not a total order there |
| `-V`, on whole lines or in a key of `-k`, where three lines have no order among the three, in a run whose text is longer than the sort buffer, which `-S` sizes | leaves the lines where the walk of the comparisons of the reference put the lines | leaves the lines where the walk of `ssort` put the lines, which is another place | the version order is not a total order, so the walk decides; in a run of a text that one sort buffer holds, `ssort` takes the walk of the reference, with or without `-s` and `-u`, and writes the bytes of the reference |
| `-R`, where two different lines compare equal. In a text of more than 20 lines: with `-b` alone or with a key of `-k`, in a run without `-s` and `-u`. In a text of any length: a key of `-k` that reads `R` beside `d`, `f` or `i` | leaves the lines where the walk of the comparisons of the reference put the lines | leaves the lines where the walk of `ssort` put the lines, which is another place; in a key of `-k` that reads `R` beside `d`, `f` or `i`, `ssort` ranks a line by the hash of the filtered text, and the reference ranks a line by the hash of the text as read | the reference holds such lines as equal and sorts with a walk that moves equal lines, so the walk decides; on whole lines with `-d`, `-f` or `-i`, `ssort` takes the walk of the reference, with or without `-s` and `-u`, and writes the bytes of the reference |
| the language of the messages | has French texts, where the build embedded the French texts | writes every message in English | the project keeps one set of texts |
| the name of the program in messages | a message names the binary as called, as in `uusort:`, and `--version` says `sort`; called as `uusort`, the reference writes the usage line of a refusal as `Usage: uusort-usage` | the texts of `ssort` say `ssort` | each program says the name of the program |
| a merge with a `-T` folder that does not exist | prints the error line, at times with the report of a panicked worker thread, and ends with status 2 or on a signal | prints one error line and ends with status 2 | an error should read as an error |
| the help screen | worded for `sort`, with the colors of the reference | worded for `ssort`, with other colors | each program words and colors the texts of the program |

Every row has a command line below that shows the difference, or that shows
the two answers of an order with no single result. The commands assume the
files of the examples above, the binary of `ssort` at `target/release/ssort`,
and a reference binary named `uusort`:

```sh
# The order of three lines of -n differs in a locale with a decimal comma. Both
# programs compare 2 and 1.9 as C floats, and read 2,0 as the locale writes the
# number, so the three lines have no single order. ssort writes 1.9 first, the
# reference writes 2 first.
printf '2\n2,0\n1.9\n' | LC_ALL=de_DE.UTF-8 target/release/ssort -n
printf '2\n2,0\n1.9\n' | LC_ALL=de_DE.UTF-8 uusort -n

# The order of -n with a key differs where lines with a letter stand among the
# numbers. Both programs compare 2 and 10 as C floats, and compare a line with
# a letter by the bytes of the line, so the four lines have no single order.
# ssort writes 10 first, the reference writes 1K first. Adding -s ends the
# difference: both programs then write 2, 1K, 10 and 1e3.
printf '2\n1K\n10\n1e3\n' | LC_ALL=C target/release/ssort -n -t , -k 2,2
printf '2\n1K\n10\n1e3\n' | LC_ALL=C uusort -n -t , -k 2,2

# The order of -V differs where the text is longer than the sort buffer,
# which -S sizes. The reference sorts each buffer and merges the sorted
# buffers, so the walk of the reference changes with -S. The text below holds
# 1,100,000 bytes, and the two sums differ. Without -S, the two sums are equal.
yes "$(printf ' .001\n  .01\n  .001.~~')" | head -n 150000 > circles.txt
LC_ALL=C target/release/ssort -V -b -S 1M circles.txt | md5sum
LC_ALL=C uusort -V -b -S 1M circles.txt | md5sum

# The language of the messages differs only where the reference holds French
# texts. A reference binary without French texts answers in English, as ssort
# does.
LC_ALL=fr_FR.UTF-8 target/release/ssort -k invalid /dev/null
LC_ALL=fr_FR.UTF-8 uusort -k invalid /dev/null

# The name of the program differs.
target/release/ssort --version    # ssort 0.1.0
uusort --version                  # sort (uutils coreutils) 0.10.0

# The help screen and the colors differ. Both programs color the help, and the
# two counts of color escapes differ, because the two screens color other parts.
CLICOLOR_FORCE=1 target/release/ssort --help | cat -v | grep -o '\^\[' | wc -l
CLICOLOR_FORCE=1 uusort --help | cat -v | grep -o '\^\[' | wc -l

# The merge with a missing -T folder differs in one place. Both programs write
# one equal error line and end with status 2. On some runs the reference adds
# the report of a panicked worker thread and then dies on a signal, because
# the reader threads of the reference are still at work.
for i in 1 2 3; do
  LC_ALL=C awk -v i=$i 'BEGIN{for(n=0;n<20000;n++) printf "%06d-%d\n",
   n*3+i, i}' > part$i.txt
done
target/release/ssort -m --batch-size=2 -T no-such-folder \
  part1.txt part2.txt part3.txt > /dev/null
uusort -m --batch-size=2 -T no-such-folder \
  part1.txt part2.txt part3.txt > /dev/null

# The order of -R differs in a key of -k that reads R beside f. Both programs
# hold apple and Apple as equal. The reference ranks a line by the hash of the
# line as read, and ssort ranks a line by the hash of the folded line. ssort
# writes BANANA, banana, Apple and apple. The reference writes BANANA, Apple,
# apple and banana.
printf 'apple\nApple\nbanana\nBANANA\n' > fold2.txt
printf 'seedseedseedseedseedseedseedseed' > src.bin
LC_ALL=C target/release/ssort -k 1,1Rf --random-source=src.bin fold2.txt | tr '\n' '|'
LC_ALL=C uusort -k 1,1Rf --random-source=src.bin fold2.txt | tr '\n' '|'

# The order of -R -b differs in a run without -s of more than 20 lines, where
# two different lines are equal behind the leading blanks. The text below holds
# 24 lines, and the two sums differ. With -s, the two sums are equal.
for i in 1 2 3 4 5 6; do printf 'a%s\n a%s\nb%s\n b%s\n' $i $i $i $i; done > blank24.txt
LC_ALL=C target/release/ssort -R -b --random-source=src.bin blank24.txt | md5sum
LC_ALL=C uusort -R -b --random-source=src.bin blank24.txt | md5sum
```

## Speed

The benchmark `ssort-bench` times `ssort` against the reference on equal
inputs, and checks every output against the output of the reference. Build
`ssort` first, then run:

```sh
cargo run --release -p ssort-bench -- --locale=C,en_US.UTF-8
```

`ssort-bench` draws plain sorts, merges, checks and one workload per ordering
option. The run above times each workload in the `C` and the `en_US.UTF-8`
locale, once on one thread and once on the default threads.

- **Locales and threads.** `--locale` picks the locales, and the default is
  `C` alone. `--threads` picks the thread counts, and the default is `1` and
  `default`.
- **One row.** Each row sorts three inputs with five rounds each, keeps the
  fastest round of every input, and averages the inputs. A workload that ends
  in a few milliseconds takes a mean of many rounds instead.
- **The programs.** `ssort-bench` looks for the reference under the names
  `sort`, `uu-sort` and `uusort`, and times the binary `target/release/ssort`
  when the binary exists.
- **The verdict.** The run fails when `ssort` takes more than 5 % more time
  than the reference on a row, writes another output, or does not run.
  `--par` names another percentage.

The stored results are in `bench/results/cortex-x925-ssort.csv` and
`bench/results/core-i9-11900k-ssort.csv`. Each file holds one reference row and
one `ssort` row for every combination of workload, locale and thread count. In
both files, every `ssort` row took less time than the reference row and wrote
byte-identical output.

"Less time" is the reference time minus the `ssort` time, divided by the
reference time. The five smallest and the five largest margins of each
processor follow, for one thread and for the default threads. The workloads
behind the smallest margins barely sort: `check` and `check-quiet` only read
the file and compare neighboring lines, and `external-compressed` spends most
of the time in `gzip`.

### Arm Cortex-X925, `bench/results/cortex-x925-ssort.csv`

One thread, the five smallest margins:

| Workload | Locale | Lines | Less time |
| --- | --- | --- | --- |
| external-compressed | C | 1,000,000 | 5.9 % |
| check | en_US.UTF-8 | 1,000,000 | 5.9 % |
| check-quiet | en_US.UTF-8 | 1,000,000 | 7.4 % |
| check | C | 1,000,000 | 13.8 % |
| small | en_US.UTF-8 | 2,000 | 15.7 % |

One thread, the five largest margins:

| Workload | Locale | Lines | Less time |
| --- | --- | --- | --- |
| blank-fields | en_US.UTF-8 | 1,000,000 | 85.4 % |
| dictionary | en_US.UTF-8 | 1,000,000 | 83.4 % |
| leading-blanks | en_US.UTF-8 | 1,000,000 | 83.2 % |
| dictionary | C | 1,000,000 | 82.9 % |
| ignore-nonprinting | C | 1,000,000 | 81.5 % |

Default threads, the five smallest margins:

| Workload | Locale | Lines | Less time |
| --- | --- | --- | --- |
| external-compressed | C | 1,000,000 | 6.1 % |
| check-quiet | en_US.UTF-8 | 1,000,000 | 6.4 % |
| check | en_US.UTF-8 | 1,000,000 | 8.3 % |
| check | C | 1,000,000 | 18.3 % |
| unique | C | 1,000,000 | 22.9 % |

Default threads, the five largest margins:

| Workload | Locale | Lines | Less time |
| --- | --- | --- | --- |
| nearly-sorted | en_US.UTF-8 | 1,000,000 | 83.9 % |
| sorted | en_US.UTF-8 | 1,000,000 | 83.8 % |
| general-numeric | C | 1,000,000 | 80.4 % |
| reverse | en_US.UTF-8 | 1,000,000 | 78.9 % |
| general-numeric | en_US.UTF-8 | 1,000,000 | 78.4 % |

### Intel Core i9-11900K, `bench/results/core-i9-11900k-ssort.csv`

One thread, the five smallest margins:

| Workload | Locale | Lines | Less time |
| --- | --- | --- | --- |
| external-compressed | C | 1,000,000 | 3.7 % |
| merge | C | 1,000,000 | 24.2 % |
| check-quiet | en_US.UTF-8 | 1,000,000 | 34.9 % |
| check | en_US.UTF-8 | 1,000,000 | 35.0 % |
| sorted | en_US.UTF-8 | 1,000,000 | 36.7 % |

One thread, the five largest margins:

| Workload | Locale | Lines | Less time |
| --- | --- | --- | --- |
| dictionary | C | 1,000,000 | 92.9 % |
| dictionary | en_US.UTF-8 | 1,000,000 | 92.8 % |
| blank-fields | en_US.UTF-8 | 1,000,000 | 90.4 % |
| ignore-nonprinting | C | 1,000,000 | 89.6 % |
| ignore-nonprinting | en_US.UTF-8 | 1,000,000 | 89.6 % |

Default threads, the five smallest margins:

| Workload | Locale | Lines | Less time |
| --- | --- | --- | --- |
| external-compressed | C | 1,000,000 | 1.3 % |
| external | C | 1,000,000 | 19.0 % |
| merge | C | 1,000,000 | 25.3 % |
| external-batch | C | 1,000,000 | 31.2 % |
| check-quiet | en_US.UTF-8 | 1,000,000 | 34.9 % |

Default threads, the five largest margins:

| Workload | Locale | Lines | Less time |
| --- | --- | --- | --- |
| blank-fields | en_US.UTF-8 | 1,000,000 | 90.1 % |
| nearly-sorted | en_US.UTF-8 | 1,000,000 | 90.1 % |
| sorted | en_US.UTF-8 | 1,000,000 | 89.9 % |
| general-numeric | en_US.UTF-8 | 1,000,000 | 89.7 % |
| general-numeric | C | 1,000,000 | 89.7 % |

## Tests

The tests run on Linux and need the reference on the search path, under the
name `sort`, `uu-sort` or `uusort`. Every test runs both programs on one
command line and compares the exit status, the bytes of standard output and
the file of `-o`. Run the quick tests with:

```sh
cargo test -p ssort
```

Each test file of `crates/ssort/ssort/tests/` covers one area:

| Test file | Compares both programs on |
| --- | --- |
| `uutils_sort.rs` | Every test of the `sort` test suite of uutils, ported to run both programs |
| `uutils.rs` | Hand-written cases in the `C` locale |
| `random_lines.rs` | Command lines drawn from the whole option set, on drawn inputs |
| `orders.rs` | The orders that read a value out of a line: `-g`, `-h`, `-M`, `-V` and `-n`, with the filters `-d`, `-i` and `-f` |
| `keys.rs` | The grammar of `-k`, of the old `+POS1 [-POS2]` pair and of `-t` |
| `options.rs` | The ways to write an option on a command line |
| `operands.rs` | The files around the input: the operands and the file of `-o` |
| `mergecheck.rs` | `-m`, `-c` and `-C` over a folder of files |
| `locales.rs` | The orders of text in more locales than `C` and `en_US.UTF-8` |
| `bad_lines.rs` | Wrong command lines |
| `size_limits.rs` | Inputs at the sizes where `ssort` switches a code path |
| `spill_paths.rs` | Sorts that write temporary files: `--compress-program`, `--batch-size` and many runs |
| `pipes.rs` | Streams that fail, and signals that end a run |
| `missing_tmp.rs` | A `-T` folder that does not exist |
| `long_line_keys.rs` | A file of one long line beside a file of short lines |
| `repeat.rs` | One command line run again and again on one input. Every run of `ssort` must write equal bytes |

A drawn test takes every choice from one seeded generator, so a reported case
repeats. A report names the command line and the locale of the case.

Each drawn test file has quick tests, which `cargo test` runs, and ignored
tests, which draw more cases and take longer:

```sh
cargo test --release -p ssort --test random_lines -- --ignored
```

`orders.rs` accepts two differences, and each difference is a row of the
section "Differences from the reference": the order of the lines of `-V` that
the version order does not rank, and the order of the lines of `-n` in a locale
with a decimal comma that the two readings of a number do not rank. `orders.rs`
compares such a case again by the exit status and by the lines without the
order of the lines, and a difference that remains is a defect of `ssort`.

## The name in the messages

The messages of `ssort` name the program by the name of the call. A copy of
the binary named `mysort` writes `mysort:` in front of an error line. The
version line and the other texts that name the program, not the call, always
say `ssort`.
