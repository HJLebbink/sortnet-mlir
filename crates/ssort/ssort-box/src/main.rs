//! ssort-box: a `sort` for a sandbox that offers no C library and no memory request.
//!
//! It reads the lines of its operands, or of its standard input when it is given none, sorts them and
//! writes them back with their newlines. It writes no file: every option the reference answers with a
//! word about the file it was asked to make, this program refuses, as does `-o`, because a run that may
//! not write a file cannot make one.
//!
//! The reference is uutils `sort` 0.10.0 read with `LC_ALL=C`, the C locale only. The options of this
//! release are `-r`, `-n`, `-u`, `-k`, `-t`, a file operand and `-` for the standard input, combinable
//! exactly as uutils combines them. `--parallel`, `-S` and `-T` only tune the speed of the reference,
//! so they are accepted and read by nobody. Any other option is refused with the message of the sandbox
//! and status 2. GNU `sort` was never read.
//!
//! The whole input is held in one static buffer and indexed by one static table, and the answer is
//! staged in one static buffer, because the program maps no memory: it asks the kernel for nothing but
//! the calls of the sandbox list, and it is one core, with no thread, no signal handler and no
//! temporary file.

#![no_std]
#![no_main]

mod keys;
mod rt;
mod sys;

use core::cmp::Ordering;
use keys::Cached;
use keys::Key;
use keys::NO_KEY;
use rt::Line;

/// The most keys one command names.
const KEYS_MAX: usize = 16;

/// The most file operands one command names.
const FILES_MAX: usize = 32;

/// Below this length a table is finished by insertion, which is cheaper than a partition.
const INSERT: usize = 16;

/// The partitioning of one table may nest this many times its size before it is heap-sorted instead,
/// which is what keeps a run from walking into a quadratic sort.
const DEPTH_FACTOR: u32 = 2;

/// Above this length a part is parted on the middle of nine lines stood across it rather than on the
/// middle of its three ends, which is a handful of compares more on a part big enough for the nine to
/// answer for.
const NINTHER: usize = 200;

/// What a run was asked for.
struct Options {
    /// `-r` of the whole command.
    reverse: bool,
    /// `-n` of the whole command.
    numeric: bool,
    /// `-u`: keep the first line of every run of equal keys.
    unique: bool,
    /// The byte of `-t`, which cuts the line into fields, or `None` for the blank splitting of no `-t`.
    separator: Option<u8>,
    /// The bytes of every `-k`, in the order they were given.
    definitions: [&'static [u8]; KEYS_MAX],
    /// The keys of every `-k`, in the order they were given. They are read once the whole command line
    /// is read, because a definition that names no order of its own takes the `-n` and `-r` of the
    /// whole command, wherever in the line they stood.
    keys: [Key; KEYS_MAX],
    /// How many of them are read.
    nkeys: usize,
    /// The form every line holds its first key in, read once the keys are known.
    cached: Cached,
    /// The names of the file operands, in the order they were given. The name of the standard input is
    /// the empty name, which no file has.
    files: [&'static [u8]; FILES_MAX],
    /// How many of them are read.
    nfiles: usize,
}

impl Options {
    fn new() -> Options {
        Options {
            reverse: false,
            numeric: false,
            unique: false,
            separator: None,
            definitions: [&[]; KEYS_MAX],
            keys: [NO_KEY; KEYS_MAX],
            nkeys: 0,
            cached: Cached::Nothing,
            files: [&[]; FILES_MAX],
            nfiles: 0,
        }
    }
}

/// The bytes of the input, the table that orders its lines, and what the run was asked for.
struct Run<'a> {
    input: &'a [u8],
    /// The lines in the order the sort left them. Every line stands once, and two lines of equal keys
    /// are told apart by the position the input gave them, which the sort carries in `start`.
    table: &'a mut [Line],
    opt: &'a Options,
}

impl Run<'_> {
    /// `bytes_of` answers the bytes of one line, which the index holds with their newline left out. A
    /// last line the input never closed is held to the end of the buffer, which is how the reference
    /// reads it.
    #[inline]
    fn bytes_of(&self, line: Line) -> &[u8] {
        &self.input[line.start as usize..line.end as usize]
    }

    /// The order of two lines in the keys of the command. Every key of `-k` is read in turn; with no
    /// `-k` the whole line is the key, read in the number order under `-n` and in the byte order
    /// without it. Two lines the keys leave equal are then told apart by the whole line in the byte
    /// order, which `-u` leaves out because it asks for one line of every key only.
    fn key_cmp(&self, a: Line, b: Line) -> Ordering {
        if self.opt.nkeys > 0 {
            let first = &self.opt.keys[0];
            // The first key is read from the word the index keeps beside its line, which is written
            // once when the line is indexed.
            let order = match self.opt.cached {
                Cached::Range => keys::bytes(
                    keys::held_range(a.key, self.input),
                    keys::held_range(b.key, self.input),
                ),
                Cached::Number => self.number_cmp(a, b, Some(first)),
                Cached::Nothing => self.plain_cmp(a, b, Some(first)),
            };
            let order = if first.reverse {
                order.reverse()
            } else {
                order
            };
            if order != Ordering::Equal {
                return order;
            }
            for at in 1..self.opt.nkeys {
                let key = &self.opt.keys[at];
                let left = self.bytes_of(a);
                let right = self.bytes_of(b);
                let left = &left[keys::selection(left, self.opt.separator, key)];
                let right = &right[keys::selection(right, self.opt.separator, key)];
                // A key of the number order reads the value of its selection and no byte of it, so two
                // spellings of one value are one key, and a selection that is no number is worth zero.
                // What the number order leaves equal is answered by the next key, and by the whole line
                // behind every key, never by the bytes the number was read out of.
                let order = if key.numeric {
                    keys::numbers(&keys::number(left), &keys::number(right))
                } else {
                    keys::bytes(left, right)
                };
                let order = if key.reverse { order.reverse() } else { order };
                if order != Ordering::Equal {
                    return order;
                }
            }
            // The whole line behind every key, which a `-u` run leaves out because it asks for one line
            // of every key only.
            if self.opt.unique {
                return Ordering::Equal;
            }
            let order = keys::bytes(self.bytes_of(a), self.bytes_of(b));
            return if self.opt.reverse {
                order.reverse()
            } else {
                order
            };
        }
        // The whole line is the key of a run that named no `-k`, read in the number order of `-n` so
        // that `2` stands before `10`. A `-u` run asks one line of every key, so only a run of no `-n`
        // reads the bytes of the line to tell two equal values apart.
        let mut order = if self.opt.numeric {
            self.number_cmp(a, b, None)
        } else {
            Ordering::Equal
        };
        if order == Ordering::Equal && (!self.opt.unique || !self.opt.numeric) {
            order = keys::bytes(self.bytes_of(a), self.bytes_of(b));
        }
        if self.opt.reverse {
            order.reverse()
        } else {
            order
        }
    }

    /// The order two lines take in the number order of their first key, read from the word the index
    /// keeps beside each line. A line whose word holds nothing is read from the line itself, which is
    /// the answer for a number too long or too deep in its line for one word.
    fn number_cmp(&self, a: Line, b: Line, key: Option<&Key>) -> Ordering {
        match (
            keys::held_number(a.key, self.input, a.start),
            keys::held_number(b.key, self.input, b.start),
        ) {
            (Some(left), Some(right)) => keys::numbers(&left, &right),
            _ => self.plain_cmp(a, b, key),
        }
    }

    /// The order two lines take in one key that is read from the lines themselves: the selection of
    /// `key`, or the whole line when the run named no key.
    fn plain_cmp(&self, a: Line, b: Line, key: Option<&Key>) -> Ordering {
        let left = self.bytes_of(a);
        let right = self.bytes_of(b);
        let (left, right) = match key {
            Some(key) => (
                &left[keys::selection(left, self.opt.separator, key)],
                &right[keys::selection(right, self.opt.separator, key)],
            ),
            None => (left, right),
        };
        if key.is_none_or(|key| key.numeric) {
            keys::numbers(&keys::number(left), &keys::number(right))
        } else {
            keys::bytes(left, right)
        }
    }

    /// The order of two lines: their keys, and behind keys that answer equal, the place the input gave
    /// them. No two lines are ever equal, so one run has one order and the answer does not depend on how
    /// the table was walked to reach it.
    #[inline]
    fn order(&self, a: Line, b: Line) -> Ordering {
        let keys = self.key_cmp(a, b);
        if keys == Ordering::Equal {
            return a.start.cmp(&b.start);
        }
        keys
    }

    /// Whether the line `a` stands before the line `b`.
    #[inline]
    fn before(&self, a: Line, b: Line) -> bool {
        self.order(a, b) == Ordering::Less
    }

    /// Order `table`, the index of the lines.
    fn sort(&mut self) {
        let n = self.table.len();
        if n > 1 {
            let depth = DEPTH_FACTOR * rt::depth_of(n);
            self.quick(0, n, depth);
        }
    }

    /// Partition `table[at..behind]` until every part is short enough for insertion, and heap-sort any
    /// part the partitioning nested too deeply, which is what brings the worst case in at n log n too.
    fn quick(&mut self, at: usize, behind: usize, mut depth: u32) {
        let mut at = at;
        let mut behind = behind;
        loop {
            let n = behind - at;
            if n <= INSERT {
                self.insert(at, behind);
                return;
            }
            if depth == 0 {
                self.heap(at, behind);
                return;
            }
            depth -= 1;
            let pivot = self.pivot(at, behind);
            // One compare sends a line to the front of the part, to its back, or leaves it in the middle
            // with the lines equal to the pivot, which are walked past. The pivot's own line answers equal
            // and no other line does, so the back of the part never walks off the front of it.
            let mut front = at;
            let mut walk = at;
            let mut back = behind - 1;
            while walk <= back {
                match self.order(self.table[walk], pivot) {
                    Ordering::Less => {
                        if front != walk {
                            self.table.swap(front, walk);
                        }
                        front += 1;
                        walk += 1;
                    }
                    Ordering::Greater => {
                        self.table.swap(walk, back);
                        back -= 1;
                    }
                    Ordering::Equal => walk += 1,
                }
            }
            // The shorter of the two outer parts is walked by recursion and the longer one here, so that
            // a partitioning that never balances nests log n times and not n.
            let greater = back + 1;
            if front - at < behind - greater {
                self.quick(at, front, depth);
                at = greater;
            } else {
                self.quick(greater, behind, depth);
                behind = front;
            }
            if behind - at <= 1 {
                return;
            }
        }
    }

    /// The line a part is parted on.
    ///
    /// A short part takes the middle of its three ends, which are put in order as they are read. A long
    /// part takes the middle of nine lines stood evenly across it, because the walk of the part leaves the
    /// largest of the three ends standing behind the part it walked, where the next level reads it as one of
    /// its ends: a part of lines the input already ordered then answers a pivot near the least of the part
    /// and is parted off a few lines at a time, while the middle of nine is near the middle of it again.
    fn pivot(&mut self, at: usize, behind: usize) -> Line {
        let n = behind - at;
        let last = behind - 1;
        if n < NINTHER {
            let mid = at + n / 2;
            if self.before(self.table[mid], self.table[at]) {
                self.table.swap(at, mid);
            }
            if self.before(self.table[last], self.table[at]) {
                self.table.swap(at, last);
            }
            if self.before(self.table[last], self.table[mid]) {
                self.table.swap(mid, last);
            }
            return self.table[mid];
        }
        let step = n / 8;
        let mut nine = [self.table[at]; 9];
        let mut slot = 1;
        let mut from = at + step;
        while slot < 8 {
            nine[slot] = self.table[from];
            slot += 1;
            from += step;
        }
        nine[8] = self.table[last];
        for walk in 1..9 {
            let held = nine[walk];
            let mut shift = walk;
            while shift > 0 && self.order(nine[shift - 1], held) == Ordering::Greater {
                nine[shift] = nine[shift - 1];
                shift -= 1;
            }
            nine[shift] = held;
        }
        nine[4]
    }

    /// Three lines: the order they need is a compare or two.
    fn sort3(&mut self, at: usize) {
        if self.before(self.table[at + 1], self.table[at]) {
            self.table.swap(at, at + 1);
        }
        if self.before(self.table[at + 2], self.table[at + 1]) {
            self.table.swap(at + 1, at + 2);
            if self.before(self.table[at + 1], self.table[at]) {
                self.table.swap(at, at + 1);
            }
        }
    }

    /// Finish `table[at..behind]` by insertion, which is the cheapest walk of nearly-ordered lines.
    fn insert(&mut self, at: usize, behind: usize) {
        match behind - at {
            0 | 1 => {}
            2 => {
                if self.before(self.table[at + 1], self.table[at]) {
                    self.table.swap(at, at + 1);
                }
            }
            3 => self.sort3(at),
            _ => {
                for walk in at + 1..behind {
                    let held = self.table[walk];
                    let mut shift = walk;
                    while shift > at && self.before(held, self.table[shift - 1]) {
                        self.table[shift] = self.table[shift - 1];
                        shift -= 1;
                    }
                    self.table[shift] = held;
                }
            }
        }
    }

    /// Order `table[at..behind]` by heap: the fallback of a partitioning that nested too deeply.
    fn heap(&mut self, at: usize, behind: usize) {
        let n = behind - at;
        for walk in (1..n / 2 + 1).rev() {
            self.sift(at, walk - 1, n);
        }
        for end in (1..n).rev() {
            self.table.swap(at, at + end);
            self.sift(at, 0, end);
        }
    }

    /// Sink the head of the heap `table[at..at+end]` down to where it belongs.
    fn sift(&mut self, at: usize, mut walk: usize, end: usize) {
        loop {
            let left = walk * 2 + 1;
            if left >= end {
                return;
            }
            let right = left + 1;
            let mut big = left;
            if right < end && self.before(self.table[at + left], self.table[at + right]) {
                big = right;
            }
            if !self.before(self.table[at + walk], self.table[at + big]) {
                return;
            }
            self.table.swap(at + walk, at + big);
            walk = big;
        }
    }

    /// Write the ordered lines. With `-u` the second and later line of a run of equal keys is left out.
    fn answer(&self, out: &'static mut [u8]) {
        let mut used = 0;
        let mut kept: Option<Line> = None;
        let mut at = 0;
        while at < self.table.len() {
            let line = self.table[at];
            at += 1;
            // The table is ordered, so the lines whose keys are equal to the last written line stand
            // in one run beside it: only the first of the run was asked for.
            if self.opt.unique
                && kept.is_some_and(|last| self.key_cmp(last, line) == Ordering::Equal)
            {
                continue;
            }
            let bytes = self.bytes_of(line);
            let room = bytes.len() + 1;
            if room > out.len() {
                // A line longer than the whole answer block goes straight to the descriptor.
                if used > 0 {
                    sys::write(1, &out[..used]);
                    used = 0;
                }
                sys::write(1, bytes);
                sys::write(1, b"\n");
            } else {
                if used + room > out.len() {
                    sys::write(1, &out[..used]);
                    used = 0;
                }
                let back = &mut out[used..];
                back[..bytes.len()].copy_from_slice(bytes);
                back[bytes.len()] = b'\n';
                used += room;
            }
            kept = Some(line);
        }
        if used > 0 {
            sys::write(1, &out[..used]);
        }
    }
}

/// The whole command: read it, read the input it names, order the lines and write them back.
pub fn run() -> i32 {
    let mut opt = match read_arguments(rt::arguments()) {
        Ok(opt) => opt,
        Err(status) => return status,
    };
    if let Err(status) = read_keys(&mut opt) {
        return status;
    }
    let rt::Mem {
        mut input,
        lines,
        out,
    } = rt::memory();
    let (used, bounds) = match read_inputs(&opt, &mut input) {
        Ok(found) => found,
        Err(()) => return 2,
    };
    let bytes: &[u8] = &input[..used];
    let count = index_lines(bytes, lines, &bounds, &opt);
    let table = &mut lines[..count];
    let mut run = Run {
        input: bytes,
        table,
        opt: &opt,
    };
    run.sort();
    run.answer(out);
    0
}

/// Read the command line. The error carries the status the run answers with.
fn read_arguments(args: &[&'static [u8]]) -> Result<Options, i32> {
    let mut opt = Options::new();
    let mut at = 1;
    let mut past = false;
    while at < args.len() {
        let arg = args[at];
        if !past && arg.first() == Some(&b'+') {
            // The old key form of the reference: an operand of `+POS` names a key and not a file, and
            // the release does not read a key given that way.
            refused_operand(arg);
            return Err(2);
        }
        if past || arg.is_empty() || arg == b"-" || arg[0] != b'-' {
            keep_file(&mut opt, arg);
        } else if arg == b"--" {
            past = true;
        } else if arg[1] == b'-' {
            at = long_option(args, at, &mut opt)?;
        } else {
            at = short_options(args, at, &mut opt)?;
        }
        at += 1;
    }
    Ok(opt)
}

/// The rest of one `--NAME` or `--NAME=VALUE`. It answers the index of the last argument it read.
fn long_option(args: &[&'static [u8]], at: usize, opt: &mut Options) -> Result<usize, i32> {
    let _ = opt;
    let body = &args[at][2..];
    let (name, given): (&[u8], &[u8]) = match body.iter().position(|&byte| byte == b'=') {
        Some(split) => (&body[..split], &body[split + 1..]),
        None => (body, &[]),
    };
    if name != b"parallel" {
        refused_long(name);
        return Err(2);
    }
    // The number of jobs is read by nobody. A `--parallel` without its `=` takes the argument behind
    // it when that argument is no option, which is how the reference takes its number.
    if !given.is_empty() {
        return Ok(at);
    }
    match args.get(at + 1) {
        Some(next) if next.is_empty() || next[0] != b'-' => Ok(at + 1),
        _ => Ok(at),
    }
}

/// The run of one argument of short options. It answers the index of the last argument it read.
fn short_options(args: &[&'static [u8]], at: usize, opt: &mut Options) -> Result<usize, i32> {
    let arg = args[at];
    let mut walk = 1;
    while walk < arg.len() {
        let letter = arg[walk];
        let behind = &arg[walk + 1..];
        let name: Option<&[u8]> = match letter {
            b'r' => {
                opt.reverse = true;
                None
            }
            b'n' => {
                opt.numeric = true;
                None
            }
            b'u' => {
                opt.unique = true;
                None
            }
            b'k' => Some(b"key <key>"),
            b't' => Some(b"field-separator <field-separator>"),
            // The two options of the reference that only tune its speed.
            b'S' => Some(b"buffer-size <SIZE>"),
            b'T' => Some(b"temporary-directory <DIR>"),
            _ => {
                refused_flag(letter);
                return Err(2);
            }
        };
        let Some(name) = name else {
            walk += 1;
            continue;
        };
        // An option letter is the last of its argument: the value is either glued to it or stands in
        // the argument behind, and both answers end the run of letters.
        match take_value(args, at, behind) {
            Some(value) => {
                match letter {
                    b'k' => keep_key(opt, value)?,
                    b't' => set_separator(opt, value)?,
                    _ => {}
                }
                return Ok(if behind.is_empty() { at + 1 } else { at });
            }
            None => {
                no_value(name);
                return Err(1);
            }
        }
    }
    Ok(at)
}

/// The value of an option: the bytes behind its letter, or the whole argument behind it. A value that
/// leads with a dash is no value, which is what the reference makes of it too.
fn take_value(args: &[&'static [u8]], at: usize, behind: &'static [u8]) -> Option<&'static [u8]> {
    if !behind.is_empty() {
        return Some(behind);
    }
    match args.get(at + 1) {
        Some(next) if next.is_empty() || next[0] != b'-' => Some(next),
        _ => None,
    }
}

/// One file operand. `-` is the standard input, which is named by no name.
fn keep_file(opt: &mut Options, name: &'static [u8]) {
    if opt.nfiles == FILES_MAX {
        limit(
            b"too many file operands: the limit is ",
            FILES_MAX as u64,
            b"files",
        );
    }
    opt.files[opt.nfiles] = name;
    opt.nfiles += 1;
}

/// One `-k` definition, kept for the second pass of [`read_keys`], which reads it once the whole
/// command line is read.
fn keep_key(opt: &mut Options, definition: &'static [u8]) -> Result<(), i32> {
    if opt.nkeys == KEYS_MAX {
        limit(b"too many keys: the limit is ", KEYS_MAX as u64, b"keys");
    }
    opt.definitions[opt.nkeys] = definition;
    opt.nkeys += 1;
    Ok(())
}

/// Read every kept `-k` definition. The letters of an order this program does not read are refused by
/// name, because a run that cannot order in it cannot order at all, and a definition that names no
/// order of its own takes the `-n` and `-r` the whole command asked for.
fn read_keys(opt: &mut Options) -> Result<(), i32> {
    for at in 0..opt.nkeys {
        let definition = opt.definitions[at];
        if let Some(letter) = keys::refused(definition) {
            refused_flag(letter);
            return Err(2);
        }
        match keys::parse(definition, opt.numeric, opt.reverse) {
            Ok(key) => {
                opt.keys[at] = key;
            }
            Err(bad) => {
                bad_key(definition, &bad);
                return Err(2);
            }
        }
    }
    // A compare of the key a run leads with stands in every compare the sort makes, so the first key of
    // every line is read once, here, and kept beside the line. The keys behind the first are named by
    // fewer runs and are read again at the compare.
    opt.cached = if opt.nkeys > 0 {
        if opt.keys[0].numeric {
            Cached::Number
        } else {
            Cached::Range
        }
    } else if opt.numeric {
        Cached::Number
    } else {
        Cached::Nothing
    };
    Ok(())
}

fn set_separator(opt: &mut Options, value: &'static [u8]) -> Result<(), i32> {
    match value {
        [byte] => {
            opt.separator = Some(*byte);
            Ok(())
        }
        // The two bytes of an escaped zero, which the reference reads as the NUL byte: no shell hands
        // a NUL over as an argument, so this is the only way a NUL separator can be asked for.
        b"\\0" => {
            opt.separator = Some(0);
            Ok(())
        }
        _ => {
            bad_separator(value);
            Err(2)
        }
    }
}

/// Fill `lines` with the index of every line of `input` and answer how many there are. A line is the
/// bytes up to and including its newline, less that newline, which the index leaves out once here rather
/// than at every read of the line. The bytes of one input end where the next begins, which is a line end
/// even without a newline to mark it.
fn index_lines(input: &[u8], lines: &mut [Line], bounds: &Bounds, opt: &Options) -> usize {
    let mut count = 0;
    let mut start = 0;
    while start < input.len() {
        let edge = bounds.edge(start, input.len());
        let stop = match input.get(start..edge) {
            Some(rest) => match rest.iter().position(|&byte| byte == b'\n') {
                Some(found) => start + found + 1,
                None => edge,
            },
            None => edge,
        };
        // The index holds one entry per line, so a run with more lines than the index cap could not be
        // built at all and is refused before it answers.
        if count >= rt::LINES_MAX {
            too_many_lines();
        }
        let mut behind = stop;
        while behind > start && input[behind - 1] == b'\n' {
            behind -= 1;
        }
        let Some(slot) = lines.get_mut(count) else {
            too_many_lines();
        };
        let line = Line {
            start: start as u32,
            end: behind as u32,
            key: 0,
        };
        *slot = Line {
            key: first_key(input, &line, opt),
            ..line
        };
        count += 1;
        start = stop;
    }
    count
}

/// The word the index keeps for the first key of `line`: the bounds of its selection in the byte order,
/// the value of its leading number in the number order, or nothing for a run whose key is the whole line
/// in the byte order. The keys behind the first are read from the line at every compare.
fn first_key(input: &[u8], line: &Line, opt: &Options) -> u64 {
    let bytes = &input[line.start as usize..line.end as usize];
    match opt.cached {
        Cached::Nothing => 0,
        Cached::Range => {
            let range = keys::selection(bytes, opt.separator, &opt.keys[0]);
            keys::keep_range(range, line.start)
        }
        Cached::Number if opt.nkeys > 0 => {
            let range = keys::selection(bytes, opt.separator, &opt.keys[0]);
            let num = keys::number(&bytes[range.clone()]);
            keys::keep_number(&num, range.start as u32)
        }
        Cached::Number => keys::keep_number(&keys::number(bytes), 0),
    }
}

/// Read every input, in the order it was given, into the one buffer. It answers how many bytes of the
/// buffer the input filled and where each input left off.
fn read_inputs(opt: &Options, input: &mut &mut [u8]) -> Result<(usize, Bounds), ()> {
    let mut used = 0;
    let mut bounds = Bounds::new();
    let mut stdin = false;
    for at in 0..opt.nfiles.max(1) {
        let name = if opt.nfiles == 0 {
            &[] as &[u8]
        } else {
            opt.files[at]
        };
        if name.is_empty() {
            if stdin {
                continue;
            }
            stdin = true;
            used = read_one(0, input, used)?;
            bounds.keep(used);
            continue;
        }
        used = match sys::open(name) {
            Ok(fd) => {
                let answer = read_one(fd, input, used);
                sys::close(fd);
                match answer {
                    Ok(used) => used,
                    Err(()) => return Err(()),
                }
            }
            Err(errno) => {
                cannot_open(name, errno);
                return Err(());
            }
        };
        bounds.keep(used);
    }
    Ok((used, bounds))
}

/// The offset each input left off at. Every input is a run of whole lines by itself: a last line one
/// input left unterminated does not run on into the bytes of the next.
struct Bounds {
    behind: [usize; FILES_MAX],
    n: usize,
}

impl Bounds {
    fn new() -> Bounds {
        Bounds {
            behind: [0; FILES_MAX],
            n: 0,
        }
    }

    /// Keep the byte the input behind `used` stands at. There is one bound per input, and the inputs
    /// are as many as the file operands, which is what the table holds.
    fn keep(&mut self, used: usize) {
        if self.n < FILES_MAX {
            self.behind[self.n] = used;
            self.n += 1;
        }
    }

    /// The end of the line that stands at `start`: the offset the next input begins at, or the end of
    /// all the bytes when no input begins before it.
    fn edge(&self, start: usize, end: usize) -> usize {
        for at in 0..self.n {
            if self.behind[at] > start && self.behind[at] < end {
                return self.behind[at];
            }
        }
        end
    }
}

/// Fill the buffer from `fd` behind the bytes that came before it. A buffer that fills up names the
/// limit: the run has written no answer yet, so a refusal of it is still a whole answer.
fn read_one(fd: i32, input: &mut &mut [u8], mut used: usize) -> Result<usize, ()> {
    loop {
        let room = match input.get_mut(used..) {
            Some(room) => room,
            None => {
                too_much_input();
            }
        };
        if room.is_empty() {
            too_much_input();
        }
        match sys::read(fd, room) {
            Ok(0) => return Ok(used),
            Ok(got) => used += got,
            Err(errno) => {
                cannot_read(errno);
                return Err(());
            }
        }
    }
}

/// The words of a run that was given more input than the one buffer holds.
fn too_much_input() -> ! {
    limit(
        b"input is too large: the limit is ",
        rt::INPUT_MAX as u64,
        b"bytes",
    );
}

/// The words of a run that was given more lines than the one index holds.
fn too_many_lines() -> ! {
    limit(
        b"input has too many lines: the limit is ",
        rt::LINES_MAX as u64,
        b"lines",
    );
}

/// The words of a run that was given more of something than it can hold, naming the limit, and the
/// status it answers with.
fn limit(prefix: &[u8], value: u64, unit: &[u8]) -> ! {
    let mut text = [0u8; 128];
    let mut used = 0;
    for &byte in b"sort: " {
        text[used] = byte;
        used += 1;
    }
    for &byte in prefix {
        text[used] = byte;
        used += 1;
    }
    decimal(&mut text, &mut used, value);
    text[used] = b' ';
    used += 1;
    for &byte in unit {
        text[used] = byte;
        used += 1;
    }
    text[used] = b'\n';
    used += 1;
    sys::write(2, &text[..used]);
    sys::exit(2);
}

/// The digits of `value`, without leading zeros.
fn decimal(text: &mut [u8], used: &mut usize, value: u64) {
    let mut digits = [0u8; 20];
    let mut count = 0;
    let mut rest = value;
    loop {
        digits[count] = b'0' + (rest % 10) as u8;
        count += 1;
        rest /= 10;
        if rest == 0 {
            break;
        }
    }
    while count > 0 {
        count -= 1;
        text[*used] = digits[count];
        *used += 1;
    }
}

/// The words of a run that could not read from an opened file, which is the folder the reference
/// answers with `Is a directory (os error 21)` and no name: the name opened, so it is not named.
fn cannot_read(errno: i32) {
    let mut text = [0u8; 96];
    let mut used = 0;
    for &byte in b"sort: " {
        text[used] = byte;
        used += 1;
    }
    for &byte in message_of(errno) {
        text[used] = byte;
        used += 1;
    }
    if errno != 21 {
        text[used] = b' ';
        used += 1;
        text[used] = b'(';
        used += 1;
        for &byte in b"os error " {
            text[used] = byte;
            used += 1;
        }
        decimal(&mut text, &mut used, u64::try_from(errno).unwrap_or(0));
        text[used] = b')';
        used += 1;
    }
    text[used] = b'\n';
    used += 1;
    sys::write(2, &text[..used]);
}

/// The words of a run that could not open a file. The reference names the file and the kernel's reason.
fn cannot_open(name: &[u8], errno: i32) {
    let mut text = [0u8; sys::NAME + 64];
    let mut used = 0;
    for &byte in b"sort: cannot read: " {
        text[used] = byte;
        used += 1;
    }
    let n = name.len().min(sys::NAME);
    for &byte in &name[..n] {
        text[used] = byte;
        used += 1;
    }
    for &byte in b": " {
        text[used] = byte;
        used += 1;
    }
    for &byte in message_of(errno) {
        text[used] = byte;
        used += 1;
    }
    text[used] = b'\n';
    used += 1;
    sys::write(2, &text[..used]);
}

/// The kernel's own words for one of the numbers a run of `sort` can answer with.
fn message_of(errno: i32) -> &'static [u8] {
    match errno {
        2 => b"No such file or directory",
        13 => b"Permission denied",
        21 => b"Is a directory (os error 21)",
        20 => b"Not a directory",
        _ => b"Read error",
    }
}

/// The words of a run that was handed an option of the reference, by its letter.
fn refused_flag(letter: u8) {
    let name = [b's', b'o', b'r', b't', b':', b' ', b'-', letter];
    sys::write(2, &name);
    sys::write(2, b" is not supported here\n");
}

/// The words of a run that was handed an operand the reference reads as one of its own options, named
/// as it was handed over.
fn refused_operand(name: &[u8]) {
    let mut text = [0u8; sys::NAME + 32];
    let mut used = 0;
    for &byte in b"sort: " {
        text[used] = byte;
        used += 1;
    }
    let n = name.len().min(sys::NAME);
    for &byte in &name[..n] {
        text[used] = byte;
        used += 1;
    }
    for &byte in b" is not supported here\n" {
        text[used] = byte;
        used += 1;
    }
    sys::write(2, &text[..used]);
}

/// The words of a run that was handed an option of the reference, by its long name.
fn refused_long(name: &[u8]) {
    let mut text = [0u8; 136];
    let mut used = 0;
    for &byte in b"sort: --" {
        text[used] = byte;
        used += 1;
    }
    let n = name.len().min(120);
    for &byte in &name[..n] {
        text[used] = byte;
        used += 1;
    }
    for &byte in b" is not supported here\n" {
        text[used] = byte;
        used += 1;
    }
    sys::write(2, &text[..used]);
}

/// The words of a run that was handed an option with no value, which the reference answers with the
/// whole words of its argument reader and the status 1.
fn no_value(name: &[u8]) {
    let mut text = [0u8; 160];
    let mut used = 0;
    for &byte in b"error: a value is required for '--" {
        text[used] = byte;
        used += 1;
    }
    let n = name.len().min(64);
    for &byte in &name[..n] {
        text[used] = byte;
        used += 1;
    }
    for &byte in b"' but none was supplied\n\nFor more information, try '--help'.\n" {
        text[used] = byte;
        used += 1;
    }
    sys::write(2, &text[..used]);
}

/// The words of a run that could not read a `-k` definition: the reference names what went wrong and,
/// after a colon, the bytes it could not read. It names the whole definition for a field specification
/// it could not make sense of, and the rest of it for a count that is no count.
fn bad_key(definition: &[u8], bad: &keys::Bad) {
    let mut text = [0u8; sys::NAME + 96];
    let mut used = 0;
    for &byte in b"sort: " {
        text[used] = byte;
        used += 1;
    }
    for &byte in bad.name.as_bytes() {
        text[used] = byte;
        used += 1;
    }
    text[used] = b':';
    used += 1;
    text[used] = b' ';
    used += 1;
    if bad.count {
        for &byte in b"invalid count at start of " {
            text[used] = byte;
            used += 1;
        }
        quoted(&mut text, &mut used, bad.text);
    } else {
        for &byte in b"invalid field specification " {
            text[used] = byte;
            used += 1;
        }
        quoted(&mut text, &mut used, definition);
    }
    text[used] = b'\n';
    used += 1;
    sys::write(2, &text[..used]);
}

/// The words of a run that was handed a `-t` whose value is not one byte, which the reference answers
/// with the value and a line pointing at its own help.
fn bad_separator(value: &[u8]) {
    let mut text = [0u8; 192];
    let mut used = 0;
    for &byte in b"sort: separator must be exactly one character long: " {
        text[used] = byte;
        used += 1;
    }
    quoted(&mut text, &mut used, value);
    for &byte in b"\nTry 'sort --help' for more information.\n" {
        text[used] = byte;
        used += 1;
    }
    sys::write(2, &text[..used]);
}

/// `quoted` writes the bytes between two single quotes, which is how the reference hands back what it
/// could not read.
fn quoted(text: &mut [u8], used: &mut usize, bytes: &[u8]) {
    text[*used] = b'\'';
    *used += 1;
    let n = bytes.len().min(64);
    for &byte in &bytes[..n] {
        text[*used] = byte;
        *used += 1;
    }
    text[*used] = b'\'';
    *used += 1;
}
