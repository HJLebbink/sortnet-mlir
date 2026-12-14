//! A text as lines: splitting it, building a string from each line, inserting lines into
//! ordered ones, writing lines in an order that positions give, and checking the order of
//! the lines of an input. A line ends with one terminator byte, such as the newline.
//!
//! The work a step does per line, per part or per position of the text goes through
//! [`map_parts`] which, where a caller asks for more than one part, gives every part a
//! thread of its own. Work that overlaps its filling with its writing, as
//! [`write_ordered`] does, keeps its threads standing by one job queue instead.

use std::any::Any;
use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};
use std::io::{self, ErrorKind, Read, Write};
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Condvar, Mutex, PoisonError};
use std::thread;

use sortnet_mlir::Order;

use crate::joined;

/// The count of bytes a text must reach to be split on more threads.
const PARALLEL_FROM: usize = 1 << 18;

/// Every read of `first_out_of_order` asks for at least this many bytes. The
/// buffer of two such parts stays in the cache of the CPU.
const CHECK_READ: usize = 1 << 16;

/// The count of bytes one worker fills before it hands its piece of the result over.
const PIECE_BYTES: usize = 1 << 18;

/// The count of positions one worker reads the line lengths of at a time, to cut the
/// pieces behind them.
const SCAN_PART: usize = 1 << 13;

/// The count of scanned parts a worker may keep ahead of the piece being written.
const SCANS_AHEAD_PER_WORKER: usize = 2;

/// The count of bytes `write_on_one_thread` gathers before it hands them to the sink.
const WRITE_CHUNK: usize = 1 << 16;

/// Fewer positions than this are written on one thread, where starting the threads costs
/// more than it saves.
const WRITE_ON_THREADS_FROM: usize = PARALLEL_FROM / 32;

/// `map_parts` returns `piece` of every part of `parts`, in order. With one part, the
/// work happens on the calling thread. With more parts, every part gets a thread of its
/// own.
pub fn map_parts<Part, Output>(
    parts: &[Part],
    piece: impl Fn(&Part) -> Output + Sync,
) -> Vec<Output>
where
    Part: Sync,
    Output: Send,
{
    if let [one] = parts {
        return vec![piece(one)];
    }
    thread::scope(|scope| {
        let piece = &piece;
        let workers: Vec<_> = parts
            .iter()
            .map(|part| scope.spawn(move || piece(part)))
            .collect();
        workers
            .into_iter()
            .map(|worker| joined(worker.join()))
            .collect()
    })
}

/// `lines_of` returns the lines of `piece` without their terminators. Every line of `piece`
/// ends with `terminator`; bytes behind the last terminator are no line.
fn lines_of(piece: &[u8], terminator: u8) -> Vec<&[u8]> {
    let mut start = 0;
    memchr::memchr_iter(terminator, piece)
        .map(|end| {
            let line = &piece[start..end];
            start = end + 1;
            line
        })
        .collect()
}

/// `split` returns the lines of `text` without their terminators. Every line of
/// `text` ends with `terminator`; bytes after the last terminator are no line.
pub fn split(text: &[u8], terminator: u8, threads: usize) -> Vec<&[u8]> {
    // A text that is below the size that splits on threads comes back from `parts` in one
    // piece, which `map_parts` hands to this very thread, so the table of that piece is the
    // answer where it stands.
    if threads < 2 || text.len() < PARALLEL_FROM {
        return lines_of(text, terminator);
    }
    let parts = parts(text, terminator, threads);
    let pieces = map_parts(&parts, |&piece| lines_of(piece, terminator));
    let mut lines = Vec::with_capacity(pieces.iter().map(Vec::len).sum());
    for piece in pieces {
        lines.extend(piece);
    }
    lines
}

/// `parts` returns `text` in `threads` pieces, each of which ends behind a
/// `terminator`, so that every piece holds whole lines of `text` and nothing else. A
/// text below the size that splits on threads comes back in one piece, and so does a
/// text whose remaining bytes hold no terminator to end a piece at.
pub fn parts(text: &[u8], terminator: u8, threads: usize) -> Vec<&[u8]> {
    let threads = if text.len() < PARALLEL_FROM {
        1
    } else {
        threads.max(1)
    };
    // Each part ends behind a terminator.
    let mut parts = Vec::with_capacity(threads);
    let mut rest = text;
    for left in (2..=threads).rev() {
        let wanted = rest.len() / left;
        let Some(found) = memchr::memchr(terminator, &rest[wanted..]) else {
            break;
        };
        let (part, tail) = rest.split_at(wanted + found + 1);
        parts.push(part);
        rest = tail;
    }
    parts.push(rest);
    parts
}

/// `first_line` returns the first line of `piece`, whose lines end with `terminator`,
/// or None when `piece` holds no line. A piece with no terminator in it is one line.
pub fn first_line(piece: &[u8], terminator: u8) -> Option<&[u8]> {
    if piece.is_empty() {
        return None;
    }
    Some(&piece[..memchr::memchr(terminator, piece).unwrap_or(piece.len())])
}

/// `end_line` returns the last line of `piece`, whose lines end with `terminator`, or
/// None when `piece` holds no byte. The bytes behind the last terminator are a line of
/// their own, whether they end with one or not.
pub fn end_line(piece: &[u8], terminator: u8) -> Option<&[u8]> {
    if piece.is_empty() {
        return None;
    }
    let body = if piece[piece.len() - 1] == terminator {
        &piece[..piece.len() - 1]
    } else {
        piece
    };
    let start = memchr::memrchr(terminator, body).map_or(0, |found| found + 1);
    Some(&body[start..])
}

/// `write_ordered` writes the lines of `lines` at `positions`, in that order, each ended
/// by `terminator`, through `sink`. The pieces of the result are filled on `threads`
/// threads while the calling thread writes them out in position order, so the result
/// never stands whole in memory and no thread carries the copying alone.
///
/// # Errors
///
/// A failed write of `sink`.
///
/// # Panics
///
/// A panic a worker meets comes back on the calling thread, as [`map_parts`] gives it.
pub fn write_ordered(
    sink: &mut dyn Write,
    lines: &[&[u8]],
    positions: &[u64],
    terminator: u8,
    threads: usize,
) -> io::Result<()> {
    if threads < 2 || positions.len() < WRITE_ON_THREADS_FROM {
        return write_on_one_thread(sink, lines, positions, terminator);
    }
    write_on_threads(sink, lines, positions, terminator, threads)
}

/// `write_on_one_thread` writes the lines at `positions` through `sink` in runs of a
/// chunk.
fn write_on_one_thread(
    sink: &mut dyn Write,
    lines: &[&[u8]],
    positions: &[u64],
    terminator: u8,
) -> io::Result<()> {
    // A line and its terminator go into the chunk together. A write of its own for the
    // terminator of every line is work of its own over a million lines.
    let mut chunk: Vec<u8> = Vec::with_capacity(WRITE_CHUNK);
    for &position in positions {
        let line = lines[position as usize];
        if chunk.len() + line.len() + 1 > chunk.capacity() {
            sink.write_all(&chunk)?;
            chunk.clear();
        }
        chunk.extend_from_slice(line);
        chunk.push(terminator);
    }
    sink.write_all(&chunk).map(drop)
}

/// What a worker is asked to do next.
enum Job {
    /// Return the length of every line of the positions of the part that starts at
    /// [`SCAN_PART`] times `block`, which the worker cuts itself so that the answer and
    /// the asking carry the same number of the part.
    Scan { block: usize },
    /// Copy the lines of the positions in `range`, each ended by the terminator, into
    /// one piece of `capacity` bytes.
    Fill {
        range: Range<usize>,
        capacity: usize,
    },
}

/// What a worker hands back, tagged so that the writing keeps the pieces in order.
enum Answer {
    /// The lengths of the lines of a scanned part, tagged with the number of the part.
    Scanned(usize, Vec<u32>),
    /// One filled piece of the result, tagged with where its positions start.
    Filled(usize, Vec<u8>),
    /// The panic of a worker, which the calling thread gives back.
    Poisoned(Box<dyn Any + Send>),
}

/// The jobs waiting for a worker, and the sign that no further job will come.
struct Queue {
    jobs: VecDeque<Job>,
    ended: bool,
}

/// `write_on_threads` fills the pieces on `threads` workers while the calling thread
/// writes them, in order, to `sink`.
fn write_on_threads(
    sink: &mut dyn Write,
    lines: &[&[u8]],
    positions: &[u64],
    terminator: u8,
    threads: usize,
) -> io::Result<()> {
    let workers = threads.min(positions.len());
    let queue = Mutex::new(Queue {
        jobs: VecDeque::new(),
        ended: false,
    });
    let waking = Condvar::new();
    let (tx, rx) = mpsc::channel();
    thread::scope(|scope| {
        for _ in 0..workers {
            let (queue, waking, tx) = (&queue, &waking, tx.clone());
            scope.spawn(move || work(queue, waking, tx, lines, positions, terminator));
        }
        drop(tx);
        write_as_it_comes(sink, positions, &queue, &waking, &rx, workers)
    })
}

/// `work` takes jobs until the queue ends, and answers every job with its lengths or its
/// piece. A panic inside a job becomes an answer too, so that no job goes unanswered and
/// no writer waits for a worker that is gone.
fn work(
    queue: &Mutex<Queue>,
    waking: &Condvar,
    tx: Sender<Answer>,
    lines: &[&[u8]],
    positions: &[u64],
    terminator: u8,
) {
    while let Some(job) = next_job(queue, waking) {
        let answer = catch_unwind(AssertUnwindSafe(|| match job {
            Job::Scan { block } => {
                let start = block * SCAN_PART;
                let end = (start + SCAN_PART).min(positions.len());
                Answer::Scanned(
                    block,
                    positions[start..end]
                        .iter()
                        .map(|&line| u32::try_from(lines[line as usize].len()).unwrap_or(u32::MAX))
                        .collect(),
                )
            }
            Job::Fill { range, capacity } => Answer::Filled(
                range.start,
                piece(&positions[range], lines, terminator, capacity),
            ),
        }));
        let answer = answer.unwrap_or_else(Answer::Poisoned);
        if tx.send(answer).is_err() {
            return;
        }
    }
}

/// `next_job` waits for the job at the front of the queue, and returns None once the
/// writing has ended the queue.
fn next_job(queue: &Mutex<Queue>, waking: &Condvar) -> Option<Job> {
    let mut waiting = queue.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        if let Some(job) = waiting.jobs.pop_front() {
            return Some(job);
        }
        if waiting.ended {
            return None;
        }
        waiting = waking.wait(waiting).unwrap_or_else(PoisonError::into_inner);
    }
}

/// `piece` returns the lines of `positions`, each ended by `terminator`, in one buffer
/// that holds `capacity` bytes before it grows.
fn piece(positions: &[u64], lines: &[&[u8]], terminator: u8, capacity: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(capacity);
    for &position in positions {
        bytes.extend_from_slice(lines[position as usize]);
        bytes.push(terminator);
    }
    bytes
}

/// `write_as_it_comes` hands the workers the scanning and the filling of each part of
/// `positions` as far ahead as the scanned lengths reach, and writes every piece to
/// `sink` in the order of the positions, as its worker answers.
fn write_as_it_comes(
    sink: &mut dyn Write,
    positions: &[u64],
    queue: &Mutex<Queue>,
    waking: &Condvar,
    rx: &Receiver<Answer>,
    workers: usize,
) -> io::Result<()> {
    let last_block = positions.len().div_ceil(SCAN_PART);
    let ahead = scans_ahead(workers);
    let mut scanned: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    let mut pieces: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    let mut awaiting: VecDeque<usize> = VecDeque::new();
    let mut next_scan = 0;
    let mut walked = 0;
    let mut piece_start = 0;
    let mut piece_bytes = 0;
    loop {
        while walked < positions.len() {
            let block = walked / SCAN_PART;
            let Some(lengths) = scanned.get(&block) else {
                break;
            };
            // The lengths of a block are spent as the walk passes them, and the answer
            // of the scan goes with the last of them, so only the blocks ahead of the
            // walk and the pieces not yet written hold room.
            while walked < positions.len() && walked / SCAN_PART == block {
                piece_bytes += lengths[walked - block * SCAN_PART] as usize + 1;
                walked += 1;
                if piece_bytes >= PIECE_BYTES {
                    hand_off(queue, waking, piece_start, walked, piece_bytes);
                    awaiting.push_back(piece_start);
                    piece_start = walked;
                    piece_bytes = 0;
                }
            }
            scanned.remove(&block);
        }
        if walked == positions.len() && piece_bytes > 0 {
            hand_off(queue, waking, piece_start, walked, piece_bytes);
            awaiting.push_back(piece_start);
            piece_bytes = 0;
        }
        // The loop hands the next scans out behind the walk, and counts the parts ahead
        // from where the walk stands then. A walk that spends every scanned part and cuts
        // no piece leaves no job with a worker, so the next scans go out before the
        // writing waits for an answer.
        while next_scan < last_block && next_scan - walked / SCAN_PART < ahead {
            hand(queue, waking, Job::Scan { block: next_scan });
            next_scan += 1;
        }
        while let Some(&start) = awaiting.front() {
            let Some(filled) = pieces.remove(&start) else {
                break;
            };
            if let Err(error) = sink.write_all(&filled) {
                stop_jobs(queue, waking);
                return Err(error);
            }
            awaiting.pop_front();
        }
        if walked == positions.len() && awaiting.is_empty() && pieces.is_empty() {
            stop_jobs(queue, waking);
            return Ok(());
        }
        match rx
            .recv()
            .expect("a worker answers while the writing waits for one")
        {
            Answer::Scanned(block, lengths) => {
                scanned.insert(block, lengths);
            }
            Answer::Filled(start, filled) => {
                pieces.insert(start, filled);
            }
            Answer::Poisoned(panic) => {
                stop_jobs(queue, waking);
                resume_unwind(panic);
            }
        }
    }
}

/// `scans_ahead` returns the count of scanned parts that `workers` workers may keep ahead
/// of the walk that cuts the pieces.
fn scans_ahead(workers: usize) -> usize {
    (SCANS_AHEAD_PER_WORKER * workers).max(4)
}

/// `hand_off` puts the filling of the positions between `start` and `end` before the
/// workers. The bytes were counted while the bounds were cut, and a piece that holds a
/// line longer than any guess still takes its bytes: the capacity only says how much
/// room to ask for at the first.
fn hand_off(queue: &Mutex<Queue>, waking: &Condvar, start: usize, end: usize, bytes: usize) {
    hand(
        queue,
        waking,
        Job::Fill {
            range: start..end,
            capacity: bytes.min(PIECE_BYTES.saturating_mul(2)),
        },
    );
}

/// `hand` puts a job before the workers and wakes one of them.
fn hand(queue: &Mutex<Queue>, waking: &Condvar, job: Job) {
    queue
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .jobs
        .push_back(job);
    waking.notify_one();
}

/// `stop_jobs` empties the queue and signs it, so that every worker leaves after the job
/// it holds.
fn stop_jobs(queue: &Mutex<Queue>, waking: &Condvar) {
    let mut waiting = queue.lock().unwrap_or_else(PoisonError::into_inner);
    waiting.jobs.clear();
    waiting.ended = true;
    waking.notify_all();
}

/// Strings built from lines, such as the keys a sort compares in place of the
/// lines. They stand in one buffer for each thread that built them.
pub struct Built {
    /// The bytes of each buffer, and where each of its strings ends.
    parts: Vec<(Vec<u8>, Vec<usize>)>,
}

impl Built {
    /// `strings` returns the strings, in the order of the lines they come from. The ends of
    /// a buffer are dropped as soon as its strings stand in the table, so the table of
    /// strings and the table of ends are never both at their full size.
    pub fn strings(&mut self) -> Vec<&[u8]> {
        let count = self.parts.iter().map(|(_, ends)| ends.len()).sum();
        let mut strings = Vec::with_capacity(count);
        for (bytes, ends) in &mut self.parts {
            let mut start = 0;
            for end in std::mem::take(ends) {
                strings.push(&bytes[start..end]);
                start = end;
            }
        }
        strings
    }
}

/// `build` makes one string from each line: `append` writes it behind the strings
/// before it. It uses at most `threads` threads.
pub fn build(
    lines: &[&[u8]],
    threads: usize,
    append: impl Fn(&[u8], &mut Vec<u8>) + Sync,
) -> Built {
    let piece = |lines: &[&[u8]]| {
        // The room of a key that holds the line and a little more.
        let room = lines.iter().map(|line| line.len() + 16).sum();
        let mut bytes = Vec::with_capacity(room);
        let ends = lines
            .iter()
            .map(|line| {
                append(line, &mut bytes);
                bytes.len()
            })
            .collect();
        (bytes, ends)
    };
    let threads = if lines.len() < PARALLEL_FROM / 32 {
        1
    } else {
        threads.max(1)
    };
    let part = lines.len().div_ceil(threads).max(1);
    let parts: Vec<&[&[u8]]> = lines.chunks(part).collect();
    Built {
        parts: map_parts(&parts, |&chunk| piece(chunk)),
    }
}

/// `adjacent_disorder` returns the place in `piece` of the first line that does not follow
/// the line before it, where `out_of_order` answers for the line before and the line behind
/// it, or None when every line of `piece` follows the line before it. The first line of
/// `piece` has no line before it within `piece`, and the bytes behind the last terminator
/// are no line, as in a split. The calls stop at the line out of order.
pub fn adjacent_disorder(
    piece: &[u8],
    terminator: u8,
    mut out_of_order: impl FnMut(&[u8], &[u8]) -> bool,
) -> Option<usize> {
    let mut start = 0;
    let mut before: Option<&[u8]> = None;
    for end in memchr::memchr_iter(terminator, piece) {
        let line = &piece[start..end];
        if before.is_some_and(|before| out_of_order(before, line)) {
            return Some(start);
        }
        before = Some(line);
        start = end + 1;
    }
    None
}

/// A line that does not follow the line before it.
#[derive(Debug, PartialEq, Eq)]
pub struct Disorder {
    /// The number of the line, where the first line has the number 1.
    pub number: u64,
    /// The count of bytes of the input before the line.
    pub offset: u64,
    /// The line, without its terminator.
    pub line: Vec<u8>,
}

/// `first_out_of_order` reads lines from `reader` and returns the first line that
/// does not follow the line before it in `order`. With `unique`, a line equal to
/// the line before it is out of order too. It reads as [`first_disorder`] does.
///
/// # Errors
///
/// A failed read of `reader`.
pub fn first_out_of_order(
    reader: impl Read,
    terminator: u8,
    order: Order,
    unique: bool,
) -> io::Result<Option<Disorder>> {
    let wrong = match order {
        Order::Ascending => Ordering::Greater,
        Order::Descending => Ordering::Less,
    };
    first_disorder(reader, terminator, |before, line| {
        let found = before.cmp(line);
        found == wrong || (unique && found == Ordering::Equal)
    })
}

/// `first_disorder` reads lines from `reader` and returns the first line for which
/// `out_of_order(before, line)` holds, where `before` is the line before it. The
/// calls go through the lines in turn, so the `line` of one call is the `before`
/// of the next. Bytes after the last terminator are a line.
///
/// The reading stops at the line out of order. The memory in use grows with the
/// longest line and not with the input.
///
/// # Errors
///
/// A failed read of `reader`.
pub fn first_disorder(
    mut reader: impl Read,
    terminator: u8,
    mut out_of_order: impl FnMut(&[u8], &[u8]) -> bool,
) -> io::Result<Option<Disorder>> {
    let mut buffer = vec![0; 2 * CHECK_READ];
    // The first `filled` bytes of the buffer are read. `before` is the last whole
    // line, and the line that is not read to its end starts at `start`.
    let mut filled = 0;
    let mut before: Option<Range<usize>> = None;
    let mut start = 0;
    let mut number = 0;
    // The count of bytes of the input before the first byte of the buffer.
    let mut dropped = 0;
    loop {
        if buffer.len() - filled < CHECK_READ {
            // Only the line before and the bytes behind it are still needed.
            let keep = before.as_ref().map_or(start, |line| line.start);
            buffer.copy_within(keep..filled, 0);
            dropped += keep as u64;
            filled -= keep;
            start -= keep;
            before = before.map(|line| line.start - keep..line.end - keep);
            if buffer.len() - filled < CHECK_READ {
                buffer.resize(2 * buffer.len(), 0);
            }
        }
        let count = match reader.read(&mut buffer[filled..]) {
            Ok(count) => count,
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        // At the end of the input, an open line ends like any other line.
        let open_end = (count == 0 && start < filled).then_some(filled);
        let ends = memchr::memchr_iter(terminator, &buffer[filled..filled + count])
            .map(|found| filled + found)
            .chain(open_end);
        for end in ends {
            number += 1;
            let line = &buffer[start..end];
            if let Some(before) = before
                && out_of_order(&buffer[before], line)
            {
                return Ok(Some(Disorder {
                    number,
                    offset: dropped + start as u64,
                    line: line.to_vec(),
                }));
            }
            before = Some(start..end);
            start = end + 1;
        }
        if count == 0 {
            return Ok(None);
        }
        filled += count;
    }
}

/// `inserted` returns `ordered`, a text of lines in `order`, with each line of
/// `others` at its place. The lines of `others` are in `order` too, and have no
/// terminator. With `unique`, a line of `others` that the result holds already is
/// left out.
pub fn inserted(
    ordered: &[u8],
    others: &[&[u8]],
    terminator: u8,
    order: Order,
    unique: bool,
) -> Vec<u8> {
    let length = others.iter().map(|line| line.len() + 1).sum::<usize>();
    let mut text = Vec::with_capacity(ordered.len() + length);
    let mut taken = 0;
    for &other in others {
        let end = taken + place(&ordered[taken..], &other, terminator, as_order(order));
        text.extend_from_slice(&ordered[taken..end]);
        taken = end;
        // Equal lines stand together, so only the last line can equal this one.
        if unique && end_line(&text, terminator) == Some(other) {
            continue;
        }
        text.extend_from_slice(other);
        text.push(terminator);
    }
    text.extend_from_slice(&ordered[taken..]);
    text
}

/// `write_inserted` writes `ordered`, a text of lines in the order that `compare` gives
/// two of them, through `sink`, with each item of `others` at its place. Every item is a
/// line to write and the answer `compare` asks its question of. The lines of `others`
/// follow that order too and carry no terminator, and `compare` answers for a line of
/// `ordered` and an item of `others` as it answers for two lines. With `unique`, an item
/// whose line `compare` calls equal to the line written before it is left out. The text
/// of `ordered` is never held whole in memory on the way.
pub fn write_inserted<Other>(
    sink: &mut dyn Write,
    ordered: &[u8],
    others: &[(&[u8], Other)],
    terminator: u8,
    unique: bool,
    mut compare: impl FnMut(&[u8], &Other) -> Ordering,
) -> io::Result<()> {
    // The head slice, the line and the terminator of an inserted line share one buffer, so
    // a line costs no write of its own at the sink.
    let mut sink = io::BufWriter::with_capacity(WRITE_CHUNK, sink);
    let mut taken = 0;
    let mut last: Option<&[u8]> = None;
    for (body, answer) in others {
        let end = taken + place(&ordered[taken..], answer, terminator, &mut compare);
        if end > taken {
            // Every line of the piece carries its own terminator.
            sink.write_all(&ordered[taken..end])?;
            last = end_line(&ordered[..end], terminator);
        }
        taken = end;
        // Equal lines stand together, so only the last line can equal this one.
        if unique && last.is_some_and(|before| compare(before, answer) == Ordering::Equal) {
            continue;
        }
        sink.write_all(body)?;
        sink.write_all(&[terminator])?;
        last = Some(*body);
    }
    sink.write_all(&ordered[taken..])?;
    sink.flush()
}

/// `as_order` returns the answer of `order` for a line of an ordered text and a line that
/// is not in it yet.
fn as_order(order: Order) -> impl FnMut(&[u8], &&[u8]) -> Ordering {
    move |line, &other| match order {
        Order::Ascending => line.cmp(other),
        Order::Descending => other.cmp(line),
    }
}

/// `place` returns the count of bytes of the lines of `ordered` that do not come after
/// `other`. `compare` gives the order of a line of `ordered` and `other`, and the lines
/// of `ordered` follow that order. It reads only the lines a binary search visits.
fn place<Other>(
    ordered: &[u8],
    other: &Other,
    terminator: u8,
    mut compare: impl FnMut(&[u8], &Other) -> Ordering,
) -> usize {
    // Both bounds are starts of lines.
    let (mut low, mut high) = (0, ordered.len());
    while low < high {
        let middle = low + (high - low) / 2;
        let start =
            memchr::memrchr(terminator, &ordered[low..middle]).map_or(low, |found| low + found + 1);
        let end = memchr::memchr(terminator, &ordered[start..])
            .map_or(ordered.len(), |found| start + found);
        if compare(&ordered[start..end], other) == Ordering::Greater {
            high = start;
        } else {
            low = (end + 1).min(ordered.len());
        }
    }
    low
}

#[cfg(test)]
mod tests {
    use super::*;
    use sortnet_testkit::Rng;
    use sortnet_testkit::timing::SEED;
    use std::sync::MutexGuard;
    use std::time::Duration;

    /// The number of the line that stands far longer than the rest of the drawn text.
    const LONG_LINE: usize = 20_000;

    /// The number of the second line that stands far longer than the rest.
    const LONG_LINE_AGAIN: usize = 39_001;

    /// `uneven_lines` returns `count` lines of very uneven length: empty lines, short
    /// lines, and two lines longer than a whole piece.
    fn uneven_lines(count: usize) -> Vec<Vec<u8>> {
        (0..count)
            .map(|number| match number {
                LONG_LINE => vec![b'x'; 300_000],
                LONG_LINE_AGAIN => vec![b'y'; 300_001],
                _ if number % 97 == 1 => Vec::new(),
                _ => (0..number % 40 + 1)
                    .map(|at| b'a' + ((number + at) % 26) as u8)
                    .collect(),
            })
            .collect()
    }

    /// `shuffled` returns the positions of `count` lines in an order the generator
    /// `rng` draws.
    fn shuffled(count: usize, rng: &mut Rng) -> Vec<u64> {
        let mut positions: Vec<u64> = (0..count as u64).collect();
        for last in (1..count).rev() {
            positions.swap(last, (rng.next_u64() % (last + 1) as u64) as usize);
        }
        positions
    }

    #[test]
    fn the_lines_of_a_text_are_the_same_on_any_count_of_threads() {
        let text: Vec<u8> = (0..100_000u32)
            .flat_map(|number| format!("{}\n", "x".repeat(number as usize % 17)).into_bytes())
            .collect();
        let one = split(&text, b'\n', 1);
        assert_eq!(one.len(), 100_000);
        for threads in [2, 3, 16] {
            assert_eq!(split(&text, b'\n', threads), one, "{threads} threads");
        }
        // The lines cover the text: each of them, ended by the terminator, is the text.
        let back: Vec<u8> = one
            .iter()
            .flat_map(|line| [line, &b"\n"[..]].concat())
            .collect();
        assert_eq!(back, text);
    }

    #[test]
    fn the_ordered_writer_gives_the_chunked_bytes_on_any_count_of_threads() {
        let mut rng = Rng::new(SEED);
        let body = uneven_lines(40_000);
        let lines: Vec<&[u8]> = body.iter().map(Vec::as_slice).collect();
        let orders: [Vec<u64>; 2] = [
            (0..body.len() as u64).collect(),
            shuffled(body.len(), &mut rng),
        ];
        for order in &orders {
            let expected: Vec<u8> = order
                .iter()
                .flat_map(|&at| [body[at as usize].as_slice(), b"\n"].concat())
                .collect();
            for threads in [1, 2, 3, 8] {
                let mut found = Vec::new();
                write_ordered(&mut found, &lines, order, b'\n', threads).unwrap();
                assert_eq!(found, expected, "{threads} threads, seed {SEED:#x}");
            }
        }
        let mut empty = Vec::new();
        write_ordered(&mut empty, &lines, &[], b'\n', 8).unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn the_ordered_writer_hands_over_pieces_of_bounded_size() {
        // Every write is one chunk of the serial run or one piece of a worker: neither
        // runs ahead of its bound, so the result never stands whole in memory.
        let body = uneven_lines(40_000);
        let lines: Vec<&[u8]> = body.iter().map(Vec::as_slice).collect();
        let positions: Vec<u64> = (0..body.len() as u64).collect();
        let longest = body.iter().map(Vec::len).max().unwrap();
        let mut sink = Writes {
            bytes: Vec::new(),
            sizes: Vec::new(),
        };
        write_ordered(&mut sink, &lines, &positions, b'\n', 8).unwrap();
        let bound = PIECE_BYTES.max(WRITE_CHUNK) + longest + 1;
        assert!(
            sink.sizes.iter().all(|&size| size <= bound),
            "a write of {} over the bound of {bound}",
            sink.sizes.iter().copied().max().unwrap()
        );
        assert!(sink.sizes.len() > 1);
        assert_eq!(sink.bytes.len(), expected_len(&body, &positions));
    }

    #[test]
    fn a_refused_write_reaches_the_caller_of_the_ordered_writer() {
        let body = uneven_lines(40_000);
        let lines: Vec<&[u8]> = body.iter().map(Vec::as_slice).collect();
        let positions: Vec<u64> = (0..body.len() as u64).collect();
        for threads in [1, 8] {
            let mut sink = FailsAfter { left: 100_000 };
            let error = write_ordered(&mut sink, &lines, &positions, b'\n', threads)
                .expect_err("a sink that refuses an end to the run");
            assert_eq!(error.kind(), io::ErrorKind::Other, "{threads} threads");
            assert_eq!(error.to_string(), "the sink is full", "{threads} threads");
        }
    }

    /// The longest wait of `wait_for_jobs`. The writing hands a job over at once, so only
    /// a writing that asks for no job makes a test wait the whole time.
    const JOBS_WITHIN: Duration = Duration::from_secs(20);

    /// `wait_for_jobs` returns the queue once `count` jobs stand on the queue, or as the
    /// queue stands when [`JOBS_WITHIN`] has passed.
    fn wait_for_jobs<'queue>(
        queue: &'queue Mutex<Queue>,
        waking: &Condvar,
        count: usize,
    ) -> MutexGuard<'queue, Queue> {
        let waiting = queue.lock().unwrap_or_else(PoisonError::into_inner);
        waking
            .wait_timeout_while(waiting, JOBS_WITHIN, |queue| queue.jobs.len() < count)
            .unwrap_or_else(PoisonError::into_inner)
            .0
    }

    #[test]
    fn the_writing_asks_for_the_next_scans_after_a_walk_that_spends_every_scanned_part() {
        // The writing never waits for an answer while no worker holds a job. The test
        // plays the workers and answers the first scan last, so one walk spends every
        // scanned part, and lines of one byte fill no piece on the way. The next scans
        // must stand on the queue before the writing waits again.
        let workers = 2;
        let ahead = scans_ahead(workers);
        assert!(
            ahead * SCAN_PART * 2 < PIECE_BYTES,
            "the lines of the first scans must stay below one piece"
        );
        let count = (ahead + 2) * SCAN_PART;
        let lines: Vec<&[u8]> = vec![&b"a"[..]; count];
        let positions: Vec<u64> = (0..count as u64).collect();
        let queue = Mutex::new(Queue {
            jobs: VecDeque::new(),
            ended: false,
        });
        let waking = Condvar::new();
        let (tx, rx) = mpsc::channel();
        let mut written = Vec::new();
        let (first, asked_again, result) = thread::scope(|scope| {
            let (queue, waking, positions, sink) = (&queue, &waking, &positions[..], &mut written);
            let writing = scope
                .spawn(move || write_as_it_comes(sink, positions, queue, waking, &rx, workers));
            // The test answers the first scans by hand, so the jobs leave the queue.
            let first = wait_for_jobs(queue, waking, ahead).jobs.drain(..).count();
            for block in (1..ahead).chain([0]) {
                tx.send(Answer::Scanned(block, vec![1; SCAN_PART])).ok();
            }
            let asked_again = !wait_for_jobs(queue, waking, 1).jobs.is_empty();
            if asked_again {
                work(queue, waking, tx, &lines, positions, b'\n');
            } else {
                // A writing that waits for an answer no worker owes ends on the closed
                // channel, and the scope can join the thread of the writing.
                drop(tx);
            }
            (first, asked_again, writing.join())
        });
        assert_eq!(first, ahead, "the writing asks for the first scans at once");
        assert!(
            asked_again,
            "the writing waited for an answer while no worker held a job"
        );
        result
            .expect("the writing ends without a panic")
            .expect("the sink takes every write");
        assert_eq!(written, b"a\n".repeat(count));
    }

    /// `expected_len` returns the count of bytes the lines at `positions`, each ended
    /// by a newline, hold.
    fn expected_len(body: &[Vec<u8>], positions: &[u64]) -> usize {
        positions
            .iter()
            .map(|&at| body[at as usize].len() + 1)
            .sum::<usize>()
    }

    /// A sink that keeps the bytes and the size of every write of its own.
    struct Writes {
        bytes: Vec<u8>,
        sizes: Vec<usize>,
    }

    impl Write for Writes {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.bytes.extend_from_slice(bytes);
            self.sizes.push(bytes.len());
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// A sink that refuses every write once `left` bytes went through.
    struct FailsAfter {
        left: usize,
    }

    impl Write for FailsAfter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.left == 0 {
                return Err(io::Error::other("the sink is full"));
            }
            let take = self.left.min(bytes.len());
            self.left -= take;
            Ok(take)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn the_strings_built_from_lines_keep_the_order_of_the_lines() {
        let text: Vec<u8> = (0..50_000u32)
            .flat_map(|number| format!("{number}\n").into_bytes())
            .collect();
        let lines = split(&text, b'\n', 1);
        for threads in [1, 2, 7] {
            let mut built = build(&lines, threads, |line, out| {
                out.extend_from_slice(line);
                out.extend_from_slice(line);
            });
            let strings = built.strings();
            assert_eq!(strings.len(), lines.len(), "{threads} threads");
            for (string, line) in strings.iter().zip(&lines) {
                assert_eq!(*string, [*line, *line].concat(), "{threads} threads");
            }
        }
        assert!(build(&[], 4, |_, _| {}).strings().is_empty());
    }

    #[test]
    fn a_text_without_lines_has_none() {
        assert!(split(b"", b'\n', 4).is_empty());
        assert_eq!(split(b"\n\n", b'\n', 4), [b"", b""]);
    }

    /// A reader that gives at most `most` bytes in one read.
    struct Pieces<'a> {
        text: &'a [u8],
        most: usize,
    }

    impl Read for Pieces<'_> {
        fn read(&mut self, into: &mut [u8]) -> io::Result<usize> {
            let most = self.most.min(into.len());
            self.text.read(&mut into[..most])
        }
    }

    #[test]
    fn disorder_is_the_first_line_that_does_not_follow() {
        let check = |text: &[u8], order, unique| {
            first_out_of_order(text, b'\n', order, unique)
                .unwrap()
                .map(|found| (found.number, found.line))
        };
        let text = b"a\nb\nb\na\n";
        let line = |number, line: &str| Some((number, line.into()));
        assert_eq!(check(text, Order::Ascending, false), line(4, "a"));
        assert_eq!(check(text, Order::Ascending, true), line(3, "b"));
        assert_eq!(check(text, Order::Descending, false), line(2, "b"));
        assert_eq!(check(b"b\na", Order::Ascending, false), line(2, "a"));
        assert_eq!(check(b"a\n", Order::Ascending, true), None);
        assert_eq!(check(b"", Order::Ascending, true), None);
        assert_eq!(check(b"\n\n", Order::Ascending, true), line(2, ""));
    }

    #[test]
    fn inserting_lines_gives_the_text_of_a_sort() {
        let ordered: [&[u8]; 6] = [b"", b"b", b"b", b"bb", b"d", b"dd"];
        let others: [&[u8]; 7] = [b"", b"a", b"b", b"c", b"c", b"dd", b"e"];
        let text = |lines: &[&[u8]]| -> Vec<u8> {
            lines
                .iter()
                .flat_map(|line| [line, &b"\n"[..]].concat())
                .collect()
        };
        for order in [Order::Ascending, Order::Descending] {
            for unique in [false, true] {
                for taken in 0..=ordered.len() {
                    let mut start = ordered[..taken].to_vec();
                    let mut rest = others.to_vec();
                    let mut expected = [&ordered[..taken], &others[..]].concat();
                    start.sort_unstable();
                    rest.sort_unstable();
                    expected.sort_unstable();
                    if unique {
                        start.dedup();
                        expected.dedup();
                    }
                    if order == Order::Descending {
                        start.reverse();
                        rest.reverse();
                        expected.reverse();
                    }
                    assert_eq!(
                        inserted(&text(&start), &rest, b'\n', order, unique),
                        text(&expected),
                        "{taken} lines, unique {unique}, {order:?}"
                    );
                }
            }
        }
    }

    /// The text of `lines`, every line ended by the terminator.
    fn text_of(lines: &[&[u8]]) -> Vec<u8> {
        let mut text = Vec::new();
        for line in lines {
            text.extend_from_slice(line);
            text.push(b'\n');
        }
        text
    }

    /// What `write_inserted` writes is the text that `inserted` returns for the same ordered
    /// text, the same items, the same order and the same `unique`: the streamed form of an
    /// insert and the form that builds a table are one and the same merge.
    #[test]
    fn write_inserted_writes_the_text_that_inserted_returns() {
        let ordered: [&[u8]; 6] = [b"", b"b", b"b", b"bb", b"d", b"dd"];
        let rest: [&[u8]; 7] = [b"", b"a", b"b", b"c", b"c", b"dd", b"e"];
        for order in [Order::Ascending, Order::Descending] {
            for unique in [false, true] {
                for taken in 0..=ordered.len() {
                    let start = text_of(&ordered[..taken]);
                    // Every item carries the line itself as the answer the search reads.
                    let items: Vec<(&[u8], &[u8])> =
                        rest.iter().map(|&line| (line, line)).collect();
                    let expected = inserted(&start, &rest, b'\n', order, unique);
                    let mut written = Vec::new();
                    write_inserted(
                        &mut written,
                        &start,
                        &items,
                        b'\n',
                        unique,
                        |line, other| {
                            let other = *other;
                            match order {
                                Order::Ascending => line.cmp(other),
                                Order::Descending => other.cmp(line),
                            }
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        written, expected,
                        "{taken} ordered lines, unique {unique}, {order:?}"
                    );
                }
            }
        }
    }

    /// An inserted line, its terminator and the head slice before it share the buffer of the
    /// writer, so the lines of an insert reach the sink in as few writes as that buffer
    /// takes, and not in two writes per line.
    #[test]
    fn inserted_lines_reach_the_sink_in_writes_of_the_buffer_and_not_in_pieces_of_their_own() {
        let body = uneven_lines(20_000);
        let mut lines: Vec<&[u8]> = body.iter().map(Vec::as_slice).collect();
        lines.sort_unstable();
        let items: Vec<(&[u8], &[u8])> = lines.iter().map(|&line| (line, line)).collect();
        let mut sink = Writes {
            bytes: Vec::new(),
            sizes: Vec::new(),
        };
        write_inserted(&mut sink, b"", &items, b'\n', false, |line, &other| {
            line.cmp(other)
        })
        .unwrap();
        let expected: Vec<u8> = lines
            .iter()
            .flat_map(|line| [line, &b"\n"[..]].concat())
            .collect();
        assert_eq!(sink.bytes, expected);
        assert_eq!(sink.sizes.iter().sum::<usize>(), expected.len());
        assert!(
            sink.sizes.len() <= expected.len() / WRITE_CHUNK + 2,
            "{} writes of a total of {} bytes take more than the buffer of {WRITE_CHUNK} \
             bytes allows between them and the two ends of the run",
            sink.sizes.len(),
            expected.len()
        );
    }

    /// The answer an item carries is what its place is measured on, not the bytes of the
    /// item itself: the folded key of a line puts the line beside the lines it folds to,
    /// wherever its own bytes would have put it.
    #[test]
    fn an_item_takes_the_place_of_the_answer_it_carries_and_not_of_its_own_bytes() {
        // The lines of the ordered text stand in the order of their folded selves.
        let ordered = text_of(&[b"a", b"B", b"c", b"D", b"e"]);
        let items: Vec<(&[u8], Vec<u8>)> = vec![(b"A", b"A".to_vec())];
        let mut written = Vec::new();
        write_inserted(&mut written, &ordered, &items, b'\n', false, |line, key| {
            let folded: Vec<u8> = line.iter().map(u8::to_ascii_uppercase).collect();
            folded.cmp(key)
        })
        .unwrap();
        assert_eq!(
            written,
            text_of(&[b"a", b"A", b"B", b"c", b"D", b"e"]),
            "the fold of the answer stands the line behind the line it folds to, while its \
             own bytes would have put it before every line of the text"
        );
    }

    /// Every piece `parts` returns ends behind a terminator but for the last, the pieces
    /// joined are the text, and no piece cuts a line: the lines read piece by piece are the
    /// lines of the text, in the order the text holds them.
    #[test]
    fn the_pieces_of_a_text_end_behind_terminators_and_together_are_the_text() {
        let written = |count: usize| -> Vec<u8> {
            (0..count)
                .flat_map(|number| format!("line {number}\n").into_bytes())
                .collect()
        };
        for count in [
            0usize,
            1,
            3,
            PARALLEL_FROM / 8,
            PARALLEL_FROM,
            3 * PARALLEL_FROM,
        ] {
            let whole = written(count);
            for open in [false, true] {
                let mut text = whole.clone();
                if open && !text.is_empty() {
                    text.pop();
                }
                let all = split(&text, b'\n', 1);
                for threads in [1, 2, 3, 8] {
                    let pieces = parts(&text, b'\n', threads);
                    let joined: Vec<u8> = pieces.concat();
                    assert_eq!(
                        joined, text,
                        "{count} lines, open {open}, {threads} threads"
                    );
                    for piece in pieces.iter().rev().skip(1) {
                        assert_eq!(
                            piece.last(),
                            Some(&b'\n'),
                            "a piece that does not end behind a terminator cuts a line"
                        );
                    }
                    let piece_by_piece: Vec<&[u8]> =
                        pieces.iter().flat_map(|p| split(p, b'\n', 1)).collect();
                    assert_eq!(
                        piece_by_piece, all,
                        "{count} lines, open {open}, {threads} threads"
                    );
                    let every = if text.len() < PARALLEL_FROM {
                        1
                    } else {
                        threads
                    };
                    assert_eq!(
                        pieces.len(),
                        every,
                        "a text of {} bytes on {threads} threads",
                        text.len()
                    );
                }
            }
        }
    }

    /// `adjacent_disorder` answers the place inside a piece of the first line whose answer
    /// is behind the answer of the line before it, and None where the piece holds nothing
    /// out of order: a piece of no bytes, of one line, or of lines that follow one another.
    #[test]
    fn adjacent_disorder_answers_the_place_of_the_line_that_stands_behind_its_neighbour() {
        let apart = |one: &[u8], two: &[u8]| one > two;
        let fold = |one: &[u8], two: &[u8]| one >= two;
        assert_eq!(adjacent_disorder(b"", b'\n', apart), None);
        assert_eq!(adjacent_disorder(b"alone", b'\n', apart), None);
        assert_eq!(adjacent_disorder(b"alone\n", b'\n', apart), None);
        assert_eq!(
            adjacent_disorder(b"apple\nbanana\ncherry\ndurian\n", b'\n', apart),
            None
        );
        assert_eq!(
            adjacent_disorder(b"\nalready\nempty", b'\n', apart),
            None,
            "an empty line leads and an open line follows, and neither is behind the other"
        );
        assert_eq!(adjacent_disorder(b"banana\napple\n", b'\n', apart), Some(7));
        assert_eq!(
            adjacent_disorder(b"apple\nbanana\napple", b'\n', apart),
            None,
            "the bytes behind the last terminator are no line, as in a split"
        );
        assert_eq!(
            adjacent_disorder(b"apple\nbanana\nbanana\n", b'\n', fold),
            Some(13),
            "a fold answers two lines that are equal as neighbours to fold"
        );
        assert_eq!(
            adjacent_disorder(b"a\n\n", b'\n', fold),
            Some(2),
            "the empty line behind the first terminator is a line of the piece"
        );
        assert_eq!(
            adjacent_disorder(b"a\nb\n", b'\n', fold),
            None,
            "a fold leaves lines that differ alone"
        );
    }

    #[test]
    fn the_check_does_not_depend_on_where_a_read_ends() {
        // The lines ascend, and some are longer than the buffer.
        let mut text = Vec::new();
        for number in 0..3_000 {
            let length = if number % 1_000 == 7 {
                3 * CHECK_READ
            } else {
                number * 13 % 200
            };
            text.extend(format!("{number:08}{}\n", "x".repeat(length)).into_bytes());
        }
        let mut open = text.clone();
        open.push(b'0');
        for most in [1, 7, 4096, usize::MAX] {
            let check = |text| {
                first_out_of_order(Pieces { text, most }, b'\n', Order::Ascending, true).unwrap()
            };
            assert_eq!(check(&text), None, "reads of {most}");
            let found = Disorder {
                number: 3_001,
                offset: text.len() as u64,
                line: b"0".to_vec(),
            };
            assert_eq!(check(&open), Some(found), "reads of {most}");
        }
    }
}
