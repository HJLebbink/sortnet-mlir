//! Which cursor stands on the least line, and the write of a merge.
//!
//! The heap holds the cursors that still have a line, least on top. A line of an
//! earlier input wins a compare that says equal, so that lines keep the order of the
//! inputs they came from, as `FileComparator` of `merge.rs` in uutils gives them.
//! Stepping a cursor is a change of its key, which the sift down below answers.

use std::cmp::Ordering;
use std::io::Write;

use crate::Error;
use crate::Print;
use crate::cursor::Cursor;
use crate::merge::Sink;

/// The cursors that have a line, least on top.
pub(crate) struct Heap {
    cursors: Vec<u32>,
}

impl Heap {
    /// `new` makes a heap of the cursors that have a line, and drops the ones that have
    /// none, which an empty input or an empty run gives.
    pub(crate) fn new<C: Cursor, Cmp: FnMut(&[u8], &[u8]) -> Ordering>(
        cursors: &[C],
        compare: &mut Cmp,
    ) -> Heap {
        let mut heap = Heap {
            cursors: (0..cursors.len() as u32)
                .filter(|&index| !cursors[index as usize].done())
                .collect(),
        };
        for start in (0..heap.cursors.len() / 2).rev() {
            heap.sift_down(start, cursors, compare);
        }
        heap
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.cursors.is_empty()
    }

    /// `least` returns the index of the cursor that stands on the least line.
    pub(crate) fn least(&self) -> usize {
        self.cursors[0] as usize
    }

    /// `sift_down` puts the cursor at `start` back where the order of the lines puts it.
    /// The merge runs it once per line it writes, from the loop that holds the heap, and it
    /// is where the compares of a line are spent.
    #[inline(always)]
    fn sift_down<C: Cursor, Cmp: FnMut(&[u8], &[u8]) -> Ordering>(
        &mut self,
        start: usize,
        cursors: &[C],
        compare: &mut Cmp,
    ) {
        let moved = self.cursors[start];
        let mut held = start;
        let mut child = 2 * held + 1;
        while child < self.cursors.len() {
            let other = child + 1;
            if other < self.cursors.len()
                && self.less(cursors, self.cursors[other], self.cursors[child], compare)
            {
                child = other;
            }
            if !self.less(cursors, self.cursors[child], moved, compare) {
                break;
            }
            self.cursors[held] = self.cursors[child];
            held = child;
            child = 2 * held + 1;
        }
        self.cursors[held] = moved;
    }

    /// `less` says whether the line of cursor `left` is below that of cursor `right`. The
    /// sift runs it for every pair it looks at, twice per level on its way down, which is
    /// the busiest place the merge has.
    #[inline(always)]
    fn less<C: Cursor, Cmp: FnMut(&[u8], &[u8]) -> Ordering>(
        &self,
        cursors: &[C],
        left: u32,
        right: u32,
        compare: &mut Cmp,
    ) -> bool {
        match compare(
            cursors[left as usize].ordered(),
            cursors[right as usize].ordered(),
        ) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => left < right,
        }
    }

    /// `reused` replaces the top with the last cursor, which is what the merge does when
    /// the cursor it stepped on has no line left.
    #[inline]
    pub(crate) fn reuse<C: Cursor, Cmp: FnMut(&[u8], &[u8]) -> Ordering>(
        &mut self,
        cursors: &[C],
        compare: &mut Cmp,
    ) {
        let last = self.cursors.pop().expect("the top of the heap is there");
        if !self.cursors.is_empty() {
            self.cursors[0] = last;
            self.sift_down(0, cursors, compare);
        }
    }

    /// `settled` puts the cursor on top back where the line it now stands on puts it.
    #[inline]
    pub(crate) fn settle<C: Cursor, Cmp: FnMut(&[u8], &[u8]) -> Ordering>(
        &mut self,
        cursors: &[C],
        compare: &mut Cmp,
    ) {
        self.sift_down(0, cursors, compare);
    }
}

/// `write_merged` writes the lines of `cursors` to `sink` in the order of `compare`, and
/// drops a line equal to the line written before it when `unique` asks.
///
/// A line is written once, straight from the bytes of the cursor that gave it, with its
/// terminator behind it, or as `print` says (see [`Print`]). With `unique`, the bytes that
/// `compare` calls the line before equal to are held in a buffer of this loop: the cursor
/// that gave them steps on to its next line, and its key goes with it.
///
/// A cursor whose read failed while the merge ran stands on no line more, and the failure
/// comes back as `Some` once every line that could be written has been written. The reader
/// thread of the reference reports its failure only when the merge came to an end, and the
/// lines it never read take no part in the merge either. A write that took no bytes is the
/// failure the sink answers for its own bytes: see [`Sink::wrote`].
pub(crate) fn write_merged<C: Cursor, Cmp, Eq>(
    cursors: &mut [C],
    terminator: u8,
    unique: bool,
    sink: &mut Sink,
    compare: &mut Cmp,
    equal: &mut Eq,
    print: Print<'_>,
) -> Result<Option<Error>, Error>
where
    Cmp: FnMut(&[u8], &[u8]) -> Ordering,
    Eq: FnMut(&[u8], &[u8]) -> bool,
{
    let mut heap = Heap::new(cursors, compare);
    let mut ended = [0u8; 1];
    ended[0] = terminator;
    // What `compare` saw for the last line the merge took. `unique` answers each line
    // against these bytes, which the cursor that gave them no longer holds once it steps.
    let mut before: Vec<u8> = Vec::new();
    let mut taken = false;
    // The first read that failed, which the merge answers after it wrote everything else.
    let mut failed: Option<Error> = None;
    while !heap.is_empty() {
        let least = heap.least();
        let line = cursors[least].written();
        let repeat = unique && taken && equal(&before, cursors[least].ordered());
        if !repeat {
            let answer = match (print, line) {
                (Some(draw), _) => draw(sink.write(), cursors[least].current()),
                // The last line of an input that does not end in the terminator still
                // gets one, which is what the writer of uutils gives it too.
                (None, Some(with_terminator)) => sink.write().write_all(with_terminator),
                (None, None) => {
                    let line = cursors[least].current();
                    let started = sink.write().write_all(line);
                    started.and_then(|()| sink.write().write_all(&ended))
                }
            };
            answer.map_err(|source| sink.wrote(source))?;
        }
        if unique {
            before.clear();
            before.extend_from_slice(cursors[least].ordered());
            taken = true;
        }
        if let Err(source) = cursors[least].advance() {
            if failed.is_none() {
                failed = Some(source);
            }
            cursors[least].abandon();
        }
        if cursors[least].done() {
            heap.reuse(cursors, compare);
        } else {
            heap.settle(cursors, compare);
        }
    }
    Ok(failed)
}
