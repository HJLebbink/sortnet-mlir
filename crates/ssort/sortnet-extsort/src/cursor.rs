//! The line a cursor stands on, whether that line came from a file or from memory.
//!
//! A cursor walks one input of a merge and hands out its lines in order. The merge
//! compares the lines the cursors stand on, and steps one cursor at a time. The bytes
//! of a line stay where they were: a cursor never copies a line.
//!
//! A cursor that is given a key builder holds the key of the line it stands on. It
//! builds that key once, when the input gives it the line, and the merge compares the
//! key in place of the line. A collation then costs one key per line, which is what a
//! merge needs: one step of the sift compares the line a cursor stands on against every
//! level of the heap below it, and a key built at each of those compares is built many
//! times over.

use memchr::memchr_iter;

use crate::Error;
use crate::Key;
use crate::feeder::{Feeder, Filled, Prepared, READ, Source};

/// An input a merge reads, one line at a time.
pub(crate) trait Cursor {
    /// `current` returns the line the cursor stands on. It is only called on a cursor
    /// that has one.
    fn current(&self) -> &[u8];

    /// `ordered` returns the bytes the merge compares for the line the cursor stands
    /// on: the key that the key builder wrote, or the line itself where there is no
    /// key. The `compare` and the `equal` of a merge receive what this returns.
    fn ordered(&self) -> &[u8];

    /// `written` returns the line the cursor stands on with its terminator behind it,
    /// or `None` when it has none, which only the last line of an input that does not
    /// end in the terminator can.
    fn written(&self) -> Option<&[u8]>;

    /// `advance` steps to the next line, and holds the key of the line it lands on.
    fn advance(&mut self) -> Result<(), Error>;

    /// `locate` puts the cursor on the line behind the one it stood on, reading whatever the
    /// line costs. A merge calls this for every cursor once before it compares any of them,
    /// which is where the read of an input that is no longer to be had answers.
    fn locate(&mut self) -> Result<(), Error>;

    /// `done` says that the cursor has no line left.
    fn done(&self) -> bool;

    /// `abandon` ends the cursor after its read failed, so that the merge goes on without
    /// it. The lines the cursor still holds stand no part in the merge: the reference loses
    /// the bytes of a failing input as it loses them, and reports the failure at the end.
    fn abandon(&mut self);

    /// `cap` ends the cursor once it has stood on `lines` more lines, the one it stands on
    /// included. A merge calls this for the inputs that stand before the one whose read
    /// failed: the reference reads its inputs one after another with one reader, so it took
    /// the first chunk of each of those inputs and no more before it came to the read that
    /// failed. A cursor whose bytes already stand in memory has no read that can fail, so it
    /// needs no cap and keeps the answer of this one.
    fn cap(&mut self, lines: usize) {
        let _ = lines;
    }
}

/// A cursor that reads a file, a pipe, or standard input.
pub(crate) struct FileCursor<'key> {
    feeder: Feeder,
    /// The two buffers a cursor reads into by turns. The merge may still read a line of
    /// the one that is not being filled.
    buffers: [Vec<u8>; 2],
    active: usize,
    /// Where the current line begins in the active buffer.
    start: usize,
    /// How many bytes of the active buffer the reads filled.
    end: usize,
    /// Where the current line ends.
    line: usize,
    /// Where each line that stands behind the current one ends in the active buffer, in
    /// the order the lines stand. The bytes of the buffer are split once, when the reads
    /// filled it, so that stepping to the next line walks a position and asks nothing of
    /// `memchr`.
    bounds: Vec<usize>,
    /// The bound of the line the cursor stands on.
    index: usize,
    /// Whether a terminator stands behind the current line. The last line of an input
    /// that does not end with the terminator has none.
    terminated: bool,
    done: bool,
    /// The lines behind the one the cursor stands on that it may still stand on, once a
    /// read behind its input failed. None is the ordinary case of no such cap.
    cap: Option<usize>,
    terminator: u8,
    /// The key of the current line, held so that no compare builds it again.
    key: Vec<u8>,
    /// The key builder of the order, or None for the order that compares lines.
    build: Key<'key>,
}

impl<'key> FileCursor<'key> {
    /// `open` opens `sources` as one input and starts what reads the bytes of a compress
    /// program's pipe, without reading a byte of them yet. `build` builds the key of a
    /// line, or None is the order that compares the lines themselves. A caller that opens
    /// more than one cursor asks every compress program of its pass to start its bytes
    /// before it waits for any of them, which is what lets them all run at once; it calls
    /// [`FileCursor::locate`] to stand each cursor on its first line.
    pub(crate) fn open(
        sources: &[Source],
        terminator: u8,
        build: Key<'key>,
    ) -> Result<FileCursor<'key>, Error> {
        let mut cursor = FileCursor {
            feeder: Feeder::new(sources.to_vec(), terminator),
            buffers: [vec![0; READ], vec![0; READ]],
            active: 0,
            start: 0,
            end: 0,
            line: 0,
            bounds: Vec::new(),
            index: 0,
            terminated: false,
            done: false,
            cap: None,
            terminator,
            key: Vec::new(),
            build,
        };
        cursor.feeder.open_next()?;
        Ok(cursor)
    }

    /// `hold_key` builds the key of the line the cursor stands on, for an order that
    /// compares keys. The line is read straight out of the buffer it stands in, so that
    /// the line and the key buffer stay two separate borrows of the cursor. The call to the
    /// key builder stands here rather than in [`FileCursor::locate`], whose path an order
    /// that builds no key runs without it.
    #[inline(never)]
    fn hold_key(&mut self) {
        let Some(build) = self.build else {
            return;
        };
        let line = &self.buffers[self.active][self.start..self.line];
        self.key.clear();
        build(line, &mut self.key);
    }

    /// `active_buffer` returns the buffer the cursor reads its lines out of. The two are
    /// named rather than indexed by the active number: the number is 0 or 1, so the arm
    /// that the compare of the heap takes at every level of its sift names a buffer whose
    /// size it knows, and nothing has to be looked up or checked there.
    #[inline]
    fn active_buffer(&self) -> &[u8] {
        if self.active == 0 {
            &self.buffers[0]
        } else {
            &self.buffers[1]
        }
    }

    /// `split` records where every line the buffer holds ends. One pass of `memchr` over
    /// the bytes the reads filled answers all the lines of a read at once, where a search
    /// per line would call `memchr` over a few bytes each time.
    fn split(&mut self) {
        let terminator = self.terminator;
        let (start, stop) = (self.start, self.end);
        let buffer = &self.buffers[self.active];
        self.bounds.clear();
        self.index = 0;
        self.bounds
            .extend(memchr_iter(terminator, &buffer[start..stop]).map(|found| start + found));
    }

    /// `make_room` frees the front of a full buffer whose bytes hold no whole line, so
    /// that the reads can go on behind them. The bytes are one line that is not read
    /// whole yet: they stand at the end of the buffer and move to its front, where the
    /// bytes behind them are read. A line that fills the buffer on its own leaves no room
    /// to move, and only such a line makes the buffer grow.
    fn make_room(&mut self) {
        let active = self.active;
        if self.start > 0 {
            let (from, to) = (self.start, self.end);
            self.buffers[active].copy_within(from..to, 0);
            self.start = 0;
            self.end = to - from;
            return;
        }
        self.feeder.grow(&mut self.buffers[active], READ);
    }

    /// `reach` reads more of the input until the line behind the one the cursor stood on
    /// can be named, which the buffer cannot answer for itself when it holds no terminator
    /// behind the current line.
    #[inline(never)]
    fn reach(&mut self) -> Result<(), Error> {
        loop {
            if let Some(&line) = self.bounds.get(self.index) {
                self.line = line;
                self.terminated = true;
                self.hold_key();
                return Ok(());
            }
            if self.feeder.ended() {
                if self.start < self.end {
                    self.line = self.end;
                    self.terminated = false;
                    self.hold_key();
                    return Ok(());
                }
                self.done = true;
                return Ok(());
            }
            // The bytes behind the current line hold no terminator, so the input has to
            // be read further before the line the cursor steps on can be named.
            if self.start == self.end {
                self.active ^= 1;
                self.start = 0;
                self.end = 0;
            } else {
                self.make_room();
            }
            let active = self.active;
            self.end = self.feeder.fill(&mut self.buffers[active], self.end)?;
            self.split();
        }
    }
}

impl Cursor for FileCursor<'_> {
    #[inline]
    fn current(&self) -> &[u8] {
        &self.active_buffer()[self.start..self.line]
    }

    #[inline]
    fn ordered(&self) -> &[u8] {
        match self.build {
            Some(_) => &self.key,
            None => self.current(),
        }
    }

    #[inline]
    fn written(&self) -> Option<&[u8]> {
        self.terminated
            .then(|| &self.active_buffer()[self.start..=self.line])
    }

    /// `locate` puts the cursor on the line behind the one it stood on. The split of the
    /// buffer names that line for every line but the last one of the buffer, so the step is
    /// a position and two stores. [`FileCursor::reach`] holds the reading, which the last
    /// line of a buffer is what asks for.
    #[inline]
    fn locate(&mut self) -> Result<(), Error> {
        if let Some(&line) = self.bounds.get(self.index) {
            self.line = line;
            self.terminated = true;
            if self.build.is_some() {
                self.hold_key();
            }
            return Ok(());
        }
        self.reach()
    }

    /// `advance` steps to the next line, the one [`FileCursor::locate`] names. A merge
    /// calls it once per line it writes, so the step and the positioning are inlined.
    #[inline]
    fn advance(&mut self) -> Result<(), Error> {
        if self.done {
            return Ok(());
        }
        if let Some(left) = self.cap {
            if left == 0 {
                self.done = true;
                return Ok(());
            }
            self.cap = Some(left - 1);
        }
        if !self.terminated {
            self.done = true;
            return Ok(());
        }
        self.start = self.line + 1;
        self.index += 1;
        self.locate()
    }

    fn done(&self) -> bool {
        self.done
    }

    fn abandon(&mut self) {
        self.done = true;
    }

    fn cap(&mut self, lines: usize) {
        if lines == 0 {
            self.done = true;
            return;
        }
        self.cap = Some(lines - 1);
    }
}

/// A cursor that walks the lines of the buffer that the thread of its input last handed
/// over.
///
/// The bytes of such an input are read, split and keyed by a thread of their own, so the
/// merge only ever compares bytes a buffer already holds. The cursor takes a new buffer when
/// it stands on the last line of the one it holds, which is the one moment its thread has a
/// second buffer free to hand over.
pub(crate) struct AheadCursor {
    /// The buffers the thread that fills this input has waiting.
    filled: Filled,
    /// The buffer the cursor stands in.
    held: Prepared,
    /// The line of `held` the cursor stands on.
    index: usize,
    /// Whether the input has no line left.
    done: bool,
    /// The lines behind the one the cursor stands on that it may still stand on, once a
    /// read behind its input failed. None is the ordinary case of no such cap.
    cap: Option<usize>,
    /// Whether the merge compares the keys the thread built rather than the lines.
    keys: bool,
}

impl AheadCursor {
    /// `new` makes a cursor ready for the first buffer of an input. `filled` is the end of
    /// the channel that the filling thread hands its buffers over on, and `keys` says whether
    /// the order compares the keys of the lines rather than the lines themselves.
    pub(crate) fn new(filled: Filled, keys: bool) -> AheadCursor {
        AheadCursor {
            filled,
            held: Prepared::empty(),
            index: 0,
            done: false,
            cap: None,
            keys,
        }
    }

    /// `settle` takes every buffer the filling thread still has to hand over, which is what
    /// lets the thread end.
    pub(crate) fn settle(&mut self) {
        self.filled.settle();
    }
}

impl Cursor for AheadCursor {
    #[inline]
    fn current(&self) -> &[u8] {
        self.held.line(self.index)
    }

    #[inline]
    fn ordered(&self) -> &[u8] {
        if self.keys {
            self.held.key(self.index)
        } else {
            self.current()
        }
    }

    #[inline]
    fn written(&self) -> Option<&[u8]> {
        self.held.written(self.index)
    }

    /// `advance` steps to the line behind the one the cursor stood on, or takes the next
    /// buffer when that line was the last of this one. A merge calls it once per line it
    /// writes, so the step is inlined and the wait for a buffer is not.
    #[inline]
    fn advance(&mut self) -> Result<(), Error> {
        if self.done {
            return Ok(());
        }
        if let Some(left) = self.cap {
            if left == 0 {
                self.done = true;
                return Ok(());
            }
            self.cap = Some(left - 1);
        }
        if self.held.written(self.index).is_none() {
            self.done = true;
            return Ok(());
        }
        self.index += 1;
        if self.index < self.held.lines() {
            return Ok(());
        }
        self.locate()
    }

    /// `locate` stands the cursor on the first line of the next buffer of its input, and on no
    /// line at all once the input has none. A merge calls this once before it compares the
    /// cursor against the others, and [`Cursor::advance`] walks the lines behind it. The wait
    /// for a buffer belongs to the filling thread, so this call stays a call of its own.
    #[inline(never)]
    fn locate(&mut self) -> Result<(), Error> {
        let next = self
            .filled
            .next()
            .map_err(|source| self.filled.refused(source))?;
        match next {
            Some(prepared) => {
                self.held = prepared;
                self.index = 0;
            }
            None => self.done = true,
        }
        Ok(())
    }

    fn done(&self) -> bool {
        self.done
    }

    fn abandon(&mut self) {
        self.done = true;
    }

    fn cap(&mut self, lines: usize) {
        if lines == 0 {
            self.done = true;
            return;
        }
        self.cap = Some(lines - 1);
    }
}

/// A cursor that reads the lines of a run the sort kept in memory.
pub(crate) struct MemoryCursor<'text> {
    /// The whole text of the run.
    text: &'text [u8],
    /// The lines of the run, in the order the caller's sort gave them.
    bounds: &'text [(u32, u32)],
    index: usize,
    /// The byte between two lines.
    terminator: u8,
    /// The key of the current line, held so that no compare builds it again.
    key: Vec<u8>,
    /// The key builder of the order, or None for the order that compares lines.
    build: Key<'text>,
}

impl<'text> MemoryCursor<'text> {
    /// `new` stands on the first line of the run. `build` builds the key of a line, or
    /// None is the order that compares the lines themselves.
    pub(crate) fn new(
        text: &'text [u8],
        bounds: &'text [(u32, u32)],
        terminator: u8,
        build: Key<'text>,
    ) -> MemoryCursor<'text> {
        let mut cursor = MemoryCursor {
            text,
            bounds,
            index: 0,
            terminator,
            key: Vec::new(),
            build,
        };
        cursor.hold_key();
        cursor
    }

    /// `hold_key` builds the key of the line the cursor stands on, for an order that
    /// compares keys. The line is read straight out of the text it stands in, so that
    /// the line and the key buffer stay two separate borrows of the cursor.
    #[inline(never)]
    fn hold_key(&mut self) {
        let Some(build) = self.build else {
            return;
        };
        if self.done() {
            return;
        }
        let (start, end) = self.bounds[self.index];
        let line = &self.text[start as usize..end as usize];
        self.key.clear();
        build(line, &mut self.key);
    }
}

impl Cursor for MemoryCursor<'_> {
    #[inline]
    fn current(&self) -> &[u8] {
        let (start, end) = self.bounds[self.index];
        &self.text[start as usize..end as usize]
    }

    #[inline]
    fn ordered(&self) -> &[u8] {
        match self.build {
            Some(_) => &self.key,
            None => self.current(),
        }
    }

    #[inline]
    fn written(&self) -> Option<&[u8]> {
        let (start, end) = self.bounds[self.index];
        let behind = self
            .text
            .get(end as usize)
            .is_some_and(|&byte| byte == self.terminator);
        behind.then(|| &self.text[start as usize..=end as usize])
    }

    /// `advance` steps to the next line of the run. A merge calls it once per line it
    /// writes, so the step is inlined and the key builder stays a call of its own.
    #[inline]
    fn advance(&mut self) -> Result<(), Error> {
        self.index += 1;
        if self.build.is_some() {
            self.hold_key();
        }
        Ok(())
    }

    /// The lines of a run all stand in one buffer the cursor was made standing on the first
    /// of, so nothing is to be read to land on the next one.
    fn locate(&mut self) -> Result<(), Error> {
        Ok(())
    }

    fn done(&self) -> bool {
        self.index >= self.bounds.len()
    }

    /// `abandon` ends the run. The bytes of a run stand in memory already, so its cursor
    /// fails at nothing, and this only answers the trait.
    fn abandon(&mut self) {
        self.index = self.bounds.len();
    }
}
