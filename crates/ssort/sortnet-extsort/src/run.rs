//! The sort of more data than memory holds, in runs.
//!
//! A run holds at most the bytes the budget names, is sorted in one call of the sort the
//! caller passes, and goes to a temporary file. The runs are merged afterwards, so the merge
//! and the sort share their order, their `unique`, and their batches. Two runs and a smaller
//! input never touch a temporary file, as the `ReadResult` of `ext_sort/threaded.rs` in
//! uutils keeps those in memory too.
//!
//! The writing of a run goes to a thread of its own, so that the copies into a temporary
//! file and the wait behind a compress program do not stand between two sorts. The reading
//! and the sorting stay together on the thread that was asked for the work, and only one run
//! is ever on its way to a file. See [`Writer`].

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::io::{self, Write};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::thread::JoinHandle;

use memchr::{memchr, memchr_iter, memrchr};

use crate::cursor::MemoryCursor;
use crate::feeder::{CHUNK, Feeder, READS, Reads, START, Source};
use crate::heap::write_merged;
use crate::merge::{self, Sink};
use crate::temp::Temp;
use crate::{Batch, Budget, Error, Format, Input, Key, Output, Print, Scratch};

/// The count of runs the writing thread may hold while the sort goes on. A run costs the
/// memory budget whether the sort or the thread holds it, and this is the one place that
/// count is set.
const WRITING: usize = 1;

/// The bytes the buffer of a run reaches past the room the reads of the reference have asked
/// for, so that the reader always has somewhere to put the bytes of the read that follows. The
/// reads look at no byte beyond the room they asked for, and a byte that stands past that room
/// answers nothing on its own. See [`read_run`].
const READ_AHEAD: usize = 64 * 1024;

/// The lines of one run, in the order the caller's sort gave them.
struct Run {
    /// The text of the run. Its lines end at the bounds below.
    text: Vec<u8>,
    /// How many bytes of `text` the run holds.
    end: usize,
    /// The lines, in their order.
    bounds: Vec<(u32, u32)>,
}

/// A run given to the thread that writes it, together with the file it goes to.
struct Assigned {
    /// The file, already made, and the compress program standing behind it when there is one.
    sink: Sink,
    /// The text of the run.
    text: Vec<u8>,
    /// The lines, in their order.
    bounds: Vec<(u32, u32)>,
}

/// What the writing thread answers for one run: the temporary file that holds it, and the
/// buffer the run was read in, which goes back to the reading.
type Written = Result<(Source, Vec<u8>), Error>;

/// The thread that writes the runs the sort has no more use for.
///
/// The sort hands a run and its file over a bounded channel and goes on sorting the next
/// run, so the copying of a run into its file and the wait for the compress program that
/// stands behind it happen beside the sort instead of between two sorts. The bound is what
/// keeps the sort from running ahead of the writing, and with it the memory the runs hold.
struct Writer {
    /// The runs to write. Taking this away ends the thread, which waits on the channel.
    to_carry: Option<SyncSender<Assigned>>,
    /// What the thread answers, in the order of the runs it was given.
    answers: Receiver<Written>,
    /// The thread, taken away once the writing has ended: waiting for the thread consumes it.
    thread: Option<JoinHandle<()>>,
}

impl Writer {
    /// `start` takes the thread that writes the runs this is later given.
    fn start() -> Result<Writer, Error> {
        let (to_carry, to_write) = mpsc::sync_channel(WRITING);
        let (answered, answers) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("extsort-write".to_owned())
            .spawn(move || carry_runs(to_write, answered))
            .map_err(|source| Error::Write { path: None, source })?;
        Ok(Writer {
            to_carry: Some(to_carry),
            answers,
            thread: Some(thread),
        })
    }

    /// `give` hands `run` to the thread, which writes it to `sink`. It waits while the
    /// thread still holds [`WRITING`] runs, which is what keeps the count of runs held in
    /// memory down to what the budget is about.
    fn give(&mut self, sink: Sink, run: Run) -> Result<(), Error> {
        let Run { text, bounds, .. } = run;
        self.to_carry
            .as_ref()
            .expect("a writer that has settled takes no more runs")
            .send(Assigned { sink, text, bounds })
            .map_err(|_| {
                // Nothing but a panic of the thread closes the channel behind our back. The
                // panic itself comes out of `drained`, which every way out of the sort
                // reaches before it answers.
                Error::Write {
                    path: None,
                    source: io::Error::other("the writing thread is gone"),
                }
            })
    }

    /// `ready` takes what the thread has written already, when it has written something.
    /// The answers come in the order of the runs.
    fn ready(&mut self) -> Option<Written> {
        self.answers.try_recv().ok()
    }

    /// `settled` ends the writing, waits for the thread, and returns the temporary files in
    /// the order of the runs.
    fn settled(&mut self) -> Result<Vec<Source>, Error> {
        let (sources, failed) = self.drained();
        match failed {
            Some(error) => Err(error),
            None => Ok(sources),
        }
    }

    /// `drained` ends the writing, waits for the thread, and returns the temporary files in
    /// the order of the runs together with the failure that ended the writing, if any. The
    /// second answer of a second call is of no writing left to wait for, so a `Writer` that
    /// has settled is safe to drop.
    fn drained(&mut self) -> (Vec<Source>, Option<Error>) {
        // Dropping the last sender ends the thread's wait for the next run.
        self.to_carry = None;
        let mut sources = Vec::new();
        let mut failed: Option<Error> = None;
        while let Ok(answer) = self.answers.recv() {
            match answer {
                Ok((source, _)) => sources.push(source),
                Err(error) => {
                    if failed.is_none() {
                        failed = Some(error);
                    }
                }
            }
        }
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            // The thread died on a panic of its own. Its caller has no more say than it
            // had.
            return (
                sources,
                Some(Error::Write {
                    path: None,
                    source: io::Error::other("the writing thread died"),
                }),
            );
        }
        (sources, failed)
    }
}

impl Drop for Writer {
    /// `drop` ends the writing, drains the answers and waits for the thread, so no way
    /// out of the sort leaves a thread holding a temporary file.
    fn drop(&mut self) {
        self.drained();
    }
}

/// `carry_runs` writes every run it is given, in the order it is given them, and answers
/// each one to `answered`. The order is what makes the temporary files stand in the order of
/// the runs they hold, which is the order the merge reads them in.
fn carry_runs(to_write: Receiver<Assigned>, answered: Sender<Written>) {
    while let Ok(assigned) = to_write.recv() {
        if answered.send(write(assigned)).is_err() {
            return;
        }
    }
}

/// `sort` sorts the lines of `inputs` into `output`. With `hand_back`, inputs that end
/// within the first run are returned instead, and `output` is not written.
///
/// `reads` plays the two reads of the reference over the first run, for the inputs whose size
/// no one can name before the run. The first run then ends at the moment the second of them
/// ends with a buffer still full, and no temporary file is asked for before that moment.
/// `None` leaves the reads alone: the caller knows the sizes and has already answered the
/// folder itself.
///
/// `print` says how one line of the result reaches the output; see [`Print`]. A run is written
/// as its lines stand, because the reference writes a chunk with `write_lines` of
/// `ext_sort/threaded.rs`, which knows no marking. The merge of the runs writes with `print`,
/// because the reference merges through the writer that marks, so the marks of one pass are the
/// lines of the pass after it.
#[allow(
    clippy::too_many_arguments,
    reason = "a sort takes its inputs, its output, its order, its budget and its temporaries in one call"
)]
pub(crate) fn sort<C, E, S>(
    inputs: &[Input],
    output: Output,
    format: Format,
    budget: Budget,
    batch: Batch,
    scratch: &Scratch,
    mut compare: C,
    mut equal: E,
    mut sort_run: S,
    hand_back: bool,
    mut reads: Option<Reads>,
    build: Key<'_>,
    print: Print<'_>,
) -> Result<Option<Vec<u8>>, Error>
where
    C: FnMut(&[u8], &[u8]) -> Ordering,
    E: FnMut(&[u8], &[u8]) -> bool,
    S: FnMut(&[&[u8]]) -> Vec<u64>,
{
    let mut temp = Temp::new();
    let made = merge::open(&output)?;
    let mut sources: Vec<Source> = inputs.iter().cloned().map(Source::Input).collect();
    merge::replace_output_in_inputs(&output, &mut sources, &mut temp, scratch)?;
    let mut feeder = Feeder::new(sources, format.terminator);

    let mut kept: VecDeque<Run> = VecDeque::new();
    let mut spilled: Vec<Source> = Vec::new();
    let mut spare: Option<Vec<u8>> = None;
    // The bytes of the buffer the last run was read in. The writing thread may still hold
    // that buffer, so the length the run after it asks for is kept here as well.
    let mut recycled = 0;
    let mut carry: Vec<u8> = Vec::new();
    let mut lines_hint = 0;
    // The thread appears with the first run that has to go to a file, so that an input of
    // one run pays nothing for it.
    let mut writer: Option<Writer> = None;
    // The count of runs given to that thread. An answer of the thread can still be on its
    // way, so this and not `spilled` says whether a run was ever written to a file.
    let mut handed = 0;
    loop {
        // What the writing thread has finished comes first: its buffer goes back to the
        // reading, and a run it could not write is the failure the sort answers, which it
        // would have answered at the writing itself.
        while let Some(written) = writer.as_mut().and_then(Writer::ready) {
            match written {
                Ok((source, buffer)) => {
                    spilled.push(source);
                    spare = Some(buffer);
                }
                Err(error) => return Err(error),
            }
        }
        // The buffer of a run is the buffer the run before it was read in, as the chunk that
        // goes back to the reader of the reference is. The first two reads of the reference
        // stand on a buffer of their own, which starts at the fewer of the budget and 8 KiB;
        // every read after them takes the recycled buffer and never grows it for want of room.
        let fresh = kept.len() < READS;
        let mut text = spare.take().unwrap_or_default();
        let least = if fresh {
            budget.get().min(START)
        } else {
            recycled
        };
        text.resize(text.len().max(least).max(carry.len()), 0);
        let filled = carry.len();
        text[..filled].copy_from_slice(&carry);
        carry.clear();
        // The reads of the reference are played over the first run alone: past it the answer
        // is in, and every further run follows the budget. The first two runs are still read
        // with the budget as the bound their buffer may not pass, as the two reads of the
        // reference are; a later run has no bound, and grows only while it holds too few lines.
        let model = kept.is_empty().then_some(reads.as_mut()).flatten();
        let (filled, cut) = read_run(
            &mut feeder,
            &mut text,
            filled,
            fresh.then_some(budget.get()),
            format,
            model,
        )?;
        recycled = text.len();
        if cut == 0 {
            break;
        }
        // No run is kept yet and no byte more will come: this run is the whole input. The hand
        // back belongs to a run that writes no temporary file at all, so a run whose two reads
        // both ended full goes on to its temporaries instead of handing its lines back.
        let spills = reads.as_ref().is_some_and(Reads::spills);
        if hand_back && !spills && kept.is_empty() && feeder.ended() {
            text.truncate(cut);
            return Ok(Some(text));
        }
        // The line positions of a run have 32 bits. Only one line of gigabytes can
        // pass them.
        if u32::try_from(cut).is_err() {
            return Err(Error::Read {
                path: None,
                source: io::Error::new(io::ErrorKind::OutOfMemory, "a line is too long"),
            });
        }
        let mut bounds = Vec::with_capacity(lines_hint.min(cut));
        let mut start = 0;
        for separator in memchr_iter(format.terminator, &text[..cut]) {
            bounds.push((start as u32, separator as u32));
            start = separator + 1;
        }
        lines_hint = bounds.len();
        carry.extend_from_slice(&text[cut..filled]);
        let lines: Vec<&[u8]> = bounds
            .iter()
            .map(|&(start, end)| &text[start as usize..end as usize])
            .collect();
        let order = sort_run(&lines);
        drop(lines);
        let bounds = order
            .iter()
            .map(|&position| bounds[position as usize])
            .collect();
        if kept.len() == 2 {
            let run = kept
                .pop_front()
                .expect("two runs are kept before a third is taken");
            // The file and the program behind it are named here, on the thread that answers
            // for a temporary folder that refuses one.
            let sink = Sink::temporary(&mut temp, scratch)?;
            if writer.is_none() {
                writer = Some(Writer::start()?);
            }
            writer
                .as_mut()
                .expect("the writing thread stands just above")
                .give(sink, run)?;
            handed += 1;
        } else if match &reads {
            // The bytes of this input can only be read once, so the run asks for the folder
            // where the two reads of the reference say that it asks: at the moment the
            // second of them ends with a buffer still full, whether or not the inputs end
            // there too.
            Some(reads) => reads.spills(),
            // The sizes of the inputs answered the same question before the run started, and
            // a run that is not the last of its input has a further run coming.
            None => !feeder.ended(),
        } {
            // The input did not end with this run, so another one is coming and a
            // temporary folder is wanted, whether or not its file is ever written.
            temp.reserve(scratch)?;
        }
        kept.push_back(Run {
            text,
            end: cut,
            bounds,
        });
    }

    let (path, file) = match &output {
        Output::Path(path) => (Some(path.clone()), made),
        Output::Stdout => (None, None),
    };
    if handed == 0 {
        // An input of no line at all leaves the output file as it stands, which is what
        // uutils does: the sink empties the file behind the first bytes it writes, and a
        // run that writes nothing never empties it.
        let mut sink = Sink::output(file, path, false);
        let mut cursors: Vec<MemoryCursor> = kept
            .iter()
            .map(|run| {
                MemoryCursor::new(&run.text[..run.end], &run.bounds, format.terminator, build)
            })
            .collect();
        // The lines of a run stand in memory already, so the merge of them fails at nothing:
        // the answer of `write_merged` is `None` here. The reference prints these lines with
        // `print_sorted`, which marks a line once, and one pass of marks is what `print` writes.
        let merged = write_merged(
            &mut cursors,
            format.terminator,
            format.unique,
            &mut sink,
            &mut compare,
            &mut equal,
            print,
        )?;
        sink.flush()?;
        return match merged {
            Some(error) => Err(error),
            None => Ok(None),
        };
    }
    for run in kept {
        let sink = Sink::temporary(&mut temp, scratch)?;
        writer
            .as_mut()
            .expect("a run was handed to the writing thread before")
            .give(sink, run)?;
    }
    spilled.extend(writer.take().expect("a run was handed over").settled()?);
    merge::merge(
        spilled,
        file,
        &output,
        format,
        batch,
        scratch,
        &mut temp,
        &mut compare,
        &mut equal,
        build,
        false,
        print,
    )
    .map(|()| None)
}

/// `read_run` fills `text` with the bytes of one run, from `filled` on, and returns how
/// far the reads got and where the run ends. The run ends behind the last terminator in
/// the buffer, so that no line is cut in two; what stands behind it goes to the next run.
///
/// `cap` is the bytes the buffer of the run may hold before it is looked at, which the two
/// first reads of the reference name and the reads after them leave free: `None` is the free
/// bound, under which the buffer grows only while it holds too few lines. Growing is by
/// [`CHUNK`] at a time either way, and it does not stop at `cap`, which is how the buffer of
/// one read of the reference comes to hold far more than the size its caller named.
///
/// A run ends only once its buffer holds two terminators, which is what `read_to_buffer` of
/// `chunks.rs` asks of a read; a buffer with one line of a longer text grows on. When the
/// inputs have no byte more, one terminator ends the run and none at all ends the sort.
///
/// `reads`, where the caller handed some, takes the place of the bound for the filling and
/// for the ending of the run: the run then ends at the moment the two reads of the reference
/// come to an end, which is the only moment the reference is owed a temporary file.
fn read_run(
    feeder: &mut Feeder,
    text: &mut Vec<u8>,
    mut filled: usize,
    cap: Option<usize>,
    format: Format,
    mut reads: Option<&mut Reads>,
) -> Result<(usize, usize), Error> {
    loop {
        filled = feeder.fill(text, filled)?;
        let ended = feeder.ended();
        let full = match &mut reads {
            Some(reads) => {
                // Whether the buffer of the reference was full is a question about the bytes it
                // had in hand. A terminator the reader wrote behind the last input takes no
                // place of that buffer: see [`Feeder::unplaced`]. The reads look at no byte
                // beyond the room they asked for, so the bytes the reader kept ahead of that
                // room wait for the next round.
                let placed = filled.saturating_sub(feeder.unplaced());
                reads.advance(&text[..placed], ended);
                reads.done()
            }
            None => ended || cap.is_none_or(|room| text.len() >= room),
        };
        if full {
            if let Some(cut) = end_of_run(text, filled, format.terminator, ended) {
                return Ok((filled, cut));
            }
            if ended {
                return Ok((filled, 0));
            }
        }
        match &mut reads {
            // The bytes of both reads stand in this one buffer of the run, so the reader needs
            // room for the read that is coming as well as for the one that is going on. It
            // fills up to the room the reads asked for, and past that by one read ahead.
            Some(reads) => {
                let room = reads.room();
                let want = if room > filled {
                    room
                } else {
                    filled + READ_AHEAD
                };
                text.resize(want.max(text.len()), 0);
            }
            None => text.resize(text.len() + CHUNK, 0),
        }
    }
}

/// `end_of_run` returns the byte behind the last terminator of the `filled` bytes of `text`,
/// which is where the run ends, or None while too few lines stand in the buffer to end one.
/// The reference ends a read once its buffer holds two terminators, so a buffer that names
/// one line only grows on; where the inputs have no byte more, one terminator is enough.
fn end_of_run(text: &[u8], filled: usize, terminator: u8, ended: bool) -> Option<usize> {
    let last = memrchr(terminator, &text[..filled])?;
    (ended || memchr(terminator, &text[..last]).is_some()).then_some(last + 1)
}

/// `write` writes one run to the file it was given, ends the compress program that stands
/// behind it, and returns that file as an input together with the buffer the run was read in.
fn write(assigned: Assigned) -> Written {
    let Assigned {
        mut sink,
        text,
        bounds,
    } = assigned;
    // Every bound ends at a terminator, which the bounds were read from, so a line and
    // the byte behind it are one write of the same bytes.
    for &(start, stop) in &bounds {
        let written = sink
            .write()
            .write_all(&text[start as usize..=stop as usize]);
        written.map_err(|source| sink.wrote(source))?;
    }
    sink.settled().map(|source| (source, text))
}
