//! Sorts byte strings in the order of `[u8]`: byte by byte, and a string that is a
//! prefix of another comes first.
//!
//! The sort reads 8 bytes of each string into one `u64` and sorts those numbers with
//! the key-value sort of `sortnet-mlir`, which moves the position of each string
//! beside its number. Strings with the same number are sorted again on their next
//! 8 bytes. Bytes that every string of a group shares are skipped.
//!
//! [`lines`] splits a text into lines, builds a string from each of them, and checks the
//! order of the lines of an input.
//!
//! [`partition`] holds the walk of the unstable sort of the reference and [`merging`] holds
//! the walk of the stable merge sort of the reference. Both ask the pairs of an order in the
//! order of the reference, which is what an order with no key needs to write the bytes of the
//! reference.

pub mod lines;
pub mod merging;
pub mod partition;

pub use merging::ordered_by_merging;
pub use partition::ordered_by_partitioning;

use std::cmp::Ordering;
use std::sync::{Mutex, PoisonError};
use std::thread;

use sortnet_mlir::sort_kv_unstable;

/// The bytes of a string that one number holds.
const NUMBER_BYTES: usize = 8;

/// A group of at most this many strings is sorted by comparing the strings.
const COMPARE_AT_MOST: usize = 32;

/// Fewer strings than this are sorted on one thread.
const PARALLEL_FROM: usize = 1 << 14;

/// Fewer positions than this are ordered by a compare function on one thread.
const COMPARE_ON_THREADS_FROM: usize = 1 << 14;

/// The buckets per thread. With more buckets than threads, a thread that is done
/// takes another one.
const BUCKETS_PER_THREAD: usize = 8;

/// The numbers a sample holds per bucket, to place the bounds of the buckets.
const SAMPLES_PER_BUCKET: usize = 16;

/// Positions one thread merges in one step of a merge that several threads share. The
/// split points of such a merge stand at multiples of this count of output positions.
const MERGE_BLOCK: usize = 1 << 12;

/// Fewer positions than this are merged by one thread, whatever the thread count.
const MERGE_ON_THREADS_FROM: usize = 4 * MERGE_BLOCK;

/// `sorted_positions` returns the positions of `strings` in ascending order. Equal
/// strings keep the order of their positions, so the sort is stable. It uses at most
/// `threads` threads.
pub fn sorted_positions(strings: &[&[u8]], threads: usize) -> Vec<u64> {
    let count = strings.len();
    if count < 2 {
        return (0..count as u64).collect();
    }
    let depth = shared_depth(strings.iter().copied(), 0);
    if threads < 2 || count < PARALLEL_FROM {
        let mut positions: Vec<u64> = (0..count as u64).collect();
        let mut numbers: Vec<u64> = strings
            .iter()
            .map(|string| number_at(string, depth))
            .collect();
        sort_group(strings, &mut numbers, &mut positions, depth);
        return positions;
    }
    sort_in_buckets(strings, depth, threads)
}

/// `sorted_positions_by` returns the positions `0..count` in the order `compares` gives
/// them, and it is stable: of two positions that `compares` calls equal, the one that
/// came first stands first. It uses at most `threads` threads.
///
/// `compares` need not be transitive. The sort only ever merges, and a merge asks one
/// question of two positions and does nothing else with the answer, so an order that no
/// key gives is sorted as well as an order that one does. A sort that drew a conclusion
/// from two answers of `compares` could stop on such an order.
pub fn sorted_positions_by(
    count: usize,
    threads: usize,
    compares: impl Fn(u64, u64) -> Ordering + Copy + Send + Sync,
) -> Vec<u64> {
    let mut positions: Vec<u64> = (0..count as u64).collect();
    ordered(&mut positions, threads, |one, two| compares(*one, *two));
    positions
}

/// `ordered` puts `items` in the order that `compares` gives them, and it is stable: of two
/// items that `compares` calls equal, the one that came first stands first. It uses at most
/// `threads` threads.
///
/// `compares` reads its whole answer out of the two items it is handed, and the items are
/// moved with the order. That is what keeps the sort to one array: no step of it reads a
/// second array by the place an item came from, so a comparison touches the bytes of the two
/// items and nothing else. [`sorted_positions_by`] says why an order that no key gives is
/// sorted as well as an order that one does.
pub fn ordered<Item: Copy + Send + Sync>(
    items: &mut [Item],
    threads: usize,
    compares: impl Fn(&Item, &Item) -> Ordering + Copy + Send + Sync,
) {
    let count = items.len();
    if count < 2 {
        return;
    }
    let threads = if count < COMPARE_ON_THREADS_FROM {
        1
    } else {
        threads.clamp(1, count)
    };
    let part = count.div_ceil(threads);
    let mut scratch = items.to_vec();
    if threads == 1 {
        order_run(items, &mut scratch, compares);
    } else {
        thread::scope(|scope| {
            for (part, scratch) in items.chunks_mut(part).zip(scratch.chunks_mut(part)) {
                scope.spawn(|| order_run(part, scratch, compares));
            }
        });
    }
    let mut width = part;
    while width < count {
        merge_pass(items, &mut scratch, width, threads, compares);
        merge_pass(&scratch, items, 2 * width, threads, compares);
        width *= 4;
    }
}

/// `order_run` puts `items` in the order that `compares` gives, using `scratch`,
/// which holds the same count of items.
fn order_run<Item: Copy + Send + Sync>(
    items: &mut [Item],
    scratch: &mut [Item],
    compares: impl Fn(&Item, &Item) -> Ordering + Copy + Send + Sync,
) {
    let passes = items.len().next_power_of_two().trailing_zeros() as usize;
    let mut width = 1;
    for pass in 0..passes {
        if pass % 2 == 0 {
            merge_pass(items, scratch, width, 1, compares);
        } else {
            merge_pass(scratch, items, width, 1, compares);
        }
        width *= 2;
    }
    // An even pass ends in `scratch`, which holds the whole ordered run then and
    // nothing else. Merging a run as wide as the chunk copies it back and asks
    // nothing of `compares`.
    if passes % 2 == 1 {
        merge_pass(scratch, items, items.len(), 1, compares);
    }
}

/// `merge_pass` merges every two runs of `width` items of `source` into `target`,
/// which holds the same count of items. `threads` counts the calling thread among
/// those the pass may use.
fn merge_pass<Item: Copy + Send + Sync>(
    source: &[Item],
    target: &mut [Item],
    width: usize,
    threads: usize,
    compares: impl Fn(&Item, &Item) -> Ordering + Copy + Send + Sync,
) {
    if threads < 2 || source.len() < MERGE_ON_THREADS_FROM {
        for (source, target) in source.chunks(2 * width).zip(target.chunks_mut(2 * width)) {
            let (left, right) = source.split_at(width.min(source.len()));
            merge(left, right, target, compares);
        }
        return;
    }
    merge_on_threads(source, target, width, threads, compares);
}

/// The two source runs of one block of a merge that several threads share, and the
/// count of positions each of them hands to that block.
struct Block {
    /// Where the part of the left run this block writes starts in `source`.
    left: usize,
    /// Where the part of the right run this block writes starts in `source`.
    right: usize,
    /// The count of positions the block takes from each of the two runs.
    parts: (usize, usize),
}

/// `merge_on_threads` merges every two runs of `width` positions of `source` into
/// `target` on `threads` threads.
///
/// Each thread writes one block of the output, which is a part of one merge of two
/// runs. Where a block ends is a split point between the two runs, and the blocks of a
/// run go in order of their output, so every split point of a run stands behind the one
/// before it as to both runs. The last block of a run takes what its blocks before it
/// left, so each position of both runs is written exactly once, whatever `compares`
/// answers. The two threads that share an edge of a block can both ask about a pair of
/// positions there.
fn merge_on_threads<Item: Copy + Send + Sync>(
    source: &[Item],
    target: &mut [Item],
    width: usize,
    threads: usize,
    compares: impl Fn(&Item, &Item) -> Ordering + Copy + Send + Sync,
) {
    let mut blocks: Vec<Block> = Vec::new();
    for (number, region) in source.chunks(2 * width).enumerate() {
        let left_len = width.min(region.len());
        let (left, right) = region.split_at(left_len);
        blocks.extend(split_runs(left, right, number * 2 * width, compares));
    }

    let mut work: Vec<(&mut [Item], Block)> = Vec::with_capacity(blocks.len());
    let mut free = target;
    for block in blocks {
        let (piece, rest) = free.split_at_mut(block.parts.0 + block.parts.1);
        free = rest;
        work.push((piece, block));
    }
    let workers = threads.min(work.len());
    let work = Mutex::new(work);
    let worker = || loop {
        let next = work.lock().unwrap_or_else(PoisonError::into_inner).pop();
        let Some((target, block)) = next else { break };
        let (left_len, right_len) = block.parts;
        merge(
            &source[block.left..block.left + left_len],
            &source[block.right..block.right + right_len],
            target,
            compares,
        );
    };
    if workers == 1 {
        worker();
        return;
    }
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(worker);
        }
    });
}

/// `split_runs` returns the blocks that write `left` and `right` in order, which start
/// at `start` in the source of the pass. A block holds `MERGE_BLOCK` items, except
/// the last block of the two runs, which holds what the blocks before it left.
fn split_runs<Item: Copy>(
    left: &[Item],
    right: &[Item],
    start: usize,
    compares: impl Fn(&Item, &Item) -> Ordering + Copy,
) -> Vec<Block> {
    let (left_len, right_len) = (left.len(), right.len());
    let mut blocks = Vec::new();
    let (mut taken_left, mut taken_right) = (0, 0);
    while taken_left + taken_right < left_len + right_len {
        let rest = left_len + right_len - taken_left - taken_right;
        // The last block takes what stands before it in both runs, so no position of
        // either run is left out and none is written twice.
        let (next_left, next_right) = if rest <= MERGE_BLOCK {
            (left_len, right_len)
        } else {
            let end = block_end(left, right, taken_left, taken_right, compares);
            (end, taken_left + taken_right + MERGE_BLOCK - end)
        };
        blocks.push(Block {
            left: start + taken_left,
            right: start + left_len + taken_right,
            parts: (next_left - taken_left, next_right - taken_right),
        });
        (taken_left, taken_right) = (next_left, next_right);
    }
    blocks
}

/// `block_end` returns the count of leading items of `left` that the blocks up to
/// and including the next one hold, given that the blocks before it hold `taken_left`
/// of `left` and `taken_right` of `right`, and that the next block holds `MERGE_BLOCK`
/// items. The answer stands within `MERGE_BLOCK` items of `taken_left`, so the
/// split points of a run rise with its blocks.
fn block_end<Item: Copy>(
    left: &[Item],
    right: &[Item],
    taken_left: usize,
    taken_right: usize,
    compares: impl Fn(&Item, &Item) -> Ordering,
) -> usize {
    let (left_len, right_len) = (left.len(), right.len());
    let end = taken_left + taken_right + MERGE_BLOCK;
    // The search only moves the split point forward, and it never takes more than the
    // block holds from `left`, so both split points stay within their run.
    let mut low = taken_left.max(end.saturating_sub(right_len));
    let mut high = (taken_left + MERGE_BLOCK).min(left_len);
    while low < high {
        let middle = low + (high - low) / 2;
        let taken_right_of_middle = end - middle;
        // The next position of `left` belongs before the last position taken from
        // `right`, so the block has to take more of `left`.
        let few = taken_right_of_middle > 0
            && middle < left_len
            && compares(&left[middle], &right[taken_right_of_middle - 1]) != Ordering::Greater;
        if few {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

/// `merge` writes the two ordered runs `left` and `right` of items into `target`,
/// which holds place for both. An item of `left` goes first when the two compare
/// equal, so the merge keeps the input order.
fn merge<Item: Copy>(
    mut left: &[Item],
    mut right: &[Item],
    target: &mut [Item],
    compares: impl Fn(&Item, &Item) -> Ordering,
) {
    for slot in target {
        *slot = match (left.first(), right.first()) {
            (Some(one), Some(two)) if compares(one, two) == Ordering::Greater => {
                right = &right[1..];
                *two
            }
            (Some(one), _) => {
                left = &left[1..];
                *one
            }
            (None, Some(two)) => {
                right = &right[1..];
                *two
            }
            (None, None) => break,
        };
    }
}

/// `number_at` returns the 8 bytes of `string` from `depth` on as a number whose order
/// is the order of those bytes. Zeros stand for the bytes past the end of the string.
fn number_at(string: &[u8], depth: usize) -> u64 {
    let rest = &string[depth.min(string.len())..];
    match rest.first_chunk::<NUMBER_BYTES>() {
        Some(&chunk) => u64::from_be_bytes(chunk),
        None => {
            let mut bytes = [0; NUMBER_BYTES];
            bytes[..rest.len()].copy_from_slice(rest);
            u64::from_be_bytes(bytes)
        }
    }
}

/// `shared_length` returns the count of bytes that `a` and `b` start with alike.
fn shared_length(a: &[u8], b: &[u8]) -> usize {
    let limit = a.len().min(b.len());
    let mut length = 0;
    while length + NUMBER_BYTES <= limit
        && a[length..length + NUMBER_BYTES] == b[length..length + NUMBER_BYTES]
    {
        length += NUMBER_BYTES;
    }
    while length < limit && a[length] == b[length] {
        length += 1;
    }
    length
}

/// `shared_depth` returns how many bytes every string of `strings` start with alike, given
/// that they share the first `depth` bytes. `strings` holds at least one string, and every
/// string of it is at least `depth` bytes long.
fn shared_depth<'a>(mut strings: impl Iterator<Item = &'a [u8]>, depth: usize) -> usize {
    let first = &strings.next().expect("at least one string")[depth..];
    let mut shared = first.len();
    for other in strings {
        if shared == 0 {
            break;
        }
        shared = shared_length(&first[..shared], &other[depth..]);
    }
    depth + shared
}

/// A part of the positions whose strings share their first `depth` bytes.
struct Group {
    start: usize,
    end: usize,
    depth: usize,
}

/// `sort_group` sorts `positions`, whose strings share their first `depth` bytes.
/// `numbers` holds the number of each of those strings at `depth`, in the order of
/// `positions`.
fn sort_group(strings: &[&[u8]], numbers: &mut [u64], positions: &mut [u64], depth: usize) {
    let compare = |depth: usize| {
        move |&a: &u64, &b: &u64| {
            strings[a as usize][depth..]
                .cmp(&strings[b as usize][depth..])
                .then(a.cmp(&b))
        }
    };
    if positions.len() <= COMPARE_AT_MOST {
        positions.sort_unstable_by(compare(depth));
        return;
    }
    let mut pending = vec![Group {
        start: 0,
        end: positions.len(),
        depth,
    }];
    while let Some(Group { start, end, depth }) = pending.pop() {
        let numbers_of_group = &mut numbers[start..end];
        let group = &mut positions[start..end];
        sort_kv_unstable(numbers_of_group, group);
        let next = depth + NUMBER_BYTES;
        let mut run_start = 0;
        let mut deeper = Vec::new();
        for run in numbers_of_group.chunk_by(|a, b| a == b) {
            let range = run_start..run_start + run.len();
            run_start = range.end;
            let members = &mut group[range.clone()];
            if members.len() <= COMPARE_AT_MOST {
                members.sort_unstable_by(compare(depth));
                continue;
            }
            // A string that ends within the number is a prefix of every longer string
            // with the same number, so it comes first, and the shortest of them leads.
            members.sort_unstable_by_key(|&position| {
                (strings[position as usize].len().min(next + 1), position)
            });
            let ended =
                members.partition_point(|&position| strings[position as usize].len() <= next);
            if members.len() - ended > 1 {
                let depth = shared_depth(
                    members[ended..]
                        .iter()
                        .map(|&position| strings[position as usize]),
                    next,
                );
                deeper.push(Group {
                    start: start + range.start + ended,
                    end: start + range.end,
                    depth,
                });
            }
        }
        for group in deeper {
            for (number, &position) in numbers[group.start..group.end]
                .iter_mut()
                .zip(&positions[group.start..group.end])
            {
                *number = number_at(strings[position as usize], group.depth);
            }
            pending.push(group);
        }
    }
}

/// `sort_in_buckets` splits the strings, which share their first `depth` bytes, into
/// buckets of rising numbers, and sorts the buckets on `threads` threads. Equal
/// numbers fall into one bucket, so no two buckets need to be merged.
fn sort_in_buckets(strings: &[&[u8]], depth: usize, threads: usize) -> Vec<u64> {
    let count = strings.len();
    let part = count.div_ceil(threads);
    let mut numbers = vec![0u64; count];
    thread::scope(|scope| {
        for (numbers, strings) in numbers.chunks_mut(part).zip(strings.chunks(part)) {
            scope.spawn(move || {
                for (number, string) in numbers.iter_mut().zip(strings) {
                    *number = number_at(string, depth);
                }
            });
        }
    });

    let wanted = threads * BUCKETS_PER_THREAD;
    let step = (count / (wanted * SAMPLES_PER_BUCKET)).max(1);
    let mut sample: Vec<u64> = numbers.iter().step_by(step).copied().collect();
    sample.sort_unstable();
    let mut bounds: Vec<u64> = (1..wanted)
        .map(|bucket| sample[bucket * sample.len() / wanted])
        .collect();
    bounds.dedup();
    let buckets = bounds.len() + 1;

    // The bucket of each string, and how many strings of each part go to each bucket.
    let mut bucket_of = vec![0u16; count];
    let counts: Vec<Vec<usize>> = thread::scope(|scope| {
        let bounds = &bounds;
        let workers: Vec<_> = bucket_of
            .chunks_mut(part)
            .zip(numbers.chunks(part))
            .map(|(bucket_of, numbers)| {
                scope.spawn(move || {
                    let mut counts = vec![0; buckets];
                    for (bucket, &number) in bucket_of.iter_mut().zip(numbers) {
                        let found = bounds.partition_point(|&bound| bound <= number);
                        *bucket = found as u16;
                        counts[found] += 1;
                    }
                    counts
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| joined(worker.join()))
            .collect()
    });

    // Every part writes into a slice of each bucket that is its own.
    let mut placed_numbers = vec![0u64; count];
    let mut positions = vec![0u64; count];
    let sizes: Vec<usize> = (0..buckets)
        .map(|bucket| counts.iter().map(|counts| counts[bucket]).sum())
        .collect();
    {
        let mut slices: Vec<Vec<(&mut [u64], &mut [u64])>> =
            counts.iter().map(|_| Vec::with_capacity(buckets)).collect();
        let mut free_numbers = &mut placed_numbers[..];
        let mut free_positions = &mut positions[..];
        for bucket in 0..buckets {
            for (slices, counts) in slices.iter_mut().zip(&counts) {
                let (numbers, rest) =
                    std::mem::take(&mut free_numbers).split_at_mut(counts[bucket]);
                free_numbers = rest;
                let (positions, rest) =
                    std::mem::take(&mut free_positions).split_at_mut(counts[bucket]);
                free_positions = rest;
                slices.push((numbers, positions));
            }
        }
        thread::scope(|scope| {
            for (index, ((mut slices, bucket_of), numbers)) in slices
                .into_iter()
                .zip(bucket_of.chunks(part))
                .zip(numbers.chunks(part))
                .enumerate()
            {
                scope.spawn(move || {
                    let mut filled = vec![0; buckets];
                    let first = (index * part) as u64;
                    for (offset, (&bucket, &number)) in bucket_of.iter().zip(numbers).enumerate() {
                        let bucket = usize::from(bucket);
                        let (numbers, positions) = &mut slices[bucket];
                        numbers[filled[bucket]] = number;
                        positions[filled[bucket]] = first + offset as u64;
                        filled[bucket] += 1;
                    }
                });
            }
        });
    }

    {
        let mut work = Vec::with_capacity(buckets);
        let mut free_numbers = &mut placed_numbers[..];
        let mut free_positions = &mut positions[..];
        for &size in &sizes {
            let (numbers, rest) = std::mem::take(&mut free_numbers).split_at_mut(size);
            free_numbers = rest;
            let (positions, rest) = std::mem::take(&mut free_positions).split_at_mut(size);
            free_positions = rest;
            work.push((numbers, positions));
        }
        // The largest bucket is taken first, so that no thread starts it last.
        work.sort_unstable_by_key(|(numbers, _)| numbers.len());
        let work = Mutex::new(work);
        thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    loop {
                        let next = work.lock().unwrap_or_else(PoisonError::into_inner).pop();
                        let Some((numbers, positions)) = next else {
                            break;
                        };
                        sort_group(strings, numbers, positions, depth);
                    }
                });
            }
        });
    }
    positions
}

/// `joined` returns the value of a thread that ended, and passes its panic on.
fn joined<T>(ended: thread::Result<T>) -> T {
    ended.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sortnet_testkit::Rng;
    use sortnet_testkit::timing::SEED;

    /// `draw` returns `count` strings of `alphabet`, each `shortest` to `longest` bytes
    /// long, after the bytes of `prefix`.
    fn draw(
        count: usize,
        prefix: &[u8],
        alphabet: &[u8],
        shortest: usize,
        longest: usize,
    ) -> Vec<Vec<u8>> {
        let mut rng = Rng::new(SEED);
        let mut below = |limit: usize| (rng.next_u64() % limit as u64) as usize;
        (0..count)
            .map(|_| {
                let length = shortest + below(longest - shortest + 1);
                let mut string = prefix.to_vec();
                string.extend((0..length).map(|_| alphabet[below(alphabet.len())]));
                string
            })
            .collect()
    }

    /// `check` compares the sort with the stable sort of the standard library.
    fn check(strings: &[Vec<u8>], what: &str) {
        let strings: Vec<&[u8]> = strings.iter().map(Vec::as_slice).collect();
        let mut expected: Vec<u64> = (0..strings.len() as u64).collect();
        expected.sort_by_key(|&position| strings[position as usize]);
        for threads in [1, 2, 7] {
            assert!(
                sorted_positions(&strings, threads) == expected,
                "{what}, {} strings, {threads} threads, seed {SEED:#x}",
                strings.len()
            );
        }
    }

    /// `ordered` moves the items it is handed, so an item stands where its own bytes put it.
    /// An item that carries its answer with it needs no second array to look that answer up.
    #[test]
    fn an_item_travels_with_the_order_of_its_own_bytes() {
        let strings = draw(2_000, b"", b"ab\0", 0, 6);
        for threads in [1, 2, 7] {
            let mut items: Vec<(&[u8], usize)> = strings
                .iter()
                .enumerate()
                .map(|(place, string)| (string.as_slice(), place))
                .collect();
            let mut wanted = items.clone();
            wanted.sort_by_key(|&(string, _)| string);
            ordered(&mut items, threads, |one, two| one.0.cmp(two.0));
            assert_eq!(
                items, wanted,
                "the item stands beside the bytes that put it there, {threads} threads"
            );
            let mut places: Vec<usize> = items.iter().map(|&(_, place)| place).collect();
            places.sort_unstable();
            assert_eq!(
                places,
                (0..items.len()).collect::<Vec<_>>(),
                "every item stands exactly once, {threads} threads"
            );
        }
    }

    /// `ordered` leaves items that compare equal in the order they came, which is what the
    /// whole line of `ssort` rests on where its keys do not tell two lines apart.
    #[test]
    fn items_that_compare_equal_keep_the_order_they_came_in() {
        for threads in [1, 3, 8] {
            let mut items: Vec<(u8, u32)> = (0..30_000u32)
                .map(|place| (if place % 2 == 0 { b'a' } else { b'b' }, place))
                .collect();
            ordered(&mut items, threads, |one, two| one.0.cmp(&two.0));
            for &letter in b"ab" {
                let places: Vec<u32> = items
                    .iter()
                    .filter(|&&(key, _)| key == letter)
                    .map(|&(_, place)| place)
                    .collect();
                assert!(
                    places.windows(2).all(|two| two[0] < two[1]),
                    "the items of `{letter}` came in that order and stayed in it, {threads} \
                     threads"
                );
            }
        }
    }

    /// A compare that is not transitive still leaves every item in the array exactly once,
    /// which is the shape of the order of `-V`: what a line compares by depends on its partner.
    #[test]
    fn a_cycle_in_the_compare_still_leaves_every_item_once() {
        /// The compare of three kinds, each below the next, which is not transitive because no
        /// kind is below itself.
        fn cyclic(one: &(u8, u32), two: &(u8, u32)) -> Ordering {
            if one.0 == two.0 {
                Ordering::Equal
            } else if two.0 == (one.0 + 1) % 3 {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        }
        let count = 30_000usize;
        for threads in [1, 3, 8] {
            let mut items: Vec<(u8, u32)> = (0..count as u32)
                .map(|place| (place as u8 % 3, place))
                .collect();
            ordered(&mut items, threads, cyclic);
            let mut places: Vec<u32> = items.iter().map(|&(_, place)| place).collect();
            places.sort_unstable();
            assert_eq!(
                places,
                (0..count as u32).collect::<Vec<_>>(),
                "the cycle wrote every place exactly once, {threads} threads"
            );
        }
    }

    #[test]
    fn short_inputs() {
        check(&[], "none");
        check(&[b"a".to_vec()], "one");
        for count in [2, 31, 33, 200] {
            check(&draw(count, b"", b"ab\0", 0, 4), "short strings");
        }
    }

    #[test]
    fn zero_bytes_are_not_the_end_of_a_string() {
        check(&draw(40_000, b"", b"\0a", 0, 20), "zeros and a");
        check(&draw(5_000, b"", b"\0", 0, 40), "zeros only");
    }

    #[test]
    fn long_shared_prefixes() {
        check(
            &draw(40_000, &[b'p'; 100], b"abcdefgh", 0, 24),
            "one prefix",
        );
        check(&draw(40_000, b"", b"a", 0, 100), "prefixes of each other");
    }

    #[test]
    fn many_equal_strings() {
        check(&draw(40_000, b"", b"ab", 0, 3), "few distinct strings");
        check(
            &vec![b"the same line, longer than one number".to_vec(); 40_000],
            "one string",
        );
    }

    #[test]
    fn random_bytes() {
        let alphabet: Vec<u8> = (0..=255).collect();
        check(&draw(100_000, b"", &alphabet, 0, 40), "all bytes");
    }
}
