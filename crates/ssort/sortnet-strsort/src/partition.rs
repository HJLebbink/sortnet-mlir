// The functions of this file follow the functions of `src/slice/sort.rs` of the crate `rayon`,
// release 1.12.0, one for one. That file of `rayon` follows the unstable sort of the Rust
// standard library. `rayon` is distributed under the MIT license or the Apache License,
// Version 2.0. The notice of the MIT license of `rayon` reads:
//
// Copyright (c) 2010 The Rust Project Developers
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software
// and associated documentation files (the "Software"), to deal in the Software without
// restriction, including without limitation the rights to use, copy, modify, merge, publish,
// distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
// BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

//! The sort that the reference calls when `-s` and `-u` are both off: the pattern defeating
//! quicksort that `rayon` runs behind `par_sort_unstable_by`.
//!
//! An order that no key gives has no answer of its own for a circle of lines: what the sort
//! leaves where depends on the pairs the sort asks, so a run of `-V` writes the bytes of the
//! reference only when it asks the same pairs in the same order. [`ordered_by_partitioning`]
//! asks them in the order of the reference, item for item, compare for compare, swap for swap.
//!
//! The thread count stands outside the walk. Two halves of a partition are handed to two
//! threads, and both halves are sorted either way, so the threads change who asks a question
//! and never which question is asked.

use std::cmp;
use std::thread;

/// The most items one insertion sort takes.
const MAX_INSERTION: usize = 20;

/// The most items that both halves of a partition may hold while one thread still sorts them
/// both itself.
const MAX_SEQUENTIAL: usize = 2000;

/// The count of items one block of [`partition_in_blocks`] reads.
const BLOCK: usize = 128;

/// The shortest slice whose pivot is drawn from the medians of three neighborhoods.
const SHORTEST_MEDIAN_OF_MEDIANS: usize = 50;

/// The count of swaps after which [`choose_pivot`] calls the slice descending.
const MAX_SWAPS: usize = 4 * 3;

/// The count of out-of-order pairs that [`partial_insertion_sort`] shifts.
const MAX_STEPS: usize = 5;

/// The shortest slice that [`partial_insertion_sort`] shifts at all.
const SHORTEST_SHIFTING: usize = 50;

/// The place of one out-of-order item of a block, which is a byte because a block holds
/// [`BLOCK`] items.
type Offset = u8;

/// `ordered_by_partitioning` puts `items` in the order that `less` gives them, on at most
/// `threads` threads, and it asks the same pairs, in the same order, as the unstable sort of
/// the reference.
///
/// The sort is not stable: two items that `less` calls equal stand wherever the walk leaves
/// the two, which is exactly what the reference writes for such a pair. `less` has to answer
/// the same for the same two items, and the walk reads no item except through `less`, so a
/// run of `-V` can hand the items over with the runs of a line beside them instead of walking
/// the bytes of the line again.
pub fn ordered_by_partitioning<Item: Copy + Send + Sync, Less>(
    items: &mut [Item],
    threads: usize,
    less: Less,
) where
    Less: Fn(&Item, &Item) -> bool + Copy + Send + Sync,
{
    if items.len() < 2 {
        return;
    }
    // The count of imbalanced partitions the walk may make before it sorts by heap instead:
    // the floor of the binary logarithm of the count of items, plus one.
    let limit = usize::BITS - items.len().leading_zeros();
    recurse(items, threads, less, None, limit);
}

/// `recurse` sorts `items` by `less`, given `pred` of the item that stands directly before
/// `items` in the whole text, which is None at the start of a run, and the `limit` of
/// imbalanced partitions left to `items`.
fn recurse<Item: Copy + Send + Sync, Less>(
    mut items: &mut [Item],
    threads: usize,
    less: Less,
    mut pred: Option<Item>,
    mut limit: u32,
) where
    Less: Fn(&Item, &Item) -> bool + Copy + Send + Sync,
{
    // True while the last partition cut the slice in half, at least as to one eighth.
    let mut was_balanced = true;
    // True while the last partition moved no item.
    let mut was_partitioned = true;

    loop {
        let len = items.len();

        if len <= MAX_INSERTION {
            if len >= 2 {
                insertion_sort_shift_left(items, 1, less);
            }
            return;
        }

        if limit == 0 {
            heapsort(items, less);
            return;
        }

        if !was_balanced {
            break_patterns(items);
            limit -= 1;
        }

        let (pivot, likely_sorted) = choose_pivot(items, less);

        if was_balanced && was_partitioned && likely_sorted && partial_insertion_sort(items, less) {
            return;
        }

        if let Some(before) = pred
            && !less(&before, &items[pivot])
        {
            // The pivot is as small as the item before the slice, so the slice starts with
            // a long run of equal items: cut that run off and go on behind it.
            let mid = partition_equal(items, pivot, less);
            items = &mut items[mid..];
            continue;
        }

        let (mid, was_p) = partition(items, pivot, less);
        was_balanced = cmp::min(mid, len - mid) >= len / 8;
        was_partitioned = was_p;

        let (left, rest) = items.split_at_mut(mid);
        let (pivot_item, right) = rest.split_at_mut(1);
        let pivot_value = pivot_item[0];

        if cmp::max(left.len(), right.len()) <= MAX_SEQUENTIAL {
            // The shorter half goes into a call of its own, and the longer half keeps this
            // loop, which is the tail recursion of the reference.
            if left.len() < right.len() {
                recurse(left, threads, less, pred, limit);
                items = right;
                pred = Some(pivot_value);
            } else {
                recurse(right, threads, less, Some(pivot_value), limit);
                items = left;
            }
        } else {
            // Both halves are sorted by calls of their own, which is what
            // `rayon_core::join` of the reference does. One thread count takes a thread for
            // one of the two calls, and another thread count makes both calls itself. The two
            // calls read disjoint halves, so the walk asks the same pairs either way.
            let half = (threads / 2).max(1);
            if threads < 2 {
                recurse(left, half, less, pred, limit);
                recurse(right, half, less, Some(pivot_value), limit);
            } else {
                thread::scope(|scope| {
                    scope.spawn(move || recurse(left, half, less, pred, limit));
                    recurse(right, half, less, Some(pivot_value), limit);
                });
            }
            break;
        }
    }
}

/// `insert_tail` inserts the last item of `items` into the sorted run before it.
fn insert_tail<Item: Copy, Less: Fn(&Item, &Item) -> bool + Copy>(items: &mut [Item], less: Less) {
    let last = items.len() - 1;
    if !less(&items[last], &items[last - 1]) {
        return;
    }
    let moved = items[last];
    // The place that the item being shifted leaves empty, which is filled by the next shift
    // and, at the end, by the inserted item.
    let mut hole = last - 1;
    items[hole + 1] = items[hole];
    let mut place = last.saturating_sub(2) as isize;
    while place >= 0 {
        if !less(&moved, &items[place as usize]) {
            break;
        }
        items[hole] = items[place as usize];
        hole = place as usize;
        place -= 1;
    }
    items[hole] = moved;
}

/// `insert_head` inserts the first item of `items` into the sorted run behind it.
fn insert_head<Item: Copy, Less: Fn(&Item, &Item) -> bool + Copy>(items: &mut [Item], less: Less) {
    if !less(&items[1], &items[0]) {
        return;
    }
    let moved = items[0];
    let mut hole = 1;
    items[0] = items[1];
    for place in 2..items.len() {
        if !less(&items[place], &moved) {
            break;
        }
        items[place - 1] = items[place];
        hole = place;
    }
    items[hole] = moved;
}

/// `insertion_sort_shift_left` sorts `items`, given that the first `offset` of them stand in
/// order already.
pub(crate) fn insertion_sort_shift_left<Item: Copy, Less: Fn(&Item, &Item) -> bool + Copy>(
    items: &mut [Item],
    offset: usize,
    less: Less,
) {
    for last in offset..items.len() {
        insert_tail(&mut items[..=last], less);
    }
}

/// `insertion_sort_shift_right` sorts `items`, given that the items from `offset` on stand in
/// order already.
fn insertion_sort_shift_right<Item: Copy, Less: Fn(&Item, &Item) -> bool + Copy>(
    items: &mut [Item],
    offset: usize,
    less: Less,
) {
    for last in (0..offset).rev() {
        insert_head(&mut items[last..], less);
    }
}

/// `partial_insertion_sort` shifts a few out-of-order items of `items` into place and returns
/// whether `items` stand in order afterwards. The shift costs a few compares, which is worth
/// it only for a slice that was nearly in order to begin with.
fn partial_insertion_sort<Item: Copy, Less: Fn(&Item, &Item) -> bool + Copy>(
    items: &mut [Item],
    less: Less,
) -> bool {
    let len = items.len();
    let mut place = 1;

    for _ in 0..MAX_STEPS {
        while place < len && !less(&items[place], &items[place - 1]) {
            place += 1;
        }
        if place == len {
            return true;
        }
        if len < SHORTEST_SHIFTING {
            return false;
        }
        items.swap(place - 1, place);
        if place >= 2 {
            insertion_sort_shift_left(&mut items[..place], place - 1, less);
            insertion_sort_shift_right(&mut items[..place], 1, less);
        }
    }
    false
}

/// `heapsort` sorts `items` by heap sort, which ends in at most this many compares per item
/// whatever the order of the items is.
fn heapsort<Item: Copy, Less: Fn(&Item, &Item) -> bool + Copy>(items: &mut [Item], less: Less) {
    // The heap holds the invariant that a parent is not less than either of its children.
    fn sift_down<Item: Copy, Less: Fn(&Item, &Item) -> bool + Copy>(
        items: &mut [Item],
        mut node: usize,
        less: Less,
    ) {
        loop {
            let mut child = 2 * node + 1;
            if child >= items.len() {
                break;
            }
            if child + 1 < items.len() && less(&items[child], &items[child + 1]) {
                child += 1;
            }
            if !less(&items[node], &items[child]) {
                break;
            }
            items.swap(node, child);
            node = child;
        }
    }

    for node in (0..items.len() / 2).rev() {
        sift_down(items, node, less);
    }
    for end in (1..items.len()).rev() {
        items.swap(0, end);
        sift_down(&mut items[..end], 0, less);
    }
}

/// `break_patterns` moves three items of `items` to the middle of it, which is what keeps a
/// slice that is already ordered in some way from being partitioned into one empty half and
/// one full half again and again. The places come from an xorshift generator seeded with the
/// count of items, so the same slice always gets the same three places.
fn break_patterns<Item: Copy>(items: &mut [Item]) {
    let len = items.len();
    if len < 8 {
        return;
    }
    let mut seed = len;
    let mut next = move || -> usize {
        // The generator of the "Xorshift RNGs" paper by George Marsaglia.
        if usize::BITS <= 32 {
            let mut r = seed as u32;
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            seed = r as usize;
        } else {
            let mut r = seed as u64;
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            seed = r as usize;
        }
        seed
    };
    let modulus = len.next_power_of_two();
    let middle = len / 4 * 2;
    for offset in 0..3 {
        let mut other = next() & (modulus - 1);
        if other >= len {
            other -= len;
        }
        items.swap(middle - 1 + offset, other);
    }
}

/// `choose_pivot` returns the place of the item that `items` is partitioned around, and
/// whether `items` stood in order before. The pivot is the median of the quarters of the
/// slice, drawn from the medians of three neighborhoods for a long slice.
fn choose_pivot<Item: Copy, Less: Fn(&Item, &Item) -> bool + Copy>(
    items: &mut [Item],
    less: Less,
) -> (usize, bool) {
    let len = items.len();
    let mut a = len / 4;
    let mut b = len / 4 * 2;
    let mut c = len / 4 * 3;
    let mut swaps = 0;

    if len >= 8 {
        let mut sort2 = |one: &mut usize, two: &mut usize| {
            if less(&items[*two], &items[*one]) {
                std::mem::swap(one, two);
                swaps += 1;
            }
        };
        let mut sort3 = |one: &mut usize, two: &mut usize, three: &mut usize| {
            sort2(one, two);
            sort2(two, three);
            sort2(one, two);
        };

        if len >= SHORTEST_MEDIAN_OF_MEDIANS {
            let mut sort_adjacent = |one: &mut usize| {
                let here = *one;
                sort3(&mut (here - 1), one, &mut (here + 1));
            };
            sort_adjacent(&mut a);
            sort_adjacent(&mut b);
            sort_adjacent(&mut c);
        }

        sort3(&mut a, &mut b, &mut c);
    }

    if swaps < MAX_SWAPS {
        (b, swaps == 0)
    } else {
        // So many swaps means that the slice runs down instead of up, and turning it around
        // is the way to partition it.
        items.reverse();
        (len - 1 - b, true)
    }
}

/// `partition` moves the items less than the item at `pivot` in front of the pivot and returns
/// the count of them, together with whether no item had to move.
fn partition<Item: Copy, Less: Fn(&Item, &Item) -> bool + Copy>(
    items: &mut [Item],
    pivot: usize,
    less: Less,
) -> (usize, bool) {
    items.swap(0, pivot);
    let moved = items[0];
    let rest = &mut items[1..];

    // The places of the first item that stands too far right, and of the last item that stands
    // too far left, read from the front and from the back of `rest`.
    let mut left = 0;
    let mut right = rest.len();
    while left < right && less(&rest[left], &moved) {
        left += 1;
    }
    while left < right && !less(&rest[right - 1], &moved) {
        right -= 1;
    }

    let mid = left + partition_in_blocks(&mut rest[left..right], &moved, less);
    let was_partitioned = left >= right;
    items.swap(0, mid);
    (mid, was_partitioned)
}

/// `partition_equal` moves the items equal to the item at `pivot` in front of the rest and
/// returns the count of them, which counts the pivot itself. No item of `items` is less than
/// the pivot, which is what the `pred` of [`recurse`] tells.
fn partition_equal<Item: Copy, Less: Fn(&Item, &Item) -> bool + Copy>(
    items: &mut [Item],
    pivot: usize,
    less: Less,
) -> usize {
    items.swap(0, pivot);
    let moved = items[0];
    let (head, rest) = items.split_at_mut(1);
    head[0] = moved;

    let len = rest.len();
    if len == 0 {
        return 0;
    }

    let mut left = 0;
    let mut right = len;
    loop {
        // The first item of `rest` that stands above the pivot.
        while left < right && !less(&moved, &rest[left]) {
            left += 1;
        }
        // The last item of `rest` before `right` that stands above the pivot.
        loop {
            right -= 1;
            if left >= right || !less(&moved, &rest[right]) {
                break;
            }
        }
        if left >= right {
            break;
        }
        rest.swap(left, right);
        left += 1;
    }

    // The count of items equal to the pivot inside `rest`, plus the pivot itself.
    left + 1
}

/// `partition_in_blocks` moves the items of `items` that are not less than `pivot` behind the
/// items that are, and returns the count of items that are less. The items are read in blocks
/// from both ends, and the out-of-order items of a pair of blocks are turned around in one
/// cycle, which is the partition of the BlockQuicksort paper.
fn partition_in_blocks<Item: Copy, Less: Fn(&Item, &Item) -> bool + Copy>(
    items: &mut [Item],
    pivot: &Item,
    less: Less,
) -> usize {
    // The block read from the left starts at `left`, and the block read from the right ends at
    // `right`. A block is read once, and the out-of-order items of it are moved out before the
    // block behind it is read.
    let mut left = 0usize;
    let mut block_left = BLOCK;
    let mut offsets_left = [0 as Offset; BLOCK];
    let mut start_left = 0usize;
    let mut end_left = 0usize;

    let mut right = items.len();
    let mut block_right = BLOCK;
    let mut offsets_right = [0 as Offset; BLOCK];
    let mut start_right = 0usize;
    let mut end_right = 0usize;

    loop {
        // Two blocks from both ends are read at full width until the two meet. Then the items
        // between them are divided between the two blocks.
        let done = right - left <= 2 * BLOCK;
        let mut rest = right - left;
        if done {
            if start_left < end_left || start_right < end_right {
                rest -= BLOCK;
            }
            if start_left < end_left {
                block_right = rest;
            } else if start_right < end_right {
                block_left = rest;
            } else {
                block_left = rest / 2;
                block_right = rest - block_left;
            }
        }

        if start_left == end_left {
            start_left = 0;
            end_left = 0;
            for read in 0..block_left {
                offsets_left[end_left] = read as Offset;
                end_left += usize::from(!less(&items[left + read], pivot));
            }
        }

        if start_right == end_right {
            start_right = 0;
            end_right = 0;
            for read in 0..block_right {
                offsets_right[end_right] = read as Offset;
                end_right += usize::from(less(&items[right - 1 - read], pivot));
            }
        }

        let count = cmp::min(end_left - start_left, end_right - start_right);
        if count > 0 {
            // The item at the front of the left block goes to the back of the right block, and
            // the items behind them follow in one cycle, which leaves the item read first
            // standing at the last place of the cycle.
            let at_left = |offset: usize| left + usize::from(offsets_left[offset]);
            let at_right = |offset: usize| right - 1 - usize::from(offsets_right[offset]);
            let saved = items[at_left(start_left)];
            items[at_left(start_left)] = items[at_right(start_right)];
            for _ in 1..count {
                start_left += 1;
                items[at_right(start_right)] = items[at_left(start_left)];
                start_right += 1;
                items[at_left(start_left)] = items[at_right(start_right)];
            }
            items[at_right(start_right)] = saved;
            start_left += 1;
            start_right += 1;
        }

        if start_left == end_left {
            left += block_left;
        }
        if start_right == end_right {
            right -= block_right;
        }
        if done {
            break;
        }
    }

    // One block is left with out-of-order items in it, because the blocks of the two sides
    // never hold the same count. Those items go to the far end of their own block.
    if start_left < end_left {
        while start_left < end_left {
            end_left -= 1;
            items.swap(left + usize::from(offsets_left[end_left]), right - 1);
            right -= 1;
        }
        right
    } else if start_right < end_right {
        while start_right < end_right {
            end_right -= 1;
            items.swap(left, right - 1 - usize::from(offsets_right[end_right]));
            left += 1;
        }
        left
    } else {
        left
    }
}
