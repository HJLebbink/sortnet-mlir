//! `sorted_positions_by` orders positions with a compare function instead of with a
//! key, so the compare may be one that no byte string gives. These runs are of the
//! library: they ask what a caller of the crate may count on.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashSet;

use sortnet_strsort::{sorted_positions, sorted_positions_by};
use sortnet_testkit::Rng;
use sortnet_testkit::timing::SEED;

/// The fewest positions that are ordered on more than one thread. A run below it takes
/// the one-thread path and a run at or above it takes the other, so the counts below
/// stand on both sides of it.
const PARALLEL: usize = 1 << 14;

/// The count of positions one thread merges in one step of a merge that several threads
/// share. Two runs of a pass are only shared between threads where they span more than
/// one such step, so the counts below reach well past a step.
const MERGE_BLOCK: usize = 1 << 12;

/// `keys` returns `count` drawn numbers, each of them repeated, to compare positions by.
fn keys(count: usize) -> Vec<u64> {
    let mut rng = Rng::new(SEED);
    (0..count)
        .map(|_| rng.next_u64() % (count as u64 / 4).max(1))
        .collect()
}

/// `draw` returns `count` strings of `alphabet`, each `shortest` to `longest` bytes long.
fn draw(count: usize, alphabet: &[u8], shortest: usize, longest: usize) -> Vec<Vec<u8>> {
    let mut rng = Rng::new(SEED);
    let mut below = |limit: usize| (rng.next_u64() % limit as u64) as usize;
    (0..count)
        .map(|_| {
            let length = shortest + below(longest - shortest + 1);
            (0..length)
                .map(|_| alphabet[below(alphabet.len())])
                .collect()
        })
        .collect()
}

/// `check_against_the_standard_sort` compares the order `sorted_positions_by` gives the
/// strings with the order of the stable sort of the standard library.
fn check_against_the_standard_sort(strings: &[Vec<u8>], what: &str) {
    let read = |one: u64, two: u64| strings[one as usize].cmp(&strings[two as usize]);
    let mut expected: Vec<u64> = (0..strings.len() as u64).collect();
    expected.sort_by_key(|&position| &strings[position as usize]);
    for threads in [1, 2, 7] {
        assert_eq!(
            sorted_positions_by(strings.len(), threads, read),
            expected,
            "{what}, {} strings, {threads} threads, seed {SEED:#x}",
            strings.len()
        );
    }
}

#[test]
fn positions_come_in_the_byte_order_of_the_strings_the_compare_reads() {
    check_against_the_standard_sort(&draw(300, b"ab\0", 0, 5), "short strings");
    check_against_the_standard_sort(&draw(300, b"a", 0, 40), "prefixes of each other");
    check_against_the_standard_sort(&draw(300, b"", 0, 0), "no string at all");
    for count in [PARALLEL, PARALLEL + 3, PARALLEL * 2 + 1] {
        check_against_the_standard_sort(&draw(count, b"abc\0", 0, 12), "past one thread");
    }
}

#[test]
fn a_compare_that_calls_every_pair_equal_leaves_every_position_where_it_stood() {
    for count in [0, 1, 2, 300, PARALLEL + 5] {
        let same = |_: u64, _: u64| Ordering::Equal;
        let wanted: Vec<u64> = (0..count as u64).collect();
        for threads in [1, 4] {
            assert_eq!(
                sorted_positions_by(count, threads, same),
                wanted,
                "{count} positions, {threads} threads"
            );
        }
    }
}

/// `three_are_in_a_ring` returns a compare over the positions that is not transitive:
/// position 0 is below 1, 1 is below 2, and 2 is below 0. No key gives such an order, so
/// a sort that read the answers of the compare against each other could not finish.
/// Every other pair keeps the order of the two positions.
fn three_are_in_a_ring() -> impl Fn(u64, u64) -> Ordering + Copy + Send {
    move |one, two| match (one, two) {
        (0, 1) | (1, 2) | (2, 0) => Ordering::Less,
        (1, 0) | (2, 1) | (0, 2) => Ordering::Greater,
        (one, two) => one.cmp(&two),
    }
}

#[test]
fn a_compare_that_is_not_transitive_ends_with_every_position_once() {
    for count in [3, 4, 300, PARALLEL + 9, MERGE_BLOCK * 24 + 5] {
        for threads in [1, 3, 8] {
            let ordered = sorted_positions_by(count, threads, three_are_in_a_ring());
            let mut once = ordered.clone();
            once.sort_unstable();
            let wanted: Vec<u64> = (0..count as u64).collect();
            assert_eq!(once, wanted, "count {count}, {threads} threads");
        }
    }
}

#[test]
fn a_merge_shared_between_threads_keeps_the_split_points_in_order() {
    // Two runs of a pass are shared only where they span more than one block, so these
    // counts give one shared merge several split points, which have to rise together
    // with the blocks. The keys repeat, so a merge that hands a position to two blocks
    // or leaves one out shows here, and so does one that is not stable.
    for count in [PARALLEL * 4 + 3, MERGE_BLOCK * 51 + 5] {
        let keys = keys(count);
        let read = |one: u64, two: u64| keys[one as usize].cmp(&keys[two as usize]);
        let mut expected: Vec<u64> = (0..count as u64).collect();
        expected.sort_by_key(|&position| keys[position as usize]);
        for threads in [1, 2, 3, 8] {
            assert_eq!(
                sorted_positions_by(count, threads, read),
                expected,
                "{count} positions, {threads} threads, seed {SEED:#x}"
            );
        }
    }
}

thread_local! {
    /// The pairs of one run that the compare was already asked about.
    static ASKED: RefCell<HashSet<(u64, u64)>> = RefCell::new(HashSet::new());
}

#[test]
fn the_compare_of_two_positions_is_asked_once_and_never_again() {
    // The sort only merges, so two positions meet in one merge at most. A sort that drew
    // a conclusion from two answers of the compare would ask again, and a compare that is
    // not transitive cannot be trusted to give the same answer twice.
    for count in [300, PARALLEL + 7] {
        ASKED.with(|asked| asked.borrow_mut().clear());
        let strings = draw(count, b"ab", 0, 6);
        let read = |one: u64, two: u64| {
            let pair = (one.min(two), one.max(two));
            let fresh = ASKED.with(|asked| asked.borrow_mut().insert(pair));
            assert!(fresh, "the pair {pair:?} is asked twice, count {count}");
            strings[one as usize].cmp(&strings[two as usize])
        };
        let ordered = sorted_positions_by(count, 1, read);
        let mut expected: Vec<u64> = (0..count as u64).collect();
        expected.sort_by_key(|&position| &strings[position as usize]);
        assert_eq!(ordered, expected, "count {count}");
    }
}

#[test]
fn the_key_sort_and_the_compare_sort_hand_back_the_same_positions() {
    // The byte sort and the compare sort are two paths to one order. On an input of
    // distinct strings they have to hand back the same positions.
    let strings = draw(PARALLEL + 11, b"abcdefghij", 8, 20);
    let read = |one: u64, two: u64| strings[one as usize].cmp(&strings[two as usize]);
    let by_key: Vec<&[u8]> = strings.iter().map(Vec::as_slice).collect();
    assert_eq!(
        sorted_positions(&by_key, 4),
        sorted_positions_by(strings.len(), 4, read),
        "seed {SEED:#x}"
    );
}
