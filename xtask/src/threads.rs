//! Runs the independent pieces of one step on several threads.

use std::sync::atomic::{AtomicUsize, Ordering};

/// `at_most` returns the threads of one step: the cores of the machine or `cap`, whichever
/// is fewer.
pub(crate) fn at_most(cap: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(cap)
}

/// `in_order` returns `work(0)` to `work(pieces - 1)`, in that order. The threads pull the
/// next piece off one shared counter, so a caller with pieces of different cost puts the
/// dearest pieces first, and no thread stays alone with a dear piece at the end.
pub(crate) fn in_order<T: Send>(
    threads: usize,
    pieces: usize,
    work: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut made: Vec<(usize, T)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads.min(pieces))
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let at = next.fetch_add(1, Ordering::Relaxed);
                        if at >= pieces {
                            break done;
                        }
                        done.push((at, work(at)));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("a piece of work does not panic"))
            .collect()
    });
    made.sort_by_key(|(at, _)| *at);
    made.into_iter().map(|(_, made)| made).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The answers keep the order of the pieces, for fewer and for more pieces than threads.
    #[test]
    fn the_answers_stand_in_the_order_of_the_pieces() {
        for pieces in [0, 1, 3, 100] {
            let squares: Vec<usize> = (0..pieces).map(|at| at * at).collect();
            assert_eq!(in_order(4, pieces, |at| at * at), squares);
        }
    }
}
