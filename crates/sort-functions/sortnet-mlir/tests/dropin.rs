//! The drop-in sort of design decision D21 returns exactly what Rust's own
//! unstable sort returns: `sort_unstable` for the integers, and sorting by
//! `total_cmp` for the floats, compared bit for bit (design decision D3). Every
//! element type, both orders and every length from 0 to 1,100 are checked. The lengths reach
//! past the largest generated size, which design decision D21 caps at 512, so the lengths that
//! go to the split rounds, to the counting sort and to Rust's sort are checked too.
//!
//! Each slice stands against both edges of a room of committed pages. The page beyond the edge
//! is reserved, so an access past the slice stops the run there, and a write on the other side
//! of the slice changes a byte that the check filled. A listing of a size above the length of
//! the slice moves the lanes of the slice alone, so no byte beside the slice may change there
//! either (design decision D4).

use sortnet_mlir::{Order, SortElement, sort_unstable, sort_unstable_with_order};
use sortnet_testkit::guard::{Edge, Pages};
use sortnet_testkit::key::PaddingKey;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Rng, agree, drawn, expected, misleading_shapes, shapes};

/// The longest length of a check. The block loop of a split takes 128 values of 32
/// bits at a time, so the lengths above the largest listing hold every remainder of that count
/// four times.
const LONGEST: usize = 1_100;

/// `draws` returns how many random inputs one length gets beside the shapes. A long slice
/// costs more and shows a wrong sort sooner, so the long lengths draw fewer inputs.
fn draws(length: usize) -> usize {
    match length {
        0..=32 => 50,
        33..=128 => 20,
        129..=600 => 5,
        _ => 0,
    }
}

/// `check` compares the answers of [`sort_unstable_with_order`] in both orders and of [`sort_unstable`] with the
/// reference sort.
fn check<T: Element + SortElement>(input: &[T]) {
    type Sort<T> = fn(&mut [T]);
    let sorts: [(&str, Order, Sort<T>); 3] = [
        ("sort_unstable_with_order", Order::Ascending, |values| {
            sort_unstable_with_order(values, Order::Ascending)
        }),
        ("sort_unstable_with_order", Order::Descending, |values| {
            sort_unstable_with_order(values, Order::Descending)
        }),
        ("sort_unstable", Order::Ascending, sort_unstable),
    ];
    for (name, order, sort) in sorts {
        let mut values = input.to_vec();
        sort(&mut values);
        let wanted = expected(input, order);
        assert!(
            agree(&values, &wanted),
            "{name} of {} values in {order:?} (seed {SEED:#X}):\n\
             input    {input:?}\nresult   {values:?}\nexpected {wanted:?}",
            input.len(),
        );
    }
}

/// `run` checks one element type over every length. The shapes that mislead a sort stand at
/// every length up to 64 and at every seventh length above. Seven is coprime with the lanes of
/// every register, so the lengths leave every remainder.
fn run<T: PaddingKey + SortElement>() {
    let mut rng = Rng::new(SEED);
    for length in 0..=LONGEST {
        for _ in 0..draws(length) {
            check(&drawn(&mut rng, length, T::random));
            check(&drawn(&mut rng, length, T::small));
        }
        let mut inputs = shapes::<T>(&mut rng, length);
        if length <= 64 || length.is_multiple_of(7) {
            inputs.extend(misleading_shapes(&mut rng, length));
        }
        let mut rooms = [Edge::End, Edge::Start].map(|edge| {
            let pages = Pages::reserve_beside::<T>(length, edge);
            (edge, pages)
        });
        for (shape, input) in &inputs {
            for order in [Order::Ascending, Order::Descending] {
                for (edge, pages) in &mut rooms {
                    pages.check_sort(*edge, shape, input, order, |values, order| {
                        sort_unstable_with_order(values, order);
                        true
                    });
                }
            }
        }
    }
}

/// `every_type!` writes one test per element type, so a failing test names the type.
macro_rules! every_type {
    ($($ty:ident)*) => {$(
        #[test]
        fn $ty() {
            run::<$ty>();
        }
    )*};
}
every_type!(i8 i16 i32 i64 isize u8 u16 u32 u64 usize f32 f64);
