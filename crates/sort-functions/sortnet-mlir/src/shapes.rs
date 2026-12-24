//! The check that the unit tests of the long-list sorts share: a sort under test answers
//! as the reference sort of testkit does, which holds the promise of the drop-in sort,
//! from every shape of input a long slice arrives in.

use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Rng, agree, expected, shapes};

use crate::dropin::Order;

/// `check_shapes` sorts every one of the [`shapes`] of `length` values of `T` with `sort` in
/// `order`. `sort` returns whether the sort sorted the slice, and a sort that declines fails.
pub(crate) fn check_shapes<T: Element>(
    rng: &mut Rng,
    length: usize,
    order: Order,
    sort: impl Fn(&mut [T], Order) -> bool,
) {
    for (shape, input) in shapes::<T>(rng, length) {
        let mut values = input.clone();
        let sorted = sort(&mut values, order);
        assert!(
            sorted && agree(&values, &expected(&input, order)),
            "{length} {shape} values of {} in {order:?}, sorted {sorted} (seed {SEED:#X}):\n\
             input  {input:?}\nresult {values:?}",
            std::any::type_name::<T>(),
        );
    }
}
