//! The check that the unit tests of the long-list sorts share: a sort under test answers
//! as the reference sort of testkit does, which holds the promise of the drop-in sort,
//! from every shape of input a long slice arrives in.

use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Order as Wanted, Rng, edge_input, expected};

use crate::dropin::Order;

/// `wanted_order` names `order` in the words of the reference sort.
pub(crate) fn wanted_order(order: Order) -> Wanted {
    match order {
        Order::Ascending => Wanted::Ascending,
        Order::Descending => Wanted::Descending,
    }
}

/// `check` sorts `input` with `sort` in `order` and compares the answer with the
/// reference sort. `sort` returns whether the sort sorted the slice, and a sort that
/// declines fails.
fn check<T: Element>(what: &str, input: &[T], order: Order, sort: fn(&mut [T], Order) -> bool) {
    let wanted = expected(input, wanted_order(order));
    let mut values = input.to_vec();
    assert!(
        sort(&mut values, order),
        "{what}: {} declined the sort of {} values",
        std::any::type_name::<T>(),
        input.len(),
    );
    assert!(
        values.len() == wanted.len() && values.iter().zip(&wanted).all(|(&a, &b)| T::same(a, b)),
        "{what} does not sort {} values of {} in {order:?} (seed {SEED:#X}):\n\
         input  {input:?}\nresult {values:?}",
        input.len(),
        std::any::type_name::<T>(),
    );
}

/// `check_shapes` sorts `length` values of `T` with `sort` from every shape of input:
/// random values, a few distinct values, one value, ordered and reversed values, an organ
/// pipe, and the edge values of the type.
pub(crate) fn check_shapes<T: Element>(
    rng: &mut Rng,
    length: usize,
    order: Order,
    sort: fn(&mut [T], Order) -> bool,
) {
    let random: Vec<T> = (0..length).map(|_| T::random(rng)).collect();
    check("random values", &random, order, sort);
    let few: Vec<T> = (0..length).map(|_| T::small(rng)).collect();
    check("few distinct values", &few, order, sort);
    let one = T::random(rng);
    check("equal values", &vec![one; length], order, sort);
    let mut ordered: Vec<T> = (0..length).map(|_| T::random(rng)).collect();
    T::reference(&mut ordered);
    check("ordered values", &ordered, order, sort);
    let mut reversed = ordered.clone();
    reversed.reverse();
    check("reversed values", &reversed, order, sort);
    let organ: Vec<T> = (0..length)
        .map(|place| ordered[place.min(length - 1 - place)])
        .collect();
    check("organ pipe values", &organ, order, sort);
    check("edge values", &edge_input::<T>(length, 1, 7), order, sort);
}
