//! The drop-in sort of design decision D21 returns exactly what Rust's own
//! unstable sort returns: `sort_unstable` for the integers, and sorting by
//! `total_cmp` for the floats, compared bit for bit (design decision D3). Every
//! element type, both orders and every length from 0 to 600 are checked, with
//! random values and with the edge values of the type. The lengths reach past
//! the largest generated size, which design decision D21 caps at 512, so the
//! lengths that go to Rust's sort are checked too. One check covers every length
//! from 0 to 513 with a guard value on either side of the slice, so a sort that
//! touches a place the caller does not own fails there.

use sortnet_mlir::{Order, SortElement, sort, sort_unstable};
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Order as Wanted, Rng, edge_input, expected};

/// Every length that a test sorts, from 0 to 600.
const MAX_LENGTH: usize = 600;
/// The lengths of the unaligned slice: the sizes that need padding and the
/// sizes beside the sizes, the lengths beside the switch length of a long-list sort,
/// and lengths past the largest generated size.
const UNALIGNED_LENGTHS: [usize; 17] = [
    0, 1, 2, 3, 5, 16, 17, 33, 100, 128, 129, 200, 256, 257, 512, 513, 600,
];
/// The lengths of the ordered and the reversed check: just below, at and just
/// above the sizes that need padding and the switch length of a long-list sort,
/// and past the largest generated size.
const ORDERED_LENGTHS: [usize; 17] = [
    0, 1, 2, 3, 4, 5, 16, 17, 32, 33, 128, 129, 256, 257, 512, 513, 600,
];
/// The largest length of the guarded check: one past the largest generated size,
/// which design decision D21 caps at 512.
const GUARDED_MAX_LENGTH: usize = 513;

/// The ten element types the drop-in sort takes, listed once. Each `every_type!`
/// call applies one check of the file to all ten types, which is how a type added
/// to the drop-in dispatcher joins every check of the file at once.
macro_rules! every_type {
    ($check:ident $(, $argument:expr)*) => {
        $check::<i8>($($argument),*);
        $check::<i16>($($argument),*);
        $check::<i32>($($argument),*);
        $check::<i64>($($argument),*);
        $check::<u8>($($argument),*);
        $check::<u16>($($argument),*);
        $check::<u32>($($argument),*);
        $check::<u64>($($argument),*);
        $check::<f32>($($argument),*);
        $check::<f64>($($argument),*);
    };
}

/// `wanted_order` names `order` in the words of `sortnet_testkit::expected`,
/// which holds the single definition of what the sort promises, the reference sort
/// and the reverse of the reference sort for a descending order (design decision D3).
fn wanted_order(order: Order) -> Wanted {
    match order {
        Order::Ascending => Wanted::Ascending,
        Order::Descending => Wanted::Descending,
    }
}

/// `draws` returns how many random inputs one length gets. A long slice costs
/// more and shows a wrong sort sooner, so the long lengths draw fewer inputs.
fn draws(length: usize) -> usize {
    match length {
        0..=32 => 50,
        33..=128 => 20,
        _ => 10,
    }
}

/// `assert_sorted` fails with the input that `what` did not sort and the seed the
/// run drew that input from, so that the run can be repeated.
fn assert_sorted<T: Element>(what: &str, input: &[T], values: &[T], expected: &[T]) {
    let same =
        values.len() == expected.len() && values.iter().zip(expected).all(|(&a, &b)| T::same(a, b));
    assert!(
        same,
        "{what} does not sort {} values of {} (seed {SEED:#X}):\n\
         input    {input:?}\nresult   {values:?}\nexpected {expected:?}",
        input.len(),
        std::any::type_name::<T>(),
    );
}

/// `check` sorts `input` with `sort` in `order`, and ascending with
/// `sort_unstable` too, comparing each result with the reference sort.
fn check<T: Element + SortElement>(order: Order, input: &[T]) {
    let want = expected(input, wanted_order(order));
    let mut values = input.to_vec();
    sort(&mut values, order);
    assert_sorted("sort", input, &values, &want);
    if let Order::Ascending = order {
        let mut values = input.to_vec();
        sort_unstable(&mut values);
        assert_sorted("sort_unstable", input, &values, &want);
    }
}

/// `run` checks one element type in one order over every length.
fn run<T: Element + SortElement>(order: Order) {
    let mut rng = Rng::new(SEED);
    for length in 0..=MAX_LENGTH {
        for _ in 0..draws(length) {
            let input: Vec<T> = (0..length).map(|_| T::random(&mut rng)).collect();
            check(order, &input);
            // A few different values, so that equal values are common.
            let input: Vec<T> = (0..length).map(|_| T::small(&mut rng)).collect();
            check(order, &input);
        }
        for start in [0, 1, 5] {
            check(order, &edge_input::<T>(length, start, 1));
        }
    }
}

/// `unaligned` sorts a slice that starts inside a larger `Vec`, so that the slice does
/// not start at a 64-byte boundary, and checks that the elements on either side of the slice
/// keep the values that the elements held before the sort.
fn unaligned<T: Element + SortElement>(order: Order, length: usize, rng: &mut Rng) {
    let guard = T::random(rng);
    let data: Vec<T> = (0..length).map(|_| T::random(rng)).collect();
    let mut whole: Vec<T> = Vec::with_capacity(length + 8);
    // The slice starts after the leading guard, and one element is at most 8
    // bytes, so one of the four leading places leaves the slice off a 64-byte
    // boundary. The capacity holds every element, so the buffer stays put.
    let base = whole.as_ptr().addr();
    let start = (1..=4)
        .find(|&lead| !(base + lead * std::mem::size_of::<T>()).is_multiple_of(64))
        .expect("a start that is not at a 64-byte boundary");
    whole.resize(start, guard);
    whole.extend_from_slice(&data);
    whole.push(guard);
    assert!(
        !whole[start..].as_ptr().addr().is_multiple_of(64),
        "the slice starts at a 64-byte boundary (seed {SEED:#X})"
    );
    let want = expected(&data, wanted_order(order));
    sort(&mut whole[start..start + length], order);
    assert_sorted(
        "sort of a slice that starts off a 64-byte boundary",
        &data,
        &whole[start..start + length],
        &want,
    );
    assert!(
        whole[..start].iter().all(|&value| T::same(value, guard)),
        "the sort wrote in front of the slice (seed {SEED:#X}): {whole:?}"
    );
    assert!(
        T::same(whole[start + length], guard),
        "the sort wrote behind the slice (seed {SEED:#X}): {whole:?}"
    );
}

/// `unaligned_every_type` runs the unaligned slice for every element type at
/// one length and in one order.
fn unaligned_every_type(order: Order, length: usize, rng: &mut Rng) {
    every_type!(unaligned, order, length, rng);
}

/// `ordered_input` returns `length` random values sorted ascending, which is
/// input that a sort sees when a caller sorts an array twice.
fn ordered_input<T: Element + SortElement>(length: usize, rng: &mut Rng) -> Vec<T> {
    let mut values: Vec<T> = (0..length).map(|_| T::random(rng)).collect();
    T::reference(&mut values);
    values
}

/// `ordered` sorts input that arrives already ordered, ascending, descending or
/// all one value, in both directions.
fn ordered<T: Element + SortElement>(length: usize, rng: &mut Rng) {
    let ascending = ordered_input::<T>(length, rng);
    check(Order::Ascending, &ascending);
    check(Order::Descending, &ascending);
    let descending = {
        let mut values = ascending.clone();
        values.reverse();
        values
    };
    check(Order::Ascending, &descending);
    check(Order::Descending, &descending);
    if let Some(&value) = ascending.first() {
        let equal = vec![value; length];
        check(Order::Ascending, &equal);
        check(Order::Descending, &equal);
    }
}

/// `ordered_every_type` runs the ordered input for every element type at one
/// length.
fn ordered_every_type(length: usize, rng: &mut Rng) {
    every_type!(ordered, length, rng);
}

/// `reversed` sorts one input both ways and checks that the descending result is
/// the ascending one reversed, which is what `sort` promises.
fn reversed<T: Element + SortElement>(length: usize, rng: &mut Rng) {
    let input: Vec<T> = (0..length).map(|_| T::random(rng)).collect();
    let mut ascending = input.clone();
    sort(&mut ascending, Order::Ascending);
    let mut descending = input.clone();
    sort(&mut descending, Order::Descending);
    descending.reverse();
    assert_sorted(
        "descending sort as the ascending one reversed",
        &input,
        &descending,
        &ascending,
    );
}

/// `reversed_every_type` runs that check for every element type at one length.
fn reversed_every_type(length: usize, rng: &mut Rng) {
    every_type!(reversed, length, rng);
}

/// The lengths above the largest generated size, which the guard of the long-list sort
/// reads before the split rounds or the counting sort take the slice. The residues of
/// one register of the widest type are spread over the lengths, because the guard walks the
/// slice a register of pairs at a time.
const GUARD_LENGTHS: [usize; 8] = [513, 576, 577, 639, 640, 1023, 1024, 1025];

/// `one_value_out_of_order` returns `length` values that read in ascending order except
/// for a single value that stands where the value does not belong, which breaks a pair at the
/// front of the slice, at the back of the slice, or in the middle of the slice. Every other
/// pair of neighbors stands in order, so the slice looks ordered to a guard that reads less of
/// the slice than the guard must.
fn one_value_out_of_order<T: Element + SortElement>(
    length: usize,
    rng: &mut Rng,
    where_: Where,
) -> Vec<T> {
    let mut values = ordered_input::<T>(length, rng);
    if length < 2 {
        return values;
    }
    match where_ {
        // The largest value moves in front of the smallest one, which breaks the first
        // pair alone.
        Where::Front => {
            let largest = values.pop();
            values.insert(0, largest.expect("the slice holds two values"));
        }
        // The smallest value moves behind the largest one, which breaks the last pair
        // alone.
        Where::Back => {
            let smallest = values.remove(0);
            values.push(smallest);
        }
        // Two values of the middle change places, which breaks two pairs there and leaves
        // every register that the guard reads before the two pairs in order.
        Where::Middle => {
            let middle = length / 2;
            if middle + 1 < length {
                values.swap(middle, middle + 1);
            }
        }
    }
    values
}

/// Where a single value that stands out of order breaks the order of the slice.
#[derive(Clone, Copy)]
enum Where {
    /// In the first pair of the slice.
    Front,
    /// In the last pair of the slice.
    Back,
    /// In a pair of the middle of the slice.
    Middle,
}

/// `out_of_order` checks a slice that reads in order except for one value, in both
/// orders. The sort may not trust what the guard reads: the slice must come out sorted
/// whatever the guard decided about the slice.
fn out_of_order<T: Element + SortElement>(length: usize, rng: &mut Rng) {
    for where_ in [Where::Front, Where::Back, Where::Middle] {
        let input = one_value_out_of_order::<T>(length, rng, where_);
        check(Order::Ascending, &input);
        check(Order::Descending, &input);
    }
}

/// `all_one_value` checks the slice of equal values, which reads in both orders at once:
/// the guard may answer that the slice needs no sort, and the guard may not write beside the
/// slice.
fn all_one_value<T: Element + SortElement>(length: usize, rng: &mut Rng) {
    for draw in 0..2 {
        let value = if draw == 0 {
            T::zero_one(false)
        } else {
            T::random(rng)
        };
        let input = vec![value; length];
        check(Order::Ascending, &input);
        check(Order::Descending, &input);
    }
}

/// `all_one_value_every_type` runs that check for every element type at one length.
fn all_one_value_every_type(length: usize, rng: &mut Rng) {
    every_type!(all_one_value, length, rng);
}

/// `long_ordered` checks the three shapes a long slice arrives in above the largest
/// generated size: in the order the caller asks for, in the opposite one, and in neither
/// because one value stands out of place.
fn long_ordered<T: Element + SortElement>(length: usize, rng: &mut Rng) {
    ordered::<T>(length, rng);
    out_of_order::<T>(length, rng);
}

/// `long_ordered_every_type` runs that check for every element type at one length.
fn long_ordered_every_type(length: usize, rng: &mut Rng) {
    every_type!(long_ordered, length, rng);
}

/// `too_short` checks that a slice of one value keeps the value and that an
/// empty slice stays empty, in both orders.
fn too_short<T: Element + SortElement>(rng: &mut Rng) {
    let wanted = T::random(rng);
    let mut single = vec![wanted];
    for order in [Order::Ascending, Order::Descending] {
        sort(&mut single, order);
        assert!(
            single.len() == 1 && T::same(single[0], wanted),
            "sort of one value changed it (seed {SEED:#X}): {single:?}"
        );
    }
    sort_unstable(&mut single);
    assert!(
        single.len() == 1 && T::same(single[0], wanted),
        "sort_unstable of one value changed it (seed {SEED:#X}): {single:?}"
    );
    let mut empty: Vec<T> = Vec::new();
    sort(&mut empty, Order::Descending);
    sort_unstable(&mut empty);
    assert!(
        empty.is_empty(),
        "sort wrote into an empty slice (seed {SEED:#X})"
    );
}

/// `too_short_every_type` runs that check for every element type.
fn too_short_every_type(rng: &mut Rng) {
    every_type!(too_short, rng);
}

/// `per_type!` writes one test per element type, each checking the drop-in sort
/// against Rust's own in both orders over every length. The body stands once; the
/// name of each test names the element type, so a failing test names the type that failed.
macro_rules! per_type {
    ($($test:ident, $ty:ty;)*) => {$(
        #[test]
        fn $test() {
            for order in [Order::Ascending, Order::Descending] {
                run::<$ty>(order);
            }
        }
    )*};
}

per_type!(
    the_drop_in_sort_returns_what_rusts_sort_returns_for_i8, i8;
    the_drop_in_sort_returns_what_rusts_sort_returns_for_i16, i16;
    the_drop_in_sort_returns_what_rusts_sort_returns_for_i32, i32;
    the_drop_in_sort_returns_what_rusts_sort_returns_for_i64, i64;
    the_drop_in_sort_returns_what_rusts_sort_returns_for_u8, u8;
    the_drop_in_sort_returns_what_rusts_sort_returns_for_u16, u16;
    the_drop_in_sort_returns_what_rusts_sort_returns_for_u32, u32;
    the_drop_in_sort_returns_what_rusts_sort_returns_for_u64, u64;
    the_drop_in_sort_returns_what_rusts_sort_returns_for_f32, f32;
    the_drop_in_sort_returns_what_rusts_sort_returns_for_f64, f64;
);

#[test]
fn a_slice_that_starts_off_a_64_byte_boundary_is_sorted_and_its_neighbours_keep_their_values() {
    let mut rng = Rng::new(SEED);
    for order in [Order::Ascending, Order::Descending] {
        for length in UNALIGNED_LENGTHS {
            unaligned_every_type(order, length, &mut rng);
        }
    }
}

/// A slice may go to a generated function of a size above the length of the slice, because the
/// picker of design decision D21 takes the cheapest listing among the sizes that hold
/// the slice. The mask of that listing is what keeps the two guards of `unaligned` intact, so
/// the check catches a listing that reads or writes beside the values that the caller owns at
/// every length the dispatcher sends to a generated sort.
#[test]
fn every_length_up_to_one_past_the_largest_generated_size_is_sorted_between_two_guards() {
    let mut rng = Rng::new(SEED);
    for order in [Order::Ascending, Order::Descending] {
        for length in 0..=GUARDED_MAX_LENGTH {
            unaligned_every_type(order, length, &mut rng);
        }
    }
}

#[test]
fn a_slice_that_arrives_ordered_is_sorted_at_every_size_that_needs_padding() {
    let mut rng = Rng::new(SEED);
    for length in ORDERED_LENGTHS {
        ordered_every_type(length, &mut rng);
    }
}

/// Every length above the largest generated size, of every type, in both orders, with
/// the slice arriving in the asked order, in the opposite one, all of one value, and with
/// one value out of place at the front, at the back, and in the middle. The ordered
/// shapes are what the guard of the long-list sort answers for alone, and the last three
/// shapes are what the guard must hand to the sort anyway.
#[test]
fn a_long_slice_that_arrives_ordered_is_sorted_at_every_length_above_the_largest_listing() {
    let mut rng = Rng::new(SEED);
    for length in GUARD_LENGTHS {
        long_ordered_every_type(length, &mut rng);
    }
}

/// Every length above the largest generated size, of every type, in both orders, with
/// the slice holding one value only: the slice reads in both orders at once, so the guard may
/// leave the slice where the slice stands.
#[test]
fn a_long_slice_of_equal_values_is_sorted_at_every_length_above_the_largest_listing() {
    let mut rng = Rng::new(SEED);
    for length in GUARD_LENGTHS {
        all_one_value_every_type(length, &mut rng);
    }
}

#[test]
fn the_descending_result_of_a_slice_is_its_ascending_result_reversed() {
    let mut rng = Rng::new(SEED);
    for length in ORDERED_LENGTHS {
        reversed_every_type(length, &mut rng);
    }
}

#[test]
fn a_slice_shorter_than_two_values_keeps_what_it_holds() {
    let mut rng = Rng::new(SEED);
    too_short_every_type(&mut rng);
}

/// Every generated size sorts a slice of the length of the size and of lengths shorter
/// than the length of the size, each slice starting off a 64-byte boundary and guarded on
/// either
/// side. The mask of the length is what lets the generated function move a
/// slice in place, so a listing that reads or writes past the values the caller
/// owns fails here (design decisions D4 and D21).
mod every_generated_size_sorts_a_slice_of_its_own_length_and_shorter_ones {
    use super::*;

    /// The lengths, of a listing of `size`, that a test sorts. A length below
    /// `size` leaves the mask of the length short of the last lane, which is
    /// what the aligned copy never asked of a listing.
    fn lengths(size: usize) -> Vec<usize> {
        [size, size - 1, size / 2, size / 3]
            .into_iter()
            .filter(|&length| length >= 2)
            .collect()
    }

    macro_rules! drop_in_functions {
        ($($method:ident, $ty:ty, $n:literal, $order:ident;)*) => {$(
            #[test]
            fn $method() {
                let mut rng = Rng::new(SEED);
                for length in lengths($n as usize) {
                    unaligned::<$ty>(Order::$order, length, &mut rng);
                }
            }
        )*};
    }

    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../generated/rust/drop_in_functions.rs"
    ));
}

// The two edges of a long slice. The slice ends at the last byte that the operating system
// committed, so an access past the end of the slice reaches a page that nothing committed, and
// a write before the start of the slice changes a byte of the fill. The check also starts a
// slice at the first committed byte of a room with a reserved page in front of the slice, so a
// read before the start of the slice reaches the reserved page too. A length at or above the
// switch length of the type goes to
// the quicksort of design decision D21, whose split stores whole registers; the two types
// of 8 bits go to the counting sort, whose runs write the whole slice out again. The
// short lengths are the lengths that a masked listing sorts: the listing moves the lanes of
// the slice alone and takes the lanes that the network of the listing needs beside the lanes
// of the slice from the filler of the listing, so no byte
// beside the slice may change there either (design decision D4).

#[cfg(sortnet_asm_x86)]
mod edge_of_the_long_slice {
    use super::*;
    use sortnet_testkit::guard::{Edge, Pages};

    /// The shortest length of the check: the stop length of the types whose split rounds
    /// take over before the largest generated size, so the walk holds the last length a
    /// generated listing finishes and every length the rounds take from there on.
    const SHORTEST: usize = 256;
    /// The longest length of the check. The block loop of a split takes 128 values of 32
    /// bits at a time, so the range holds every remainder of that count four times.
    const LONGEST: usize = 1_100;
    /// The shortest length of the short check: one value above the count that fills one
    /// register of the types of 32 bits, so the walk holds the lengths whose listing can end
    /// the vector of the listing in the middle of a register.
    const SHORTEST_SHORT: usize = 17;
    /// The longest length of the short check: two registers of the types of 16 bits, above
    /// which the lengths go to the listings of the next sizes.
    const LONGEST_SHORT: usize = 64;
    /// The byte that the fill leaves in every byte of the committed room that the slice does
    /// not own, and that no sort writes: a byte that a sort wrote stands out from the fill.
    /// The room is read one byte at a time, so a byte that a sort wrote beside the count of
    /// values stands out whatever width the type of the slice has.
    const FILL: u8 = 0xA5;

    /// What the room of a check holds before the sort runs the room: values drawn from the
    /// whole range of the type, or the drawn values already in ascending or in descending
    /// order, which are the two shapes that the guard of the long-list sort reads before the
    /// split rounds or the counting sort take the slice. The last two shapes hold one
    /// value throughout but for the values beside the copies, which are what the read of
    /// a part has to answer for.
    #[derive(Clone, Copy)]
    enum Shape {
        Random,
        Ascending,
        Descending,
        /// Every value of the slice is the value that sorts last of the type, but for the
        /// value that sorts first of the type, which stands at [`Place`]. A split on a pivot
        /// of
        /// the last value leaves behind a part of nothing but copies of the last value, which
        /// is the
        /// part that the rounds have to stop on, and a single part that holds the value beside
        /// the
        /// copies, which the rounds must not stop on.
        OneValue(Place),
        /// Every value of the slice is one draw from the middle of the range of the type,
        /// but for the value that sorts first of the type and the value that sorts last of the
        /// type, which stand at [`Place`] and at the mirror of the place of [`Place`]. The
        /// sample of such a
        /// slice is one value, so the read of the whole slice runs and has to answer that
        /// the slice is not one value, which is the answer that spends a round on the slice.
        SampleOfOneValue(Place),
    }

    /// Where the value beside the copies of one value stands: at the front of the slice,
    /// in the middle of the slice, or at the back of the slice. The read of a part walks the
    /// part
    /// one register at a time and ends on the last whole register inside the part, so the
    /// three places are the front,
    /// the middle, and the tail of the walk.
    #[derive(Clone, Copy)]
    enum Place {
        Front,
        Middle,
        Back,
    }

    impl Place {
        /// `of` returns the place inside a slice of `length` values.
        fn of(self, length: usize) -> usize {
            match self {
                Place::Front => 0,
                Place::Middle => length / 2,
                Place::Back => length - 1,
            }
        }
    }

    /// `the_two_ends` returns the value that sorts first and the value that sorts last of
    /// the type, which are the two ends of the edge values of [`Element::edges`] put in the
    /// order of the reference sort. For a float the two ends are the two patterns of NaN that
    /// the
    /// keys of design decision D3 put at the two ends of the order, not the infinities.
    fn the_two_ends<T: Element>() -> (T, T) {
        let mut edges = T::edges();
        T::reference(&mut edges);
        (edges[0], edges[edges.len() - 1])
    }

    /// The three shapes of a slice drawn from the whole range of the type.
    const DRAWN: [Shape; 3] = [Shape::Random, Shape::Ascending, Shape::Descending];

    /// `guarded` reserves one room for `length` values of one type, with a reserved page at
    /// `edge`, and sorts a slice of every shape of `shapes` in both orders there, each slice
    /// standing against that edge.
    fn guarded<T: Element + SortElement>(length: usize, edge: Edge, shapes: &[Shape]) {
        let mut pages = Pages::reserve_beside::<T>(length, edge);
        for order in [Order::Ascending, Order::Descending] {
            for &shape in shapes {
                sort_in_room::<T>(&mut pages, edge, length, order, shape);
            }
        }
    }

    /// `sort_in_room` draws `length` values of one type, lays the values against `edge` of
    /// the
    /// room that `pages` commits, and sorts the values in `order`. The check of the room
    /// compares the answer against
    /// the reference sort, and every byte of the room outside the slice against the fill.
    fn sort_in_room<T: Element + SortElement>(
        pages: &mut Pages,
        edge: Edge,
        length: usize,
        order: Order,
        shape: Shape,
    ) {
        let mut rng = Rng::new(SEED);
        let mut input: Vec<T> = (0..length).map(|_| T::random(&mut rng)).collect();
        match shape {
            Shape::Random => {}
            Shape::Ascending => T::reference(&mut input),
            Shape::Descending => {
                T::reference(&mut input);
                input.reverse();
            }
            Shape::OneValue(place) => {
                let (first, last) = the_two_ends::<T>();
                input = vec![last; length];
                input[place.of(length)] = first;
            }
            Shape::SampleOfOneValue(place) => {
                let (first, last) = the_two_ends::<T>();
                let middle = T::ordinary(&mut rng);
                input = vec![middle; length];
                input[place.of(length)] = first;
                input[length - 1 - place.of(length)] = last;
            }
        }
        pages.fill(FILL);
        let values = pages.slice_at::<T>(length, edge);
        values.copy_from_slice(&input);
        sort(values, order);
        assert_sorted(
            "sort of a slice whose edge stands on the last committed byte of its room",
            &input,
            values,
            &expected(&input, wanted_order(order)),
        );
        let start = values.as_ptr().addr();
        let written = start..start + length * std::mem::size_of::<T>();
        let outside = pages.untouched_outside::<u8>(std::slice::from_ref(&written), FILL);
        assert!(
            outside.is_none(),
            "the drop-in sort wrote where its caller owns no place: {length} values of {} \
             in the {order:?} order, at byte {outside:?} of the room beside its slice \
             (seed {SEED:#X})",
            std::any::type_name::<T>(),
        );
    }

    /// Every length from [`SHORTEST`] to [`LONGEST`], of every type with a long-list sort,
    /// in both orders and with every [`Shape`] of the input, with the slice ending at the
    /// last committed byte: the slice comes out sorted, no access passes the end of the
    /// slice, and no
    /// byte before the start of the slice changes.
    #[test]
    fn no_sort_of_a_long_slice_reaches_a_byte_beside_the_slice() {
        for length in SHORTEST..=LONGEST {
            every_type!(guarded, length, Edge::End, &DRAWN);
        }
    }

    /// Every length from [`SHORTEST`] to [`LONGEST`], of every type with a long-list sort,
    /// in both orders and with every [`Shape`] of the input, with the slice starting at
    /// the first committed byte and a reserved page in front of the slice: the sort reads no
    /// value before the start of the slice. A read of one value on the reserved page stops the
    /// run on the page,
    /// because nothing of the check ever touches the page.
    #[test]
    fn no_sort_of_a_long_slice_reads_a_byte_before_its_start() {
        for length in SHORTEST..=LONGEST {
            every_type!(guarded, length, Edge::Start, &DRAWN);
        }
    }

    /// Every length of [`SHORTEST`] to [`LONGEST`] at a stride of seven, of every type
    /// with a long-list sort, in both orders, with the slice holding one value throughout
    /// but for the values beside the copies at the front, the middle, and the back: the
    /// rounds stop on the part of copies of one value and do not stop on the part beside
    /// the part of copies, so the slice comes out sorted either way. A stride of seven is
    /// coprime with the
    /// width of every register, so the values beside the copies end at every remainder of
    /// a register length. The slice ends at the last committed byte in one check and starts
    /// at the first committed byte in the other check, so a read of a part that walked past
    /// the end of the part would change a byte of the fill or fault on the reserved page.
    #[test]
    fn the_rounds_stop_on_a_part_of_one_value_and_nowhere_else() {
        let shapes: Vec<Shape> = [Place::Front, Place::Middle, Place::Back]
            .into_iter()
            .flat_map(|place| [Shape::OneValue(place), Shape::SampleOfOneValue(place)])
            .collect();
        for length in (SHORTEST..=LONGEST).step_by(7) {
            every_type!(guarded, length, Edge::End, &shapes);
            every_type!(guarded, length, Edge::Start, &shapes);
        }
    }

    /// Every length from [`SHORTEST_SHORT`] to [`LONGEST_SHORT`], of every type, in both
    /// orders, with the slice ending at the last committed byte. A masked listing sorts the
    /// lengths, and the listing pads the vector of the listing with the filler of the listing,
    /// so a
    /// move that reaches one lane beside the slice changes a byte of the fill or faults on
    /// the reserved page behind the slice (design decision D4).
    #[test]
    fn no_sort_of_a_slice_of_a_masked_length_reaches_a_byte_beside_the_slice() {
        for length in SHORTEST_SHORT..=LONGEST_SHORT {
            every_type!(guarded, length, Edge::End, &[Shape::Random]);
        }
    }

    /// Every length from [`SHORTEST_SHORT`] to [`LONGEST_SHORT`], of every type, in both
    /// orders, with the slice starting at the first committed byte and a reserved page in
    /// front of the slice: the masked read takes the lanes of the slice alone, so the read
    /// takes no
    /// value before the start of the slice.
    #[test]
    fn no_sort_of_a_slice_of_a_masked_length_reads_a_byte_before_its_start() {
        for length in SHORTEST_SHORT..=LONGEST_SHORT {
            every_type!(guarded, length, Edge::Start, &[Shape::Random]);
        }
    }
}
