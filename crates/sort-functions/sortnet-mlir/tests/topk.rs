//! Every generated top-k function of design decision D24 hands back the values that
//! the reference sort keeps at one end of the sort. A function takes one aligned
//! array read-only and writes the `k` answers of the function into an array of the
//! caller's own, in any order. The check sorts the answer and compares the answer
//! with the `k` values that the reference holds at the end of the sort that the
//! function names. The largest form of a shape
//! answers with the `k` largest of the input. The smallest form applies that
//! network with every compare the other way round and answers with the `k` smallest.
//! One shape has a listing per CPU feature set of the family that pays for the
//! listing, and the generated list names the feature sets, so one set of checks runs the
//! listing of each feature set.
//!
//! The inputs are the edge values of the type, an
//! input where one value fills the array, an input in order, the reverse of an input,
//! an input whose `k` answers all stand in the first register, a random input, and a
//! small random input. The edge values carry the quiet NaNs and both zeros for the
//! floats, which the order of `total_cmp` puts above every number and below the
//! negatives (design decision D3), and the smallest and largest number for the
//! integers.
//!
//! Two further checks hold the promise of the form beyond the answer: the function
//! leaves the array that the function reads exactly as the caller left the array, and
//! writes nothing outside the `k` values given to the function, which the guard values
//! around the answer catch.
//!
//! The pointer form and the multi form stand at the AVX-512 feature set alone, so the module
//! [`masked`] checks both forms where the build holds the listings of x86-64.

use sortnet_mlir::Aligned;
use sortnet_testkit::guard::Guarded;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, End, RANDOM_INPUTS, Rng, Shapes, agree, inputs, keeps, kept};

/// The kinds of input the checks of the top-k family run. The answers of the shape
/// stand at the front of one input, which is where a network that reads only the
/// registers answers wrong.
const fn shapes(end: End, kept: usize) -> Shapes {
    Shapes {
        edges: true,
        kept_in_front: Some((end, kept)),
        zero_one: false,
    }
}

/// The top-k method of one function, which answers with `K` of the values that the function
/// reads from a `V`.
type TopK<V, T, const K: usize> = Box<dyn Fn(&V, &mut [T; K])>;

/// The top-k method of an aligned array at one CPU feature set, behind the name of the set.
type Listed<T, const N: usize, const K: usize> = (&'static str, TopK<Aligned<[T; N]>, T, K>);

/// `check` runs `top` on the `kind` input `read`, whose values `values` returns, and compares
/// the answer with `wanted`, the values that the reference sort keeps. The answer sits between
/// guard values, so a function that writes beside the answer moves a guard.
fn check<V: ?Sized, T: Element, const K: usize>(
    name: &str,
    kind: &str,
    top: &dyn Fn(&V, &mut [T; K]),
    read: &V,
    values: impl Fn(&V) -> &[T],
    wanted: &[T],
) {
    let input = values(read).to_vec();
    let mut buffer = Guarded::<T>::new(&mut Rng::new(SEED), K);
    top(read, buffer.answers::<K>());
    let answer = *buffer.answers::<K>();
    let context = || {
        format!(
            "{name} on the {kind} input of {} values (seed {SEED:#X}):\ninput  {input:?}\n\
             answer {answer:?}\nwanted {wanted:?}",
            input.len()
        )
    };
    let moved = buffer.first_moved();
    assert!(moved.is_none(), "a write beside the answer: {}", context());
    let left = agree(values(read), &input);
    assert!(left, "a write into the values of the caller: {}", context());
    assert!(keeps(&answer, wanted), "the wrong values: {}", context());
}

/// `run` checks one shape on every kind of input, at every feature set of the line
/// that the processor of the machine runs.
fn run<T: Element, const N: usize, const K: usize>(
    name: &str,
    end: End,
    functions: &[Listed<T, N, K>],
) {
    let inputs = inputs::<T, N>(&mut Rng::new(SEED), RANDOM_INPUTS, &shapes(end, K));
    for input in inputs {
        let wanted = kept::<T, K>(&input.values, end);
        let read = Aligned(input.values);
        for (which, top) in functions {
            let name = format!("{name} at {which}");
            check(&name, input.kind, &**top, &read, |read| &read.0, &wanted);
        }
    }
}

/// `topk_functions_at!` makes one test per generated function of the top-k family that
/// answers with the `K` values of `$end`, the end of the order that the listing keeps.
/// The line names the method of the
/// function, the type of the values, the length of the array, the count of values that
/// the function hands back, and the CPU feature sets that hold a listing of the
/// function, which
/// is every feature set of the family whose instructions compare the type and whose
/// registers pay for the shape. A feature set that the processor lacks is
/// reported, because the listing of the feature set then goes untested here. The `Sve2` token
/// runs the NEON listing wherever the choice of design decision D23 kept only that listing.
macro_rules! topk_functions_at {
    ($end:ident, $($method:ident, $ty:ty, $n:literal, $kept:literal, [$($feature_set:ident),* $(,)?];)*) => {$(
        #[test]
        fn $method() {
            // A shape whose listings all stand on the other architecture leaves the vector
            // unmutated.
            #[allow(unused_mut)]
            let mut functions: Vec<Listed<$ty, $n, $kept>> = Vec::new();
            $(sortnet_testkit::offer_at!(
                $feature_set, into functions, report stringify!($method),
                |token, name| (name, Box::new(move |values, out| token.$method(values, out)))
            );)*
            run(stringify!($method), End::$end, &functions);
        }
    )*};
}

/// `topk_functions!` makes the tests of [`topk_functions_at!`] for the family that
/// answers with the largest values.
macro_rules! topk_functions {
    ($($line:tt)*) => {
        topk_functions_at!(Largest, $($line)*);
    };
}

/// `topk_smallest_functions!` makes the tests of [`topk_functions_at!`] for the family
/// that answers with the smallest values.
macro_rules! topk_smallest_functions {
    ($($line:tt)*) => {
        topk_functions_at!(Smallest, $($line)*);
    };
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_functions.rs"
));

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/topk_smallest_functions.rs"
));

// `xtask/src/catalog/families.rs` names two more shapes in `TOPK_CHECKS`, which are rows of no
// family table. The counts reach the selection network of design decision D24, the listing
// of the network and the method of the token through one `k` that a row of the
// family takes, and a `k` that reached only part of that path would answer with the
// wrong values.
topk_functions! {
    topk_u32_64_k4, u32, 64, 4, [avx512];
    topk_u32_64_k16, u32, 64, 16, [avx512];
}

/// The check accepts the values of the end in any order, and refuses the values of the other
/// end and an answer with a value missing.
#[test]
fn the_check_refuses_a_wrong_answer() {
    let passes = |end, front: usize| {
        let read: Vec<u32> = (0..32).rev().collect();
        let top = move |values: &Vec<u32>, out: &mut [u32; 4]| {
            out.copy_from_slice(&values[front..front + 4]);
        };
        let wanted = kept::<u32, 4>(&read, end);
        let run = || check("a copy", "reversed", &top, &read, |read| read, &wanted);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_ok()
    };
    assert!(passes(End::Largest, 0) && passes(End::Smallest, 28));
    assert!(!passes(End::Largest, 28) && !passes(End::Smallest, 0));
    assert!(!passes(End::Largest, 1) && !passes(End::Smallest, 27));
}

/// The checks of the pointer form and of the multi form.
#[cfg(sortnet_asm_x86)]
mod masked {
    use sortnet_mlir::Avx512;
    use sortnet_testkit::guard::{Edge, Pages, first_moved};
    use sortnet_testkit::{Order, assert_refuses, drawn, draws, expected};

    use super::*;

    /// Random inputs per function and per length of the pointer form. The form runs at up to
    /// seven lengths of a shape, so the draws of one shape are the multiple of that.
    const POINTER_RANDOM_INPUTS: usize = 30;
    /// The counts of arrays the multi form runs at, zero included: a multi of none has
    /// no answer to write and no byte to read (design decision D17).
    const MULTI_COUNTS: [usize; 3] = [0, 1, 3];
    /// The multis per function and count.
    const MULTI_RANDOM_INPUTS: usize = 20;

    /// `token` returns the token of AVX-512, or reports that the processor leaves `name`
    /// untested.
    fn token(name: &str) -> Option<Avx512> {
        let token = Avx512::detect();
        if token.is_none() {
            eprintln!("no AVX-512: {name} is not run at that feature set");
        }
        token
    }

    /// `end_of` returns the end that a listing answers from, by the order in the line of the
    /// listing.
    fn end_of(order: Order) -> End {
        match order {
            Order::Ascending => End::Largest,
            Order::Descending => End::Smallest,
        }
    }

    /// `run_pointer` checks the pointer form of a shape of `n` values, which answers for a slice
    /// of the caller's own length (design decisions D21 and D4). The count of answers is the
    /// smallest length the method takes. One value more than twice the count of answers puts a
    /// single value in the register behind a full register at some shapes, and the length beside
    /// the largest is where a mask one lane too wide shows up. The slice ends at the last committed
    /// byte of a room of pages, so a read past the last value stops the run.
    fn run_pointer<T: Element, const K: usize>(
        name: &str,
        n: usize,
        end: End,
        top: &dyn Fn(&[T], &mut [T; K]),
    ) {
        let mut rng = Rng::new(SEED);
        let mut pages = Pages::reserve_beside::<T>(n, Edge::End);
        for length in [K, K + 1, 2 * K, 2 * K + 1, n / 2, n - 1, n] {
            if (K..=n).contains(&length) {
                for input in draws(&mut rng, length, POINTER_RANDOM_INPUTS, &shapes(end, K)) {
                    let wanted = kept::<T, K>(&input.values, end);
                    let values = pages.slice_at::<T>(length, Edge::End);
                    values.copy_from_slice(&input.values);
                    check(name, input.kind, top, &*values, |read| read, &wanted);
                }
            }
        }
    }

    /// The three methods of the multi form of one shape (design decision D17), each boxed: the
    /// arrays back to back, one aligned object per array, and the strided multi, whose arrays
    /// and whose answers stand at two strides of the caller.
    type Multi<T, const N: usize, const K: usize> = (
        Box<dyn Fn(&[[T; N]], &mut [[T; K]])>,
        Box<dyn Fn(&[Aligned<[T; N]>], &mut [[T; K]])>,
        Box<dyn Fn(&[T], usize, &mut [T], usize)>,
    );

    /// `check_answers` compares the answer of each array of a multi, `stride` values apart in
    /// `answers`, with what the reference sort keeps at `end` of the array.
    fn check_answers<T: Element, const N: usize, const K: usize>(
        name: &str,
        arrays: &[[T; N]],
        answers: &[T],
        stride: usize,
        end: End,
    ) {
        for (index, array) in arrays.iter().enumerate() {
            let wanted = kept::<T, K>(array, end);
            let answer = &answers[index * stride..][..K];
            assert!(
                keeps(answer, &wanted),
                "{name} keeps the wrong values for array {index} of the multi (seed {SEED:#X}):\n\
                 input  {array:?}\nanswer {:?}\nwanted {wanted:?}",
                expected(answer, Order::Ascending),
            );
        }
    }

    /// `run_multi` checks the three methods of the multi form of one shape at every count
    /// of arrays of [`MULTI_COUNTS`] and at two strides: every answer against the
    /// reference of the array behind the answer, the arrays left as the
    /// caller left the arrays, and nothing written beside an answer. The arrays of the
    /// back-to-back method end at the last committed byte of a room of pages, because the
    /// method loads whole blocks.
    fn run_multi<T: Element, const N: usize, const K: usize>(
        name: &str,
        end: End,
        (back_to_back, aligned, strided): Multi<T, N, K>,
    ) {
        let mut rng = Rng::new(SEED);
        for count in MULTI_COUNTS
            .into_iter()
            .flat_map(|count| [count; MULTI_RANDOM_INPUTS])
        {
            let arrays: Vec<[T; N]> = drawn(&mut rng, count, |rng| {
                std::array::from_fn(|_| T::random(rng))
            });
            let mut pages = Pages::reserve_beside::<[T; N]>(count, Edge::End);
            let packed = pages.slice_at::<[T; N]>(count, Edge::End);
            packed.copy_from_slice(&arrays);
            let apart: Vec<_> = arrays.iter().copied().map(Aligned).collect();
            let mut buffers = [(); 2].map(|()| Guarded::<T>::new(&mut rng, count * K));
            back_to_back(packed, buffers[0].windows(count));
            aligned(&apart, buffers[1].windows(count));
            let left = agree(packed.as_flattened(), arrays.as_flattened())
                && apart.iter().zip(&arrays).all(|(a, b)| agree(&a.0, b));
            assert!(left, "{name} wrote into the arrays (seed {SEED:#X})");
            for buffer in &buffers {
                let moved = buffer.first_moved();
                assert!(moved.is_none(), "{name} wrote beside the answers");
                check_answers::<T, N, K>(name, &arrays, buffer.between(), K, end);
            }

            // The strided method counts the arrays from the room that the caller gives,
            // so the two spans hold exactly `count` of each.
            let out_stride = K + 1;
            let room = |stride, width| count.checked_sub(1).map_or(0, |gaps| gaps * stride + width);
            for stride in [N, N + 2] {
                let mut values = drawn(&mut rng, room(stride, N), T::random);
                for (index, array) in arrays.iter().enumerate() {
                    values[index * stride..][..N].copy_from_slice(array);
                }
                let mut answers = drawn(&mut rng, room(out_stride, K), T::random);
                let before = (values.clone(), answers.clone());
                strided(&values, stride, &mut answers, out_stride);
                assert!(agree(&values, &before.0), "{name} wrote into the values");
                let spans: Vec<_> = (0..count)
                    .map(|at| at * out_stride..at * out_stride + K)
                    .collect();
                let moved = first_moved(&before.1, &answers, &spans);
                assert!(moved.is_none(), "{name} wrote beside the strided answers");
                check_answers::<T, N, K>(name, &arrays, &answers, out_stride, end);
            }
        }
    }

    /// `topk_pointer_functions!` makes one test per generated pointer form of the top-k
    /// family of design decision D21. The line names the method of the form, the type of the
    /// values, the largest count of values that the form reads, the count of
    /// values that the form hands back, the word of the end that the answers
    /// come from, and the CPU feature set of the masked listing. A form of another feature set
    /// matches no line.
    macro_rules! topk_pointer_functions {
        ($($method:ident, $ty:ty, $n:literal, $kept:literal, $order:ident, [avx512];)*) => {$(
            #[test]
            fn $method() {
                let Some(token) = token(stringify!($method)) else { return };
                run_pointer::<$ty, $kept>(
                    stringify!($method), $n, end_of(Order::$order),
                    &|values, out| token.$method(values, out),
                );
            }
        )*};
    }

    /// `topk_multi_functions!` makes one test per generated multi form of the top-k family
    /// of design decision D17. The line names the three methods, and then the columns of
    /// [`topk_pointer_functions!`].
    macro_rules! topk_multi_functions {
        ($($back:ident, $aligned:ident, $strided:ident, $ty:ty, $n:literal, $kept:literal,
          $order:ident, [avx512];)*) => {$(
            #[test]
            fn $back() {
                let Some(token) = token(stringify!($back)) else { return };
                let methods: Multi<$ty, $n, $kept> = (
                    Box::new(move |values, out| token.$back(values, out)),
                    Box::new(move |values, out| token.$aligned(values, out)),
                    Box::new(move |values, stride, out, out_stride| {
                        token.$strided(values, stride, out, out_stride)
                    }),
                );
                run_multi(stringify!($back), end_of(Order::$order), methods);
            }
        )*};
    }

    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../generated/rust/topk_pointer_functions.rs"
    ));

    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../generated/rust/topk_multi_functions.rs"
    ));

    /// The strided method refuses a stride with no room for an array, because two arrays
    /// would then share one run of values, and a stride with no room for an answer, because
    /// two answers would then be written over one another. The pointer form refuses more
    /// values than the listing was built for, which no read of the listing reaches, and fewer
    /// values than the answer holds. A multi method refuses a count of answers that differs from
    /// the count of arrays, and the message names the called method. The strided method refuses
    /// answers without room for every array.
    #[test]
    fn a_method_refuses_a_stride_without_room_and_a_wrong_count() {
        let Some(token) = token("a refusal") else {
            return;
        };
        for (call, words) in [
            (
                &(|values: &[u32], out: &mut [u32]| {
                    token.topk_u32_128_k4_multi_strided(values, 64, out, 4)
                }) as &dyn Fn(&[u32], &mut [u32]),
                "a stride of 64 values has no room for an array of 128 values",
            ),
            (
                &|values, out| token.topk_u32_128_k4_multi_strided(values, 128, out, 3),
                "a stride of 3 values has no room for an answer of 4 values",
            ),
            (
                &|values, out| {
                    token.topk_u32_128_k4_multi_strided(values, 128, &mut out[..3], 4);
                },
                "holds no room for 1 answers",
            ),
            (
                &|values, _| token.topk_u32_128_k4_ptr(values, &mut [0; 4]),
                "takes 4 to 128 values, and the caller gave 200",
            ),
            (
                &|values, _| token.topk_u32_128_k4_ptr(&values[..3], &mut [0; 4]),
                "takes 4 to 128 values, and the caller gave 3",
            ),
            (
                &|values, _| token.topk_u32_128_k4_multi(values.as_chunks().0, &mut []),
                "`topk_u32_128_k4_multi` writes one answer per array",
            ),
            (
                &|_, _| token.topk_u32_128_k4_multi_aligned(&[Aligned([0; 128])], &mut []),
                "`topk_u32_128_k4_multi_aligned` writes one answer per array",
            ),
        ] {
            assert_refuses(|| call(&[0; 200], &mut [0; 200]), words);
        }
    }
}
