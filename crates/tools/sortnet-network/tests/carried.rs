//! The carried apply of design decision D18: a network run on keys and on a second vector that
//! moves exactly as the keys move. The checks are the ones D18 names. The keys come out as the
//! plain apply leaves the keys. Each carried value travels with the key beside the value, which the
//! indices show. The inputs are the cases that show equal keys most often: every input of 0s and 1s
//! up to 16 keys, random input with many equal keys, random input without equal keys, and the edge
//! values of `f32` mapped as D3 does. A decision made at each position of a pair separately must
//! fail what the rule of D18 keeps.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::fmt::{Arguments, Debug};

use sortnet_network::{Network, Order, Rng, order_word};
use sortnet_testkit::carried::per_position;
use sortnet_testkit::data::{count, pair, sorter};
use sortnet_testkit::key::KeyDomain;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, edge_input};

/// The input counts of the `data/` sorters that the checks run.
const SIZES: [u16; 17] = [
    2, 4, 6, 8, 10, 12, 16, 17, 20, 24, 26, 32, 48, 52, 56, 64, 128,
];

/// `networks` returns the networks that the checks run, each beside the name of the network:
///
/// - Sorters of `data/`.
/// - Matrix networks of design decision D1 that the lowering runs, of 16, 64 and 128
///   positions. A layer of a matrix network exchanges whole registers, so the carried half
///   of such an exchange is the step a lowering forgets.
/// - The selection of the four largest of eight registers of four lanes.
fn networks() -> Vec<(String, Network)> {
    let files = SIZES.map(|inputs| {
        let name = format!("sort-{inputs:03}.txt");
        let network = sorter(&name).network().clone();
        (name, network)
    });
    let shapes = [
        ("sort-002.txt", 8),
        ("sort-004.txt", 16),
        ("sort-008.txt", 16),
    ];
    let shapes = shapes.map(|(name, lanes)| {
        let sorting = sorter(name).matrix(count(lanes)).expect("a matrix network");
        (format!("{name} x {lanes}"), sorting.network().clone())
    });
    let selection = sorter("sort-004.txt").selection(count(8), count(4));
    let selection = selection.expect("a selection").network().clone();
    let mut networks: Vec<_> = files.into_iter().chain(shapes).collect();
    networks.push(("4 of 8 x 4".to_string(), selection));
    networks
}

/// `crafted` returns the inputs of `length` keys that put equal keys where a
/// compare can least afford to move one of the keys wrongly.
fn crafted(length: usize) -> [(&'static str, Vec<u32>); 6] {
    let keys = |key: fn(usize, usize) -> usize| -> Vec<u32> {
        (0..length).map(|at| key(at, length) as u32).collect()
    };
    [
        ("ordered", keys(|at, _| at)),
        ("reversed", keys(|at, length| length - at)),
        ("all equal", keys(|_, _| 7)),
        (
            "two blocks",
            keys(|at, length| usize::from(at >= length / 2)),
        ),
        ("alternating", keys(|at, _| at % 2)),
        (
            "every third equal",
            keys(|at, _| if at % 3 == 0 { 5 } else { at }),
        ),
    ]
}

/// `random_cases` returns two random inputs of `length` keys: keys drawn from the
/// few values of `Element::small`, where equal keys are the rule, and keys of the
/// whole range, with no two keys equal.
fn random_cases(rng: &mut Rng, length: usize) -> [(&'static str, Vec<u32>); 2] {
    let equal = (0..length).map(|_| u32::small(rng)).collect();
    let mut drawn = BTreeSet::new();
    while drawn.len() < length {
        drawn.insert(u32::random(rng));
    }
    let mut distinct: Vec<u32> = drawn.into_iter().collect();
    rng.shuffle(&mut distinct);
    [("many equal keys", equal), ("distinct keys", distinct)]
}

/// `zero_one` returns the input of `length` 0s and 1s that `number` names,
/// position by position.
fn zero_one(number: u64, length: usize) -> Vec<u32> {
    (0..length).map(|at| ((number >> at) & 1) as u32).collect()
}

/// `plain_apply` returns `input` as the plain `Network::apply` leaves the input in
/// `order`. The plain apply runs the ascending order, so a descending run uses the
/// compares over keys read the other way round, which is what `Reverse` makes of
/// the keys.
fn plain_apply<K: Ord + Copy>(network: &Network, input: &[K], order: Order) -> Vec<K> {
    match order {
        Order::Ascending => {
            let mut keys = input.to_vec();
            network.apply(&mut keys);
            keys
        }
        Order::Descending => {
            let mut keys: Vec<Reverse<K>> = input.iter().copied().map(Reverse).collect();
            network.apply(&mut keys);
            keys.into_iter().map(|Reverse(key)| key).collect()
        }
    }
}

/// `holds_every_position` says whether `carried` holds every position of the array once.
fn holds_every_position(carried: &[usize]) -> bool {
    let mut positions = carried.to_vec();
    positions.sort_unstable();
    positions.into_iter().eq(0..carried.len())
}

/// `carries` runs `network` on `input` in both orders, with the positions of the input as the
/// carried values, and checks what design decision D18 promises. The keys are the keys of the
/// plain apply. The carried vector holds every position once, so no value was copied or lost.
/// The key at each position entered beside the carried position. `carries` hands the order and
/// the carried vector to `more`, and `case` names the run in a failure.
fn carries<K: Ord + Copy + Debug>(
    network: &Network,
    input: &[K],
    case: Arguments<'_>,
    more: impl Fn(Order, &[usize]),
) {
    for order in [Order::Ascending, Order::Descending] {
        let mut keys = input.to_vec();
        let mut carried: Vec<usize> = (0..input.len()).collect();
        network.apply_carried(&mut keys, &mut carried, order);
        let word = order_word(order);
        let plain = plain_apply(network, input, order);
        assert_eq!(keys, plain, "{case}, {word}, seed {SEED:#X}");
        assert!(
            holds_every_position(&carried),
            "{case}, {word}, seed {SEED:#X}: {carried:?}"
        );
        let entered: Vec<K> = carried.iter().map(|&from| input[from]).collect();
        assert_eq!(keys, entered, "{case}, {word}, seed {SEED:#X}: {carried:?}");
        more(order, &carried);
    }
}

#[test]
fn every_network_carries_each_index_with_its_own_key() {
    let mut rng = Rng::new(SEED);
    for (name, network) in networks() {
        let length = usize::from(network.inputs());
        for (case, input) in crafted(length) {
            carries(&network, &input, format_args!("{name}, {case}"), |_, _| {});
        }
        for round in 0..500 {
            for (case, input) in random_cases(&mut rng, length) {
                let case = format_args!("{name}, {case}, round {round}");
                carries(&network, &input, case, |_, _| {});
            }
        }
    }
}

/// An input of 0s and 1s shows equal keys more than any other shape: 16
/// positions hold two values, so most compares of a layer hold two equal keys, which
/// is where the rule of design decision D18 and a decision made per position come apart.
#[test]
fn every_zero_one_input_up_to_sixteen_keys_carries_each_index_with_its_own_key() {
    for (name, network) in networks() {
        let length = usize::from(network.inputs());
        if length <= 16 {
            for number in 0..(1_u64 << length) {
                let case = format_args!("{name}, input {number}");
                carries(&network, &zero_one(number, length), case, |_, _| {});
            }
        }
    }
}

/// The floats themselves are carried beside their sorting keys. A float has no order in Rust,
/// so a carried value needs none, and the sort never reads the value. Two zeros of different
/// sign share a key with nothing, so the check compares the bits of the floats.
#[test]
fn the_edge_values_of_f32_mapped_to_their_sorting_keys_carry_their_own_bits() {
    for (name, network) in networks() {
        for (start, stride) in [(0, 1), (1, 3), (2, 5), (5, 7)] {
            let floats = edge_input::<f32>(usize::from(network.inputs()), start, stride);
            let input: Vec<i32> = floats.iter().map(|&value| value.key()).collect();
            let case = format_args!("{name}, edges from {start} by {stride}");
            carries(&network, &input, case, |order, carried| {
                let mut moved = floats.clone();
                network.apply_carried(&mut input.clone(), &mut moved, order);
                let entered = carried.iter().map(|&from| floats[from].to_bits());
                assert!(
                    moved.iter().map(|value| value.to_bits()).eq(entered),
                    "{case}, {}: {moved:?}",
                    order_word(order)
                );
            });
        }
    }
}

/// The rule of design decision D18 moves nothing when the two keys are equal. The wrong rule of
/// [`per_position`] copies the lower carried value over the upper one, and so loses a carried value
/// on every input of 0s and 1s of a network of 16 keys.
#[test]
fn a_decision_made_at_each_position_of_a_pair_separately_loses_a_carried_value() {
    let one = Network::new(2, vec![vec![pair(0, 1)]]).expect("one compare");
    for order in [Order::Ascending, Order::Descending] {
        let mut carried = [100, 101];
        one.apply_carried(&mut [3, 3], &mut carried, order);
        assert_eq!(carried, [100, 101]);
    }
    let (_, carried) = per_position(&one, &[3_u32, 3], Order::Ascending);
    assert_eq!(carried, [0, 0]);

    let network = sorter("sort-016.txt").network().clone();
    for number in 0..(1_u64 << 16) {
        let input = zero_one(number, 16);
        let array: [u32; 16] = input.as_slice().try_into().expect("16 keys");
        let (keys, carried) = per_position(&network, &array, Order::Ascending);
        let plain = plain_apply(&network, &input, Order::Ascending);
        assert_eq!(keys[..], plain, "input {number}: the keys hide the fault");
        assert!(!holds_every_position(&carried), "input {number}");
    }
}

#[test]
#[should_panic(expected = "cannot move 3 carried values")]
fn a_carried_vector_of_the_wrong_length_panics() {
    let network = sorter("sort-004.txt").network().clone();
    network.apply_carried(&mut [0, 1, 2, 3], &mut [0, 1, 2], Order::Ascending);
}

#[test]
#[should_panic(expected = "cannot run on 3 values")]
fn keys_of_the_wrong_length_panic() {
    let network = sorter("sort-004.txt").network().clone();
    network.apply_carried(&mut [0, 1, 2], &mut [0, 1, 2, 3], Order::Ascending);
}
