//! The carried apply of design decision D18: a network run on keys and on a
//! second vector that moves exactly as the keys move. The checks are the ones
//! D18 names. The keys are what the plain apply leaves them. Each carried value
//! travels with its own key, which the indices show. The inputs are the ones
//! that show equal keys most often: every input of 0s and 1s up to 16 keys,
//! random input with many equal keys, random input without equal keys, and the
//! edge values of `f32` mapped as D3 does. A decision made at each position of
//! a pair separately must fail what the rule of D18 keeps.

use std::cmp::Reverse;
use std::collections::HashSet;
use std::fmt::Debug;

use sortnet_network::{Network, Order, Rng, SelectionNetwork};
use sortnet_testkit::data::{count, pair, sorter};
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, edge_input};

/// The `data/` sorter files, smallest first.
const SORT_FILES: &[&str] = &[
    "sort-002.txt",
    "sort-004.txt",
    "sort-006.txt",
    "sort-008.txt",
    "sort-010.txt",
    "sort-012.txt",
    "sort-016.txt",
    "sort-017.txt",
    "sort-020.txt",
    "sort-024.txt",
    "sort-026.txt",
    "sort-032.txt",
    "sort-048.txt",
    "sort-052.txt",
    "sort-056.txt",
    "sort-064.txt",
    "sort-128.txt",
];

/// The two orders a run takes.
const ORDERS: [Order; 2] = [Order::Ascending, Order::Descending];

/// `word` names an order in the words a failure quotes.
fn word(order: Order) -> &'static str {
    match order {
        Order::Ascending => "ascending",
        Order::Descending => "descending",
    }
}

/// `data_sorters_up_to` returns the `data/` sorter of every size up to `max`
/// inputs, each beside the name of its file.
fn data_sorters_up_to(max: u16) -> Vec<(&'static str, Network)> {
    SORT_FILES
        .iter()
        .map(|name| (*name, sorter(name).network().clone()))
        .filter(|(_, network)| network.inputs() <= max)
        .collect()
}

/// `matrix_shapes` returns the matrix networks of design decision D1 that the
/// lowering runs: 16, 64 and 128 positions. A layer of a matrix network
/// exchanges whole registers, so the carried half of such an exchange is the
/// step a lowering forgets.
fn matrix_shapes() -> Vec<(&'static str, Network)> {
    [
        ("2 x 8", "sort-002.txt", 8_u16),
        ("4 x 16", "sort-004.txt", 16),
        ("8 x 16", "sort-008.txt", 16),
    ]
    .into_iter()
    .map(|(shape, file, lanes)| {
        let sorting = sorter(file)
            .matrix(count(lanes))
            .unwrap_or_else(|e| panic!("{shape}: {e}"));
        (shape, sorting.network().clone())
    })
    .collect()
}

/// `every_network` returns the networks the general checks run on: every
/// `data/` sorter and every matrix shape.
fn every_network() -> Vec<(&'static str, Network)> {
    data_sorters_up_to(u16::MAX)
        .into_iter()
        .chain(matrix_shapes())
        .collect()
}

/// `wide_networks` returns the networks no proof of every input of 0s and 1s
/// reaches, which are the ones random input matters for: the `data/` sorters
/// above 32 inputs and the two vector shapes.
fn wide_networks() -> Vec<(&'static str, Network)> {
    data_sorters_up_to(u16::MAX)
        .into_iter()
        .chain(matrix_shapes())
        .filter(|(_, network)| network.inputs() > 32)
        .collect()
}

/// `crafted` returns the inputs of `length` keys that put equal keys where a
/// compare can least afford to move one of them wrongly.
fn crafted(length: usize) -> Vec<(&'static str, Vec<u32>)> {
    let half = length / 2;
    vec![
        ("ordered", (0..length).map(|p| p as u32).collect()),
        ("reversed", (0..length).rev().map(|p| p as u32).collect()),
        ("all equal", vec![7; length]),
        (
            "two blocks",
            (0..length).map(|p| u32::from(p >= half)).collect(),
        ),
        ("alternating", (0..length).map(|p| (p % 2) as u32).collect()),
        (
            "every third equal",
            (0..length)
                .map(|p| if p % 3 == 0 { 5 } else { p as u32 })
                .collect(),
        ),
    ]
}

/// `many_equal_keys` returns `length` keys drawn from the few values of
/// `Element::small`, where equal keys are the rule.
fn many_equal_keys(rng: &mut Rng, length: usize) -> Vec<u32> {
    (0..length).map(|_| u32::small(rng)).collect()
}

/// `distinct_keys` returns `length` keys drawn from the whole range, no two of
/// them equal.
fn distinct_keys(rng: &mut Rng, length: usize) -> Vec<u32> {
    let mut drawn = HashSet::with_capacity(length);
    (0..length)
        .map(|_| {
            loop {
                let key = u32::random(rng);
                if drawn.insert(key) {
                    break key;
                }
            }
        })
        .collect()
}

/// `random_cases` returns the two random inputs of `length` keys, named as a
/// failure quotes them.
fn random_cases(rng: &mut Rng, length: usize) -> Vec<(&'static str, Vec<u32>)> {
    vec![
        ("many equal keys", many_equal_keys(rng, length)),
        ("distinct keys", distinct_keys(rng, length)),
    ]
}

/// `zero_one` returns the input of `length` 0s and 1s that `number` names,
/// position by position.
fn zero_one(number: u64, length: usize) -> Vec<u32> {
    (0..length)
        .map(|position| ((number >> position) & 1) as u32)
        .collect()
}

/// `apply_indices` runs `network` on a copy of `input` in `order`, carrying the
/// positions `0 .. inputs`, and returns the two results.
fn apply_indices<K: Ord + Copy>(
    network: &Network,
    input: &[K],
    order: Order,
) -> (Vec<K>, Vec<usize>) {
    let mut keys = input.to_vec();
    let mut carried: Vec<usize> = (0..input.len()).collect();
    network.apply_carried(&mut keys, &mut carried, order);
    (keys, carried)
}

/// `plain_apply` returns `input` as the plain `Network::apply` leaves it in
/// `order`. The plain apply runs the ascending order, so a descending run is
/// the same compares over keys read the other way round, which is what
/// `Reverse` makes of them.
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

/// `promise` checks what design decision D18 promises of one run: the carried
/// vector holds every input position once, so nothing was copied or lost, and
/// the key at each position is the key that entered beside the position it
/// holds. `case` names the run in a failure.
fn promise<K>(input: &[K], keys: &[K], carried: &[usize], case: &str)
where
    K: Copy + PartialEq + Debug,
{
    let mut seen = vec![false; input.len()];
    for (place, &from) in carried.iter().enumerate() {
        match seen.get_mut(from) {
            None => panic!(
                "{case}: the carried vector names {from} at position {place}, which is no \
                 input position"
            ),
            Some(entry) => assert!(
                !*entry,
                "{case}: position {place} carries {from} a second time, so one carried value \
                 was copied and another lost"
            ),
        }
        seen[from] = true;
    }
    for (place, &from) in carried.iter().enumerate() {
        assert_eq!(
            keys[place], input[from],
            "{case}: the key at position {place} is not the key that entered at position {from}"
        );
    }
}

/// `holds_every_position` says whether `carried` holds every position below
/// `length` once.
fn holds_every_position(carried: &[usize], length: usize) -> bool {
    let mut seen = vec![false; length];
    for &position in carried {
        let Some(entry) = seen.get_mut(position) else {
            return false;
        };
        if *entry {
            return false;
        }
        *entry = true;
    }
    true
}

#[test]
fn the_carried_apply_leaves_the_keys_as_the_plain_apply_does() {
    let mut rng = Rng::new(SEED);
    for (name, network) in every_network() {
        let length = usize::from(network.inputs());
        for order in ORDERS {
            for (case, input) in crafted(length)
                .into_iter()
                .chain(random_cases(&mut rng, length))
            {
                let (keys, _) = apply_indices(&network, &input, order);
                assert_eq!(
                    keys,
                    plain_apply(&network, &input, order),
                    "{name}, {}, {case}, seed {SEED}",
                    word(order)
                );
            }
        }
    }
}

#[test]
fn the_carried_indices_are_a_permutation_naming_the_key_at_each_position() {
    let mut rng = Rng::new(SEED);
    for (name, network) in every_network() {
        let length = usize::from(network.inputs());
        for order in ORDERS {
            for (case, input) in crafted(length)
                .into_iter()
                .chain(random_cases(&mut rng, length))
            {
                let (keys, carried) = apply_indices(&network, &input, order);
                let case = format!("{name}, {}, {case}, seed {SEED}", word(order));
                assert!(
                    holds_every_position(&carried, length),
                    "{case}: the carried vector {carried:?} does not hold every position once"
                );
                promise(&input, &keys, &carried, &case);
            }
        }
    }
}

/// An input of 0s and 1s shows equal keys more than any other shape: 16
/// positions hold two values between them, so most compares of a layer hold two
/// equal keys, which is where the rule of design decision D18 and a decision made
/// per position come apart.
#[test]
fn every_zero_one_input_up_to_sixteen_keys_carries_each_index_with_its_own_key() {
    let networks = data_sorters_up_to(16).into_iter().chain(
        matrix_shapes()
            .into_iter()
            .filter(|(_, network)| network.inputs() <= 16),
    );
    for (name, network) in networks {
        let length = usize::from(network.inputs());
        for order in ORDERS {
            for number in 0..(1_u64 << length) {
                let input = zero_one(number, length);
                let (keys, carried) = apply_indices(&network, &input, order);
                let case = format!("{name}, {}, input {number}", word(order));
                assert_eq!(
                    keys,
                    plain_apply(&network, &input, order),
                    "{case}, seed {SEED}"
                );
                promise(&input, &keys, &carried, &case);
            }
        }
    }
}

#[test]
fn random_input_with_many_equal_keys_carries_each_index_with_its_own_key() {
    const ROUNDS: u64 = 500;
    let mut rng = Rng::new(SEED);
    for (name, network) in wide_networks() {
        let length = usize::from(network.inputs());
        for round in 0..ROUNDS {
            let input = many_equal_keys(&mut rng, length);
            for order in ORDERS {
                let (keys, carried) = apply_indices(&network, &input, order);
                let case = format!("{name}, {}, round {round}", word(order));
                assert_eq!(
                    keys,
                    plain_apply(&network, &input, order),
                    "{case}, seed {SEED}"
                );
                promise(&input, &keys, &carried, &case);
            }
        }
    }
}

#[test]
fn random_input_without_equal_keys_carries_each_index_with_its_own_key() {
    const ROUNDS: u64 = 500;
    let mut rng = Rng::new(SEED);
    for (name, network) in wide_networks() {
        let length = usize::from(network.inputs());
        for round in 0..ROUNDS {
            let input = distinct_keys(&mut rng, length);
            for order in ORDERS {
                let (keys, carried) = apply_indices(&network, &input, order);
                let case = format!("{name}, {}, round {round}", word(order));
                assert_eq!(
                    keys,
                    plain_apply(&network, &input, order),
                    "{case}, seed {SEED}"
                );
                promise(&input, &keys, &carried, &case);
            }
        }
    }
}

/// `sorting_key` returns the integer key that the mapping of design decision D3
/// gives an `f32`: its bits, with those below the sign flipped when the sign is
/// set. The keys compare as signed integers in the order of `f32::total_cmp`,
/// and the mapping is one-to-one, so two keys are equal exactly when the bits
/// of their values are equal.
fn sorting_key(value: f32) -> i32 {
    let bits = value.to_bits();
    let sign = 1 << 31;
    if bits & sign == 0 {
        bits as i32
    } else {
        (bits ^ (sign - 1)) as i32
    }
}

#[test]
fn the_edge_values_of_f32_mapped_to_their_sorting_keys_carry_their_own_bits() {
    let networks = data_sorters_up_to(16)
        .into_iter()
        .chain(matrix_shapes())
        .chain(
            data_sorters_up_to(u16::MAX)
                .into_iter()
                .filter(|(_, network)| network.inputs() > 32),
        );
    for (name, network) in networks {
        let length = usize::from(network.inputs());
        for (start, stride) in [(0, 1), (1, 3), (2, 5), (5, 7)] {
            let floats = edge_input::<f32>(length, start, stride);
            let input: Vec<i32> = floats.iter().map(|&value| sorting_key(value)).collect();
            for order in ORDERS {
                let case = format!("{name}, {}, edges from {start} by {stride}", word(order));
                let (keys, carried) = apply_indices(&network, &input, order);
                assert_eq!(
                    keys,
                    plain_apply(&network, &input, order),
                    "{case}, seed {SEED}"
                );
                promise(&input, &keys, &carried, &case);
                // The same input with the floats themselves carried, which the
                // sort never reads. Two zeros of different sign share a key with
                // nothing, so the check compares their bits.
                let mut keys = input.clone();
                let mut bits: Vec<u32> = floats.iter().map(|&value| value.to_bits()).collect();
                network.apply_carried(&mut keys, &mut bits, order);
                for (place, &from) in carried.iter().enumerate() {
                    assert_eq!(
                        bits[place],
                        floats[from].to_bits(),
                        "{case}: position {place} does not hold the bits that entered at \
                         position {from}"
                    );
                }
            }
        }
    }
}

/// A tag beside a key: the carried type of [`Network::apply_carried`], which it
/// only moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tag {
    /// The input position this tag entered at.
    entered: usize,
    /// The key it entered beside, which the tag never reads.
    key: u32,
}

#[test]
fn a_carried_value_is_moved_without_being_read_and_needs_no_order() {
    const ROUNDS: u64 = 500;
    let mut rng = Rng::new(SEED);
    let network = sorter("sort-016.txt").network().clone();
    let length = usize::from(network.inputs());
    for round in 0..ROUNDS {
        let input = many_equal_keys(&mut rng, length);
        let entered: Vec<Tag> = (0..length)
            .map(|position| Tag {
                entered: position,
                key: input[position],
            })
            .collect();
        for order in ORDERS {
            let mut keys = input.clone();
            let mut carried = entered.clone();
            network.apply_carried(&mut keys, &mut carried, order);
            let case = format!("16 tags, {}, round {round}", word(order));
            for (place, tag) in carried.iter().enumerate() {
                assert_eq!(
                    *tag, entered[tag.entered],
                    "{case}, seed {SEED}: the tag at position {place} is not the tag that \
                     entered at position {}",
                    tag.entered
                );
                assert_eq!(
                    tag.key, keys[place],
                    "{case}, seed {SEED}: the tag at position {place} did not travel with \
                     its own key"
                );
            }
        }
    }
}

/// `apply_per_position` is the wrong rule, written out so the check of the rule
/// of design decision D18 can fail. Each position of a pair decides for itself
/// whether it takes its partner's value. On two unequal keys the two positions
/// agree, and the step is an exchange. On two equal keys the lower position
/// keeps its value and the upper one takes the lower one's, so one carried
/// value is copied over the other and is gone. The keys still come out sorted,
/// which is why only the carried vector shows the fault.
fn apply_per_position(network: &Network, keys: &mut [u32], carried: &mut [usize]) {
    for compare in network.compares() {
        let (lo, hi) = (usize::from(compare.lo()), usize::from(compare.hi()));
        let (low, high) = (keys[lo], keys[hi]);
        let (mine, partner) = (carried[lo], carried[hi]);
        if low > high {
            keys[lo] = high;
            carried[lo] = partner;
        }
        if high <= low {
            keys[hi] = low;
            carried[hi] = mine;
        }
    }
}

#[test]
fn a_decision_made_at_each_position_of_a_pair_separately_loses_a_carried_value() {
    let one = Network::new(2, vec![vec![pair(0, 1)]]).expect("one compare");
    let mut keys = [3, 3];
    let mut carried = [100_usize, 101];
    one.apply_carried(&mut keys, &mut carried, Order::Ascending);
    assert_eq!(
        carried,
        [100, 101],
        "the rule of design decision D18 moves nothing when the keys are equal"
    );
    let mut keys = [3, 3];
    let mut carried = [100_usize, 101];
    apply_per_position(&one, &mut keys, &mut carried);
    assert_eq!(
        carried,
        [100, 100],
        "the per-position rule copies the lower carried value over the upper one"
    );

    let network = sorter("sort-016.txt").network().clone();
    let length = usize::from(network.inputs());
    let mut lost = 0;
    for number in 0..(1_u64 << length) {
        let input = zero_one(number, length);
        let mut keys = input.clone();
        let mut carried: Vec<usize> = (0..length).collect();
        apply_per_position(&network, &mut keys, &mut carried);
        assert_eq!(
            keys,
            plain_apply(&network, &input, Order::Ascending),
            "input {number}: the per-position rule still sorts the keys, so the keys hide \
             what the carried vector shows"
        );
        if !holds_every_position(&carried, length) {
            lost += 1;
        }
    }
    assert_eq!(
        lost,
        1 << length,
        "the per-position rule loses a carried value on every input of 0s and 1s of a \
         network of 16 keys"
    );
}

#[test]
fn a_selection_network_carries_its_channels_with_the_indices_of_their_keys() {
    const ROUNDS: u64 = 500;
    // The four largest of eight registers of four lanes, as in `tests/select.rs`.
    let selection: SelectionNetwork = sorter("sort-004.txt")
        .selection(count(8), count(4))
        .expect("the selection of 8 x 4 is built");
    let network = selection.network();
    let length = usize::from(network.inputs());
    let top = usize::from(selection.top());
    let mut rng = Rng::new(SEED);
    for round in 0..ROUNDS {
        let input = many_equal_keys(&mut rng, length);
        let mut sorted = input.clone();
        sorted.sort_unstable();
        for order in ORDERS {
            let (keys, carried) = apply_indices(network, &input, order);
            let case = format!("4 of 8 x 4, {}, round {round}", word(order));
            promise(&input, &keys, &carried, &case);
            // An ascending run leaves the largest keys on the channels. A
            // descending run is the same compares read the other way round, so
            // its channels hold the smallest of them.
            let wanted = match order {
                Order::Ascending => sorted[length - top..].to_vec(),
                Order::Descending => sorted[..top].to_vec(),
            };
            let mut kept: Vec<u32> = selection
                .outputs()
                .iter()
                .map(|&channel| keys[usize::from(channel)])
                .collect();
            let channels: Vec<usize> = selection
                .outputs()
                .iter()
                .map(|&channel| carried[usize::from(channel)])
                .collect();
            kept.sort_unstable();
            assert_eq!(kept, wanted, "{case}, seed {SEED}");
            assert!(
                holds_every_position(&channels, length),
                "{case}, seed {SEED}: two channels carry the same index, so one of them does \
                 not hold the key that entered beside its carried value"
            );
        }
    }
}

#[test]
#[should_panic(expected = "cannot move 3 carried values")]
fn a_carried_vector_of_the_wrong_length_panics() {
    let network = sorter("sort-004.txt").network().clone();
    let mut keys = [0_u32, 1, 2, 3];
    let mut carried = [0_usize, 1, 2];
    network.apply_carried(&mut keys, &mut carried, Order::Ascending);
}

#[test]
#[should_panic(expected = "cannot run on 3 values")]
fn keys_of_the_wrong_length_panic() {
    let network = sorter("sort-004.txt").network().clone();
    let mut keys = [0_u32, 1, 2];
    let mut carried = [0_usize, 1, 2, 3];
    network.apply_carried(&mut keys, &mut carried, Order::Ascending);
}
