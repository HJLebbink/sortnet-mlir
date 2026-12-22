//! `SortingNetwork::selection` moves the largest values of a matrix of
//! registers onto the channels of a `SelectionNetwork`, in any order. The
//! construction proves every merge round on the two candidates it joins, so the
//! result carries its promise at any size. Up to 32 inputs a proof still tests
//! every input of 0s and 1s; above that, random values check the channels
//! against a sorted copy, as for the large networks in `data/`.

use sortnet_network::data::{self, DataFile, DataNetwork};
use sortnet_network::{Needs, Network, Order, Rng, SelectionNetwork};
use sortnet_testkit::data::{count, sorter};

/// The seed every random check of this file starts from. A failure names it, so
/// the run repeats from the same sequence.
const SEED: u64 = 0x2026_1117;

/// `built` returns the selection that keeps the values `group` sorts, over
/// `registers` registers of `lanes` lanes.
fn built(group: &str, registers: u16, lanes: u16) -> SelectionNetwork {
    sorter(group)
        .selection(count(registers), count(lanes))
        .unwrap_or_else(|e| panic!("{group}, {registers} x {lanes}: {e}"))
}

/// `keeps_the_largest` runs `rounds` inputs of `draw` through `selection` and
/// checks that its channels hold the same values, as a multiset, as the top of a
/// sorted copy of the input. The other values are left where the compares put
/// them, so a check says nothing about them.
fn keeps_the_largest<T>(
    selection: &SelectionNetwork,
    shape: &str,
    rounds: u64,
    mut draw: impl FnMut(&mut Rng) -> T,
) where
    T: Ord + Copy + core::fmt::Debug,
{
    let inputs = usize::from(selection.network().inputs());
    let top = usize::from(selection.top());
    let mut rng = Rng::new(SEED);
    for round in 0..rounds {
        let mut values: Vec<T> = (0..inputs).map(|_| draw(&mut rng)).collect();
        let mut sorted = values.clone();
        sorted.sort_unstable();
        let mut wanted: Vec<T> = sorted[inputs - top..].to_vec();
        wanted.sort_unstable();
        selection.network().apply(&mut values);
        let mut kept: Vec<T> = selection
            .outputs()
            .iter()
            .map(|&channel| values[usize::from(channel)])
            .collect();
        kept.sort_unstable();
        assert_eq!(
            kept, wanted,
            "{shape} keeps the wrong values at round {round} with seed {SEED}",
        );
    }
}

/// The channels of the two largest of 16 values are lanes 2 and 3 of register 3:
/// the highest lanes of the last register, the register being four lanes wide.
#[test]
fn the_two_largest_of_four_registers_of_four_lanes_prove() {
    let selection = built("sort-002.txt", 4, 4);
    assert_eq!(selection.network().inputs(), 16);
    assert_eq!(selection.top(), 2);
    assert_eq!(selection.outputs(), [14, 15]);
    SelectionNetwork::prove(selection.network().clone(), selection.outputs().to_vec())
        .expect("every input of 0s and 1s keeps the two largest on channels 14 and 15");
}

/// The last merge is what moves the larger half of two registers into the
/// channels. Without it the channels hold only the largest values of one
/// register, and the proof that admits a network as a `SelectionNetwork` is the
/// check that finds it.
#[test]
fn a_network_without_its_last_merge_is_a_counter_example() {
    let selection = built("sort-002.txt", 4, 4);
    let layers = selection
        .network()
        .layers()
        .iter()
        .map(|layer| layer.pairs().to_vec())
        .collect::<Vec<_>>();
    let (last, rest) = layers.split_last().expect("the network has layers");
    assert_eq!(
        last.len(),
        2,
        "the last merge joins two candidates of two channels"
    );
    let damaged = Network::new(selection.network().inputs(), rest.to_vec())
        .expect("the rounds before the last are a network");
    let error = SelectionNetwork::prove(damaged, selection.outputs().to_vec())
        .expect_err("the channels of one register are not those of the whole input")
        .to_string();
    assert!(
        error.starts_with("the network leaves the input"),
        "the damaged network gave {error}"
    );
}

/// The four largest of 32 values with four lanes, which no proof of every 0/1
/// input can reach: eight registers of four lanes, each holding one sorted block
/// of four values that the rounds then join, two registers at a time.
#[test]
fn the_four_largest_of_eight_registers_of_four_lanes_keeps_random_values() {
    let selection = built("sort-004.txt", 8, 4);
    assert_eq!(selection.network().inputs(), 32);
    assert_eq!(selection.top(), 4);
    // Every lane is one block, so the survivor is the whole of the last
    // register: lanes 0 to 3 of register 7.
    assert_eq!(selection.outputs(), [28, 29, 30, 31]);
    keeps_the_largest(&selection, "4 of 8 x 4", 20_000, |rng| {
        rng.next_u64() as i32
    });
    keeps_the_largest(&selection, "4 of 8 x 4 with ties", 20_000, |rng| {
        (rng.next_u64() % 3) as i32
    });
    for ones in [1, 8, 16, 24] {
        keeps_the_largest(
            &selection,
            &format!("4 of 8 x 4 with {ones} ones"),
            20_000,
            |rng| (rng.next_u64() % 32) < ones,
        );
    }
}

/// `keeps_the_smallest` runs `rounds` inputs of `draw` through `selection` in
/// descending order and checks that its channels hold the same values, as a
/// multiset, as the first `top` of a sorted copy of the input. A descending run
/// of a network turns every compare into its mirror, so the channels that hold
/// the largest values of an ascending run hold the smallest of a descending one.
fn keeps_the_smallest<T>(
    selection: &SelectionNetwork,
    shape: &str,
    rounds: u64,
    mut draw: impl FnMut(&mut Rng) -> T,
) where
    T: Ord + Copy + core::fmt::Debug,
{
    let inputs = usize::from(selection.network().inputs());
    let top = usize::from(selection.top());
    let mut rng = Rng::new(SEED);
    for round in 0..rounds {
        let mut values: Vec<T> = (0..inputs).map(|_| draw(&mut rng)).collect();
        let mut sorted = values.clone();
        sorted.sort_unstable();
        let wanted = sorted[..top].to_vec();
        // The carried vector takes no part in the compare: it is there because
        // `apply_carried` is the run of the library that names an order.
        let mut carried = vec![(); inputs];
        selection
            .network()
            .apply_carried(&mut values, &mut carried, Order::Descending);
        let mut kept: Vec<T> = selection
            .outputs()
            .iter()
            .map(|&channel| values[usize::from(channel)])
            .collect();
        kept.sort_unstable();
        assert_eq!(
            kept, wanted,
            "{shape} keeps the wrong smallest values at round {round} with seed {SEED}",
        );
    }
}

/// The channels of a selection hold the `top` smallest values of the input when
/// the same network runs in descending order, which is the promise the top-k
/// family of design decision D24 puts on its smallest forms. The network, its
/// channels and its one-sided layers are those of the largest forms.
#[test]
fn the_same_selection_run_in_descending_order_keeps_the_smallest_values() {
    for (group, registers, lanes, shape, rounds) in [
        ("sort-002.txt", 4, 4, "2 smallest of 4 x 4", 20_000),
        ("sort-004.txt", 8, 4, "4 smallest of 8 x 4", 20_000),
        ("sort-008.txt", 32, 16, "8 smallest of 32 x 16", 2_000),
    ] {
        let selection = built(group, registers, lanes);
        let inputs = usize::from(selection.network().inputs());
        let top = usize::from(selection.top());
        let expected: Vec<u16> = (inputs - top..inputs)
            .map(|at| u16::try_from(at).expect("a network has fewer than 65536 positions"))
            .collect();
        assert_eq!(
            selection.outputs(),
            expected,
            "{shape}: the channels are those of the largest forms"
        );
        keeps_the_smallest(&selection, shape, rounds, |rng| rng.next_u64() as i32);
        keeps_the_smallest(&selection, &format!("{shape} with ties"), rounds, |rng| {
            (rng.next_u64() % 3) as i32
        });
    }
}

/// The two layouts of 512 values at AVX-512: `u32` in 32 registers of 16 lanes
/// and `u64` in 64 registers of 8 lanes, both keeping 8 values, the way the
/// lowering holds an array (`SortingNetwork::matrix`).
#[test]
fn both_512_value_layouts_keep_the_eight_largest() {
    for (registers, lanes, name) in [(32, 16, "u32"), (64, 8, "u64")] {
        let selection = built("sort-008.txt", registers, lanes);
        assert_eq!(selection.network().inputs(), 512);
        assert_eq!(selection.top(), 8);
        // The eight highest lanes of the last register, in both layouts:
        // positions 504 to 511.
        assert_eq!(
            selection.outputs(),
            [504, 505, 506, 507, 508, 509, 510, 511]
        );
        let shape = format!("8 of {registers} x {lanes} {name}");
        keeps_the_largest(&selection, &shape, 2_000, |rng| rng.next_u64());
        keeps_the_largest(&selection, &format!("{shape} with ties"), 2_000, |rng| {
            rng.next_u64() % 5
        });
        for ones in [1, 8, 64, 448, 511] {
            keeps_the_largest(
                &selection,
                &format!("{shape} with {ones} ones"),
                2_000,
                |rng| (rng.next_u64() % 512) < ones,
            );
        }
    }
}

/// The layers that need one position of each of their pairs only are the join
/// rounds, which carry the larger half of two registers forward, so nothing
/// later reads the smaller half. The pass of the dialect lowers such a layer with
/// a permute and one compare instead of a permute, both compares and a select, so
/// the census decides how much work a selection listing saves (design decision
/// D26). The network of 512 values has six join rounds and no round that needs
/// the lower position alone, which is what an ascending selection of the largest
/// values looks like.
#[test]
fn the_selection_of_512_values_has_six_layers_that_need_their_upper_positions_only() {
    for (registers, lanes) in [(32, 16), (64, 8)] {
        let selection = built("sort-008.txt", registers, lanes);
        let needs = selection.needs();
        let layers = |need: Needs| {
            needs
                .iter()
                .enumerate()
                .filter(|(_, found)| **found == need)
                .map(|(at, _)| u32::try_from(at).expect("a network has few enough layers"))
                .collect::<Vec<u32>>()
        };
        let compares = |layer: u32| {
            let at = usize::try_from(layer).expect("a network has few enough layers");
            selection.network().layers()[at].pairs().len()
        };
        let upper = layers(Needs::Upper);
        assert_eq!(upper, [6, 10, 14, 18, 22, 26], "{registers} x {lanes}");
        assert!(layers(Needs::Lower).is_empty(), "{registers} x {lanes}");
        let saved: usize = upper.iter().map(|&layer| compares(layer)).sum();
        assert_eq!(saved, 504, "{registers} x {lanes}");
    }
}

/// The header of a selection file states its promise and names its channels, and
/// reading that text back gives the same network with the same channels
/// (`docs/design-rules.md` rule 9).
#[test]
fn the_selection_file_round_trips_its_header_and_channels() {
    let selection = built("sort-004.txt", 4, 4);
    let file = DataFile {
        network: DataNetwork::Selecting(selection.clone()),
        notes: vec!["A note for the reader.".to_string()],
    };
    let text = data::write(&file);
    let lines: Vec<&str> = text.lines().collect();
    assert!(
        lines[0].starts_with("# Selection network for 16 inputs, "),
        "{}",
        lines[0]
    );
    assert_eq!(
        lines[1],
        "# Outputs 12,13,14,15 hold the 4 largest values, in any order."
    );
    assert_eq!(lines[2], "# A note for the reader.");
    let back = data::parse(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
    assert_eq!(back, file);
}

/// A selection file is refused when the line after its header does not name
/// distinct channels of the network, in ascending order, with the count it gives
/// equal to their own.
#[test]
fn a_selection_file_without_usable_channels_is_refused() {
    let whole = "# Selection network for 4 inputs, 1 CE, 1 layer.\n\
                 # Outputs 2,3 hold the 2 largest values, in any order.\n\
                 [(0,3)]\n";
    data::parse(whole).expect("the channels of a written file read back");
    for broken in [
        "# Selection network for 4 inputs, 1 CE, 1 layer.\n[(0,3)]\n".to_string(),
        whole.replace("# Outputs 2,3 ", "# Outputs "),
        whole.replace("# Outputs 2,3 ", "# Outputs 2,4 "),
        whole.replace("# Outputs 2,3 ", "# Outputs 3,2 "),
        whole.replace("# Outputs 2,3 ", "# Outputs 2,2 "),
        whole.replace("hold the 2 largest", "hold the 3 largest"),
    ] {
        assert!(
            data::parse(&broken).is_err(),
            "a file with these channels is not a selection file: {broken}"
        );
    }
}
