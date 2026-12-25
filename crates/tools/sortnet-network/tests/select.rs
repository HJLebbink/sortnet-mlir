//! `SortingNetwork::selection` moves the largest values of a matrix of
//! registers onto the channels of a `SelectionNetwork`, in any order. The
//! construction proves every merge round on the two candidates of the round, so
//! the result carries the promise of the `SelectionNetwork` at any size. Up to 32
//! inputs a proof still tests every input of 0s and 1s; above that, random values
//! check the channels against a sorted copy, as for the large networks in `data/`.

use sortnet_network::data::{self, DataFile, DataNetwork};
use sortnet_network::{Needs, Network, Order, Rng, SelectionNetwork};
use sortnet_testkit::data::{count, sorter};

/// The seed every random check of the file starts from. A failure names the seed, so
/// the run repeats from the same sequence.
const SEED: u64 = 0x2026_1117;

/// `built` returns the selection that keeps the values `group` sorts, over
/// `registers` registers of `lanes` lanes.
fn built(group: &str, registers: u16, lanes: u16) -> SelectionNetwork {
    sorter(group)
        .selection(count(registers), count(lanes))
        .unwrap_or_else(|e| panic!("{group}, {registers} x {lanes}: {e}"))
}

/// `keeps_the_end` runs random inputs through `selection` in both orders and checks that the
/// channels of the selection hold, as a multiset, the values at one end of a sorted copy
/// of the input: the largest values of an ascending run, and the smallest of a descending run,
/// which turns every compare around. The inputs hold values of the whole range, three values
/// with many ties, and two values at five densities. The check says nothing about the other
/// values.
fn keeps_the_end(selection: &SelectionNetwork) {
    let inputs = usize::from(selection.network().inputs());
    let top = usize::from(selection.top());
    let mut rng = Rng::new(SEED);
    let mut check = |shape: &str, draw: &dyn Fn(u64) -> u64| {
        for round in 0..320_000 / inputs {
            let input: Vec<u64> = (0..inputs).map(|_| draw(rng.next_u64())).collect();
            let mut sorted = input.clone();
            sorted.sort_unstable();
            for (order, wanted) in [
                (Order::Ascending, &sorted[inputs - top..]),
                (Order::Descending, &sorted[..top]),
            ] {
                // The compares never read the carried vector. `apply_carried` is the only run
                // of the library that takes an order.
                let mut values = input.clone();
                let network = selection.network();
                network.apply_carried(&mut values, &mut vec![(); inputs], order);
                let outputs = selection.outputs().iter();
                let mut kept: Vec<u64> = outputs.map(|&at| values[usize::from(at)]).collect();
                kept.sort_unstable();
                assert_eq!(
                    kept, wanted,
                    "{top} of {inputs} with {shape}, {order:?}, round {round}, seed {SEED:#X}"
                );
            }
        }
    };
    check("any values", &|bits| bits);
    check("ties", &|bits| bits % 3);
    let size = inputs as u64;
    for ones in [1, size / 8, size / 2, size - size / 8, size - 1] {
        check(&format!("{ones} ones"), &|bits| {
            u64::from(bits % size < ones)
        });
    }
}

/// The channels of a selection are the highest lanes of the last register, so the highest
/// positions of the network. The shapes are 2 of 4 registers of 4 lanes, 4 of 8 registers of 4
/// lanes, and the two layouts of 512 values at AVX-512: `u32` in 32 registers of 16 lanes and
/// `u64` in 64 registers of 8 lanes, the way the lowering holds an array
/// (`SortingNetwork::matrix`). The promise of the descending run is the promise that the top-k
/// family of design decision D24 puts on the smallest forms.
#[test]
fn a_selection_keeps_one_end_of_the_values_on_the_last_positions() {
    for (group, registers, lanes, top) in [
        ("sort-002.txt", 4, 4, 2),
        ("sort-004.txt", 8, 4, 4),
        ("sort-008.txt", 32, 16, 8),
        ("sort-008.txt", 64, 8, 8),
    ] {
        let selection = built(group, registers, lanes);
        let inputs = selection.network().inputs();
        assert_eq!(inputs, registers * lanes);
        assert_eq!(selection.top(), top);
        let last: Vec<u16> = (inputs - top..inputs).collect();
        assert_eq!(selection.outputs(), last);
        keeps_the_end(&selection);
    }
}

/// The last merge is what moves the larger half of two registers into the
/// channels. Without the last merge the channels hold only the largest values of one
/// register, and the proof that admits a network as a `SelectionNetwork` is the
/// check that finds the missing merge.
#[test]
fn a_network_without_its_last_merge_is_a_counter_example() {
    let selection = built("sort-002.txt", 4, 4);
    let network = selection.network();
    let prove = |network| SelectionNetwork::prove(network, selection.outputs().to_vec());
    prove(network.clone()).expect("every input of 0s and 1s keeps the two largest");
    let layers = network.layers().iter().map(|layer| layer.pairs().to_vec());
    let mut layers: Vec<_> = layers.collect();
    let last = layers.pop().expect("the network has layers");
    assert_eq!(
        last.len(),
        2,
        "the last merge joins two candidates of two channels"
    );
    let damaged = Network::new(16, layers).expect("the rounds before the last are a network");
    let error = prove(damaged).unwrap_err().to_string();
    assert!(error.starts_with("the network leaves the input"), "{error}");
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
        assert!(!needs.contains(&Needs::Lower), "{registers} x {lanes}");
        let layers = needs.iter().zip(selection.network().layers()).enumerate();
        let (upper, saved): (Vec<usize>, Vec<usize>) = layers
            .filter(|(_, (need, _))| **need == Needs::Upper)
            .map(|(at, (_, layer))| (at, layer.pairs().len()))
            .unzip();
        assert_eq!(upper, [6, 10, 14, 18, 22, 26], "{registers} x {lanes}");
        assert_eq!(saved.iter().sum::<usize>(), 504, "{registers} x {lanes}");
    }
}

/// The header of a selection file states the promise of the file and names the
/// channels of the file, and reading that text back gives the same network with the
/// same channels (`docs/design-rules.md` rule 9).
#[test]
fn the_selection_file_round_trips_its_header_and_channels() {
    let selection = built("sort-004.txt", 4, 4);
    let file = DataFile {
        network: DataNetwork::Selecting(selection),
        notes: vec!["A note for the reader.".to_string()],
    };
    let text = data::write(&file);
    let mut lines = text.lines();
    let header = lines.next().unwrap_or_default();
    assert!(
        header.starts_with("# Selection network for 16 inputs, "),
        "{header}"
    );
    let promise = "# Outputs 12,13,14,15 hold the 4 largest values, in any order.";
    assert_eq!(lines.next(), Some(promise));
    assert_eq!(lines.next(), Some("# A note for the reader."));
    let back = data::parse(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
    assert_eq!(back, file);
}

/// A selection file is refused when the line after the header of the file does not name
/// distinct channels of the network, in ascending order, with the count of the line equal
/// to the number of channels.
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
        whole.replace("largest values", "largest keys"),
    ] {
        assert!(
            data::parse(&broken).is_err(),
            "a file with these channels is not a selection file: {broken}"
        );
    }
}
