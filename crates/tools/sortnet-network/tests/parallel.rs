//! `Network::parallel` places copies of a network as its layout says, and each
//! copy of a sorter sorts its own group of positions. The plain network kind of
//! the data format, which the parallel tool writes, reads back to the same text.

use sortnet_network::data::{self, DataFile, DataNetwork};
use sortnet_network::{Layout, Network, NetworkError, Rng};
use sortnet_testkit::data::{count, plain};

const SORT_4: &str = "\
# Sorting network for 4 inputs, 5 CEs, 3 layers.
[(0,2),(1,3)]
[(0,1),(2,3)]
[(1,2)]
";

fn network(text: &str) -> Network {
    data::parse(text)
        .expect("a valid file")
        .network
        .network()
        .clone()
}

/// The layers of `network` in the data format, one line each.
fn layer_lines(network: &Network) -> Vec<String> {
    let file = DataFile {
        network: DataNetwork::Plain(network.clone()),
        notes: Vec::new(),
    };
    data::write(&file)
        .lines()
        .skip(1)
        .map(str::to_string)
        .collect()
}

#[test]
fn blocks_put_each_copy_on_neighbouring_positions() {
    let composed = network(SORT_4).parallel(count(4), Layout::Blocks).unwrap();
    assert_eq!(composed.inputs(), 16);
    assert_eq!(
        layer_lines(&composed),
        [
            "[(0,2),(1,3),(4,6),(5,7),(8,10),(9,11),(12,14),(13,15)]",
            "[(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)]",
            "[(1,2),(5,6),(9,10),(13,14)]",
        ]
    );
}

#[test]
fn interleaved_puts_each_copy_on_every_fourth_position() {
    let composed = network(SORT_4)
        .parallel(count(4), Layout::Interleaved)
        .unwrap();
    assert_eq!(
        layer_lines(&composed),
        [
            "[(0,8),(4,12),(1,9),(5,13),(2,10),(6,14),(3,11),(7,15)]",
            "[(0,4),(8,12),(1,5),(9,13),(2,6),(10,14),(3,7),(11,15)]",
            "[(4,8),(5,9),(6,10),(7,11)]",
        ]
    );
}

/// Copies of a sorter sort each group of positions, in both layouts, and
/// keep the depth of the original network.
#[test]
fn every_copy_sorts_its_group() {
    let sorter = plain("sort-008.txt");
    let copies = 3_u16;
    let n = usize::from(sorter.inputs());
    let c = usize::from(copies);
    let mut rng = Rng::new(7);
    for layout in [Layout::Blocks, Layout::Interleaved] {
        let composed = sorter.parallel(count(copies), layout).unwrap();
        assert_eq!(composed.layers().len(), sorter.layers().len());
        assert_eq!(composed.compare_count(), sorter.compare_count() * c);
        for _ in 0..1_000 {
            let mut values: Vec<u64> = (0..n * c).map(|_| rng.next_u64() % 10).collect();
            composed.apply(&mut values);
            for copy in 0..c {
                let group: Vec<u64> = (0..n)
                    .map(|position| match layout {
                        Layout::Blocks => values[copy * n + position],
                        Layout::Interleaved => values[position * c + copy],
                    })
                    .collect();
                assert!(
                    group.is_sorted(),
                    "{layout:?}: copy {copy} is not sorted: {group:?}"
                );
            }
        }
    }
}

#[test]
fn too_many_inputs_fail() {
    let error = network(SORT_4)
        .parallel(count(20_000), Layout::Blocks)
        .unwrap_err();
    assert_eq!(error, NetworkError::TooWide);
}

/// The header of a plain network is a format that the tools read back
/// (`docs/design-rules.md` rule 9).
#[test]
fn plain_network_reads_back_to_the_same_text() {
    let composed = network(SORT_4).parallel(count(2), Layout::Blocks).unwrap();
    let file = DataFile {
        network: DataNetwork::Plain(composed),
        notes: vec!["2 copies of sort-004.txt".to_string()],
    };
    let text = data::write(&file);
    assert!(
        text.starts_with("# Network for 8 inputs, 10 CEs, 3 layers.\n# 2 copies of sort-004.txt\n")
    );
    assert_eq!(data::parse(&text).unwrap(), file);
}
