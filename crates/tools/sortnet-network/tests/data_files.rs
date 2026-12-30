//! Checks every network file in `data/`. The tests support the trust of the reader
//! in `data/`: a sorting network sorts every input, and each file reads back to the
//! exact text of the file.

use std::path::PathBuf;

use sortnet_network::data::{self, DataFile, DataNetwork};
use sortnet_network::{Network, Rng, SortingNetwork};
use sortnet_testkit::data::folder;
use sortnet_testkit::timing::SEED;

fn data_files() -> Vec<(PathBuf, DataFile)> {
    let dir = folder();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("the data folder is readable")
        .map(|entry| entry.expect("a readable folder entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "txt"))
        .collect();
    paths.sort();
    assert!(
        paths.len() >= 23,
        "data/ holds {} network files",
        paths.len()
    );
    paths
        .into_iter()
        .map(|path| {
            let file = data::read(&path).unwrap_or_else(|e| panic!("{e}"));
            (path, file)
        })
        .collect()
}

#[test]
fn every_file_writes_back_to_its_exact_text() {
    for (path, file) in data_files() {
        let text = std::fs::read_to_string(&path).expect("the file is readable");
        assert_eq!(data::write(&file), text, "{}", path.display());
    }
}

/// Every sorting network of `data/` is proven with the zero-one principle, up to the network of 128
/// inputs.
#[test]
fn every_sorting_network_is_proven() {
    for (path, file) in data_files() {
        if let DataNetwork::Sorting(sorting) = &file.network {
            SortingNetwork::prove(sorting.network().clone())
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
    }
}

#[test]
fn regrouping_the_compares_keeps_every_compare_and_adds_no_layer() {
    let mut rng = Rng::new(SEED);
    for (path, file) in data_files() {
        let network = file.network.network();
        let regrouped = Network::from_compares(network.inputs(), network.compares())
            .expect("the compares of a valid network are valid");
        let mut before: Vec<_> = network.compares().collect();
        let mut after: Vec<_> = regrouped.compares().collect();
        before.sort();
        after.sort();
        assert_eq!(before, after, "{}", path.display());
        assert!(
            regrouped.layers().len() <= network.layers().len(),
            "{}",
            path.display()
        );
        // The same output on random inputs, sorted or not: regrouping keeps the
        // order of the compares at every position.
        for _ in 0..1000 {
            let input: Vec<u8> = (0..network.inputs())
                .map(|_| rng.next_u64() as u8)
                .collect();
            let (mut a, mut b) = (input.clone(), input);
            network.apply(&mut a);
            regrouped.apply(&mut b);
            assert_eq!(a, b, "{}", path.display());
        }
    }
}
