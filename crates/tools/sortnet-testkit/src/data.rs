//! The `data/` files the tests and the benchmarks read. Each helper names the
//! kind of network that the helper wants and panics with the file name when the file holds
//! another kind, so a test states what the test needs and nothing else.
//!
//! The path is relative to the crate, which sits at the same depth as every
//! crate whose tests read `data/`.

use std::num::NonZeroU16;
use std::path::{Path, PathBuf};

use sortnet_network::data::{DataFile, DataNetwork};
use sortnet_network::{Network, Pair, SortingNetwork};

/// `folder` returns the `data/` folder of the repository, which holds the
/// network files.
pub fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../data")
}

/// `sorter` returns the network of `data/<name>` with the promise that the network sorts.
pub fn sorter(name: &str) -> SortingNetwork {
    match read(name).network {
        DataNetwork::Sorting(sorting) => sorting,
        DataNetwork::Merging(_) | DataNetwork::Plain(_) | DataNetwork::Selecting(_) => {
            panic!("{name} is not a sorting network")
        }
    }
}

/// `read` reads the network file `data/<name>`.
fn read(name: &str) -> DataFile {
    sortnet_network::data::read(&folder().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// `plain` returns the network of `data/<name>` without a promise, which is what
/// a test that only reads the layers of the network needs.
pub fn plain(name: &str) -> Network {
    read(name).network.network().clone()
}

/// `plain_text` reads `data/<name>` by the text of the file alone, without the rule that a
/// file name states the kind of the file and the input count of the file. A picture of a network
/// the tools wrote, whose header says `# Network for`, needs that looser reader.
fn plain_text(name: &str) -> Network {
    let path = folder().join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    sortnet_network::data::parse(&text)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .network
        .network()
        .clone()
}

/// `compares` returns the compares of `data/<name>` in the order of the file: the compares of
/// the first layer of the file, then the compares of the second layer of the file, and so on.
pub fn compares(name: &str) -> Vec<Pair> {
    plain_text(name).compares().collect()
}

/// `layers` returns the layers of `data/<name>`, one list of compares each, as
/// the file wrote the layers.
pub fn layers(name: &str) -> Vec<Vec<Pair>> {
    plain_text(name)
        .layers()
        .iter()
        .map(|layer| layer.pairs().to_vec())
        .collect()
}

/// `count` returns `value` as the non-zero count a construction takes.
pub fn count(value: u16) -> NonZeroU16 {
    NonZeroU16::new(value).expect("a positive count")
}

/// `pair` returns the compare-exchange of two positions. A test that builds an invalid
/// pair has a bug in the test, which is what the panic says.
pub fn pair(lo: u16, hi: u16) -> Pair {
    Pair::new(lo, hi).expect("a valid pair")
}

/// `network` returns the network that the one-line form `spec` names, which is how the
/// generated list of a function hands the construction of the candidate network of the function to
/// a check (`Variant::spec` of `xtask/src/catalog/networks.rs`). `file(data/sort-016.txt)` is the
/// network of a file, `matrix(data/sort-002.txt,2,8)` the matrix network of design decision D1 over
/// `2` registers of `8` values whose columns that file's network sorts, and
/// `select(data/sort-008.txt,2,8)` the selection network of design decision D24 of the same shape,
/// which moves the largest `k` values onto the last `k` positions in any order. `bitonic` names the
/// column sorter of one value, which has no compare and leaves the bitonic merges alone. A network
/// name counts from the repository root, and a reader of the crate counts from inside the `data/`
/// folder. A caller that sorts a fixed count of values asks the network for that count.
pub fn network(spec: &str) -> Network {
    let (form, rest) = spec
        .strip_suffix(')')
        .and_then(|spec| spec.split_once('('))
        .unwrap_or_else(|| panic!("{spec} names no network"));
    if form == "file" {
        return plain(inside_folder(rest));
    }
    let parts: Vec<&str> = rest.split(',').collect();
    let &[columns, registers, lanes] = parts.as_slice() else {
        panic!("{spec} names no column sorter, register count and lane count");
    };
    let [registers, lanes] = [registers, lanes].map(|word| {
        let value = word.parse::<NonZeroU16>();
        value.unwrap_or_else(|e| panic!("{spec}: {word} is no count: {e}"))
    });
    let columns = column_sorter(columns);
    let network = match form {
        "matrix" => columns.matrix(lanes).map(|built| built.network().clone()),
        "select" => columns
            .selection(registers, lanes)
            .map(|built| built.network().clone()),
        _ => panic!("the checks read no network form {spec}"),
    };
    let network = network.unwrap_or_else(|e| panic!("{spec}: {e}"));
    let positions = u32::from(registers.get()) * u32::from(lanes.get());
    assert_eq!(u32::from(network.inputs()), positions, "{spec}");
    network
}

/// `inside_folder` drops the `data/` a network name carries, because the generated list
/// names a network from the repository root and [`read`] reads from inside that folder.
fn inside_folder(name: &str) -> &str {
    name.strip_prefix("data/").unwrap_or(name)
}

/// `column_sorter` returns the sorter that decides the columns of a matrix network or
/// the groups of a selection network: `bitonic` is the column sorter of one value, which
/// has no compare, and anything else is the sorting network of that file.
fn column_sorter(word: &str) -> SortingNetwork {
    if word == "bitonic" {
        let one = Network::new(1, Vec::new()).expect("a network of one input names no pair");
        return SortingNetwork::prove(one).expect("a network without a compare sorts every input");
    }
    sorter(inside_folder(word))
}
