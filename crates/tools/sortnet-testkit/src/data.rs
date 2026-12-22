//! The `data/` files the tests and the benchmarks read. Each helper names the
//! kind of network it wants and panics with the file name when the file holds
//! another kind, so a test states what it needs and nothing else.
//!
//! The path is relative to this crate, which sits at the same depth as every
//! crate whose tests read `data/`.

use std::num::NonZeroU16;
use std::path::{Path, PathBuf};

use sortnet_network::data::{DataFile, DataNetwork};
use sortnet_network::{Network, Pair, SelectionNetwork, SortingNetwork};

/// `folder` returns the `data/` folder of the repository, which holds the
/// network files.
pub fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../data")
        .to_path_buf()
}

/// `file` reads the network file `data/<name>`.
pub fn file(name: &str) -> DataFile {
    sortnet_network::data::read(&folder().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// `sorter` returns the network of `data/<name>` with the promise that it sorts.
pub fn sorter(name: &str) -> SortingNetwork {
    match file(name).network {
        DataNetwork::Sorting(sorting) => sorting,
        DataNetwork::Merging(_) | DataNetwork::Plain(_) | DataNetwork::Selecting(_) => {
            panic!("{name} is not a sorting network")
        }
    }
}

/// `selection` returns the network of `data/<name>` with its output channels.
pub fn selection(name: &str) -> SelectionNetwork {
    match file(name).network {
        DataNetwork::Selecting(selecting) => selecting,
        DataNetwork::Sorting(_) | DataNetwork::Merging(_) | DataNetwork::Plain(_) => {
            panic!("{name} is not a selection network")
        }
    }
}

/// `plain` returns the network of `data/<name>` without a promise, which is what
/// a test that only reads its layers needs.
pub fn plain(name: &str) -> Network {
    file(name).network.network().clone()
}

/// `plain_text` reads `data/<name>` by its text alone, without the rule that a
/// file name states its kind and its input count. A picture of a network the
/// tools wrote, whose header says `# Network for`, needs that looser reader.
fn plain_text(name: &str) -> Network {
    let path = folder().join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    sortnet_network::data::parse(&text)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .network
        .network()
        .clone()
}

/// `compares` returns the compares of `data/<name>` in the order the file wrote
/// them: those of its first layer, then those of its second, and so on.
pub fn compares(name: &str) -> Vec<Pair> {
    plain_text(name).compares().collect()
}

/// `layers` returns the layers of `data/<name>`, one list of compares each, as
/// the file wrote them.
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
/// one has a bug of its own, which is what the panic says.
pub fn pair(lo: u16, hi: u16) -> Pair {
    Pair::new(lo, hi).expect("a valid pair")
}

/// `network` returns the network that the one-line form `spec` names, which is how the
/// generated list of a function hands the construction of its candidate network to a
/// check (`Variant::spec` of `xtask/src/catalog/networks.rs`). `file(data/sort-016.txt)` is the
/// network of a file, `matrix(data/sort-008.txt,2,8)` the matrix network of design
/// decision D1 over `2` registers of `8` values whose columns that file's network
/// sorts, and `select(data/sort-008.txt,2,8)` the selection network of design decision
/// D24 of the same shape, which moves the largest `k` values onto the last `k`
/// positions in any order. `bitonic` names the column sorter of one value, which has no
/// compare and leaves the bitonic merges alone. A network name counts from the
/// repository root, and a reader of this crate counts from inside the `data/` folder.
/// A caller that sorts a fixed count of values asks the network for that count.
pub fn network(spec: &str) -> Network {
    if let Some(name) = form("file", spec) {
        return plain(inside_folder(name));
    }
    let (widening, rest) = if let Some(rest) = form("matrix", spec) {
        (true, rest)
    } else if let Some(rest) = form("select", spec) {
        (false, rest)
    } else {
        panic!("the checks read no network form {spec}");
    };
    let parts: Vec<&str> = rest.split(',').collect();
    let [columns, registers, lanes] = parts.as_slice() else {
        panic!("{spec} names no column sorter, register count and lane count");
    };
    let (columns, registers, lanes) = (
        column_sorter(columns),
        counts(spec, registers),
        counts(spec, lanes),
    );
    let network = if widening {
        columns
            .matrix(lanes)
            .unwrap_or_else(|e| panic!("{spec}: {e}"))
            .network()
            .clone()
    } else {
        columns
            .selection(registers, lanes)
            .unwrap_or_else(|e| panic!("{spec}: {e}"))
            .network()
            .clone()
    };
    assert_eq!(
        usize::from(network.inputs()),
        usize::from(registers.get()) * usize::from(lanes.get()),
        "{spec} builds a network of {} inputs",
        network.inputs(),
    );
    network
}

/// `form` returns what stands inside the parentheses of `word(...)` in `spec`, and
/// nothing when `spec` is not of that form.
fn form<'a>(word: &str, spec: &'a str) -> Option<&'a str> {
    spec.strip_prefix(word)?
        .strip_prefix('(')?
        .strip_suffix(')')
}

/// `inside_folder` drops the `data/` a network name carries, because the generated list
/// names a network from the repository root and [`file`] reads from inside that folder.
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

/// `counts` returns `word` as one of the counts a network construction takes.
fn counts(spec: &str, word: &str) -> NonZeroU16 {
    let Ok(count) = word.parse::<u16>() else {
        panic!("{spec}: {word} is not a count of registers or lanes");
    };
    NonZeroU16::new(count).unwrap_or_else(|| panic!("{spec} names no count of registers or lanes"))
}
