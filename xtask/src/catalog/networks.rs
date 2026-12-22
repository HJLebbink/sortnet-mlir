//! The networks of the catalog. The module reads the sorting networks of `data/`,
//! builds the matrix networks and the bitonic networks of design decision D1, and
//! lists the candidate networks of one length at one CPU feature set (design decision
//! D22). The module names no family and writes no MLIR.

use super::*;

/// The network of one function at one CPU feature set.
#[derive(Clone)]
pub(crate) struct Variant {
    /// The network. The network has at least as many inputs as the function has
    /// values; the inputs beyond the values of the function are padding.
    pub(super) network: Network,
    /// Where the network comes from: which of the four shapes built the network, and
    /// the network or construction behind the shape.
    pub(super) source: Source,
    /// What the network keeps when the network selects rather than sorts, and which
    /// layers of the network may write one position of a pair only. Nothing for a
    /// sort, because the caller reads every position of the result. A selection that
    /// writes the whole array of the caller also carries nothing, because the three
    /// lists tell the pass which positions the pass may leave behind. See
    /// [`Variant::tail`].
    pub(super) selection: Option<Selection>,
}

/// What a candidate network keeps, and what the layers of the network still have to
/// deliver to one another (design decision D26).
///
/// The network library owns both facts: the kept positions are the promise of a
/// `SelectionNetwork`, and the layers that need one end of each pair are the census
/// of [`SelectionNetwork::needs`]. The generated function writes the two facts into
/// the network attribute, where the pass reads the two facts.
#[derive(Clone)]
pub(crate) struct Selection {
    /// The positions of the array the caller reads, in increasing order.
    pub(super) keeps: Vec<u16>,
    /// The indices of the layers that need the upper position of a pair only.
    upper_only: Vec<u32>,
    /// The indices of the layers that need the lower position of a pair only.
    lower_only: Vec<u32>,
}

impl Selection {
    /// `of` returns the promise of `selection` and the layers that the census of
    /// `selection` calls one-sided.
    pub(super) fn of(selection: &SelectionNetwork) -> Selection {
        let layers = |need: Needs| {
            selection
                .needs()
                .iter()
                .enumerate()
                .filter(|(_, found)| **found == need)
                .map(|(at, _)| {
                    u32::try_from(at).expect("a network has fewer than four billion layers")
                })
                .collect()
        };
        Selection {
            keeps: selection.outputs().to_vec(),
            upper_only: layers(Needs::Upper),
            lower_only: layers(Needs::Lower),
        }
    }

    /// `attribute` returns the three lists in the syntax of the network
    /// attribute, each list with the comma that sets the list off.
    pub(super) fn attribute(&self) -> String {
        format!(
            "{}{}{}",
            list("keeps", &self.keeps),
            list("upper_only", &self.upper_only),
            list("lower_only", &self.lower_only)
        )
    }

    /// `tail` returns how many values the function can store as the end of the
    /// array, or nothing when the kept positions are not the last of the array.
    /// Every selection that the network library builds keeps the highest channels
    /// of the last register of the selection, which is the shape that lets the
    /// function store the answer alone and leave the rest of the array to the
    /// caller.
    fn tail(&self, inputs: u16) -> Option<u16> {
        let count = u16::try_from(self.keeps.len()).ok()?;
        let first = inputs.checked_sub(count)?;
        self.keeps
            .iter()
            .enumerate()
            .all(|(at, &position)| {
                position == first + u16::try_from(at).expect("fewer keeps than a u16 holds")
            })
            .then_some(count)
    }
}

/// `list` returns `, name=[a,b,c]`, or nothing when `entries` is empty, so that
/// a sort carries none of the three lists of a selection.
fn list<T: std::fmt::Display>(name: &str, entries: &[T]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let entries: Vec<String> = entries.iter().map(T::to_string).collect();
    format!(", {name}=[{}]", entries.join(","))
}

/// `count_word` returns how English writes the count of answers that a top-k
/// function hands the caller, which is how the banner of the family names the
/// count. The table holds a word for the counts that the family and the checks of
/// the family use, and nothing for another count, whose banner prints the digits.
pub(super) fn count_word(kept: usize) -> Option<&'static str> {
    match kept {
        2 => Some("two"),
        4 => Some("four"),
        8 => Some("eight"),
        16 => Some("sixteen"),
        32 => Some("thirty-two"),
        _ => None,
    }
}

/// Where the network of a built function comes from: one of the four shapes the
/// catalog builds. Each shape holds the network behind the shape and carries a path
/// only where a file of `data/` stands behind the network
/// (`docs/design-rules.md` rule 6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Source {
    /// The network of the file `path` of `data/`, as the file has the network.
    File { path: String },

    /// The matrix construction of design decision D1: `registers` registers of
    /// `lanes` values, whose columns [`Columns`] sorts. At one register the shape
    /// is the bitonic sorter: the column sorter of one value is a network of one
    /// input and no compare, so the bitonic merges are all that is left of the
    /// construction.
    Matrix {
        columns: Columns,
        registers: u16,
        lanes: u16,
    },

    /// The selection construction of design decision D24 over `registers`
    /// registers of `lanes` values, whose groups the network of `path` sorts. The
    /// construction keeps the `k` largest values on the last `k` positions and
    /// leaves the order of the `k` values free.
    Selection {
        path: String,
        registers: u16,
        lanes: u16,
    },

    /// Batcher's odd-even merge of two sorted parts of `parts` values each, which
    /// the network library builds and proves over `(parts + 1)²` zero-one inputs
    /// (`MergeNetwork::batcher`, `crates/tools/sortnet-network/src/batcher.rs`). No
    /// file stands behind the merge, so the shape carries no path:
    /// [`Variant::phrase`] is what names the merge.
    Batcher { parts: u16 },
}

impl Source {
    /// `path` returns the file of `data/` the network comes from, and nothing for
    /// a network the network library builds in code, which no file holds.
    fn path(&self) -> Option<&str> {
        match self {
            Source::File { path } | Source::Selection { path, .. } => Some(path),
            Source::Matrix { columns, .. } => columns.path(),
            Source::Batcher { .. } => None,
        }
    }

    /// `phrase` returns the network in words: the construction of the network and
    /// the network behind the construction. The stage-1 comment, the banner of a
    /// listing that names the construction, and [`Variant::describe`] share the
    /// words, so the three cannot drift apart.
    pub(super) fn phrase(&self) -> String {
        match self {
            Source::File { path } => format!("the network of {path}"),
            Source::Matrix {
                columns,
                registers,
                lanes,
            } => format!(
                "the matrix network of {registers} registers of {lanes} values from {} (design \
                 decision D1)",
                columns.phrase()
            ),
            Source::Selection {
                path,
                registers,
                lanes,
            } => format!(
                "the selection network of {path} over {registers} registers of {lanes} lanes"
            ),
            Source::Batcher { parts } => batcher_phrase(*parts),
        }
    }

    /// `provenance` returns the shortest words that name the network behind the
    /// construction, for the banner that opens a generated file: the file of
    /// `data/` where a file stands behind the network, and the name of the
    /// construction where no file stands behind the network. A matrix network names
    /// the column sorter of the matrix network, and the words of the column sorter
    /// say whether a file stands behind the column sorter.
    fn provenance(&self) -> String {
        match self {
            Source::File { path } | Source::Selection { path, .. } => path.clone(),
            Source::Matrix { columns, .. } => columns.phrase(),
            Source::Batcher { parts } => batcher_phrase(*parts),
        }
    }

    /// `spec` returns the network in the single-line form that the execution checks
    /// read: `file(data/sort-016.txt)` for the network of a file,
    /// `matrix(data/sort-008.txt,2,8)` for the matrix construction of design
    /// decision D1 over `registers` registers of `lanes` values, whose columns
    /// the named file sorts, and `select(data/sort-008.txt,2,8)` for the
    /// selection construction of design decision D24 over the shape of `registers`
    /// registers of `lanes` values.
    /// `bitonic` stands for the column sorter that has no compare. The checks
    /// rebuild the network from the form and carry a value beside every key with
    /// the rebuilt network. The construction travels and the compares of the
    /// network do not, because the matrix network of 256 values names thousands of
    /// compares. A merge network answers with the name `batcher(16)`, the
    /// construction behind `cargo xtask network batcher --left 16 --right 16`; no
    /// check of the family rebuilds a merge network from the name, because the
    /// merge has no carried vector to rebuild.
    fn spec(&self) -> String {
        match self {
            Source::File { path } => format!("file({path})"),
            Source::Matrix {
                columns,
                registers,
                lanes,
            } => {
                let columns = match columns {
                    Columns::Bitonic => "bitonic".to_string(),
                    columns @ (Columns::File { .. } | Columns::Copied { .. }) => columns.phrase(),
                };
                format!("matrix({columns},{registers},{lanes})")
            }
            Source::Selection {
                path,
                registers,
                lanes,
            } => format!("select({path},{registers},{lanes})"),
            Source::Batcher { parts } => format!("batcher({parts})"),
        }
    }
}

/// The network that sorts the columns of one register of a matrix network. A matrix
/// network has a file of `data/` behind the column sorter, except when the column
/// sorter is the bitonic sorter of one register: the bitonic sorter holds no
/// compare, so no file holds the bitonic sorter either.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Columns {
    /// The network of the file `path` of `data/`, used as the file has the network.
    File { path: String },

    /// The matrix network of `lanes` lanes whose columns the network of `path`
    /// sorts, which is the column sorter above the reach of `data/`: the widest
    /// network of the folder is the base that the copy uses (`column_sorter`).
    Copied { path: String, lanes: u16 },

    /// The bitonic construction over the lanes alone, which is the column sorter
    /// of one register and holds no compare at all.
    Bitonic,
}

impl Columns {
    /// `path` returns the file of `data/` behind the column sorter, and nothing
    /// for the bitonic construction, which no file holds.
    fn path(&self) -> Option<&str> {
        match self {
            Columns::File { path } | Columns::Copied { path, .. } => Some(path),
            Columns::Bitonic => None,
        }
    }

    /// `phrase` returns the words that say where the column sorter comes from, as
    /// the phrase of a matrix network names the column sorter: the file of `data/`,
    /// the file of the network that a wider sorter copies with the lanes after the
    /// name of the file, or the bitonic construction.
    pub(super) fn phrase(&self) -> String {
        match self {
            Columns::File { path } => path.clone(),
            Columns::Copied { path, lanes } => format!("{path} over {lanes} lanes"),
            Columns::Bitonic => BITONIC.to_string(),
        }
    }
}

impl Variant {
    /// `path` returns the file of `data/` the network comes from, and nothing for
    /// a network the network library builds in code, such as a merge.
    pub(crate) fn path(&self) -> Option<&str> {
        self.source.path()
    }

    /// `inputs` returns the count of values the network takes: the values of the
    /// function and the padding that the rules of the network need beside the
    /// values.
    pub(crate) fn inputs(&self) -> u16 {
        self.network.inputs()
    }

    /// `tail` returns how many of the last positions of the array the function
    /// stores alone, together with what the network keeps, or nothing when the
    /// function stores the whole array. Only the aligned form of a selection whose
    /// kept positions are the last positions of the array does. A store that leaves
    /// the other positions to the caller is also the only case in which the pass
    /// may leave a position behind (design decision D26).
    pub(crate) fn tail(&self, form: Form, length: u16) -> Option<(&Selection, u16)> {
        if form != Form::Aligned {
            return None;
        }
        let selection = self.selection.as_ref()?;
        let kept = selection.tail(length)?;
        Some((selection, kept))
    }

    /// `phrase` returns the network in words: the construction of the network and
    /// the network behind the construction. The stage-1 comment, the banner of the
    /// family that names the construction, and [`Variant::describe`] share
    /// [`Source::phrase`], so the three cannot drift apart.
    pub(crate) fn phrase(&self) -> String {
        self.source.phrase()
    }

    /// `provenance` returns the shortest words that name the network behind the
    /// construction, for the banner that opens a generated file: the file of
    /// `data/` where a file stands behind the network, and the name of the
    /// construction where no file stands behind the network.
    pub(crate) fn provenance(&self) -> String {
        self.source.provenance()
    }

    /// `describe` returns the network in words, for the table of choices and
    /// the selection files (design decision D22). The name of the file names the
    /// network of a file, and the name of the construction names a network that a
    /// construction builds.
    pub(crate) fn describe(&self) -> String {
        match &self.source {
            Source::File { path } => path.clone(),
            source
            @ (Source::Matrix { .. } | Source::Selection { .. } | Source::Batcher { .. }) => {
                source.phrase()
            }
        }
    }

    /// `spec` returns the network in the single-line form that the execution checks
    /// read, which is [`Source::spec`].
    pub(crate) fn spec(&self) -> String {
        self.source.spec()
    }
}

/// The phrase that names the merge network of two sorted parts of `parts` values
/// each, which the banner of a merge listing, the row of the choice table and the
/// comment of stage 1 all share: Batcher's odd-even merge, the construction
/// `MergeNetwork::batcher` builds and proves
/// (`crates/tools/sortnet-network/src/batcher.rs`).
fn batcher_phrase(parts: u16) -> String {
    format!("Batcher's odd-even merge of two sorted parts of {parts} values")
}

/// `registers_for` returns how many registers of `lanes` values the matrix network of
/// `length` values has: the fewest that hold the values and that a network of `sorters`
/// sorts as a column. The next power of two stands in above the networks of `sorters`,
/// and for an element type whose instructions need a power of two of lanes. The count is
/// one when the values fit in a single register, where the network of one register is the
/// bitonic sorter.
fn registers_for(
    length: u16,
    lanes: u16,
    element: Element,
    sorters: &BTreeMap<u16, Sorter>,
) -> u16 {
    let fewest = length.div_ceil(lanes);
    let whole = fewest.next_power_of_two();
    if fewest == 1 || element.needs_power_of_two_lanes() {
        return whole;
    }
    let sorted = sorters.range(fewest..whole).next();
    sorted.map_or(whole, |(&registers, _)| registers)
}

/// A network that sorts the columns of a matrix, with the [`Columns`] that says
/// where the network comes from. For a network of `data/` the [`Columns`] value
/// names the file of the network; for a column sorter above the reach of `data/`
/// the [`Columns`] value names the file of the network that the copy uses and the
/// lanes after the name of the file, and the bitonic sorter of one register names
/// the construction that builds the bitonic sorter.
type Sorter = (SortingNetwork, Columns);

/// The lengths that need a sort function without a sorting network in `data/`
/// (design decision D21). The widest register holds 64 `u8` values, so every size
/// needs more than one register at every CPU feature set and for every element
/// type, and every variant of the sizes is a matrix network. The sizes between two powers
/// of two take the parts of the long-list sort, whose lengths are spread evenly, so that
/// a part does not pay for the next power of two.
pub(super) const LENGTHS_WITHOUT_A_NETWORK: [u16; 9] = [96, 160, 192, 224, 256, 320, 384, 448, 512];

/// `largest_length` returns the largest length a sort function covers: the last of
/// [`LENGTHS_WITHOUT_A_NETWORK`], which lies above every network of `data/`. The drop-in
/// sort of design decision D21 declines every longer slice.
pub(crate) fn largest_length() -> u16 {
    let [.., largest] = LENGTHS_WITHOUT_A_NETWORK;
    largest
}

/// `lengths` returns every length a sort function covers: each count that `data/`
/// holds a sorting network for, and the sizes that need a sort function without a
/// network in `data/`.
pub(super) fn lengths(sorters: &BTreeMap<u16, Sorter>) -> BTreeSet<u16> {
    sorters
        .keys()
        .copied()
        .chain(LENGTHS_WITHOUT_A_NETWORK)
        .collect()
}

/// The phrase that names where the column sorter of a matrix network comes from
/// when the column sorter has no compare at all: the column sorter of one value is
/// the bitonic construction over the lanes alone.
const BITONIC: &str = "the bitonic construction";

/// `cached` returns what `cache` holds for `key`, or what `build` makes for the
/// key, which the cache keeps so that the second lookup of one key never builds
/// the value again. Every cache of the module stands in front of a network that a
/// construction has to prove (`docs/design-rules.md` rule 1).
pub(super) fn cached<K, V>(
    cache: &mut BTreeMap<K, V>,
    key: K,
    build: impl FnOnce() -> Result<V, String>,
) -> Result<V, String>
where
    K: Ord + Clone,
    V: Clone,
{
    if let Some(value) = cache.get(&key) {
        return Ok(value.clone());
    }
    let value = build()?;
    cache.insert(key, value.clone());
    Ok(value)
}

/// `column_sorter` returns the network that sorts the columns of a matrix of
/// `registers` registers, with the phrase that names the origin of the network.
/// The network of `data/` for that many inputs sorts the columns while `data/`
/// holds such a network. Above that reach the column sorter is a matrix network
/// that `SortingNetwork::matrix` builds, and `SortingNetwork::matrix` proves every
/// merge round that the builder appends (`docs/design-rules.md` rule 1).
///
/// The widest network `data/` holds is the base of that matrix, because the column
/// sort copies the network of the base once per lane, so a wide base means fewer
/// compares overall. For 256 columns the matrix needs 3,894 compares, where the
/// 16-input network over 16 lanes needs 4,304, and the sort of 512 values above
/// the 256-column matrix spends 7% fewer instructions (`cargo xtask lower`).
/// `built` keeps each column sorter built so far, so that the builder builds each
/// column sorter once.
fn column_sorter(
    length: u16,
    element: Element,
    feature_set: &FeatureSet,
    registers: u16,
    sorters: &BTreeMap<u16, Sorter>,
    built: &mut BTreeMap<u16, Sorter>,
) -> Result<Sorter, String> {
    // The column sorter of one value is a network of one input and no compare,
    // so nothing is left of the matrix construction but the bitonic merges.
    // `data/` holds no network of one input, and the bitonic sorter needs none, so
    // the check of one register comes before the lookups below.
    if registers == 1 {
        return cached(built, registers, || {
            Ok((one_value_sorter(), Columns::Bitonic))
        });
    }
    if let Some(sorter) = sorters.get(&registers) {
        return Ok(sorter.clone());
    }
    // The widest network of `data/` whose input count divides the columns. A count of
    // registers above the networks of `data/` is a power of two ([`registers_for`]), so the
    // lanes come out a power of two, which the matrix construction needs.
    cached(built, registers, || {
        let widest = sorters
            .iter()
            .rev()
            .find(|&(inputs, _)| inputs.is_power_of_two() && registers.is_multiple_of(*inputs));
        let Some((inputs, (columns, file))) = widest else {
            return Err(format!(
                "{length} values of {} at {} need {registers} registers, and data/ holds no \
                 sorting network to build a column sorter from",
                element.name(),
                feature_set.title
            ));
        };
        let lanes = registers / *inputs;
        let lane_count = NonZeroU16::new(lanes).expect("the column sorter has a lane to sort");
        let network = columns
            .matrix(lane_count)
            .map_err(|e| format!("the column sorter of {registers} inputs: {e}"))?;
        let file = file.path().ok_or_else(|| {
            format!(
                "the widest network of data/ that divides {registers} registers builds its \
                 columns by a construction, which names no file to copy"
            )
        })?;
        Ok((
            network,
            Columns::Copied {
                path: file.to_string(),
                lanes,
            },
        ))
    })
}

/// `one_value_sorter` returns the sorting network of one input and no layers. The
/// network of one input is the column sorter of a matrix of one register: one
/// column of one value is sorted already, so the bitonic merges are all that is
/// left of the construction. `SortingNetwork::prove` is what makes the network of
/// one input a sorter (`docs/design-rules.md` rule 1).
fn one_value_sorter() -> SortingNetwork {
    let network = Network::new(1, Vec::new()).expect("a network of one input names no position");
    SortingNetwork::prove(network).expect("a network without a compare sorts every input")
}

/// `matrix_network` returns the matrix network of `registers` registers of
/// `lanes` values whose columns `columns` sorts, and keeps the network in
/// `matrices` so that the builder builds each matrix once. The `lanes` of a sort
/// that does not fill a register are the length of the sort rounded up to a power
/// of two, which is the width that the sort pads to, and one register of that many
/// lanes is the bitonic sorter.
pub(super) fn matrix_network(
    registers: u16,
    lanes: u16,
    columns: &SortingNetwork,
    file: &str,
    matrices: &mut BTreeMap<(u16, u16), Network>,
) -> Result<Network, String> {
    cached(matrices, (registers, lanes), || {
        let lane_count = NonZeroU16::new(lanes).ok_or("a register holds no value")?;
        let matrix = columns.matrix(lane_count).map_err(|e| {
            format!(
                "the matrix network of {registers} registers of {lanes} values from {file}: {e}"
            )
        })?;
        Ok(matrix.network().clone())
    })
}

/// The files of `data/` that hold a network that a function may use beside the
/// network of the length of the function, so that the model has two networks of
/// that length to choose between (design decision D22).
///
/// A file of the list carries a word after the digits of the length of the file,
/// and the word says what the network of the file optimizes, as
/// `sort-006-masks.txt` does. The file of
/// three digits alone is the network of the rule of design decision D1, which
/// [`sorters`] reads as the single network of the length: [`sorters`] skips every file
/// with a word, so a second network never takes the place of the first. Every file
/// of the list joins the candidates of a function under the rule of the file, which
/// [`candidates_at`] holds, and a file with no rule there is an error rather than a
/// network offered everywhere.
const SECOND_CANDIDATES: [Second; 2] = [Second::Masks, Second::Layers];

/// The second network that a function may be handed beside the network of the
/// length of the function: one file of `data/` each, with the rule that decides
/// where the file joins the candidates of a function ([`candidates_at`],
/// `docs/design-rules.md` rule 5).
///
/// A file of `data/` carries a word after the digits of the length of the file, and
/// the word says what the network of the file optimizes, as `sort-006-masks.txt` does.
/// The file of three digits alone is the network of the rule of design decision D1,
/// which [`sorters`] reads as the single network of the length: [`sorters`] skips
/// every file with a word, so a second network never takes the place of the first.
/// Every arm of the enum joins the candidates of a function under a separate rule,
/// which [`candidates_at`] holds, so an arm that no rule answers is a compile error
/// rather than a network offered at every function of the length of the arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Second {
    /// The second network of 6 inputs, which has more compares and fewer select
    /// masks than the network of `data/sort-006.txt`.
    Masks,

    /// The second network of 56 inputs, which has fewer layers and more compares
    /// than the network of `data/sort-056.txt`.
    Layers,
}

impl Second {
    /// `path` returns the file of `data/` that holds the network.
    fn path(self) -> &'static str {
        match self {
            Second::Masks => MASK_CANDIDATE,
            Second::Layers => LAYERS_CANDIDATE,
        }
    }
}

/// The second network of 6 inputs, which has more compares and fewer select
/// masks than `data/sort-006.txt`.
const MASK_CANDIDATE: &str = "data/sort-006-masks.txt";

/// The second network of 56 inputs, which has fewer layers and more compares
/// than the network of `data/sort-056.txt`.
const LAYERS_CANDIDATE: &str = "data/sort-056-layers.txt";

/// A second candidate network of one length, with the [`Second`] that says which
/// file the network came from, as [`Sorter`] holds the single network of a length.
type SecondNetwork = BTreeMap<u16, (Second, Variant)>;

/// `second_candidates` returns every network of [`SECOND_CANDIDATES`] by input
/// count. [`sorters`] never reads the files of [`SECOND_CANDIDATES`], so the
/// promise of each second network is checked here, where the catalog decides to
/// sort with the second network (`docs/design-rules.md` rule 1).
fn second_candidates(root: &Path) -> Result<SecondNetwork, String> {
    let mut candidates = BTreeMap::new();
    for second in SECOND_CANDIDATES {
        let file = second.path();
        let network = read_sorter(&root.join(file))?.network().clone();
        let inputs = network.inputs();
        // A proof tests every input of 0s and 1s, which reaches 32 inputs
        // (`sortnet_network::check::MAX_PROOF_INPUTS`). A wider second network
        // keeps the promise that the file of the network states, the way
        // [`sorters`] takes every file of `data/`, and rests on the random checks
        // of `crates/tools/sortnet-network/tests/data_files.rs`, which read the
        // whole folder.
        if inputs <= sortnet_network::check::MAX_PROOF_INPUTS {
            SortingNetwork::prove(network.clone())
                .map_err(|e| format!("{file} does not sort every input: {e}"))?;
        }
        let previous = candidates.insert(
            inputs,
            (
                second,
                Variant {
                    network,
                    source: Source::File {
                        path: file.to_string(),
                    },
                    selection: None,
                },
            ),
        );
        if previous.is_some() {
            return Err(format!("{file} is a second network of {inputs} inputs"));
        }
    }
    Ok(candidates)
}

/// The networks that every family builder of one run shares, read from `data/`
/// once, with the caches of the networks that a builder builds and proves beside
/// the networks of `data/`.
///
/// A run builds the value once and hands the value to every builder, so that the
/// builders read the folder once and build and prove each network once. The caches
/// hold what an earlier builder of one run already made, and a builder never
/// writes an entry that no lookup reads (`docs/design-rules.md` rule 8). The
/// builders run one after another, so no two builders hold a cache at once.
pub(crate) struct Inputs {
    /// The repository, which holds the `data/` folder a cache miss reads.
    root: PathBuf,
    /// The sorting network of each length `data/` holds, by input count.
    pub(super) sorters: BTreeMap<u16, Sorter>,
    /// The second network of each length that has one.
    second: SecondNetwork,
    /// The column sorters built so far, by the count of columns of each sorter.
    columns: BTreeMap<u16, Sorter>,
    /// The matrix networks built so far, by registers and lanes.
    matrices: BTreeMap<(u16, u16), Network>,
    /// The selection networks built so far, by `k`, registers and lanes.
    pub(super) selections: BTreeMap<(u16, u16, u16), SelectionNetwork>,
    /// The top-k group sorter of each `k` read so far.
    groups: BTreeMap<u16, SortingNetwork>,
}

impl Inputs {
    /// `new` reads the networks of `data/` that the builders share and starts every
    /// cache empty, because the builders build nothing until a builder asks for a
    /// network.
    pub(crate) fn new(root: &Path) -> Result<Inputs, String> {
        Ok(Inputs {
            root: root.to_path_buf(),
            sorters: sorters(root)?,
            second: second_candidates(root)?,
            columns: BTreeMap::new(),
            matrices: BTreeMap::new(),
            selections: BTreeMap::new(),
            groups: BTreeMap::new(),
        })
    }

    /// `group_sorter` returns the network that sorts one group of `k` lanes, the
    /// answer of [`read_sorter`], which the run reads the first time a builder asks
    /// for the group sorter.
    pub(super) fn group_sorter(&mut self, k: u16) -> Result<SortingNetwork, String> {
        let root = &self.root;
        cached(&mut self.groups, k, || {
            read_sorter(&root.join(sorter_file(k)))
        })
    }

    /// `candidate_lists` returns the candidate networks of `length` values of
    /// `element`, one list per feature set of `feature_sets` in the order of
    /// `feature_sets`, as [`Function::candidates`] holds the lists: the network of
    /// the rule of design decision D1 first, and beside the first network every
    /// second network of design decision D22 that joins under the rule of the
    /// second network. The caches of `self` stand behind every answer, so the
    /// family builder that asks for a shape again reads what an earlier builder of
    /// one run already made.
    pub(super) fn candidate_lists(
        &mut self,
        length: u16,
        element: Element,
        feature_sets: &[&'static FeatureSet],
    ) -> Result<Vec<Arc<[Variant]>>, String> {
        let (sorters, second, columns, matrices) = (
            &self.sorters,
            &self.second,
            &mut self.columns,
            &mut self.matrices,
        );
        feature_sets
            .iter()
            .map(|&feature_set| {
                candidates_at(
                    length,
                    element,
                    feature_set,
                    sorters,
                    second,
                    columns,
                    matrices,
                )
                .map(Arc::from)
            })
            .collect()
    }
}

/// `candidates_at` returns the networks that a sort of `length` values of
/// `element` at `feature_set` may use, the network of the rule first. Each
/// candidate is the matrix construction of design decision D1 over the registers of
/// [`registers_for`], padded to the width of the
/// network of the candidate. At one register the construction leaves the bitonic
/// sorter, whose layers stay inside 128-bit blocks, where `llvm-mca` models
/// one-cycle shuffles and whose select masks repeat. When `data/` holds a network
/// for `length` too, the network of `data/` is a candidate as well, because just
/// above one register the padding of the matrix can cost more than the matrix
/// saves. A network of [`SECOND_CANDIDATES`] of the length joins the candidates
/// last, so that the network of the rule gives way only to a modelled gain. The
/// model of the feature set keeps one of the candidates (design decision D22).
/// `matrices` keeps each matrix network built so far, by registers and lanes, so
/// that the builder builds each matrix once.
fn candidates_at(
    length: u16,
    element: Element,
    feature_set: &FeatureSet,
    sorters: &BTreeMap<u16, Sorter>,
    second: &SecondNetwork,
    built: &mut BTreeMap<u16, Sorter>,
    matrices: &mut BTreeMap<(u16, u16), Network>,
) -> Result<Vec<Variant>, String> {
    let element_bits = element.bits();
    let lanes = feature_set.register_bits / element_bits;
    let own = sorters
        .get(&length)
        // The network of `length` inputs sorts at `length` lanes. The two floats
        // the hardware compares reach no instruction at a width that is not a
        // power of two (see [`Element::needs_power_of_two_lanes`]), so for the two
        // floats only the padded network below, of the next power of two, is a
        // candidate, and the network of `data/` is not.
        .filter(|_| length.is_power_of_two() || !element.needs_power_of_two_lanes())
        .map(|(sorter, columns)| -> Result<Variant, String> {
            // The single network of a length is the file of `data/` that holds the
            // network, which is what the table of choices names the network by
            // (design decision D22).
            let path = columns.path().ok_or(format!(
                "the network of {length} inputs names no file of data/ to offer it by"
            ))?;
            Ok(Variant {
                network: sorter.network().clone(),
                source: Source::File {
                    path: path.to_string(),
                },
                selection: None,
            })
        })
        .transpose()?;
    let registers = registers_for(length, lanes, element, sorters);
    // The lanes of the network: a sort that does not fill one register pads to the
    // next power of two of the length of the sort, which is the width that the sort
    // sorts, and a sort of whole registers uses the register of the feature set.
    let width = if registers == 1 {
        length.next_power_of_two()
    } else {
        lanes
    };
    let (columns, base) = column_sorter(length, element, feature_set, registers, sorters, built)?;
    let network = matrix_network(registers, width, &columns, &base.phrase(), matrices)?;
    let matrix = Variant {
        network,
        source: Source::Matrix {
            columns: base,
            registers,
            lanes: width,
        },
        selection: None,
    };
    // The first candidate is the network of the rule of design decision D1: the
    // file in `data/` for values that fit in one register, the matrix network
    // for more.
    let mut candidates = match own {
        Some(own) if registers == 1 => vec![own, matrix],
        own => std::iter::once(matrix).chain(own).collect(),
    };
    // Each second network joins under the rule of the arm of the second network,
    // so that a new arm of [`SECOND_CANDIDATES`] is a decision here rather than a
    // network offered at every function of the length of the arm
    // (`docs/design-rules.md` rule 5).
    if let Some((second, network)) = second.get(&length) {
        let joins = match second {
            // The masks network joins a sort of 64-bit values at a 512-bit register
            // alone. At that shape the port that runs the vector work receives 19
            // operations for a call of six values, and two operations of the 19 are
            // writes to a mask register. Five layers that share two masks give both mask
            // writes away: `llvm-mca` models 17.38 cycles against 19.34 for
            // six `u64`, and 17.45 against 19.41 for six `f64`. Six `u32` write five
            // mask registers whichever of the two networks the call holds, and a
            // 64-bit compare at one of the 128-bit feature sets is a blend and two
            // `xor`s rather than a minimum and a maximum, so the rule offers the
            // masks network only where the two mask writes are.
            Second::Masks => element.bits() == 64 && feature_set.mask_registers(),
            // The network of fewer layers competes at every sort of 56 values that
            // holds the network of the file, so that the two networks meet at one
            // function and the model keeps the cheaper of the two (design decision
            // D22). The two 16-bit floats are the only types of 56 values without the
            // candidate: a network of 56 half-precision values reaches no machine
            // instruction.
            Second::Layers => {
                let plain = sorter_file(length);
                candidates
                    .iter()
                    .any(|variant| variant.path() == Some(plain.as_str()))
            }
        };
        if joins {
            candidates.push(network.clone());
        }
    }
    Ok(candidates)
}

/// `sorter_file` returns the file of the network that sorts `inputs` values, relative to
/// the repository root. The top-k families copy that network onto the groups of a selection
/// network.
pub(crate) fn sorter_file(inputs: u16) -> String {
    format!("data/sort-{inputs:03}.txt")
}

/// `read_sorter` returns the sorting network of the file `path`. A file that promises less
/// than a sorted array is an error (`docs/design-rules.md` rule 1).
pub(crate) fn read_sorter(path: &Path) -> Result<SortingNetwork, String> {
    let file = data::read(path).map_err(|e| e.to_string())?;
    let DataNetwork::Sorting(sorting) = file.network else {
        return Err(format!("{} is not a sorting network", path.display()));
    };
    Ok(sorting)
}

/// `sorters` returns the sorting network of each length in `data/`, by input
/// count: the files named `sort-NNN.txt`. A file with a word after the digits of
/// the length of the file is a second network of the length
/// ([`SECOND_CANDIDATES`]) and is not read here.
pub(super) fn sorters(root: &Path) -> Result<BTreeMap<u16, Sorter>, String> {
    let dir = root.join("data");
    let mut paths: Vec<_> = crate::files::entries(&dir)?
        .into_iter()
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_prefix("sort-")?.strip_suffix(".txt"))
                .is_some_and(|digits| {
                    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
                })
        })
        .collect();
    paths.sort();
    let mut sorters = BTreeMap::new();
    for path in paths {
        let sorting = read_sorter(&path)?;
        let name = format!(
            "data/{}",
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("")
        );
        sorters.insert(
            sorting.network().inputs(),
            (sorting, Columns::File { path: name }),
        );
    }
    Ok(sorters)
}

#[cfg(test)]
mod tests;
