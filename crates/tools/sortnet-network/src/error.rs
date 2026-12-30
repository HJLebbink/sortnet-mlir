//! The error types of the network library. Each variant names a condition
//! that a caller can act on.

use std::fmt;
use std::path::PathBuf;

use crate::check::MAX_PROOF_INPUTS;
use crate::reach::MAX_STATES;

/// A rule of the network shape that a pair, a layer or a network breaks.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NetworkError {
    /// `PairOrder` requires the first position of a pair below the second position.
    #[error("pair ({lo},{hi}) does not have its first position below its second")]
    PairOrder { lo: u16, hi: u16 },
    /// Every position must be below the number of inputs.
    #[error("position {position} is not below the input count {inputs}")]
    OutOfRange { position: u16, inputs: u16 },
    /// A position may appear only once in a layer.
    #[error("position {position} appears twice in one layer")]
    RepeatedInLayer { position: u16 },
    /// A layer must hold at least one pair.
    #[error("a layer holds no pair")]
    EmptyLayer,
    /// The input count of a joined network must fit in 16 bits.
    #[error("the joined network would have more than 65535 inputs")]
    TooWide,
    /// Merge-split needs a merge network whose two sorted parts have the
    /// same size: the size of one block.
    #[error("merge-split needs two parts of the same size, not {left} and {right}")]
    UnequalMergeParts { left: u16, right: u16 },
    /// Two networks that run one after the other need the same inputs.
    #[error("a network of {first} inputs cannot be followed by one of {next} inputs")]
    UnequalInputs { first: u16, next: u16 },
    /// The selection construction joins the candidates two at a time until one is left,
    /// so the number of registers must be a power of two.
    #[error("the selection construction needs a power of two registers, not {registers}")]
    RegistersNotPowerOfTwo { registers: u16 },
    /// The matrix construction doubles the merged lanes in each round, and the selection
    /// construction doubles the joined blocks, so both need a number of lanes that is a
    /// power of two.
    #[error("the construction needs a power of two lanes, not {lanes}")]
    LanesNotPowerOfTwo { lanes: u16 },
    /// The selection construction joins candidates two at a time and sorts the survivor with a
    /// bitonic merge, so the count of values to keep must be a power of two.
    #[error("the selection construction needs a power of two values to keep, not {top}")]
    TopNotPowerOfTwo { top: u16 },
    /// The selection construction keeps the values in one register at a time, so a register must
    /// hold at least the count of values to keep.
    #[error("a register of {lanes} lanes cannot hold {top} values to keep")]
    TopAboveLanes { top: u16, lanes: u16 },
    /// Each copy of a sorter takes one group of positions, and together the groups must hold every
    /// position of the network once, in ascending order within each group.
    #[error("the {groups} groups do not hold the {inputs} positions once each")]
    GroupsNotPartition { groups: usize, inputs: u16 },
    /// A merge round joins two groups at a time, so the round needs an even number of groups.
    #[error("merging groups needs an even number of groups, not {groups}")]
    OddGroups { groups: usize },
    /// A network over groups sorts the whole input only once one group is
    /// left to hold every position.
    #[error("{groups} groups are left, so the network of {inputs} positions does not sort yet")]
    GroupsRemain { groups: usize, inputs: u16 },
    /// A network over candidates selects the largest values only once one
    /// candidate is left to hold every position.
    #[error(
        "{groups} candidates are left, so the network of {inputs} positions does not select yet"
    )]
    CandidatesRemain { groups: usize, inputs: u16 },
    /// One step of a construction failed the proof of the step. The check names the input or the
    /// compare that shows the failure.
    #[error(transparent)]
    Unproved(#[from] CheckError),
}

/// A line of a network file that the reader cannot accept.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("line {line}: {problem}")]
pub struct ParseError {
    /// The line number, counted from 1.
    pub line: usize,
    /// What is wrong with the line.
    pub problem: ParseProblem,
}

/// What is wrong with one line of a network file.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ParseProblem {
    /// The first line must be a header that states the counts.
    #[error(
        "the line is not a header such as \"# Sorting network for 4 inputs, 5 CEs, 3 layers.\""
    )]
    Header,
    /// A line that is not a comment must be one layer of pairs.
    #[error("the line is not a layer such as \"[(0,2),(1,3)]\"")]
    Layer,
    /// The layer breaks a rule of the network shape.
    #[error(transparent)]
    Network(#[from] NetworkError),
    /// `ParseProblem::Count` is a count in the header that differs from the network below the
    /// header.
    #[error("the header states {header} {count}, but the network has {actual}")]
    Count {
        count: Count,
        header: usize,
        actual: usize,
    },
    /// `ParseProblem::Split` requires a merging network to state the two parts on the line after
    /// the header.
    #[error(
        "a merging network needs the line \"# Inputs 0 to A and inputs B to C must each be \
         sorted already.\" after its header, with B = A + 1 and C the last input"
    )]
    Split,
    /// `ParseProblem::Outputs` requires a selection network to state the output channels on the
    /// line after the header, as distinct positions of the network in ascending order.
    #[error(
        "a selection network needs the line \"# Outputs 2,3 hold the 2 largest values, in any \
         order.\" after its header, with the channels distinct and below the input count"
    )]
    Outputs,
}

/// A count that the header of a network file states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Count {
    /// The number of compare-exchange operations (CEs).
    Compares,
    /// The number of layers.
    Layers,
}

impl fmt::Display for Count {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Count::Compares => "CEs",
            Count::Layers => "layers",
        })
    }
}

/// A network file that cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum DataError {
    /// The file cannot be read from disk.
    #[error("{}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The file content is not a valid network.
    #[error("{}: {source}", path.display())]
    Parse { path: PathBuf, source: ParseError },
    /// The file name does not name a kind the `data/` reader accepts. The
    /// message lists the accepted forms, which `data::FILE_FORMS` holds.
    #[error("{}: the file name is not {}", path.display(), crate::data::FILE_FORMS)]
    FileName { path: PathBuf },
    /// The kind or the input count in the file name differs from the header.
    #[error("{}: the file name does not match the kind or the input count in the header", path.display())]
    NameMismatch { path: PathBuf },
}

/// A network that fails a check, or a check that cannot run.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CheckError {
    /// The proof of a selection tests every input of 0s and 1s, which is feasible only
    /// up to [`MAX_PROOF_INPUTS`] inputs.
    #[error(
        "the proof of a selection tests every input of 0s and 1s, which is feasible up to {MAX_PROOF_INPUTS} \
         inputs; this network has {inputs}"
    )]
    TooWideToProve { inputs: u16 },
    /// The proof of a sorting network follows the states that the network can reach, and
    /// a group of joined positions has more than [`MAX_STATES`] states.
    #[error(
        "the network of {inputs} inputs reaches more than {MAX_STATES} states of 0s and 1s on one \
         group of positions, which is too many to follow"
    )]
    TooManyStates { inputs: u16 },
    /// The network turns the input of 0s and 1s into an output that is not sorted.
    #[error(
        "the network turns the input {} into {}, which is not sorted",
        ZeroOne(input),
        ZeroOne(output)
    )]
    UnsortedZeroOne { input: Vec<bool>, output: Vec<bool> },
    /// A merging network needs two parts that are not empty.
    #[error("{inputs} inputs cannot split into two parts at {left}")]
    Split { left: u16, inputs: u16 },
    /// The proof of a merge round checks one pair of groups at a time, and a compare of the round
    /// reaches a position outside the pair, so the round does not merge the pair alone.
    #[error("compare ({lo},{hi}) reaches outside the pair of groups it should merge alone")]
    OutsideGroups { lo: u16, hi: u16 },
    /// The network leaves the input of 0s and 1s with too few 1s on the
    /// channels of a selection. `wanted` is the smaller of the number of
    /// channels and the number of 1s in the input, which is as many as the
    /// channels can hold.
    #[error(
        "the network leaves the input {} with {found} 1s on its output channels, where {wanted} \
         were possible",
        ZeroOne(input)
    )]
    MissingZeroOne {
        input: Vec<bool>,
        found: usize,
        wanted: usize,
    },
    /// The output channels of a selection are not a non-empty set of distinct
    /// positions of the network, in ascending order.
    #[error("{outputs:?} are not the output channels of a network of {inputs} inputs")]
    Channels { outputs: Vec<u16>, inputs: u16 },
}

/// Prints an input of 0s and 1s as a string such as `0110`.
struct ZeroOne<'a>(&'a [bool]);

impl fmt::Display for ZeroOne<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for &bit in self.0 {
            f.write_str(if bit { "1" } else { "0" })?;
        }
        Ok(())
    }
}
