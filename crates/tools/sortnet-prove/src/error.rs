//! The ways in which a proof of a listing fails.

use sortnet_network::CheckError;

/// Why a listing has no proof.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Fault {
    /// The reader of the listing does not know the line.
    #[error("the reader does not know the line `{0}`")]
    Line(String),
    /// The model of the processor does not know the instruction, or a form of the operands.
    #[error("the model of the processor does not know the use of `{0}`")]
    Instruction(String),
    /// A label that a jump or an address names is missing.
    #[error("no line carries the label `{0}`")]
    Label(String),
    /// The listing runs past the last instruction, or a loop does not end.
    #[error("the listing does not return")]
    NoReturn,
    /// A fault of one instruction.
    #[error("`{line}`: {fault}")]
    At { line: String, fault: Box<Fault> },
    /// A lane depends on so many choices that the model cannot follow each one.
    #[error("a lane depends on more than {} choices", crate::values::MOST_OUTCOMES)]
    Choices,
    /// An access outside the memory that the caller hands over.
    #[error("an access of {bytes} bytes at {offset} of the {block} leaves the block")]
    Outside {
        block: String,
        offset: i64,
        bytes: usize,
    },
    /// An access that needs a multiple of the bytes stands elsewhere.
    #[error("an access of {bytes} bytes at {offset} of the {block} is not aligned")]
    Alignment {
        block: String,
        offset: i64,
        bytes: usize,
    },
    /// An address, a count, a permute or a jump depends on the values that the function sorts.
    #[error("`{0}` needs a number that the listing alone decides")]
    NotKnown(&'static str),
    /// An operation mixes the bits of two values.
    #[error("an operation on bits mixes the bits of two values")]
    Bits,
    /// The function returns with another value in a register that the calling convention keeps.
    #[error("the function does not give back the register {0} of the caller")]
    Register(String),
    /// The function changed a place that keeps the value of the caller.
    #[error("the function changes byte {offset} of the {block}")]
    Changed { block: String, offset: usize },
    /// An answer is no value that the compares of the function lead to.
    #[error("the answer at place {0} is no result of the compares")]
    NoAnswer(u16),
    /// A compare orders the values in another way than the element type does.
    #[error("a compare orders the values in another way than the element type does")]
    Ranking,
    /// A value goes into two compares, or into a compare and an answer.
    #[error("a value takes part in two compares at once, so the compares are no network")]
    UsedTwice,
    /// The answer at a place holds another rank than the place asks for.
    #[error("the answer at place {place} is the value of rank {rank}")]
    Rank { place: u16, rank: u16 },
    /// A carried value leaves beside a key of another place.
    #[error("the carried value at place {0} does not belong to the key of the place")]
    Parted(u16),
    /// The compares are a network that does not keep the promise of the function.
    #[error("the compares of the listing fail the proof: {0}")]
    Network(#[from] CheckError),
}
