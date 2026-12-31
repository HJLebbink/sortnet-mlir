//! The memory that a listing reads and writes: the arrays of the caller, the stack and the constant
//! tables. An access outside the bytes of a block is a fault, so a proof also shows that a listing
//! stays inside the arrays of the caller.

use crate::error::Fault;
use crate::values::{Byte, Node, Term, Values, bytes_of_number, number};

/// The bytes of an address or of a general register.
pub(crate) const WORD: usize = 8;

/// The most bytes that a listing may use of the stack.
const STACK: i64 = 1 << 16;

/// The bytes of the stack that a run starts with. A listing that stores further below makes the
/// block longer.
const FIRST_STACK: i64 = 1 << 10;

/// The bytes of the caller above the stack that a listing may read. LLVM sometimes loads a register
/// from the stack where any value serves, and the load of a whole register can reach past a small
/// stack. A listing cannot use the bytes, because the bytes have no known value.
const ABOVE_STACK: i64 = 64;

/// One block of the memory.
pub(crate) struct Block {
    pub(crate) name: String,
    /// The bytes. The function may not touch a place that holds nothing.
    pub(crate) bytes: Vec<Option<Byte>>,
    /// The distance of the first byte from the address of the block.
    first: i64,
    /// What a masked load finds behind the values of the caller.
    padding: Option<Padding>,
    /// The distance of the address of the block from a multiple of 64 bytes.
    skew: i64,
}

/// The places behind the values of the caller, in an array that a listing reads under a mask. The
/// listing puts the value that sorts last into the lanes there, so a proof takes the lanes for
/// values of the network like all others: the network of every length is then the whole network.
pub(crate) struct Padding {
    /// The first byte behind the values.
    pub(crate) start: usize,
    /// The bytes of the values that stand for the padding.
    pub(crate) bytes: Vec<Byte>,
    /// The bits that the listing has to put into a lane, or nothing for a carried value.
    pub(crate) filler: Option<u64>,
}

impl Block {
    /// `new` returns the block `name` with `bytes`, whose address is the first byte.
    pub(crate) fn new(name: &str, bytes: Vec<Option<Byte>>) -> Block {
        Block {
            name: name.to_string(),
            bytes,
            first: 0,
            padding: None,
            skew: 0,
        }
    }

    /// `skewed` returns the block at an address `skew` bytes behind a multiple of 64 bytes, as an
    /// array that promises no alignment.
    pub(crate) fn skewed(self, skew: usize) -> Block {
        Block {
            skew: skew as i64,
            ..self
        }
    }

    /// `padded` returns the block with `padding` behind the values.
    pub(crate) fn padded(self, padding: Padding) -> Block {
        Block {
            padding: Some(padding),
            ..self
        }
    }
}

/// An address: the number of a block and the distance in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Address {
    pub(crate) block: u16,
    pub(crate) offset: i64,
}

impl Address {
    /// `moved` returns the address `distance` bytes further.
    pub(crate) fn moved(self, distance: i64) -> Address {
        Address {
            offset: self.offset.wrapping_add(distance),
            ..self
        }
    }
}

/// The blocks of the memory.
pub(crate) struct Memory {
    pub(crate) blocks: Vec<Block>,
    constants: u16,
    stack: u16,
    /// The stack from the offset on belongs to the caller.
    entry: i64,
}

impl Memory {
    /// `new` returns the memory of a run: the blocks `arrays` of the caller, in the order of the
    /// numbers of the blocks, the constant tables, and a stack without a known value. The caller
    /// keeps the stack pointer at a multiple of 16 bytes, and the call left `pushed` bytes behind.
    pub(crate) fn new(mut arrays: Vec<Block>, constants: &[u8], pushed: usize) -> Memory {
        let number = arrays.len() as u16;
        let constants = constants.iter().map(|&byte| Some(Byte::Known(byte)));
        arrays.push(Block::new("constant tables", constants.collect()));
        let unset = (-FIRST_STACK..ABOVE_STACK).map(|offset| Some(unset(offset)));
        arrays.push(Block {
            name: "stack".to_string(),
            bytes: unset.collect(),
            first: -FIRST_STACK,
            padding: None,
            skew: 0,
        });
        Memory {
            blocks: arrays,
            constants: number,
            stack: number + 1,
            // No multiple of 32 bytes, so a listing that needs such a multiple has to round.
            entry: -16 - pushed as i64,
        }
    }

    /// `constant` returns the address of byte `offset` of the constant tables.
    pub(crate) fn constant(&self, offset: i64) -> Address {
        Address {
            block: self.constants,
            offset,
        }
    }

    /// `stack` returns the address in the stack pointer when the function starts. The end of the
    /// stack block is a multiple of every alignment that a listing asks for.
    pub(crate) fn stack(&self) -> Address {
        Address {
            block: self.stack,
            offset: self.entry,
        }
    }

    /// `aligned` returns the address of the stack rounded down to a multiple of the power of two
    /// whose negative is `mask`.
    pub(crate) fn aligned(&self, address: Address, mask: i64) -> Result<Address, Fault> {
        if address.block != self.stack || mask.count_zeros() != mask.trailing_zeros() {
            return Err(Fault::NotKnown("a rounded address"));
        }
        Ok(Address {
            offset: address.offset & mask,
            ..address
        })
    }

    /// `place` returns the block of `address` and the places of the `bytes` bytes there.
    fn place(&self, address: Address, bytes: usize) -> Result<(usize, usize), Fault> {
        let block = &self.blocks[usize::from(address.block)];
        let start = usize::try_from(address.offset - block.first).ok();
        let start = start.filter(|start| start + bytes <= block.bytes.len());
        let start = start.ok_or_else(|| self.outside(address, bytes))?;
        Ok((address.block.into(), start))
    }

    /// `outside` returns the fault of an access that leaves the block.
    fn outside(&self, address: Address, bytes: usize) -> Fault {
        Fault::Outside {
            block: self.blocks[usize::from(address.block)].name.clone(),
            offset: address.offset,
            bytes,
        }
    }

    /// `load` returns the `bytes` bytes from `address` on.
    pub(crate) fn load(&self, address: Address, bytes: usize) -> Result<Vec<Byte>, Fault> {
        let mut loaded = vec![Byte::Known(0); bytes];
        self.load_into(address, &mut loaded)?;
        Ok(loaded)
    }

    /// `load_into` fills `target` with the bytes from `address` on.
    pub(crate) fn load_into(&self, address: Address, target: &mut [Byte]) -> Result<(), Fault> {
        if address.block == self.stack {
            // The bytes below the block are part of the stack too.
            let end = address.offset + target.len() as i64;
            if address.offset < -STACK || end > ABOVE_STACK {
                return Err(self.outside(address, target.len()));
            }
            let block = &self.blocks[usize::from(self.stack)];
            for (offset, target) in (address.offset..).zip(target) {
                *target = usize::try_from(offset - block.first)
                    .ok()
                    .and_then(|at| block.bytes[at])
                    .unwrap_or_else(|| unset(offset));
            }
            return Ok(());
        }
        let (block, start) = self.place(address, target.len())?;
        let bytes = &self.blocks[block].bytes[start..start + target.len()];
        for (target, byte) in target.iter_mut().zip(bytes) {
            *target = byte.ok_or_else(|| self.outside(address, bytes.len()))?;
        }
        Ok(())
    }

    /// `grow_stack` makes the block of the stack long enough for a store at `address`.
    fn grow_stack(&mut self, address: Address) {
        let block = &mut self.blocks[usize::from(address.block)];
        if address.block != self.stack || address.offset >= block.first || address.offset < -STACK {
            return;
        }
        let first = address.offset.min(2 * block.first).max(-STACK);
        let more = (first..block.first).map(|offset| Some(unset(offset)));
        block.bytes.splice(..0, more);
        block.first = first;
    }

    /// `check_alignment` checks that `address` is a multiple of `bytes`.
    pub(crate) fn check_alignment(&self, address: Address, bytes: usize) -> Result<(), Fault> {
        let block = &self.blocks[usize::from(address.block)];
        if (block.skew + address.offset).rem_euclid(bytes as i64) == 0 {
            return Ok(());
        }
        Err(Fault::Alignment {
            block: block.name.clone(),
            offset: address.offset,
            bytes,
        })
    }

    /// `padding` returns the padding at `address`, for a lane that a mask leaves out and that holds
    /// `old`. The answer is nothing where the lane is no padding of the array.
    pub(crate) fn padding(&self, address: Address, old: &[Byte]) -> Option<Vec<Byte>> {
        let padding = self.blocks[usize::from(address.block)].padding.as_ref()?;
        let start = usize::try_from(address.offset)
            .ok()?
            .checked_sub(padding.start)?;
        let bytes = padding.bytes.get(start..start + old.len())?;
        let fills = padding.filler.is_none() || number(old) == padding.filler;
        fills.then(|| bytes.to_vec())
    }

    /// `store` writes `bytes` from `address` on.
    pub(crate) fn store(&mut self, address: Address, bytes: &[Byte]) -> Result<(), Fault> {
        self.grow_stack(address);
        let (block, start) = self.place(address, bytes.len())?;
        let of_caller =
            address.block == self.stack && address.offset + bytes.len() as i64 > self.entry;
        let places = &mut self.blocks[block].bytes[start..start + bytes.len()];
        let is_open = places.iter().all(Option::is_some);
        if block == usize::from(self.constants) || of_caller || !is_open {
            return Err(self.outside(address, bytes.len()));
        }
        for (place, &byte) in places.iter_mut().zip(bytes) {
            *place = Some(byte);
        }
        Ok(())
    }
}

/// `unset` returns the byte at `offset` of a stack that nothing has written.
fn unset(offset: i64) -> Byte {
    Byte::unset((offset + STACK) as u32)
}

/// `address_of` returns the address that the bytes of a general register hold, or nothing where the
/// register holds another value.
pub(crate) fn address_of(values: &Values, bytes: &[Byte]) -> Option<Address> {
    let Byte::Of { term, .. } = bytes[0] else {
        return None;
    };
    let &Node::Address { block, offset } = values.node(term) else {
        return None;
    };
    let whole = bytes.len() == WORD
        && bytes.iter().zip(0..).all(|(byte, index)| {
            let own = Byte::Of {
                term,
                index,
                flips: 0,
            };
            *byte == own
        });
    whole.then_some(Address { block, offset })
}

/// `register_of` returns the bytes of a general register that holds `address`.
pub(crate) fn register_of(values: &mut Values, address: Address) -> [Byte; WORD] {
    let Address { block, offset } = address;
    let term: Term = values.term(Node::Address { block, offset }, WORD);
    std::array::from_fn(|index| Byte::Of {
        term,
        index: index as u8,
        flips: 0,
    })
}

/// `register_of_number` returns the bytes of a general register that holds `value`.
pub(crate) fn register_of_number(value: u64) -> [Byte; WORD] {
    value.to_le_bytes().map(Byte::Known)
}

/// `sum` returns the sum of two lanes: of two numbers, or of an address and a number. The number
/// may hold the place of a word.
pub(crate) fn sum(
    values: &mut Values,
    lanes: &[&[Byte]],
    answer: &mut Vec<Byte>,
) -> Result<(), Fault> {
    let lane = lanes[0].len();
    let bytes: Vec<Byte> = lanes
        .concat()
        .iter()
        .map(|&byte| values.known_outcomes(byte))
        .collect();
    let sum = values.each(&bytes, &mut |values, bytes| {
        let (first, second) = bytes.split_at(lane);
        for (start, distance) in [(first, second), (second, first)] {
            if let (Some(start), Some(distance)) = (address_of(values, start), number(distance)) {
                return Ok(register_of(values, start.moved(distance as i64)).to_vec());
            }
        }
        let (Some(first), Some(second)) = (number(first), number(second)) else {
            return Err(Fault::NotKnown("a sum of two registers"));
        };
        Ok(bytes_of_number(first.wrapping_add(second), lane).collect())
    })?;
    answer.extend(sum);
    Ok(())
}
