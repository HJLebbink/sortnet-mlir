//! A sorting network shaped for vector registers: the matrix construction of
//! design decision D1.
//!
//! The construction states what it proves through [`GroupSorter`]: the column
//! sort leaves one sorted group per lane, and every merge round is proved on
//! its own before the network takes it. The result therefore carries the
//! promise of a `SortingNetwork` at any size, with no check of all the 0/1
//! inputs, which is out of reach above 32 positions.

use std::num::NonZeroU16;

use crate::error::NetworkError;
use crate::groups::{GroupSorter, column_groups};
use crate::kinds::SortingNetwork;
use crate::network::{Network, pairs_of};

impl SortingNetwork {
    /// `matrix` returns a sorting network for `registers × lanes` positions,
    /// where `registers` is the input count of `self`, a sorting network.
    /// Position `r * lanes + l` stands for lane `l` of register `r`, which is
    /// where the lowering places it, and the result is sorted in that order.
    ///
    /// The construction follows Intel's x86-simd-sort:
    ///
    /// 1. `self` sorts every column, one copy per lane. Each compare is
    ///    between the same lane of two registers.
    /// 2. Bitonic merge rounds join neighbouring groups of 1, 2, 4 and more
    ///    lanes. Each round first compares across registers, with the lanes
    ///    of half the registers taken in mirrored order, then compares inside
    ///    registers.
    ///
    /// x86-simd-sort reverses the lanes of a register to mirror them. A
    /// network cannot move values, so the construction tracks which position
    /// each lane holds after such a reversal, and writes every compare with
    /// those positions. At the end every lane holds its own position again.
    ///
    /// Every round is proved on the pairs of groups it merges before the
    /// network appends it, so a round that does not merge its pairs fails with
    /// the input that shows it, and never becomes part of the result.
    ///
    /// The merge rounds are the rounds of the next power of two of registers without the
    /// compares that touch a register behind the last one. A value that sorts last in such a
    /// register never moves, because every compare leaves the larger value at the larger
    /// position, so the compares that stay sort the registers in front.
    ///
    /// It fails when the number of lanes is not a power of two, or when the positions of the
    /// next power of two of registers do not fit in 16 bits.
    pub fn matrix(&self, lanes: NonZeroU16) -> Result<SortingNetwork, NetworkError> {
        let registers = self.network().inputs();
        let lanes = lanes.get();
        if !lanes.is_power_of_two() {
            return Err(NetworkError::LanesNotPowerOfTwo { lanes });
        }
        let whole = registers.checked_next_power_of_two();
        if whole.and_then(|whole| whole.checked_mul(lanes)).is_none() {
            return Err(NetworkError::TooWide);
        }
        let groups = column_groups(usize::from(registers), usize::from(lanes));
        let mut proved = GroupSorter::columns(self, groups)?;
        for round in rounds(usize::from(registers), usize::from(lanes))? {
            proved = proved.merge(&round)?;
        }
        proved.into_sorting_network()
    }
}

/// `rounds` returns the merge rounds of the matrix construction for
/// `registers` registers and `lanes` lanes, in the order they run. Each round
/// is one network over all `registers × lanes` positions: the compares across
/// the registers, then those inside them. The grid has a power of two of registers,
/// and a round leaves out the compares that touch a register behind `registers`.
pub(crate) fn rounds(registers: usize, lanes: usize) -> Result<Vec<Network>, NetworkError> {
    let mut grid = Grid::new(registers.next_power_of_two(), lanes);
    let mut rounds = Vec::new();
    let mut scale = 2;
    while scale <= lanes {
        rounds.push(grid.round(scale, registers)?);
        scale *= 2;
    }
    assert!(
        grid.positions
            .iter()
            .enumerate()
            .all(|(slot, &position)| usize::from(position) == slot),
        "the matrix construction must end with every lane at its own position"
    );
    Ok(rounds)
}

/// The registers and lanes of the construction. `positions[r * lanes + l]`
/// is the position whose value lane `l` of register `r` holds now.
struct Grid {
    registers: usize,
    lanes: usize,
    positions: Vec<u16>,
}

impl Grid {
    fn new(registers: usize, lanes: usize) -> Grid {
        let slots = registers * lanes;
        let positions = (0..slots)
            .map(|slot| u16::try_from(slot).expect("the caller checked the input count"))
            .collect();
        Grid {
            registers,
            lanes,
            positions,
        }
    }

    /// `round` returns the merge round at `scale` lanes on the first `registers` registers:
    /// the layers of `merge_across`, then those of `merge_inside`.
    fn round(&mut self, scale: usize, registers: usize) -> Result<Network, NetworkError> {
        let mut layers = self.merge_across(scale);
        layers.extend(self.merge_inside(scale));
        let inputs = u16::try_from(registers * self.lanes).expect("the caller checked the count");
        let layers = layers
            .into_iter()
            .map(|mut layer| {
                // The larger position of a compare comes second.
                layer.retain(|&(_, hi)| hi < inputs);
                pairs_of(layer)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Network::new(inputs, layers)
    }

    /// `compare` adds the compare of the values in slots `low` and `high`,
    /// each a register and a lane, to `compares`. The smaller value goes
    /// to `low`, as in x86-simd-sort, so after the compare `low` holds the
    /// smaller of the two positions and `high` the larger one.
    fn compare(
        &mut self,
        low: (usize, usize),
        high: (usize, usize),
        compares: &mut Vec<(u16, u16)>,
    ) {
        let (low, high) = (low.0 * self.lanes + low.1, high.0 * self.lanes + high.1);
        let (a, b) = (self.positions[low], self.positions[high]);
        let (lo, hi) = (a.min(b), a.max(b));
        compares.push((lo, hi));
        self.positions[low] = lo;
        self.positions[high] = hi;
    }

    /// `reverse` reverses the lanes of `register` within each block of
    /// `scale` lanes. No value moves: only the record of which lane holds
    /// which position changes.
    fn reverse(&mut self, register: usize, scale: usize) {
        let row = &mut self.positions[register * self.lanes..(register + 1) * self.lanes];
        for block in row.chunks_mut(scale) {
            block.reverse();
        }
    }

    /// `merge_across` compares across registers, as `merge_substep_n_vec` of
    /// x86-simd-sort does: for groups of `n` registers, from all registers
    /// down to pairs, it mirrors the lanes of the upper half of each group,
    /// then compares register `i` with register `n - 1 - i` in every lane.
    fn merge_across(&mut self, scale: usize) -> Vec<Vec<(u16, u16)>> {
        let mut layers = Vec::new();
        let mut n = self.registers;
        while n >= 2 {
            let mut compares = Vec::new();
            for start in (0..self.registers).step_by(n) {
                for register in start + n / 2..start + n {
                    self.reverse(register, scale);
                }
                for i in 0..n / 2 {
                    for lane in 0..self.lanes {
                        self.compare((start + i, lane), (start + n - 1 - i, lane), &mut compares);
                    }
                }
            }
            layers.push(compares);
            n /= 2;
        }
        layers
    }

    /// `merge_inside` compares inside registers, as `internal_merge_n_vec`
    /// of x86-simd-sort does: first each lane with its mirror within a block
    /// of `scale` lanes, then each lane with the one half a block away, for
    /// blocks of `scale / 2` lanes down to 2. The smaller value always goes
    /// to the lower lane.
    fn merge_inside(&mut self, scale: usize) -> Vec<Vec<(u16, u16)>> {
        let mut layers = Vec::new();
        let mut block = scale;
        let mut mirror = true;
        while block >= 2 {
            let mut compares = Vec::new();
            for register in 0..self.registers {
                for start in (0..self.lanes).step_by(block) {
                    for i in 0..block / 2 {
                        let partner = if mirror {
                            start + block - 1 - i
                        } else {
                            start + i + block / 2
                        };
                        self.compare((register, start + i), (register, partner), &mut compares);
                    }
                }
            }
            layers.push(compares);
            block /= 2;
            mirror = false;
        }
        layers
    }
}
