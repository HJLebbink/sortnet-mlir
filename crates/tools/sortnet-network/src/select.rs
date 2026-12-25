//! The selector chooses the largest values of a matrix of registers, in any order.
//!
//! The construction states what the rounds prove through [`Selector`], the way
//! `SortingNetwork::matrix` does through `GroupSorter`: every merge round is
//! proved on the two candidates of the round before the network takes the round,
//! so the result carries the promise of a `SelectionNetwork` at any size, with no
//! check of all the 0/1 inputs. The check is out of reach above 32 positions.
//!
//! A candidate is a set of channels that holds the largest values of the
//! positions that the candidate draws from. The construction starts with one candidate per
//! block of lanes of a register and joins candidates two at a time until one
//! candidate is left, and the candidate is the network's output.
//!
//! A compare-exchange sends the smaller value to the lower of the two
//! positions, so a merge can only keep the larger half of two candidates when
//! the whole lower candidate sits below the whole higher candidate. That is why
//! the candidates of one merge are always two blocks of neighbouring lanes of
//! one register, or two registers: a register's positions follow each other,
//! and one register's positions all lie below the positions of the next register.

use std::num::NonZeroU16;

use crate::check;
use crate::error::{CheckError, NetworkError};
use crate::groups::{GroupSorter, compares_inside_pair, set_sorted_run, sorted_run_input};
use crate::kinds::{Needs, SelectionNetwork, SortingNetwork};
use crate::network::{Network, Pair, pairs_of};

impl SortingNetwork {
    /// `selection` returns a network that moves the `top` largest values of
    /// `registers × lanes` positions onto the output channels of the network,
    /// in any order, and leaves the other values wherever the compares put the values.
    /// `top` is the input count of `self`, and `self` must sort each group of `top`
    /// positions, the way `data/sort-008.txt` sorts eight.
    ///
    /// Position `r * lanes + l` is lane `l` of register `r`, the convention of
    /// [`SortingNetwork::matrix`]. The output channels are the `top` highest
    /// lanes of the last register, the values of every lane being kept in one
    /// register at a time.
    ///
    /// The construction is:
    ///
    /// 1. `self` sorts each block of `top` lanes of each register. The compares of
    ///    `self` are between the lanes of one register, and every register holds the
    ///    same block pattern.
    /// 2. Two sorted candidates of the same register are joined by comparing
    ///    channel `i` of the lower one with channel `top - 1 - i` of the
    ///    higher one. The maxima are the larger half, a bitonic sequence, which
    ///    `log2(top)` layers of `top / 2` compares each sort again.
    /// 3. The candidates of two registers are joined by the comparison of step 2,
    ///    half of the candidates at a time, until one register holds the `top`
    ///    largest values of the candidates.
    /// 4. The last join needs no following sort, because the values may come out
    ///    in any order.
    ///
    /// `selection` fails when `top`, the number of registers or of lanes is not a
    /// power of two, when one register holds fewer lanes than `top`, or when the
    /// total input count does not fit in 16 bits. A round that does not keep the
    /// larger half of the two candidates fails with the input that shows the loss,
    /// and never becomes part of the result.
    pub fn selection(
        &self,
        registers: NonZeroU16,
        lanes: NonZeroU16,
    ) -> Result<SelectionNetwork, NetworkError> {
        let top = self.network().inputs();
        if !top.is_power_of_two() {
            return Err(NetworkError::TopNotPowerOfTwo { top });
        }
        if !registers.is_power_of_two() {
            let registers = registers.get();
            return Err(NetworkError::RegistersNotPowerOfTwo { registers });
        }
        if !lanes.is_power_of_two() {
            let lanes = lanes.get();
            return Err(NetworkError::LanesNotPowerOfTwo { lanes });
        }
        if lanes.get() < top {
            let lanes = lanes.get();
            return Err(NetworkError::TopAboveLanes { top, lanes });
        }
        let inputs = registers.checked_mul(lanes).ok_or(NetworkError::TooWide)?;
        // The blocks of the registers follow each other, so the lower block of every two
        // neighbours lies wholly below the higher one: first two blocks of one register,
        // then the blocks that two registers kept.
        let positions: Vec<u16> = (0..inputs.get()).collect();
        let blocks: Vec<Vec<u16>> = positions
            .chunks(usize::from(top))
            .map(<[u16]>::to_vec)
            .collect();
        let rounds = blocks.len().ilog2();
        let mut selector = Selector::columns(self, blocks)?;
        for left in (0..rounds).rev() {
            selector.merge(left > 0)?;
        }
        selector.into_selection_network()
    }
}

/// A network together with the candidates that the network has built, in ascending order of
/// position. A candidate is a list of channels, in ascending order of position too.
///
/// The promise of a candidate is that, for every input, the channels hold the largest values
/// of all the positions that the candidate draws from: the positions of the block of the
/// candidate, and the positions of every joined candidate. While the candidate waits for a merge,
/// the values stand in ascending order.
///
/// A value of the type exists only through `columns`, which copies a proved sorter onto the
/// blocks, or through `merge`, which appends a proved round.
#[derive(Debug)]
struct Selector {
    network: Network,
    candidates: Vec<Vec<u16>>,
}

impl Selector {
    /// `columns` returns the selector whose network places one copy of `sorter` on
    /// each block, as [`GroupSorter::columns`] places the copies: each block comes
    /// out sorted, and every position of a block may hold one of the largest values
    /// of the block. `columns` fails where [`GroupSorter::columns`] fails.
    fn columns(sorter: &SortingNetwork, blocks: Vec<Vec<u16>>) -> Result<Selector, NetworkError> {
        let (network, candidates) = GroupSorter::columns(sorter, blocks)?.into_parts();
        Ok(Selector {
            network,
            candidates,
        })
    }

    /// `merge` joins every two neighbouring candidates with one round: the layer that keeps
    /// the larger half, and, when `sort_after` holds, the layers that sort that half again.
    ///
    /// The first layer compares channel `top - 1 - i` of the lower candidate, which holds the
    /// `i`-th largest value there, with channel `i` of the higher one. The maxima then form a
    /// bitonic sequence in the channels of the higher candidate.
    fn merge(&mut self, sort_after: bool) -> Result<(), NetworkError> {
        let (pairs, _) = self.candidates.as_chunks::<2>();
        let join = pairs
            .iter()
            .flat_map(|[low, high]| low.iter().rev().copied().zip(high.iter().copied()));
        let mut layers = vec![pairs_of(join)?];
        let top = self.candidates[0].len();
        let mut stride = if sort_after { top / 2 } else { 0 };
        while stride > 0 {
            let layer = pairs.iter().flat_map(|[_, high]| {
                let lower_ends = (0..top).filter(|channel| channel & stride == 0);
                lower_ends.map(|channel| (high[channel], high[channel + stride]))
            });
            layers.push(pairs_of(layer)?);
            stride /= 2;
        }
        self.merge_round(layers, sort_after)
    }

    /// `merge_round` proves `layers` on every two neighbouring candidates and appends `layers`.
    /// The construction calls `merge_round` through `merge`, which builds the layers. A test hands
    /// over other layers, to check that the proof rejects such layers. The surviving candidate
    /// takes the channels of the higher one, whose positions all lie above the lower one's, so
    /// every maximum lands in the channels.
    ///
    /// Every compare of the round that touches a pair of candidates must keep both
    /// positions inside the pair, which is what makes the pairs independent of each other.
    /// Then the higher candidate must hold as many 1s as the two sorted runs allow, for every
    /// input of 0s and 1s whose two runs are ascending.
    ///
    /// `merge_round` fails when the count of candidates is odd, when a pair does not keep the
    /// larger half, with the input that shows the loss, or when a layer breaks a rule of the
    /// network shape.
    fn merge_round(
        &mut self,
        layers: Vec<Vec<Pair>>,
        sort_after: bool,
    ) -> Result<(), NetworkError> {
        let (pairs, []) = self.candidates.as_chunks::<2>() else {
            return Err(NetworkError::OddGroups {
                groups: self.candidates.len(),
            });
        };
        let inputs = self.network.inputs();
        let round = Network::new(inputs, layers)?;
        let compares: Vec<Pair> = round.compares().collect();
        for [low, high] in pairs {
            prove_round(&compares, usize::from(inputs), low, high, sort_after)?;
        }
        let kept = pairs.iter().map(|[_, high]| high.clone()).collect();
        self.network = self.network.serial(&round)?;
        self.candidates = kept;
        Ok(())
    }

    /// `into_selection_network` returns the network as a `SelectionNetwork` once one
    /// candidate is left to cover every position. `into_selection_network` fails
    /// while candidates are left.
    fn into_selection_network(self) -> Result<SelectionNetwork, NetworkError> {
        match <[Vec<u16>; 1]>::try_from(self.candidates) {
            Ok([outputs]) => Ok(SelectionNetwork::trusted(self.network, outputs)),
            Err(candidates) => Err(NetworkError::CandidatesRemain {
                groups: candidates.len(),
                inputs: self.network.inputs(),
            }),
        }
    }
}

/// `prove_round` checks one merge round on one pair of candidates. `prove_round`
/// assumes each candidate's channels hold an ascending run of 0s and 1s, which
/// the construction guarantees before the round. `prove_round` checks that the
/// higher candidate's channels hold as many 1s as the two runs together allow.
/// With `sort_after`, the channels must also come out in ascending order, which
/// the next round assumes.
///
/// A compare of the round that reaches out of the pair makes the round depend on
/// values the proof knows nothing about, so `prove_round` fails too.
fn prove_round(
    compares: &[Pair],
    inputs: usize,
    lower: &[u16],
    higher: &[u16],
    sort_after: bool,
) -> Result<(), NetworkError> {
    let top = lower.len();
    let pair = compares_inside_pair(compares, inputs, lower, higher)?;

    let mut values = vec![false; inputs];
    for lower_ones in 0..=top {
        for higher_ones in 0..=top {
            // The compares write to the channels that the compares read, so both runs are
            // set again for every pair of counts.
            set_sorted_run(&mut values, lower, lower_ones);
            set_sorted_run(&mut values, higher, higher_ones);
            for &compare in &pair {
                check::exchange(&mut values, compare);
            }
            let found = higher.iter().filter(|&&p| values[usize::from(p)]).count();
            let wanted = top.min(lower_ones + higher_ones);
            // `values` holds what the compares left, so a failure builds the input again.
            let input = || sorted_run_input(inputs, lower, higher, lower_ones, higher_ones);
            if found != wanted {
                return Err(NetworkError::Unproved(CheckError::MissingZeroOne {
                    input: input(),
                    found,
                    wanted,
                }));
            }
            if sort_after && !higher.iter().map(|&p| values[usize::from(p)]).is_sorted() {
                return Err(NetworkError::Unproved(check::unsorted(&pair, input())));
            }
        }
    }
    Ok(())
}

/// `channels` returns `outputs` checked to be a non-empty set of distinct
/// positions below `inputs`, in ascending order. `channels` is how the reader of
/// a file and a proof both validate channels that a caller handed in.
pub(crate) fn channels(outputs: Vec<u16>, inputs: u16) -> Result<Vec<u16>, CheckError> {
    let ascending = outputs.is_sorted_by(|a, b| a < b);
    if ascending && outputs.last().is_some_and(|&last| last < inputs) {
        Ok(outputs)
    } else {
        Err(CheckError::Channels { outputs, inputs })
    }
}

/// `needs` returns what the compares of each layer of `network` still have to
/// deliver to the layers after the layer and to the `outputs` channels.
///
/// `needs` walks the layers backwards with one set of positions: the positions
/// whose values later compares and channels still read. For each layer, `needs`
/// computes the answer while the set describes the layers after the layer. `needs`
/// then adds the positions of the pairs of the layer, because a compare reads both
/// positions of the pair.
pub(crate) fn needs(network: &Network, outputs: &[u16]) -> Vec<Needs> {
    let mut read = vec![false; usize::from(network.inputs())];
    for &channel in outputs {
        read[usize::from(channel)] = true;
    }
    let mut answer = Vec::with_capacity(network.layers().len());
    for layer in network.layers().iter().rev() {
        // What the layer writes: the value at the lower position of a pair, and
        // the value at the upper position of the pair. Where nothing reads one of the two
        // positions for any pair of the layer, a lowering may leave the position behind.
        let mut lower = false;
        let mut upper = false;
        for pair in layer.pairs() {
            lower |= read[usize::from(pair.lo())];
            upper |= read[usize::from(pair.hi())];
        }
        answer.push(match (lower, upper) {
            // A layer that nothing reads is not part of a selection: the network misses the
            // later layers. `needs` reports `Both`, which asks for the ordinary lowering and is
            // always correct.
            (true, true) | (false, false) => Needs::Both,
            (false, true) => Needs::Upper,
            (true, false) => Needs::Lower,
        });
        for pair in layer.pairs() {
            read[usize::from(pair.lo())] = true;
            read[usize::from(pair.hi())] = true;
        }
    }
    answer.reverse();
    answer
}

/// `every_zero_one` tests every input of 0s and 1s of `network`, which by the
/// zero-one principle proves that the `channels` hold the largest values: a
/// network moves the largest values onto the channels for every input exactly
/// when, for every input of 0s and 1s, the channels hold as many 1s as
/// possible, the smaller of the channel count and the number of 1s in the input.
/// `every_zero_one` fails with a counter example, or when the network has more
/// than [`check::MAX_PROOF_INPUTS`] inputs.
///
/// `every_zero_one` assumes `channels` holds distinct positions below the input
/// count, which [`channels`] checks.
pub(crate) fn every_zero_one(network: &Network, channels: &[u16]) -> Result<(), CheckError> {
    let inputs = usize::from(network.inputs());
    check::proof_width(network.inputs())?;
    let top = channels.len();
    let mut input = vec![false; inputs];
    let mut values = vec![false; inputs];
    for bits in 0..(1_u64 << inputs) {
        for (position, bit) in input.iter_mut().enumerate() {
            *bit = (bits >> position) & 1 == 1;
        }
        values.copy_from_slice(&input);
        network.apply(&mut values);
        let found = channels.iter().filter(|&&p| values[usize::from(p)]).count();
        let wanted = top.min(bits.count_ones() as usize);
        if found != wanted {
            return Err(CheckError::MissingZeroOne {
                input: input.clone(),
                found,
                wanted,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{pairs, sorter};
    use sortnet_testkit::data::count;

    /// The 2-input sorter, whose every group is a pair of lanes of one register.
    fn pair_sorter() -> SortingNetwork {
        sorter(2, &[&[(0, 1)]])
    }

    #[test]
    fn the_channels_of_the_two_largest_are_the_highest_lanes_of_the_last_register() {
        let selection = pair_sorter()
            .selection(count(4), count(4))
            .expect("4 registers of 4 lanes with 2 kept values");
        assert_eq!(selection.network().inputs(), 16);
        // Lanes 2 and 3 of register 3: 3 * 4 + 2 and 3 * 4 + 3.
        assert_eq!(selection.outputs(), [14, 15]);
        assert_eq!(selection.top(), 2);
    }

    #[test]
    fn a_shape_that_is_not_a_power_of_two_fails() {
        let three = sorter(3, &[&[(0, 1)], &[(1, 2)], &[(0, 1)]]);
        for (sorter, registers, lanes, error) in [
            (
                pair_sorter(),
                3,
                4,
                NetworkError::RegistersNotPowerOfTwo { registers: 3 },
            ),
            (
                pair_sorter(),
                4,
                1,
                NetworkError::TopAboveLanes { top: 2, lanes: 1 },
            ),
            // Six lanes cannot be split into blocks of two that double.
            (
                pair_sorter(),
                4,
                6,
                NetworkError::LanesNotPowerOfTwo { lanes: 6 },
            ),
            (three, 4, 8, NetworkError::TopNotPowerOfTwo { top: 3 }),
        ] {
            assert_eq!(
                sorter
                    .selection(count(registers), count(lanes))
                    .unwrap_err(),
                error
            );
        }
    }

    #[test]
    fn one_register_of_top_lanes_needs_no_merge() {
        let selection = pair_sorter()
            .selection(count(1), count(2))
            .expect("one register of two lanes");
        assert_eq!(selection.network().inputs(), 2);
        assert_eq!(selection.outputs(), [0, 1]);
        every_zero_one(selection.network(), selection.outputs())
            .expect("the single block keeps the larger value");
    }

    /// `rejected` returns the error of the round `layers` on `blocks` blocks of two lanes.
    fn rejected(blocks: u16, layers: &[&[(u16, u16)]], sort_after: bool) -> NetworkError {
        let blocks = (0..blocks)
            .map(|block| vec![2 * block, 2 * block + 1])
            .collect();
        let mut selector = Selector::columns(&pair_sorter(), blocks).expect("blocks of two lanes");
        let layers = layers.iter().map(|layer| pairs(layer)).collect();
        selector.merge_round(layers, sort_after).unwrap_err()
    }

    /// A round that does not keep the larger half names the first input that shows the loss: the
    /// input of the round, and not what the compares make of the input.
    ///
    /// - The max filter compares channel `i` of one candidate with channel `i` of the other.
    ///   Each candidate keeps an own value, so the survivor keeps one 1 where two were
    ///   possible. The survivor is sorted, so a round in front of another round has to count
    ///   the values too.
    /// - The single compare (1,2) moves a 1 of the first input that the round fails on.
    #[test]
    fn a_round_that_loses_a_value_names_the_input_that_shows_it() {
        for (layer, sort_after, input) in [
            (&[(0, 2), (1, 3)][..], false, [false, true, false, true]),
            (&[(0, 2), (1, 3)], true, [false, true, false, true]),
            (&[(1, 2)], false, [true, true, false, false]),
        ] {
            assert_eq!(
                rejected(2, &[layer], sort_after),
                NetworkError::Unproved(CheckError::MissingZeroOne {
                    input: input.to_vec(),
                    found: 1,
                    wanted: 2,
                })
            );
        }
    }

    /// A round without the layers behind the join keeps the larger half in no order, so the next
    /// round cannot take the survivor as a sorted run.
    #[test]
    fn a_join_alone_does_not_sort_the_survivor() {
        let error = rejected(2, &[&[(1, 2), (0, 3)]], true);
        let NetworkError::Unproved(CheckError::UnsortedZeroOne { input, .. }) = error else {
            panic!("the join gave {error}");
        };
        assert_eq!(input, [false, true, false, false]);
    }

    /// The first layer is the join of candidates 0 and 1. The last compare reaches from
    /// channel 0 to channel 4, which belongs to candidate 2, so the round does not merge a
    /// pair without a value of another pair. A candidate without a partner joins nothing.
    #[test]
    fn a_round_that_leaves_the_pair_it_merges_fails() {
        let round = [&[(0, 2), (1, 3)][..], &[(2, 3), (0, 4)]];
        assert_eq!(
            rejected(4, &round, true),
            NetworkError::Unproved(CheckError::OutsideGroups { lo: 0, hi: 4 })
        );
        assert_eq!(
            rejected(3, &round, true),
            NetworkError::OddGroups { groups: 3 }
        );
    }

    /// Position 1 stands in both blocks of the first list, so position 2 is missing. The two
    /// candidates of the second list are no selection before a merge.
    #[test]
    fn candidates_that_do_not_cover_the_positions_are_an_error() {
        let columns = |second| Selector::columns(&pair_sorter(), vec![vec![0, 1], second]);
        let (groups, inputs) = (2, 4);
        assert_eq!(
            columns(vec![1, 3]).unwrap_err(),
            NetworkError::GroupsNotPartition { groups, inputs }
        );
        let left = columns(vec![2, 3]).unwrap().into_selection_network();
        assert_eq!(
            left.unwrap_err(),
            NetworkError::CandidatesRemain { groups, inputs }
        );
    }

    #[test]
    fn channels_must_be_distinct_positions_of_the_network() {
        for outputs in [vec![], vec![0, 0], vec![1, 0], vec![0, 4]] {
            let error = channels(outputs.clone(), 4).unwrap_err();
            assert_eq!(error, CheckError::Channels { outputs, inputs: 4 });
        }
        assert_eq!(channels(vec![0, 3], 4).expect("two channels"), [0, 3]);
    }

    /// A join sends the larger half of two candidates to the channels of the
    /// higher candidate, so nothing reads what the join leaves at the lower position
    /// of the pairs of the join: the layer needs only the upper positions of the join.
    /// The sort that follows a join needs both positions of the pairs of the sort,
    /// because the next round takes the candidate as a sorted run.
    #[test]
    fn a_join_needs_its_upper_positions_and_a_sort_needs_both() {
        let selection = pair_sorter()
            .selection(count(4), count(4))
            .expect("4 registers of 4 lanes with 2 kept values");
        let (both, upper) = (Needs::Both, Needs::Upper);
        assert_eq!(selection.needs(), [both, upper, both, upper, both, upper]);
    }

    /// `the_lower_positions_of_a_one_sided_layer_hold_nothing_the_channels_read`
    /// checks that overwriting the lower positions of a one-sided layer with either
    /// value cannot change the count of 1s in the channels. A lowering relies on the
    /// invariant when the lowering skips the minimum of such a layer (design decision
    /// D26). The test checks every input of 0s and 1s, for every one-sided layer.
    #[test]
    fn the_lower_positions_of_a_one_sided_layer_hold_nothing_the_channels_read() {
        let selection = pair_sorter()
            .selection(count(4), count(4))
            .expect("4 registers of 4 lanes with 2 kept values");
        let network = selection.network();
        let inputs = usize::from(network.inputs());
        let kept = |values: &[bool]| -> usize {
            let channels = selection.outputs().iter();
            channels
                .map(|&channel| usize::from(values[usize::from(channel)]))
                .sum()
        };
        let mut checked = 0;
        for (index, need) in selection.needs().into_iter().enumerate() {
            if need != Needs::Upper {
                continue;
            }
            checked += 1;
            for bits in 0..(1_u64 << inputs) {
                let input: Vec<bool> = (0..inputs).map(|at| (bits >> at) & 1 == 1).collect();
                let mut whole = input.clone();
                network.apply(&mut whole);
                for junk in [false, true] {
                    let mut values = input.clone();
                    for (at, layer) in network.layers().iter().enumerate() {
                        for &pair in layer.pairs() {
                            check::exchange(&mut values, pair);
                        }
                        if at == index {
                            for pair in layer.pairs() {
                                values[usize::from(pair.lo())] = junk;
                            }
                        }
                    }
                    assert_eq!(
                        kept(&values),
                        kept(&whole),
                        "layer {index}, {bits:#b}, {junk}"
                    );
                }
            }
        }
        assert!(checked > 0, "the test network holds no one-sided layer");
    }
}
