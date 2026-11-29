//! Selecting the largest values of a matrix of registers, without ordering
//! them.
//!
//! The construction states what it proves through [`Candidate`], the way
//! `SortingNetwork::matrix` does through `GroupSorter`: every merge round is
//! proved on the two candidates it joins before the network takes it, so the
//! result carries the promise of a `SelectionNetwork` at any size, with no
//! check of all the 0/1 inputs, which is out of reach above 32 positions.
//!
//! A candidate is a set of channels that holds the largest values of the
//! positions it draws from. The construction starts with one candidate per
//! block of lanes of a register and joins candidates two at a time until one
//! is left, and that one is the network's output.
//!
//! A compare-exchange sends the smaller value to the lower of its two
//! positions, so a merge can only keep the larger half of two candidates when
//! the whole lower candidate sits below the whole higher one. That is why the
//! candidates of one merge are always two blocks of neighbouring lanes of the
//! same register, or two registers: a register's positions follow each other,
//! and one register's positions all lie below those of the next one.

use std::num::NonZeroU16;

use crate::check;
use crate::error::{CheckError, NetworkError};
use crate::groups::{compares_inside_pair, is_partition, set_sorted_run};
use crate::kinds::{Needs, SelectionNetwork, SortingNetwork};
use crate::network::{Network, Pair};

impl SortingNetwork {
    /// `selection` returns a network that moves the `top` largest values of
    /// `registers × lanes` positions onto its output channels, in any order,
    /// and leaves the other values wherever the compares put them. `top` is
    /// the input count of `self`, which must sort each group of `top`
    /// positions it is given, the way `data/sort-008.txt` sorts eight.
    ///
    /// Position `r * lanes + l` is lane `l` of register `r`, the convention of
    /// [`SortingNetwork::matrix`]. The output channels are the `top` highest
    /// lanes of the last register, the values of every lane being kept in one
    /// register at a time.
    ///
    /// The construction is:
    ///
    /// 1. `self` sorts each block of `top` lanes of each register. Its compares
    ///    are between the lanes of one register, and every register holds the
    ///    same block pattern.
    /// 2. Two sorted candidates of the same register are joined by comparing
    ///    channel `i` of the lower one with channel `top - 1 - i` of the
    ///    higher one. The maxima are the larger half, a bitonic sequence, which
    ///    `log2(top)` layers of `top / 2` compares each sort again.
    /// 3. The candidates of two registers are joined the same way, half of them
    ///    at a time, until one register holds the `top` largest values of them
    ///    all.
    /// 4. The last join needs no sort after it, because the values may come out
    ///    in any order.
    ///
    /// It fails when `top`, the number of registers or of lanes is not a power
    /// of two, when one register holds fewer lanes than `top`, or when the
    /// total input count does not fit in 16 bits. A round that does not keep
    /// the larger half of its two candidates fails with the input that shows
    /// it, and never becomes part of the result.
    pub fn selection(
        &self,
        registers: NonZeroU16,
        lanes: NonZeroU16,
    ) -> Result<SelectionNetwork, NetworkError> {
        let top = usize::from(self.network().inputs());
        if !top.is_power_of_two() {
            return Err(NetworkError::TopNotPowerOfTwo {
                top: self.network().inputs(),
            });
        }
        let registers_count = registers.get();
        if !registers_count.is_power_of_two() {
            return Err(NetworkError::RegistersNotPowerOfTwo {
                registers: registers_count,
            });
        }
        let lanes_count = lanes.get();
        if !lanes_count.is_power_of_two() {
            return Err(NetworkError::LanesNotPowerOfTwo { lanes: lanes_count });
        }
        if lanes_count < self.network().inputs() {
            return Err(NetworkError::TopAboveLanes {
                top: self.network().inputs(),
                lanes: lanes_count,
            });
        }
        let (registers, lanes) = (usize::from(registers_count), usize::from(lanes_count));
        let total = registers
            .checked_mul(lanes)
            .and_then(|total| u16::try_from(total).ok())
            .ok_or(NetworkError::TooWide)?;
        let position = |register: usize, lane: usize| {
            u16::try_from(register * lanes + lane).expect("the caller checked the input count")
        };

        // The blocks of one register follow each other, so the lower block of
        // every pair lies wholly below the higher one.
        let blocks = lanes / top;
        let groups: Vec<Vec<u16>> = (0..registers)
            .flat_map(|register| {
                (0..blocks).map(move |block| {
                    (0..top)
                        .map(|slot| position(register, block * top + slot))
                        .collect()
                })
            })
            .collect();
        let mut selector = Selector::columns(self, groups, total, top)?;

        let rounds = log2(blocks) + log2(registers);
        for left in (0..rounds).rev() {
            // The candidates are kept in ascending order of position, so the
            // neighbouring ones are the two halves of the next merge: the two
            // blocks of a register, then the two registers.
            let pairs = (0..selector.candidates.len())
                .step_by(2)
                .map(|first| (first, first + 1))
                .collect();
            selector.merge(pairs, left > 0)?;
        }
        selector.into_selection_network()
    }
}

/// One candidate of the construction: the channels that hold its largest
/// values, and the positions those values may come from.
///
/// Its promise is that, for every input, its channels hold the same multiset of
/// values as the `top` largest values of its sources, and that they are in
/// ascending order of position while the construction still needs to merge them.
#[derive(Debug)]
struct Candidate {
    /// The channels, in ascending order of position. While the candidate still
    /// waits for a merge, channel `0` holds its smallest kept value.
    channels: Vec<u16>,
    /// Every position whose value the candidate may have kept.
    sources: Vec<u16>,
}

/// A network together with the candidates it has built. A value of it exists
/// only through `columns`, which copies a proved sorter onto the blocks, or
/// through `merge`, which appends a round it proved.
#[derive(Debug)]
struct Selector {
    network: Network,
    candidates: Vec<Candidate>,
    top: usize,
    inputs: u16,
}

impl Selector {
    /// `columns` returns the selector whose network places one copy of `sorter`
    /// on each block: copy `k` gives input `i` of the sorter the `i`-th
    /// position of block `k`. The layers hold all copies of one layer together,
    /// so every compare stays inside its own block and each block comes out
    /// sorted, because `sorter` sorts its inputs.
    ///
    /// It fails when the blocks do not each hold `top` positions in ascending
    /// order, or do not cover every position once.
    fn columns(
        sorter: &SortingNetwork,
        blocks: Vec<Vec<u16>>,
        inputs: u16,
        top: usize,
    ) -> Result<Selector, NetworkError> {
        if !is_partition(&blocks, top, usize::from(inputs)) {
            return Err(NetworkError::GroupsNotPartition {
                groups: blocks.len(),
                inputs,
            });
        }
        let layers = sorter
            .network()
            .layers()
            .iter()
            .map(|layer| {
                layer
                    .pairs()
                    .iter()
                    .flat_map(|pair| {
                        blocks.iter().map(move |block| {
                            Pair::new(block[usize::from(pair.lo())], block[usize::from(pair.hi())])
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<Vec<Pair>>, _>>()?;
        let candidates = blocks
            .into_iter()
            .map(|block| Candidate {
                channels: block.clone(),
                sources: block,
            })
            .collect();
        Ok(Selector {
            network: Network::new(inputs, layers)?,
            candidates,
            top,
            inputs,
        })
    }

    /// `merge` joins every two candidates named in `pairs` with one round: the
    /// compare that keeps the larger half, and, when `sort_after` holds, the
    /// layers that sort it again. The surviving candidate takes the channels of
    /// the higher one, whose positions all lie above the lower one's, so every
    /// maximum lands in them.
    ///
    /// Each round is proved for one pair at a time. Every compare of it that
    /// touches the pair must keep both its positions inside the pair, which is
    /// what makes the pairs independent of each other. Then the higher
    /// candidate must hold as many 1s as the two sorted runs allow, for every
    /// input of 0s and 1s whose two runs are ascending.
    ///
    /// It fails when a pair does not keep the larger half and names the input
    /// that shows it, or when a layer of the round breaks a rule of the network
    /// shape.
    fn merge(&mut self, pairs: Vec<(usize, usize)>, sort_after: bool) -> Result<(), NetworkError> {
        let mut layers = vec![self.join(&pairs)?];
        if sort_after {
            let mut stride = self.top / 2;
            while stride >= 1 {
                let mut layer = Vec::new();
                for &(_, higher) in &pairs {
                    let channels = &self.candidates[higher].channels;
                    for channel in 0..self.top {
                        if channel & stride == 0 {
                            layer.push(Pair::new(channels[channel], channels[channel + stride])?);
                        }
                    }
                }
                layers.push(layer);
                stride /= 2;
            }
        }
        self.merge_round(layers, pairs, sort_after)
    }

    /// `merge_round` proves `layers` on every pair and appends them. The
    /// construction reaches it through `merge`, which builds the layers; a test
    /// hands it layers of its own to check that the proof rejects them.
    fn merge_round(
        &mut self,
        layers: Vec<Vec<Pair>>,
        pairs: Vec<(usize, usize)>,
        sort_after: bool,
    ) -> Result<(), NetworkError> {
        let compares: Vec<(u16, u16)> = layers
            .iter()
            .flat_map(|layer| layer.iter())
            .map(|pair| (pair.lo(), pair.hi()))
            .collect();
        let mut joined = Vec::with_capacity(pairs.len());
        for &(lower, higher) in &pairs {
            let (lower, higher) = (&self.candidates[lower], &self.candidates[higher]);
            prove_round(
                &compares,
                usize::from(self.inputs),
                &lower.channels,
                &higher.channels,
                sort_after,
            )?;
            let mut sources = lower.sources.clone();
            sources.extend_from_slice(&higher.sources);
            joined.push(Candidate {
                channels: higher.channels.clone(),
                sources,
            });
        }
        let round = Network::new(self.inputs, layers)?;
        self.network = self.network.serial(&round)?;
        self.candidates = joined;
        Ok(())
    }

    /// `join` returns the layer that keeps the larger half of each pair: channel
    /// `top - 1 - i` of the lower candidate, which holds its `i`-th largest
    /// value, with channel `i` of the higher one. The maxima then form a bitonic
    /// sequence in the higher candidate's channels.
    fn join(&self, pairs: &[(usize, usize)]) -> Result<Vec<Pair>, NetworkError> {
        let mut layer = Vec::new();
        for &(lower, higher) in pairs {
            let (lower, higher) = (
                &self.candidates[lower].channels,
                &self.candidates[higher].channels,
            );
            for channel in 0..self.top {
                layer.push(Pair::new(lower[self.top - 1 - channel], higher[channel])?);
            }
        }
        Ok(layer)
    }

    /// `into_selection_network` returns the network with its promise, which it
    /// holds once one candidate is left to cover every position. It fails while
    /// candidates are left.
    fn into_selection_network(self) -> Result<SelectionNetwork, NetworkError> {
        let [only] = self.candidates.as_slice() else {
            return Err(NetworkError::CandidatesRemain {
                groups: self.candidates.len(),
                inputs: self.inputs,
            });
        };
        if !is_partition(
            std::slice::from_ref(&only.sources),
            usize::from(self.inputs),
            usize::from(self.inputs),
        ) {
            return Err(NetworkError::GroupsNotPartition {
                groups: 1,
                inputs: self.inputs,
            });
        }
        Ok(SelectionNetwork::trusted(
            self.network,
            only.channels.clone(),
        ))
    }
}

/// `prove_round` checks one merge round on one pair of candidates. It assumes
/// each candidate's channels hold an ascending run of 0s and 1s, which is what
/// the construction guarantees before the round, and checks that the higher
/// candidate's channels hold as many 1s as the two runs together allow. With
/// `sort_after` they must also come out in ascending order, which is what the
/// next round assumes.
///
/// A compare of the round that reaches out of the pair makes the round depend on
/// values the proof knows nothing about, so it fails too.
fn prove_round(
    compares: &[(u16, u16)],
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
            // The compares write to the channels they read, so both runs are
            // set again for every pair of counts.
            set_sorted_run(&mut values, lower, lower_ones);
            set_sorted_run(&mut values, higher, higher_ones);
            for &(lo, hi) in &pair {
                check::exchange_zero_one(&mut values, usize::from(lo), usize::from(hi));
            }
            let found = higher.iter().filter(|&&p| values[usize::from(p)]).count();
            let wanted = top.min(lower_ones + higher_ones);
            if found != wanted {
                return Err(NetworkError::Unproved(CheckError::MissingZeroOne {
                    input: values.clone(),
                    found,
                    wanted,
                }));
            }
            if sort_after
                && higher.windows(2).any(|neighbours| {
                    values[usize::from(neighbours[0])] && !values[usize::from(neighbours[1])]
                })
            {
                return Err(NetworkError::Unproved(CheckError::UnsortedZeroOne {
                    input: values.clone(),
                }));
            }
        }
    }
    Ok(())
}

/// `channels` returns `outputs` checked to be a non-empty set of distinct
/// positions below `inputs`, in ascending order. It is how the reader of a file
/// and a proof both validate channels that a caller handed in.
pub(crate) fn channels(outputs: Vec<u16>, inputs: u16) -> Result<Vec<u16>, CheckError> {
    let mut last: Option<u16> = None;
    for &position in &outputs {
        if position >= inputs || last.is_some_and(|last| position <= last) {
            return Err(CheckError::Channels { outputs, inputs });
        }
        last = Some(position);
    }
    if outputs.is_empty() {
        return Err(CheckError::Channels { outputs, inputs });
    }
    Ok(outputs)
}

/// `needs` returns what the compares of each layer of `network` still have to
/// deliver to the layers after it and to the `outputs` channels.
///
/// It walks the layers backwards with one set of positions: those whose value
/// something still reads. A layer decides its own answer while that set still
/// describes the layers after it, and then adds the positions its own pairs
/// consume, because a compare reads both of them.
pub(crate) fn needs(network: &Network, outputs: &[u16]) -> Vec<Needs> {
    let mut read = vec![false; usize::from(network.inputs())];
    for &channel in outputs {
        read[usize::from(channel)] = true;
    }
    let mut answer = Vec::with_capacity(network.layers().len());
    for layer in network.layers().iter().rev() {
        // What the layer writes: the value at the lower position of a pair, and
        // the value at its upper position. Where nothing reads one of the two
        // for any pair of the layer, a lowering may leave that position behind.
        let mut lower = false;
        let mut upper = false;
        for pair in layer.pairs() {
            lower |= read[usize::from(pair.lo())];
            upper |= read[usize::from(pair.hi())];
        }
        answer.push(match (lower, upper) {
            // A layer nothing reads is not part of a selection: it is a network
            // that was cut short. It reports `Both`, which asks for the ordinary
            // lowering and is always correct.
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
/// zero-one principle proves that its `channels` hold the largest values: a
/// network moves the largest values onto its channels for every input exactly
/// when, for every input of 0s and 1s, those channels hold as many 1s as
/// possible, the smaller of their own count and the number of 1s in the input.
/// It fails with a counter example, or when the network has more than
/// [`check::MAX_PROOF_INPUTS`] inputs.
///
/// It assumes `channels` holds distinct positions below the input count, which
/// [`channels`] checks.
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

/// `log2` returns the base-2 logarithm of a power of two, and 0 of one.
fn log2(count: usize) -> u32 {
    usize::BITS - 1 - count.leading_zeros()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::sorter;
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
        assert_eq!(
            pair_sorter().selection(count(3), count(4)).unwrap_err(),
            NetworkError::RegistersNotPowerOfTwo { registers: 3 }
        );
        assert_eq!(
            pair_sorter().selection(count(4), count(1)).unwrap_err(),
            NetworkError::TopAboveLanes { top: 2, lanes: 1 }
        );
        // Six lanes cannot be split into blocks of two that double.
        assert_eq!(
            pair_sorter().selection(count(4), count(6)).unwrap_err(),
            NetworkError::LanesNotPowerOfTwo { lanes: 6 }
        );
        assert_eq!(
            sorter(3, &[&[(0, 1)], &[(1, 2)], &[(0, 1)]])
                .selection(count(4), count(8))
                .unwrap_err(),
            NetworkError::TopNotPowerOfTwo { top: 3 }
        );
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

    #[test]
    fn a_round_that_keeps_one_channel_from_each_candidate_names_the_input_that_shows_it() {
        // The max filter, which compares channel i of one candidate with channel
        // i of the other: each candidate keeps its own value, so the survivor
        // does not hold the two largest of the four positions.
        let mut selector = Selector::columns(&pair_sorter(), vec![vec![0, 1], vec![2, 3]], 4, 2)
            .expect("two blocks of two lanes");
        let filter = vec![vec![
            Pair::new(0, 2).expect("(0,2) is a pair"),
            Pair::new(1, 3).expect("(1,3) is a pair"),
        ]];
        let error = selector
            .merge_round(filter, vec![(0, 1)], true)
            .unwrap_err();
        let NetworkError::Unproved(CheckError::MissingZeroOne {
            input,
            found,
            wanted,
        }) = error
        else {
            panic!("the max filter gave {error}");
        };
        assert_eq!(input.len(), 4);
        // Channels 0 and 2 hold a 0 and channels 1 and 3 a 1, so the survivor
        // keeps one 1 where two were possible.
        assert_eq!(input, vec![false, true, false, true]);
        assert_eq!(found, 1);
        assert_eq!(wanted, 2);
    }

    #[test]
    fn a_round_whose_compare_leaves_the_pair_it_merges_fails() {
        let mut selector = Selector::columns(
            &pair_sorter(),
            vec![vec![0, 1], vec![2, 3], vec![4, 5]],
            6,
            2,
        )
        .expect("three blocks of two lanes");
        // The first layer is the join of candidates 0 and 1. The last compare
        // reaches from channel 0 to channel 4, which belongs to candidate 2, so
        // the round does not merge its pair on its own.
        let round = vec![
            vec![
                Pair::new(0, 2).expect("(0,2) is a pair"),
                Pair::new(1, 3).expect("(1,3) is a pair"),
            ],
            vec![
                Pair::new(2, 3).expect("(2,3) is a pair"),
                Pair::new(0, 4).expect("(0,4) is a pair"),
            ],
        ];
        assert_eq!(
            selector.merge_round(round, vec![(0, 1)], true).unwrap_err(),
            NetworkError::Unproved(CheckError::OutsideGroups { lo: 0, hi: 4 })
        );
    }

    #[test]
    fn blocks_that_are_not_a_partition_of_the_positions_are_an_error() {
        // Position 1 stands in both blocks, so position 2 is missing.
        assert_eq!(
            Selector::columns(&pair_sorter(), vec![vec![0, 1], vec![1, 3]], 4, 2).unwrap_err(),
            NetworkError::GroupsNotPartition {
                groups: 2,
                inputs: 4
            }
        );
    }

    #[test]
    fn two_candidates_left_are_not_a_selection() {
        let selector = Selector::columns(&pair_sorter(), vec![vec![0, 1], vec![2, 3]], 4, 2)
            .expect("two blocks of two lanes");
        assert_eq!(
            selector.into_selection_network().unwrap_err(),
            NetworkError::CandidatesRemain {
                groups: 2,
                inputs: 4
            }
        );
    }

    #[test]
    fn channels_must_be_distinct_positions_of_the_network() {
        for (outputs, inputs) in [
            (vec![], 4),
            (vec![0, 0], 4),
            (vec![1, 0], 4),
            (vec![0, 4], 4),
        ] {
            let message = format!("{outputs:?} is not a set of channels of {inputs} inputs");
            assert_eq!(
                channels(outputs.clone(), inputs).unwrap_err(),
                CheckError::Channels { outputs, inputs },
                "{message}"
            );
        }
        assert_eq!(channels(vec![0, 3], 4).expect("two channels"), [0, 3]);
    }

    /// A join sends the larger half of two candidates to the channels of the
    /// higher one, so nothing reads what the join leaves at the lower position of
    /// its pairs: the layer needs only its upper positions. The sort that follows
    /// a join reads both positions of its pairs, because the next round takes the
    /// candidate as a sorted run.
    #[test]
    fn a_join_needs_its_upper_positions_and_a_sort_needs_both() {
        let selection = pair_sorter()
            .selection(count(4), count(4))
            .expect("4 registers of 4 lanes with 2 kept values");
        assert_eq!(
            selection.needs(),
            [
                Needs::Both,
                Needs::Upper,
                Needs::Both,
                Needs::Upper,
                Needs::Both,
                Needs::Upper
            ]
        );
    }

    /// What a layer that needs only its upper positions promises: overwriting
    /// what it left at the lower positions of its pairs, with either value,
    /// cannot change its channels' count of 1s. It is the invariant a lowering
    /// relies on when it skips the minimum of such a layer (design decision D26),
    /// so it is checked on every input of 0s and 1s, for every layer the query
    /// calls one-sided.
    #[test]
    fn the_lower_positions_of_a_one_sided_layer_hold_nothing_the_channels_read() {
        let selection = pair_sorter()
            .selection(count(4), count(4))
            .expect("4 registers of 4 lanes with 2 kept values");
        let network = selection.network();
        let needs = selection.needs();
        let inputs = usize::from(network.inputs());
        let checked = needs.iter().filter(|need| **need == Needs::Upper).count();
        assert!(checked > 0, "the test network holds no one-sided layer");

        let count = |values: &[bool], channels: &[u16]| {
            channels
                .iter()
                .filter(|&&channel| values[usize::from(channel)])
                .count()
        };
        for (index, need) in needs.iter().enumerate() {
            if *need != Needs::Upper {
                continue;
            }
            let lower: Vec<usize> = network.layers()[index]
                .pairs()
                .iter()
                .map(|pair| usize::from(pair.lo()))
                .collect();
            for bits in 0..(1_u64 << inputs) {
                for junk in [false, true] {
                    let input: Vec<bool> = (0..inputs)
                        .map(|position| (bits >> position) & 1 == 1)
                        .collect();
                    let mut values = input.clone();
                    for (at, layer) in network.layers().iter().enumerate() {
                        for pair in layer.pairs() {
                            let (lo, hi) = (usize::from(pair.lo()), usize::from(pair.hi()));
                            let (low, high) = (values[lo], values[hi]);
                            values[lo] = low & high;
                            values[hi] = low | high;
                        }
                        if at == index {
                            for &position in &lower {
                                values[position] = junk;
                            }
                        }
                    }
                    assert_eq!(
                        count(&values, selection.outputs()),
                        count(&network_run(network, &input), selection.outputs()),
                        "layer {index} with the input {bits:#b} and its lower positions set to {junk}"
                    );
                }
            }
        }
    }

    /// `network_run` returns `input` after every layer of `network`.
    fn network_run(network: &Network, input: &[bool]) -> Vec<bool> {
        let mut values = input.to_vec();
        for layer in network.layers() {
            for pair in layer.pairs() {
                let (lo, hi) = (usize::from(pair.lo()), usize::from(pair.hi()));
                let (low, high) = (values[lo], values[hi]);
                values[lo] = low & high;
                values[hi] = low | high;
            }
        }
        values
    }
}
