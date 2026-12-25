//! Sorting a set of positions at a time, which is how a construction proves
//! the sort (`docs/design-rules.md` rule 1).
//!
//! A group is a set of positions, read in ascending order of position. A
//! network sorts the groups when, for every input, the values at each group's
//! positions are in ascending order. Once one group holds every position, the
//! network sorts every input.
//!
//! A merge round is checked the way `check::every_merge_input` checks a merge:
//! every 0/1 input whose two groups are sorted already. A group of `a`
//! positions holds some 0s then some 1s, so one shape of input is named by how
//! many 1s the group holds, and a pair needs `(a + 1) * (b + 1)` inputs. For 128
//! positions that is at most 65 × 65, which is quick, and the proof is exact: no
//! random sampling stands in for the proof.

use crate::check;
use crate::error::{CheckError, NetworkError};
use crate::kinds::SortingNetwork;
use crate::network::{Network, Pair};

/// `GroupSorter` is a network together with the groups the network sorts. The promise
/// of the sorter is that, for every input, the values at each group's positions are in
/// ascending order of position.
///
/// A value of the sorter exists only through `columns`, which copies a proved sorter
/// onto the groups, or through `merge`, which appends a round the sorter proved.
#[derive(Debug)]
pub(crate) struct GroupSorter {
    network: Network,
    /// `groups` holds the groups, in the order the construction made the groups. Each group holds
    /// the positions in ascending order, and every position is in exactly one
    /// group.
    groups: Vec<Vec<u16>>,
}

impl GroupSorter {
    /// `columns` returns the group sorter whose network places one copy of
    /// `sorter` on each group: copy `g` gives input `k` of the sorter the
    /// `k`-th position of group `g`. The layers hold all copies of one layer
    /// of the sorter together, so every compare stays inside the group of the copy and
    /// each group comes out sorted, because `sorter` sorts the inputs of the sorter.
    ///
    /// The call fails when the groups do not each hold the input count of the sorter of
    /// positions in ascending order, or do not cover every position once, or
    /// when the copies together would have more than 65535 inputs.
    pub(crate) fn columns(
        sorter: &SortingNetwork,
        groups: Vec<Vec<u16>>,
    ) -> Result<GroupSorter, NetworkError> {
        let copies = u16::try_from(groups.len()).map_err(|_| NetworkError::TooWide)?;
        let inputs = sorter
            .network()
            .inputs()
            .checked_mul(copies)
            .ok_or(NetworkError::TooWide)?;
        if !is_partition(
            &groups,
            usize::from(sorter.network().inputs()),
            usize::from(inputs),
        ) {
            return Err(NetworkError::GroupsNotPartition {
                groups: groups.len(),
                inputs,
            });
        }
        // A group is ascending, so a pair keeps the first position below the second.
        let copies = |pair: &Pair| -> Vec<Pair> {
            let groups = groups.iter();
            groups
                .map(|group| pair.placed(|at| group[usize::from(at)]))
                .collect()
        };
        let layers = sorter.network().layers().iter();
        let layers = layers
            .map(|layer| layer.pairs().iter().flat_map(copies).collect())
            .collect();
        Ok(GroupSorter {
            network: Network::new(inputs, layers)?,
            groups,
        })
    }

    /// `into_parts` returns the network and the groups of the sorter.
    pub(crate) fn into_parts(self) -> (Network, Vec<Vec<u16>>) {
        (self.network, self.groups)
    }

    /// `merge` appends `round` after the network, one layer after another, and
    /// returns the result with every two neighbouring groups joined into one.
    ///
    /// The round is proved for one pair of groups at a time. Every compare of
    /// the round that touches the pair must keep both positions of the compare inside the pair,
    /// which is what makes the pairs independent of each other. Then the pair
    /// must come out sorted for every 0/1 input whose two groups are sorted.
    ///
    /// The call fails when the number of groups is odd, when the round has another
    /// input count than the network, or when a pair does not sort, and names
    /// the input that shows the failure.
    pub(crate) fn merge(self, round: &Network) -> Result<GroupSorter, NetworkError> {
        let inputs = self.network.inputs();
        if round.inputs() != inputs {
            return Err(NetworkError::UnequalInputs {
                first: inputs,
                next: round.inputs(),
            });
        }
        let (pairs, []) = self.groups.as_chunks::<2>() else {
            return Err(NetworkError::OddGroups {
                groups: self.groups.len(),
            });
        };
        let compares: Vec<Pair> = round.compares().collect();
        let mut merged = Vec::with_capacity(pairs.len());
        for [low, high] in pairs {
            prove_pair(&compares, usize::from(inputs), low, high)?;
            let mut group = [&low[..], high].concat();
            group.sort_unstable();
            merged.push(group);
        }
        Ok(GroupSorter {
            network: self.network.serial(round)?,
            groups: merged,
        })
    }

    /// `into_sorting_network` returns the network as a sorter once one group holds every position.
    /// The call fails while groups are left.
    pub(crate) fn into_sorting_network(self) -> Result<SortingNetwork, NetworkError> {
        let whole = self.groups.first().is_some_and(|group| {
            self.groups.len() == 1 && group.len() == usize::from(self.network.inputs())
        });
        if !whole {
            return Err(NetworkError::GroupsRemain {
                groups: self.groups.len(),
                inputs: self.network.inputs(),
            });
        }
        Ok(SortingNetwork::trusted(self.network))
    }
}

/// `column_groups` returns the groups of a column sort: one per lane, each
/// holding the positions of that lane over all `registers`, in ascending
/// order. Position `register * lanes + lane` is lane `lane` of register
/// `register`, and the total must already be known to fit in 16 bits.
pub(crate) fn column_groups(registers: usize, lanes: usize) -> Vec<Vec<u16>> {
    (0..lanes)
        .map(|lane| {
            (0..registers)
                .map(|register| {
                    u16::try_from(register * lanes + lane)
                        .expect("the caller checked the input count")
                })
                .collect()
        })
        .collect()
}

/// `is_partition` reports whether the groups each hold `size` positions in
/// ascending order, and whether the groups together hold every position below
/// `inputs` exactly once.
fn is_partition(groups: &[Vec<u16>], size: usize, inputs: usize) -> bool {
    let ascending = |group: &Vec<u16>| group.len() == size && group.is_sorted_by(|a, b| a < b);
    let mut positions = groups.concat();
    positions.sort_unstable();
    groups.iter().all(ascending) && positions.into_iter().map(usize::from).eq(0..inputs)
}

/// `compares_inside_pair` returns the compares of `compares` whose two positions
/// both lie inside the positions of the two groups `low` and `high`. A compare
/// with only one position inside the two groups makes the round depend on values
/// the proof knows nothing about, so the call fails with the compare.
pub(crate) fn compares_inside_pair(
    compares: &[Pair],
    inputs: usize,
    low: &[u16],
    high: &[u16],
) -> Result<Vec<Pair>, NetworkError> {
    let mut inside = vec![false; inputs];
    for &position in low.iter().chain(high) {
        inside[usize::from(position)] = true;
    }
    let mut pair = Vec::new();
    for &compare in compares {
        let (lo, hi) = (compare.lo(), compare.hi());
        if inside[usize::from(lo)] != inside[usize::from(hi)] {
            return Err(NetworkError::Unproved(CheckError::OutsideGroups { lo, hi }));
        }
        if inside[usize::from(lo)] {
            pair.push(compare);
        }
    }
    Ok(pair)
}

/// `prove_pair` checks that the compares of one round sort `low` and `high`
/// into one ascending run, for every 0/1 input that is sorted within each of the groups.
/// The proof fails when a compare of the round reaches out of the pair, or when
/// such an input leaves the pair unsorted, and names the input.
fn prove_pair(
    compares: &[Pair],
    inputs: usize,
    low: &[u16],
    high: &[u16],
) -> Result<(), NetworkError> {
    let pair = compares_inside_pair(compares, inputs, low, high)?;
    check::sorts_two_runs(&pair, inputs, low, high).map_err(NetworkError::from)
}

/// `set_sorted_run` writes an ascending 0/1 run, with `ones` 1s, over the
/// positions of `part`, which are already in ascending order.
pub(crate) fn set_sorted_run(values: &mut [bool], part: &[u16], ones: usize) {
    for (index, &position) in part.iter().enumerate() {
        values[usize::from(position)] = index >= part.len() - ones;
    }
}

/// `sorted_run_input` returns the input that `set_sorted_run` would have
/// written into the two groups: the two ascending runs, and 0 everywhere else.
pub(crate) fn sorted_run_input(
    inputs: usize,
    low: &[u16],
    high: &[u16],
    low_ones: usize,
    high_ones: usize,
) -> Vec<bool> {
    let mut input = vec![false; inputs];
    set_sorted_run(&mut input, low, low_ones);
    set_sorted_run(&mut input, high, high_ones);
    input
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{pairs, sorter};

    /// The 2-register, 4-lane construction: a 2-input sorter per lane, then
    /// the rounds of scale 2 and scale 4.
    fn grid() -> (SortingNetwork, usize, usize) {
        (sorter(2, &[&[(0, 1)]]), 2, 4)
    }

    fn proved(sorter: &SortingNetwork, registers: usize, lanes: usize) -> GroupSorter {
        let groups = column_groups(registers, lanes);
        GroupSorter::columns(sorter, groups).expect("the lanes are groups of the sorter")
    }

    #[test]
    fn columns_sorts_each_lane_and_merges_the_whole_grid() {
        let (sorter, registers, lanes) = grid();
        let mut proved = proved(&sorter, registers, lanes);
        assert_eq!(proved.groups.len(), lanes);
        for round in crate::matrix::rounds(registers, lanes).expect("the rounds") {
            proved = proved.merge(&round).expect("each round merges its pairs");
        }
        let sorting = proved
            .into_sorting_network()
            .expect("one group holds every position");
        assert_eq!(sorting.network().inputs(), (registers * lanes) as u16);
    }

    #[test]
    fn a_group_sorter_with_groups_left_is_not_a_sorting_network() {
        let (sorter, registers, lanes) = grid();
        let proved = proved(&sorter, registers, lanes);
        assert_eq!(
            proved.into_sorting_network().unwrap_err(),
            NetworkError::GroupsRemain {
                groups: lanes,
                inputs: (registers * lanes) as u16
            }
        );
    }

    #[test]
    fn a_round_that_leaves_one_group_alone_is_an_error() {
        let (sorter, registers, lanes) = grid();
        let proved = proved(&sorter, registers, lanes);
        // One group cannot be merged with itself.
        let single = GroupSorter {
            network: proved.network.clone(),
            groups: vec![proved.groups[0].clone()],
        };
        let round = Network::new((registers * lanes) as u16, vec![pairs(&[(0, 1)])])
            .expect("the round is a network");
        assert_eq!(
            single.merge(&round).unwrap_err(),
            NetworkError::OddGroups { groups: 1 }
        );
    }

    #[test]
    fn groups_that_are_not_a_partition_of_the_positions_are_an_error() {
        let (sorter, _, _) = grid();
        // Position 1 stands in both groups, so the second position is missing. The groups
        // behind hold every position, and not two each.
        for groups in [[vec![0, 1], vec![1, 3]], [vec![0, 1, 2], vec![3]]] {
            let (groups, inputs) = (groups.to_vec(), 4);
            let error = GroupSorter::columns(&sorter, groups).unwrap_err();
            assert_eq!(
                error,
                NetworkError::GroupsNotPartition { groups: 2, inputs }
            );
        }
    }

    #[test]
    fn a_round_whose_compare_crosses_two_pairs_of_groups_fails() {
        let (sorter, registers, lanes) = grid();
        let proved = proved(&sorter, registers, lanes);
        // Groups 0 and 1 hold lanes 0 and 1: positions 0, 4, 1 and 5. The
        // compare below reaches from lane 0 to lane 2, which belongs to the
        // next pair of groups.
        let round = Network::new(
            (registers * lanes) as u16,
            vec![pairs(&[(0, 2)]), pairs(&[(4, 6)])],
        )
        .expect("the round is a network");
        assert_eq!(
            proved.merge(&round).unwrap_err(),
            NetworkError::Unproved(CheckError::OutsideGroups { lo: 0, hi: 2 })
        );
    }

    /// A round is proved for the inputs that hold ones in both groups at once. The
    /// round below sorts every input whose ones stand in one group alone, and leaves
    /// the input 0, 1, 0, 1 unsorted.
    #[test]
    fn a_round_that_fails_only_with_ones_in_both_groups_is_not_proved() {
        assert_eq!(
            prove_pair(&pairs(&[(0, 2), (1, 3)]), 4, &[0, 1], &[2, 3]).unwrap_err(),
            NetworkError::Unproved(CheckError::UnsortedZeroOne {
                input: vec![false, true, false, true],
                output: vec![false, true, false, true],
            })
        );
    }

    /// The proof reaches the pairs of counts behind the first word of 64 inputs. The compares
    /// move a 0 down past 32 1s, so the run of 33 1s is the single input that stays unsorted.
    #[test]
    fn a_round_that_fails_only_behind_the_first_word_is_not_proved() {
        let low: Vec<u16> = (0..33).collect();
        let compares: Vec<(u16, u16)> = (1..33).rev().map(|lo| (lo, lo + 1)).collect();
        let compares = pairs(&compares);
        let input = (0..34).map(|position| position < 33).collect();
        assert_eq!(
            prove_pair(&compares, 34, &low, &[33]).unwrap_err(),
            NetworkError::Unproved(check::unsorted(&compares, input))
        );
    }

    /// The counter example of a round names the first pair of counts that leaves the
    /// pair unsorted, counting with the count of the lower run outside and the count
    /// of the upper run inside. The test walks the pairs in that order alone, so
    /// a proof that answered with a later pair would fail here. The two runs of the
    /// round interleave by position, which is the case the check reads by rank.
    #[test]
    fn the_counter_example_names_the_first_pair_of_counts_that_leaves_the_runs_unsorted() {
        let compare = Pair::new(2, 3).expect("a valid pair");
        let low = [0_u16, 2, 4];
        let high = [1_u16, 3, 5];
        let first_failing = (0..=low.len())
            .flat_map(|low_ones| (0..=high.len()).map(move |high_ones| (low_ones, high_ones)))
            .find(|&(low_ones, high_ones)| {
                let mut values = sorted_run_input(6, &low, &high, low_ones, high_ones);
                check::exchange(&mut values, compare);
                !values.is_sorted()
            })
            .expect("a pair of counts leaves the runs unsorted");
        assert_eq!(
            prove_pair(&[compare], 6, &low, &high).unwrap_err(),
            NetworkError::Unproved(check::unsorted(
                &[compare],
                sorted_run_input(6, &low, &high, first_failing.0, first_failing.1),
            ))
        );
    }

    #[test]
    fn a_round_with_one_compare_removed_fails_and_names_an_input_it_leaves_unsorted() {
        let (sorter, registers, lanes) = grid();
        let rounds = crate::matrix::rounds(registers, lanes).expect("the rounds");
        let last = rounds.last().expect("the scale 4 round");
        let mut compares: Vec<Pair> = last.compares().collect();
        let removed = compares.remove(0);
        let damaged = Network::from_compares((registers * lanes) as u16, compares)
            .expect("the damaged round is a network");
        let proved = proved(&sorter, registers, lanes);
        let proved = proved
            .merge(&rounds[0])
            .expect("the scale 2 round merges its pairs");
        // The pairs that the round below joins, which are the groups as the
        // construction left the groups.
        let groups = proved.groups.clone();
        let error = proved.merge(&damaged).unwrap_err();
        let NetworkError::Unproved(CheckError::UnsortedZeroOne { input, .. }) = error else {
            panic!("removing compare {removed:?} gave {error}");
        };
        assert_eq!(input.len(), registers * lanes);

        // The input the error names really is one that the damaged round
        // leaves unsorted within one pair of groups, and that the whole round
        // does sort.
        let leaves_a_pair_unsorted = |round: &Network| {
            groups.chunks(2).any(|pair| {
                let mut values = input.clone();
                round.apply(&mut values);
                let mut order: Vec<usize> = pair[0]
                    .iter()
                    .chain(&pair[1])
                    .map(|&position| usize::from(position))
                    .collect();
                order.sort_unstable();
                order
                    .windows(2)
                    .any(|neighbours| values[neighbours[0]] && !values[neighbours[1]])
            })
        };
        assert!(
            leaves_a_pair_unsorted(&damaged),
            "the damaged round sorts the input {input:?} in every pair of groups"
        );
        assert!(
            !leaves_a_pair_unsorted(last),
            "the input {input:?} already fails the round it is whole"
        );
    }
}
