//! Proves that a network sorts, from the states that the network can reach.
//!
//! By the zero-one principle, a network sorts every input if the network sorts every input of 0s
//! and 1s. A network of 64 inputs has `2^64` such inputs, but after a few compares most of the
//! inputs have led to equal values. The proof follows the different values alone:
//!
//! - **A group** is a set of positions that compares have joined. The proof holds every state of a
//!   group, which is the values of 0 and 1 that the positions of the group can have.
//! - **No compare has joined two groups,** so every state of one group occurs beside every state of
//!   the other group. A compare across two groups joins the two, and the states of the joined
//!   group come from every pair of states.
//! - **The order of the joins keeps the groups small.** All compares inside the groups run before
//!   the next join, and the join with the fewest pairs comes first. The `data/` network of 64
//!   inputs then needs 14 million pairs of states at the largest join, and no group keeps more
//!   than 3,754 states.
//!
//! Each state keeps one input that leads to the state, so a network that does not sort fails with
//! an input that shows the fault.

use std::collections::BTreeMap;
use std::mem;

use crate::check::{INPUTS_PER_WORD, run_words, unsorted};
use crate::error::CheckError;
use crate::network::{Network, Pair};

/// The most states that the proof keeps for one group. A join of two groups at the limit takes
/// `2^32` pairs of states, which is the number of inputs of 0s and 1s of 32 positions.
pub(crate) const MAX_STATES: usize = 1 << 16;

/// One value of 0 or 1 for each position of a group, in the order of `Group::positions`.
type Values = Vec<bool>;

/// `Group` holds positions that compares have joined, and every state of the positions.
#[derive(Default)]
struct Group {
    positions: Vec<usize>,
    /// Each state, with one input that leads to the state.
    states: BTreeMap<Values, Values>,
}

/// `every_state` proves that `network` sorts every input. The proof fails with an input of 0s and
/// 1s that the network leaves unsorted, or when a group has more than [`MAX_STATES`] states.
pub(crate) fn every_state(network: &Network) -> Result<(), CheckError> {
    let inputs = usize::from(network.inputs());
    let mut group_of: Vec<usize> = (0..inputs).collect();
    let mut groups: Vec<Group> = (0..inputs).map(Group::of_one).collect();
    let mut left: Vec<Pair> = network.compares().collect();
    // Each group holds one position, so no compare lies inside a group yet.
    let mut joins = take_ready(&mut left, &group_of).across;
    while let Some(&(a, b)) = joins
        .iter()
        .min_by_key(|&&(a, b)| groups[a].states.len() * groups[b].states.len())
    {
        let other = mem::take(&mut groups[b]);
        for &position in &other.positions {
            group_of[position] = a;
        }
        let ready = take_ready(&mut left, &group_of);
        // The join frees compares of the joined group alone. The join would drop a compare of
        // another group, and the proof would be wrong.
        let of_joined = |pair: &Pair| group_of[usize::from(pair.lo())] == a;
        assert!(ready.inside.iter().all(of_joined));
        groups[a] = groups[a].join(&other, &ready.inside, inputs);
        if groups[a].states.len() > MAX_STATES {
            let inputs = network.inputs();
            return Err(CheckError::TooManyStates { inputs });
        }
        joins = ready.across;
    }

    let apart = group_of.windows(2).position(|pair| pair[0] != pair[1]);
    let failing = match apart {
        // No compare joins the two neighbors, so the lower one can hold a 1 beside a 0.
        Some(lower) => {
            let group = group_of[lower];
            Some(group_of.iter().map(|&of| of == group).collect())
        }
        None => groups[group_of[0]].unsorted_input(),
    };
    failing.map_or(Ok(()), |input| {
        let compares: Vec<Pair> = network.compares().collect();
        Err(unsorted(&compares, input))
    })
}

/// `Ready` holds the compares that no earlier compare holds back.
struct Ready {
    /// The compares inside one group, in the order of the network.
    inside: Vec<Pair>,
    /// The two groups of each compare that joins two groups.
    across: Vec<(usize, usize)>,
}

/// `take_ready` takes every compare inside a group out of `left` that no compare across two groups
/// holds back. A compare holds back every later compare that shares a position.
fn take_ready(left: &mut Vec<Pair>, group_of: &[usize]) -> Ready {
    let mut held = vec![false; group_of.len()];
    let (mut inside, mut across) = (Vec::new(), Vec::new());
    left.retain(|&pair| {
        let at = [pair.lo(), pair.hi()].map(usize::from);
        let ready = at.iter().all(|&position| !held[position]);
        let [low, high] = at.map(|position| group_of[position]);
        if ready && low == high {
            inside.push(pair);
            return false;
        }
        if ready {
            across.push((low, high));
        }
        for position in at {
            held[position] = true;
        }
        true
    });
    Ready { inside, across }
}

impl Group {
    /// `of_one` returns the group of one position, which holds a 0 or a 1.
    fn of_one(position: usize) -> Group {
        Group {
            positions: vec![position],
            states: [false, true].map(|bit| (vec![bit], vec![bit])).into(),
        }
    }

    /// `join` returns the group of the positions of both groups, behind `compares`. The network
    /// has `inputs` positions.
    ///
    /// The states of `other` stand in columns: one word for each position holds
    /// [`INPUTS_PER_WORD`] states, so one pass over the compares serves as many pairs of states.
    fn join(&self, other: &Group, compares: &[Pair], inputs: usize) -> Group {
        // States with an equal number of 1s often lead to equal values, so the order puts equal
        // results side by side, and the loop below reads the first one of a run alone.
        let mut others: Vec<(&Values, &Values)> = other.states.iter().collect();
        others.sort_by_key(|(state, _)| state.iter().filter(|&&bit| bit).count());
        let columns: Vec<Vec<u64>> = others
            .chunks(INPUTS_PER_WORD)
            .map(|chunk| {
                let word = |place| {
                    (0..).zip(chunk).fold(0, |word, (lane, (state, _))| {
                        word | u64::from(state[place]) << lane
                    })
                };
                (0..other.positions.len()).map(word).collect()
            })
            .collect();

        let positions = [&self.positions[..], &other.positions].concat();
        let mut states = BTreeMap::new();
        let mut values = vec![0_u64; inputs];
        for (state, input) in &self.states {
            for (column, chunk) in columns.iter().zip(others.chunks(INPUTS_PER_WORD)) {
                for (&position, &bit) in self.positions.iter().zip(state) {
                    values[position] = if bit { u64::MAX } else { 0 };
                }
                for (&position, &word) in other.positions.iter().zip(column) {
                    values[position] = word;
                }
                run_words(compares, &mut values);
                let changes =
                    |changes, &position: &usize| changes | values[position] ^ values[position] << 1;
                let changes = positions.iter().fold(1, changes);
                for (lane, (_, other_input)) in chunk.iter().enumerate() {
                    if changes >> lane & 1 == 1 {
                        let state = positions.iter().map(|&at| values[at] >> lane & 1 == 1);
                        states
                            .entry(state.collect())
                            .or_insert_with(|| [&input[..], other_input].concat());
                    }
                }
            }
        }
        Group { positions, states }
    }

    /// `unsorted_input` returns an input that leads to a state out of order, when the group has
    /// such a state. The group holds every position of the network.
    fn unsorted_input(&self) -> Option<Values> {
        let by_position = |values: &Values| {
            let mut ordered = vec![false; values.len()];
            for (&position, &bit) in self.positions.iter().zip(values) {
                ordered[position] = bit;
            }
            ordered
        };
        let mut states = self.states.iter();
        states.find_map(|(state, input)| {
            (!by_position(state).is_sorted()).then(|| by_position(input))
        })
    }
}
