//! Proves what a network does, from the states that the network can reach.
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
//! - **A state leaves out a position that nothing reads any more,** which is what a selection
//!   network has many of. The state keeps one fact about the positions left out: whether one of
//!   the positions held a 1. A selection of the 8 largest of 512 values then keeps at most 87
//!   states in a group.
//!
//! Each state keeps one input that leads to the state, so a network that breaks the promise fails
//! with an input that shows the fault.

use std::collections::BTreeMap;
use std::mem;

use crate::check::{INPUTS_PER_WORD, run_words, unsorted};
use crate::error::CheckError;
use crate::network::{Network, Pair};

/// The most states that the proof keeps for one group. A join of two groups at the limit takes
/// `2^32` pairs of states, which is the number of inputs of 0s and 1s of 32 positions.
pub(crate) const MAX_STATES: usize = 1 << 16;

/// One value of 0 or 1 for each position of a list.
type Values = Vec<bool>;

/// `State` is what the positions of a group can hold.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct State {
    /// The values of `Group::read`, in the order of the list.
    values: Values,
    /// Whether a position of the group outside `Group::read` held a 1.
    lost: bool,
}

/// `Group` holds positions that compares have joined, and every state of the positions.
#[derive(Default)]
struct Group {
    /// Every position of the group, in the order of the inputs that `states` holds.
    positions: Vec<usize>,
    /// The positions that a later compare or the answer of the network reads.
    read: Vec<usize>,
    /// Each state, with one input that leads to the state.
    states: BTreeMap<State, Values>,
}

/// `Reached` holds the groups behind the last compare of a network.
struct Reached {
    /// The place in `groups` of the group of each position.
    group_of: Vec<usize>,
    /// The groups. A group that another group took in is empty.
    groups: Vec<Group>,
}

/// `sorts` proves that `network` sorts every input. The proof fails with an input of 0s and 1s
/// that the network leaves unsorted, or when a group has more than [`MAX_STATES`] states.
pub(crate) fn sorts(network: &Network) -> Result<(), CheckError> {
    let inputs = usize::from(network.inputs());
    let Reached { group_of, groups } = follow(network, &vec![true; inputs])?;
    let apart = group_of.windows(2).position(|pair| pair[0] != pair[1]);
    let failing = match apart {
        // No compare joins the two neighbors, so the lower one can hold a 1 beside a 0.
        Some(lower) => Some(ones_of(&group_of, group_of[lower])),
        None => {
            let group = &groups[group_of[0]];
            group.input_of(inputs, |state| {
                !by_position(inputs, &group.read, &state.values).is_sorted()
            })
        }
    };
    failing.map_or(Ok(()), |input| {
        let compares: Vec<Pair> = network.compares().collect();
        Err(unsorted(&compares, input))
    })
}

/// `selects` proves that `network` moves the largest values onto `outputs`: for every input of 0s
/// and 1s, the outputs hold as many 1s as possible, the smaller of the count of outputs and the
/// count of 1s in the input. The proof fails with an input that leaves too few 1s on the outputs,
/// or when a group has more than [`MAX_STATES`] states.
///
/// `outputs` holds distinct positions of the network.
pub(crate) fn selects(network: &Network, outputs: &[u16]) -> Result<(), CheckError> {
    let inputs = usize::from(network.inputs());
    let mut is_output = vec![false; inputs];
    for &output in outputs {
        is_output[usize::from(output)] = true;
    }
    let Reached { group_of, groups } = follow(network, &is_output)?;
    // An output in another group never sees the 1s of the group of the position.
    let apart = (0..inputs).find(|&position| {
        let of_output = |&output: &u16| group_of[usize::from(output)];
        !is_output[position]
            && outputs
                .iter()
                .map(of_output)
                .any(|of| of != group_of[position])
    });
    let failing = match apart {
        Some(position) => Some(ones_of(&group_of, group_of[position])),
        None => groups.iter().find_map(|group| {
            group.input_of(inputs, |state| state.lost && state.values.contains(&false))
        }),
    };
    failing.map_or(Ok(()), |input| {
        let mut values = input.clone();
        network.apply(&mut values);
        let outputs = outputs.iter().map(|&at| values[usize::from(at)]);
        let wanted = outputs.len().min(ones(input.iter().copied()));
        let found = ones(outputs);
        Err(CheckError::MissingZeroOne {
            input,
            found,
            wanted,
        })
    })
}

/// `ones` returns how many of `values` are a 1.
fn ones(values: impl Iterator<Item = bool>) -> usize {
    values.filter(|&bit| bit).count()
}

/// `ones_of` returns the input that holds a 1 at every position of `group` alone.
fn ones_of(group_of: &[usize], group: usize) -> Values {
    group_of.iter().map(|&of| of == group).collect()
}

/// `by_position` returns one value for each of the `inputs` positions: `values` at the places
/// `positions`, and 0 elsewhere.
fn by_position(inputs: usize, positions: &[usize], values: &[bool]) -> Values {
    let mut placed = vec![false; inputs];
    for (&position, &bit) in positions.iter().zip(values) {
        placed[position] = bit;
    }
    placed
}

/// `follow` runs every compare of `network` on the states of the groups. `answer` says for each
/// position whether the answer of the network reads the position.
fn follow(network: &Network, answer: &[bool]) -> Result<Reached, CheckError> {
    let inputs = answer.len();
    let mut group_of: Vec<usize> = (0..inputs).collect();
    let mut left: Vec<Pair> = network.compares().collect();
    let read = still_read(answer, &left);
    let mut groups: Vec<Group> = (0..inputs).map(|at| Group::of_one(at, read[at])).collect();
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
        groups[a] = groups[a].join(&other, &ready.inside, &still_read(answer, &left));
        if groups[a].states.len() > MAX_STATES {
            let inputs = network.inputs();
            return Err(CheckError::TooManyStates { inputs });
        }
        joins = ready.across;
    }
    Ok(Reached { group_of, groups })
}

/// `still_read` returns for each position whether the answer or a compare of `left` reads the
/// position.
fn still_read(answer: &[bool], left: &[Pair]) -> Vec<bool> {
    let mut read = answer.to_vec();
    for pair in left {
        for position in [pair.lo(), pair.hi()] {
            read[usize::from(position)] = true;
        }
    }
    read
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
    fn of_one(position: usize, read: bool) -> Group {
        let state = |bit: bool| State {
            values: if read { vec![bit] } else { Vec::new() },
            lost: bit && !read,
        };
        Group {
            positions: vec![position],
            read: if read { vec![position] } else { Vec::new() },
            states: [false, true].map(|bit| (state(bit), vec![bit])).into(),
        }
    }

    /// `join` returns the group of the positions of both groups, behind `compares`. `read` says for
    /// each position of the network whether anything reads the position behind `compares`.
    ///
    /// The states of `other` stand in columns: one word for each position holds
    /// [`INPUTS_PER_WORD`] states, so one pass over the compares serves as many pairs of states.
    fn join(&self, other: &Group, compares: &[Pair], read: &[bool]) -> Group {
        // States with an equal number of 1s often lead to equal values, so the order puts equal
        // results side by side, and the loop below reads the first one of a run alone.
        let mut others: Vec<(&State, &Values)> = other.states.iter().collect();
        others.sort_by_key(|(state, _)| state.values.iter().filter(|&&bit| bit).count());
        let word = |chunk: &[(&State, &Values)], bit: &dyn Fn(&State) -> bool| {
            (0..).zip(chunk).fold(0, |word, (lane, (state, _))| {
                word | u64::from(bit(state)) << lane
            })
        };
        let columns: Vec<(Vec<u64>, u64)> = others
            .chunks(INPUTS_PER_WORD)
            .map(|chunk| {
                let places = 0..other.read.len();
                let values = places.map(|place| word(chunk, &|state| state.values[place]));
                (values.collect(), word(chunk, &|state| state.lost))
            })
            .collect();

        let (kept, dropped): (Vec<usize>, Vec<usize>) = [&self.read[..], &other.read]
            .concat()
            .into_iter()
            .partition(|&position| read[position]);
        let mut states = BTreeMap::new();
        let mut values = vec![0_u64; read.len()];
        for (state, input) in &self.states {
            for ((column, others_lost), chunk) in columns.iter().zip(others.chunks(INPUTS_PER_WORD))
            {
                for (&position, &bit) in self.read.iter().zip(&state.values) {
                    values[position] = if bit { u64::MAX } else { 0 };
                }
                for (&position, &word) in other.read.iter().zip(column) {
                    values[position] = word;
                }
                run_words(compares, &mut values);
                let own_lost = if state.lost { u64::MAX } else { 0 };
                let lost = dropped
                    .iter()
                    .fold(own_lost | others_lost, |lost, &at| lost | values[at]);
                let changes = |changes, word: u64| changes | word ^ word << 1;
                let changes = kept
                    .iter()
                    .map(|&at| values[at])
                    .chain([lost])
                    .fold(1, changes);
                for (lane, (_, other_input)) in chunk.iter().enumerate() {
                    if changes >> lane & 1 == 1 {
                        let bit = |word: u64| word >> lane & 1 == 1;
                        let state = State {
                            values: kept.iter().map(|&at| bit(values[at])).collect(),
                            lost: bit(lost),
                        };
                        states
                            .entry(state)
                            .or_insert_with(|| [&input[..], other_input].concat());
                    }
                }
            }
        }
        Group {
            positions: [&self.positions[..], &other.positions].concat(),
            read: kept,
            states,
        }
    }

    /// `input_of` returns an input of the network, of `inputs` positions, that leads to a state
    /// for which `wanted` holds. The input holds 0 outside the group.
    fn input_of(&self, inputs: usize, wanted: impl Fn(&State) -> bool) -> Option<Values> {
        let mut states = self.states.iter();
        let (_, input) = states.find(|(state, _)| wanted(state))?;
        Some(by_position(inputs, &self.positions, input))
    }
}
