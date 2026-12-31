//! What a listing promises, and the proof of the promise.
//!
//! A run of the listing leaves a term at every place of the answer. The compares behind the terms
//! are a network: a minimum and a maximum of two values are the two sides of one compare. The
//! proof gives every value a position, in the order in which the compares send the smaller value
//! to the lower position. `sortnet-network` then proves the network. A network that sorts leaves
//! an input in order unchanged, so the value of rank `i` stands at position `i`, and the answer at
//! place `i` has to be the value of position `i`.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use sortnet_network::{CheckError, MergeNetwork, Network, Pair, SelectionNetwork, SortingNetwork};

use crate::error::Fault;
use crate::lanes;
use crate::values::{
    Byte, Lane, Node, Place, Question, Ranking, Role, Selector, Term, Test, Values,
};

/// What a function does with the keys of the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Promise {
    /// The answer holds the keys in order.
    Sorts,
    /// The answer holds the keys in order, where the first `left` keys and the rest stand in order.
    Merges {
        /// The keys of the first part.
        left: u16,
    },
    /// The answer holds the last keys of the order, in any order.
    Selects,
}

/// The networks that a proof has covered. Many listings hold one network, for other element types
/// and orders.
#[derive(Default)]
pub struct Proofs(Mutex<HashMap<Claim, Arc<Answers>>>);

/// The answer of the proof of one network, once a listing has asked for the proof.
type Answers = OnceLock<Result<(), CheckError>>;

/// A network, by the count of the inputs and the compares, with the promise and the positions of
/// the answer.
type Claim = (u16, Vec<Pair>, Promise, Vec<u16>);

impl Proofs {
    /// `len` returns how many different networks have a proof or a counter example.
    pub fn len(&self) -> usize {
        self.0.lock().expect("no proof panics").len()
    }

    /// `is_empty` returns whether no listing has asked for a proof.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `prove` proves that `network` keeps `promise`, with the last keys on the positions
    /// `outputs`.
    fn prove(
        &self,
        network: Network,
        promise: Promise,
        outputs: Vec<u16>,
    ) -> Result<(), CheckError> {
        // The compares of one layer have no order, so the sorted layers are one form for listings
        // that order the instructions in different ways.
        let mut compares = Vec::with_capacity(network.compare_count());
        for layer in network.layers() {
            let start = compares.len();
            compares.extend(layer.pairs());
            compares[start..].sort_unstable();
        }
        let claim = (network.inputs(), compares, promise, outputs.clone());
        let proof = {
            let mut proofs = self.0.lock().expect("no proof panics");
            proofs.entry(claim).or_default().clone()
        };
        // A second listing with the network waits for the proof of the first one.
        let proof = proof.get_or_init(|| match promise {
            Promise::Sorts => SortingNetwork::prove(network).map(drop),
            Promise::Merges { left } => MergeNetwork::prove(network, left).map(drop),
            Promise::Selects => SelectionNetwork::prove(network, outputs).map(drop),
        });
        proof.clone()
    }
}

/// The answer of one array: the bytes of the keys, and of the carried values where the function
/// moves values with the keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Answer {
    pub(crate) keys: Vec<Vec<Byte>>,
    pub(crate) carried: Vec<Vec<Byte>>,
}

/// The keys that a function sorts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Keys {
    /// How many keys one array holds.
    pub count: u16,
    /// The bytes of a key.
    pub width: usize,
    /// How the element type orders the keys.
    pub ranking: Ranking,
    /// Whether the largest key comes first.
    pub descending: bool,
}

/// The two sides of one compare, in ascending order of term.
type Sides = [Term; 2];

/// The proof of one answer.
struct Proof<'a> {
    values: &'a mut Values,
    /// The array of the multi form.
    set: u16,
    keys: Keys,
    /// How the compares order the words of a packed sort.
    words: Option<Ranking>,
    /// The answers of [`Proof::key_of`].
    owners: HashMap<Term, Option<Term>>,
}

/// `prove` proves that `answer`, the answer of the array `set`, keeps `promise`.
pub(crate) fn prove(
    values: &mut Values,
    proofs: &Proofs,
    promise: Promise,
    keys: Keys,
    set: u16,
    answer: &Answer,
) -> Result<(), Fault> {
    let mut proof = Proof {
        values,
        set,
        keys,
        words: None,
        owners: HashMap::new(),
    };
    let wires = answer.keys.iter().zip(0..).map(|(bytes, place)| {
        let wire = proof.wire_of(bytes);
        wire.ok_or(Fault::NoAnswer(place))
    });
    let wires: Vec<Term> = wires.collect::<Result<_, _>>()?;
    let position = proof.positions(proofs, promise, &wires)?;
    for (place, wire) in (0..).zip(&wires) {
        let rank = position[wire];
        if promise != Promise::Selects && rank != place {
            return Err(Fault::Rank { place, rank });
        }
    }
    for (at, (&wire, key)) in wires.iter().zip(&answer.keys).enumerate() {
        let carried = answer.carried.get(at).map(Vec::as_slice);
        if !proof.belongs(wire, key, carried) {
            return Err(Fault::Parted(at as u16));
        }
    }
    proof.one_decision(&answer.carried)
}

impl Proof<'_> {
    /// `wire_of` returns the term that decides the key `bytes`: the key itself, or the word of a
    /// packed sort that holds the key in the upper half.
    fn wire_of(&mut self, bytes: &[Byte]) -> Option<Term> {
        let Lane::Of { mut term, .. } = self.values.lane_without_choice(bytes)? else {
            return None;
        };
        loop {
            term = match self.values.node(term) {
                Node::Input(_) | Node::Extreme { .. } => return Some(term),
                &Node::FloatKey(float) => float,
                Node::Joined(bytes) => match bytes[0] {
                    Byte::Of { term, .. } => term,
                    Byte::Known(_) | Byte::Split(_) => return None,
                },
                Node::Address { .. }
                | Node::Unknown(_)
                | Node::Bits(_)
                | Node::Known(_)
                | Node::Chosen { .. } => {
                    return None;
                }
            };
        }
    }

    /// `positions` rebuilds the network behind `wires`, proves the network, and returns the
    /// position of each value behind the last compare.
    fn positions(
        &mut self,
        proofs: &Proofs,
        promise: Promise,
        wires: &[Term],
    ) -> Result<HashMap<Term, u16>, Fault> {
        // The smaller and the larger side of each compare, where the listing computes the side.
        let mut compares: HashMap<Sides, [Option<Term>; 2]> = HashMap::new();
        let mut rankings: Vec<Ranking> = Vec::new();
        let mut starts: Vec<Term> = Vec::new();
        let mut open = wires.to_vec();
        let mut seen: HashSet<Term> = HashSet::new();
        while let Some(term) = open.pop() {
            if !seen.insert(term) {
                continue;
            }
            if let &Node::Extreme {
                largest,
                ranking,
                of,
            } = self.values.node(term)
            {
                compares.entry(of).or_default()[usize::from(largest)] = Some(term);
                rankings.push(ranking);
                open.extend(of);
            } else {
                starts.push(term);
            }
        }
        let is_word = |term: &Term| matches!(self.values.node(*term), Node::Joined(_));
        let wanted = if starts.iter().any(is_word) {
            self.words = rankings.first().copied();
            self.words.ok_or(Fault::Ranking)?
        } else {
            self.keys.ranking
        };
        if rankings.iter().any(|own| *own != wanted) {
            return Err(Fault::Ranking);
        }
        let mut position: HashMap<Term, u16> = HashMap::new();
        for term in starts {
            position.insert(term, self.key_at(term).ok_or(Fault::Ranking)?);
        }

        // The table holds the sides of a compare behind the values that the compare reads.
        let mut compares: Vec<(Sides, [Option<Term>; 2])> = compares.into_iter().collect();
        compares.sort_unstable_by_key(|(_, answers)| answers.iter().flatten().min().copied());
        let mut pairs = Vec::with_capacity(compares.len());
        for (sides, [smaller, larger]) in compares {
            let taken = sides.map(|side| position.remove(&side));
            let [Some(first), Some(second)] = taken else {
                return Err(Fault::UsedTwice);
            };
            let pair = Pair::new(first.min(second), first.max(second));
            let pair = pair.expect("two values stand at two positions");
            let [to_low, to_high] = if self.keys.descending {
                [larger, smaller]
            } else {
                [smaller, larger]
            };
            position.extend(to_low.map(|term| (term, pair.lo())));
            position.extend(to_high.map(|term| (term, pair.hi())));
            pairs.push(pair);
        }
        let outputs = wires.iter().map(|wire| position.get(wire).copied());
        let mut outputs: Vec<u16> = outputs.collect::<Option<_>>().ok_or(Fault::UsedTwice)?;
        outputs.sort_unstable();
        outputs.dedup();
        if outputs.len() != wires.len() {
            return Err(Fault::UsedTwice);
        }
        let network = Network::from_compares(self.keys.count, pairs);
        let network = network.expect("every position lies in the array");
        proofs.prove(network, promise, outputs)?;
        Ok(position)
    }

    /// `input_at` returns the place of the key `term` of the caller.
    fn input_at(&self, term: Term) -> Option<u16> {
        let &Node::Input(Place { role, set, at }) = self.values.node(term) else {
            return None;
        };
        (role == Role::Key && set == self.set).then_some(at)
    }

    /// `key_at` returns the place of the key that `term` holds in front of the first compare. The
    /// answer is nothing where `term` is no key, or a word that ranks in another way than the key.
    fn key_at(&mut self, term: Term) -> Option<u16> {
        let Node::Joined(word) = self.values.node(term).clone() else {
            return self.input_at(term);
        };
        let (_, upper) = word.split_at(word.len() / 2);
        let Lane::Of { term, flips } = self.values.lane(upper) else {
            return None;
        };
        // A flipped sign bit turns the order of signed numbers into the order of unsigned ones.
        let top = 1_u64 << (8 * upper.len() - 1);
        let signed = match flips {
            0 => self.words == Some(Ranking::Signed),
            _ if flips == top => self.words == Some(Ranking::Unsigned),
            _ => return None,
        };
        let (key, ranking) = match (self.values.node(term), signed) {
            (&Node::FloatKey(float), true) => (float, Ranking::Total),
            (_, true) => (term, Ranking::Signed),
            (_, false) => (term, Ranking::Unsigned),
        };
        self.input_at(key).filter(|_| ranking == self.keys.ranking)
    }

    /// `belongs` returns whether the answers `key` and `carried` are the key and the carried value
    /// of one place of the caller, whatever place the compares choose for `wire`.
    fn belongs(&mut self, wire: Term, key: &[Byte], carried: Option<&[Byte]>) -> bool {
        if self.words.is_none() {
            let own = Some(Lane::Of {
                term: wire,
                flips: 0,
            });
            return self.values.lane_without_choice(key) == own
                && carried.is_none_or(|bytes| match self.values.lane_without_choice(bytes) {
                    Some(Lane::Of { term, flips: 0 }) => self.key_of(term) == Some(wire),
                    Some(Lane::Known(_) | Lane::Of { .. }) | None => false,
                });
        }
        let words = self.values.words_of(wire);
        words.iter().enumerate().all(|(outcome, &word)| {
            let Some(at) = self.key_at(word) else {
                return false;
            };
            let set = self.set;
            let place = |role| Place { role, set, at };
            let key = self.values.replaced(key, wire, word);
            key.is_ok_and(|key| self.values.is_input(&key, place(Role::Key)))
                && carried.is_none_or(|bytes| {
                    let bytes = self.values.chosen_word(bytes, wire, outcome);
                    self.values.is_input(&bytes, place(Role::Carried))
                })
        })
    }

    /// `key_of` returns the key that the carried value `term` moves with.
    fn key_of(&mut self, term: Term) -> Option<Term> {
        if let Some(owner) = self.owners.get(&term) {
            return *owner;
        }
        let owner = self.new_key_of(term);
        self.owners.insert(term, owner);
        owner
    }

    /// `new_key_of` is [`Proof::key_of`] for a term that the proof has not seen.
    fn new_key_of(&mut self, term: Term) -> Option<Term> {
        if let &Node::Input(Place { role, set, at }) = self.values.node(term) {
            let is_carried = role == Role::Carried && set == self.set;
            return is_carried.then(|| {
                let role = Role::Key;
                let key = Node::Input(Place { role, set, at });
                self.values.term(key, self.keys.width)
            });
        }
        let &Node::Chosen { test, yes, no } = self.values.node(term) else {
            return None;
        };
        let [yes, no] = [self.key_of(yes)?, self.key_of(no)?];
        let Question::Above {
            ranking,
            left,
            right,
        } = self.values.question(test)
        else {
            return None;
        };
        // The side that the test calls the larger one goes to the maximum.
        let largest = [yes, no] == [left, right];
        if !largest && [yes, no] != [right, left] {
            return None;
        }
        let of = [left.min(right), left.max(right)];
        let node = Node::Extreme {
            largest,
            ranking,
            of,
        };
        Some(self.values.term(node, self.keys.width))
    }

    /// `one_decision` checks that both carried values of a compare follow one test. Two tests, such
    /// as "above" for one side and "below" for the other side, give two answers for equal keys, and
    /// one carried value is then lost. The words of a packed sort hold different places, so no two
    /// words are equal.
    fn one_decision(&mut self, carried: &[Vec<Byte>]) -> Result<(), Fault> {
        let mut tests: HashMap<Sides, Test> = HashMap::new();
        let mut seen: HashSet<Term> = HashSet::new();
        for (place, bytes) in (0..).zip(carried) {
            let lane = self.values.lane_without_choice(bytes);
            let Some(Lane::Of { term, .. }) = lane else {
                continue;
            };
            let mut open = vec![term];
            while let Some(term) = open.pop() {
                let &Node::Chosen { test, yes, no } = self.values.node(term) else {
                    continue;
                };
                if !seen.insert(term) {
                    continue;
                }
                if let Question::Above { left, right, .. } = self.values.question(test) {
                    let sides = [left.min(right), left.max(right)];
                    if *tests.entry(sides).or_insert(test) != test {
                        return Err(Fault::Parted(place));
                    }
                }
                open.extend([yes, no]);
            }
        }
        Ok(())
    }
}

impl Values {
    /// `lane_without_choice` returns the lane of `bytes`, or nothing where a byte is a choice.
    fn lane_without_choice(&mut self, bytes: &[Byte]) -> Option<Lane> {
        let is_choice = |byte: &Byte| matches!(byte, Byte::Split(_));
        (!bytes.iter().any(is_choice)).then(|| self.lane(bytes))
    }

    /// `is_input` returns whether `bytes` are the value that the caller handed over at `place`.
    fn is_input(&mut self, bytes: &[Byte], place: Place) -> bool {
        match self.lane_without_choice(bytes) {
            Some(Lane::Of { term, flips: 0 }) => *self.node(term) == Node::Input(place),
            Some(Lane::Known(_) | Lane::Of { .. }) | None => false,
        }
    }

    /// `chosen_word` returns `bytes` where the compares choose the word number `outcome` for
    /// `wire`.
    fn chosen_word(&self, bytes: &[Byte], wire: Term, outcome: usize) -> Vec<Byte> {
        let bytes = bytes.iter();
        bytes
            .map(|&byte| self.outcome(byte, Selector::Word(wire), outcome))
            .collect()
    }

    /// `replaced` returns `bytes` where `wire` is `word`.
    fn replaced(&mut self, bytes: &[Byte], wire: Term, word: Term) -> Result<Vec<Byte>, Fault> {
        let mut answer = Vec::with_capacity(bytes.len());
        for &byte in bytes {
            let Byte::Of { term, index, flips } = byte else {
                answer.push(byte);
                continue;
            };
            let inner = if term == wire {
                self.bytes(word)
            } else if let &Node::FloatKey(float) = self.node(term) {
                let float = self.bytes(float);
                let float = self.replaced(&float, wire, word)?;
                self.float_keys(&float)?
            } else {
                answer.push(byte);
                continue;
            };
            let zero = Byte::Known(0);
            let own = inner[usize::from(index)];
            answer.push(self.bitwise(lanes::XOR, [own, Byte::Known(flips), zero])?);
        }
        Ok(answer)
    }

    /// `float_keys` returns the key of the float that `bytes` hold (design decision D3): the bits
    /// below the sign flip where the sign is set.
    fn float_keys(&mut self, bytes: &[Byte]) -> Result<Vec<Byte>, Fault> {
        /// The bits of the first byte, flipped where the second and the third byte hold ones.
        const FLIP_BOTH: u8 = 0b0111_1000;
        let top = bytes.len() - 1;
        let sign = self.sign(bytes[top]);
        let below = |at: usize| Byte::Known(if at == top { 0x7F } else { 0xFF });
        let keys = bytes.iter().enumerate();
        keys.map(|(at, &byte)| self.bitwise(FLIP_BOTH, [byte, sign, below(at)]))
            .collect()
    }
}
