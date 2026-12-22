//! The search for a network of fewer different select masks
//! (`cargo xtask network fewer-masks`).
//!
//! At AVX-512 a layer of a network runs as one shuffle, one minimum, one maximum
//! and one select. The select takes a mask in a mask register, and writing that
//! mask is one operation on the port that also runs the shuffles and the 64-bit
//! compares. The lowering writes the mask of a layer as the set of lower ends of
//! its pairs and shares a mask register only between layers whose sets are equal,
//! so the network whose layers share the fewest different masks writes the fewest
//! masks. A compare added inside a layer costs nothing beyond the shuffle that
//! layer already does.
//!
//! A compare of two positions a layer leaves alone is free when it never swaps,
//! and a free compare may join that layer because it changes no result. The
//! zero-one principle decides whether a compare ever swaps: follow the inputs of
//! 0s and 1s that reach the layer, and the compare never swaps exactly when none
//! of them holds a 1 at the lower position and a 0 at the higher one. A free
//! compare changes no result, so the later layers still reach the inputs the
//! unmodified network leaves them.
//!
//! Two layers can share one mask, which is the union of their lower ends, when
//! each of them still reaches that mask: every lower end the union adds has to
//! pair with a position that layer leaves alone, and both of those pairs have to
//! be free in that layer. A matching says whether such pairs exist. The search
//! then splits the layers into the fewest groups whose union each group reaches,
//! and adds the compares that the matching asks for.

use std::collections::BTreeSet;

use sortnet_network::check::MAX_PROOF_INPUTS;
use sortnet_network::{Network, Pair, SortingNetwork};

/// The largest input count the search takes. It follows the inputs of 0s and 1s
/// that reach each layer, which are `2` to the power of the input count, and it
/// proves the network it writes with every one of them.
const MAX_INPUTS: u16 = 26;

// The search proves the network it writes with every input of 0s and 1s, which the
// network library does up to [`MAX_PROOF_INPUTS`] alone. The check of the width below
// relies on that bound, so the compiler holds it.
const _: () = assert!(MAX_INPUTS <= MAX_PROOF_INPUTS);

/// The largest layer count the search takes. The split of the layers into groups
/// walks the parts of a set of layers, which costs `3` to the power of this
/// count.
const MAX_LAYERS: usize = 16;

/// What [`share_masks`] found for one network.
pub(crate) struct Shared {
    /// The network of the shared masks, proved to sort with every input of 0s and
    /// 1s.
    pub(crate) network: SortingNetwork,
    /// The different masks of the network that was read.
    pub(crate) masks_before: usize,
    /// The different masks of [`Shared::network`].
    pub(crate) masks_after: usize,
    /// The free compares the search added.
    pub(crate) added: usize,
}

/// `mask_count` returns how many different select masks the lowering writes for
/// `network`, which is how many different sets of lower ends its layers have.
pub(crate) fn mask_count(network: &Network) -> usize {
    network
        .layers()
        .iter()
        .map(|layer| lower_ends(layer.pairs()))
        .collect::<BTreeSet<u64>>()
        .len()
}

/// `share_masks` returns `network` with as few different select masks as its free
/// compares allow, in the same number of layers. It fails when the network is too
/// wide or too deep for the search, or does not sort.
pub(crate) fn share_masks(source: &Network) -> Result<Shared, String> {
    let inputs = source.inputs();
    if inputs > MAX_INPUTS {
        return Err(format!(
            "a network of {inputs} inputs is too wide for the search, which follows {} inputs of \
             0s and 1s per layer",
            1_u64 << MAX_INPUTS
        ));
    }
    let pairs: Vec<Vec<Pair>> = source
        .layers()
        .iter()
        .map(|layer| layer.pairs().to_vec())
        .collect();
    if pairs.len() > MAX_LAYERS {
        return Err(format!(
            "a network of {} layers is too deep for the search, which splits the layers into \
             groups",
            pairs.len()
        ));
    }
    let own: Vec<u64> = pairs.iter().map(|layer| lower_ends(layer)).collect();
    let taken: Vec<u64> = pairs.iter().map(|layer| taken_ends(layer)).collect();
    let free = free_partners(inputs, &pairs);
    let groups = fewest_groups(&own, &taken, &free);

    let masks_after = groups
        .iter()
        .map(|group| shared_mask(group, &own))
        .collect::<BTreeSet<u64>>()
        .len();
    let mut added = 0;
    let mut layers = pairs;
    for group in &groups {
        let shared = shared_mask(group, &own);
        for &layer in group {
            let extra = shared_pairs(&free[layer], taken[layer], own[layer], shared)
                .expect("the search groups only the layers a shared mask reaches");
            added += extra.len();
            layers[layer].extend(extra);
            layers[layer].sort_by_key(|pair| pair.lo());
        }
    }
    let network = Network::new(inputs, layers).map_err(|e| e.to_string())?;
    Ok(Shared {
        masks_before: mask_count(source),
        masks_after,
        added,
        network: SortingNetwork::prove(network).map_err(|e| e.to_string())?,
    })
}

/// `lower_ends` returns the set of lower ends of a layer's pairs, one bit per
/// position. The lowering writes exactly this set as the select mask of the layer.
fn lower_ends(pairs: &[Pair]) -> u64 {
    pairs
        .iter()
        .fold(0, |ends, pair| ends | (1_u64 << pair.lo()))
}

/// `taken_ends` returns the positions a layer pairs, either end of a pair.
fn taken_ends(pairs: &[Pair]) -> u64 {
    pairs.iter().fold(0, |taken, pair| {
        taken | (1_u64 << pair.lo()) | (1_u64 << pair.hi())
    })
}

/// `shared_mask` returns the mask the layers of `group` share: the union of their
/// own lower ends, which is the only mask they can share by adding compares.
fn shared_mask(group: &[usize], own: &[u64]) -> u64 {
    group.iter().fold(0, |union, &layer| union | own[layer])
}

/// `free_partners` returns, for every layer and every position the layer leaves
/// alone, the higher positions it may pair with in that layer without ever
/// swapping.
fn free_partners(inputs: u16, layers: &[Vec<Pair>]) -> Vec<Vec<u64>> {
    let mut reaching = ZeroOne::every(inputs);
    let mut free = Vec::with_capacity(layers.len());
    for layer in layers {
        free.push(reaching.never_swapping(taken_ends(layer)));
        for &pair in layer {
            reaching.apply(pair);
        }
    }
    free
}

/// The inputs of 0s and 1s that reach one point of a network, one bit per input:
/// bit `input` is set when the input whose bit `position` is the value at that
/// position reaches this point of the network.
struct ZeroOne {
    inputs: u16,
    bits: Vec<u64>,
}

impl ZeroOne {
    /// `every` returns the set of all `2` to the power of `inputs` inputs.
    fn every(inputs: u16) -> Self {
        let bits = match inputs {
            0..6 => vec![(1_u64 << (1_u32 << inputs)) - 1],
            _ => vec![u64::MAX; 1_usize << (inputs - 6)],
        };
        ZeroOne { inputs, bits }
    }

    /// `apply` runs one compare-exchange on every input of the set. Only an input
    /// holding a 1 at the lower position and a 0 at the higher one changes, and it
    /// becomes the input with those two bits exchanged.
    fn apply(&mut self, pair: Pair) {
        let (lo, hi) = (usize::from(pair.lo()), usize::from(pair.hi()));
        let (low, high) = (1_usize << lo, 1_usize << hi);
        let entries = 1_usize << usize::from(self.inputs);
        for block in (0..entries).step_by(high << 1) {
            for tail in 0..low {
                let mut input = block + low + tail;
                while input < block + high {
                    if self.bits[input / 64] >> (input % 64) & 1 == 1 {
                        // The exchanged input holds a 0 at the lower position and a
                        // 1 at the higher one, so it is never itself a state this
                        // loop visits, and the two writes cannot meet.
                        self.bits[(input - low + high) / 64] |=
                            1_u64 << ((input - low + high) % 64);
                        self.bits[input / 64] &= !(1_u64 << (input % 64));
                    }
                    input += low << 1;
                }
            }
        }
    }

    /// `never_swapping` returns, for every position outside `taken`, the higher positions
    /// outside `taken` that hold no less in any input of the set. The pair of two such
    /// positions never swaps at the layer. A position of `taken` gets no partner.
    fn never_swapping(&self, taken: u64) -> Vec<u64> {
        let left = ((1_u64 << self.inputs) - 1) & !taken;
        let mut free: Vec<u64> = (0..self.inputs)
            .map(|lower| match left >> lower & 1 {
                0 => 0,
                _ => left & !((2_u64 << lower) - 1),
            })
            .collect();
        for (word, &held) in self.bits.iter().enumerate() {
            for (lower, partners) in free.iter_mut().enumerate() {
                // An input with a 1 at the lower position and a 0 at the higher one swaps
                // the pair.
                let high_at_lower = held & ones(lower, word);
                for higher in bits_of(*partners) {
                    if high_at_lower & !ones(higher, word) != 0 {
                        *partners &= !(1_u64 << higher);
                    }
                }
            }
            if free.iter().all(|&partners| partners == 0) {
                break;
            }
        }
        free
    }
}

/// `ones` returns which of the 64 inputs of word `word` of [`ZeroOne::bits`] hold a 1 at
/// `position`. The six lowest positions repeat inside every word, and every higher position
/// has one value in a whole word.
fn ones(position: usize, word: usize) -> u64 {
    const INSIDE: [u64; 6] = [
        0xAAAA_AAAA_AAAA_AAAA,
        0xCCCC_CCCC_CCCC_CCCC,
        0xF0F0_F0F0_F0F0_F0F0,
        0xFF00_FF00_FF00_FF00,
        0xFFFF_0000_FFFF_0000,
        0xFFFF_FFFF_0000_0000,
    ];
    match INSIDE.get(position) {
        Some(&pattern) => pattern,
        None if word >> (position - INSIDE.len()) & 1 == 1 => u64::MAX,
        None => 0,
    }
}

/// `shared_pairs` returns the compares that give a layer every lower end of
/// `shared` besides the `own` ones it already has, or `None` when no such compares
/// exist. `free` are the partners that never swap in this layer, and `taken` the
/// positions it already pairs.
fn shared_pairs(free: &[u64], taken: u64, own: u64, shared: u64) -> Option<Vec<Pair>> {
    // A position the layer already pairs cannot take a second pair, either as a
    // lower end or as the partner of one.
    if shared & !own & taken != 0 {
        return None;
    }
    let missing: Vec<usize> = bits_of(shared & !own).collect();
    // The partner of a new lower end is a position the layer leaves alone, and it
    // is not a lower end of the shared mask itself.
    let available = !(taken | shared);
    let mut matching = Matching::new(free, available);
    for &lower in &missing {
        matching.take(lower)?;
    }
    matching.pairs(&missing)
}

/// The matching of the lower ends a layer still has to take onto the higher
/// positions it leaves alone.
struct Matching {
    /// The higher positions each lower end may take, as bits, among the free ones.
    allowed: Vec<u64>,
    /// The lower end that holds each higher position, or `None`.
    holder: Vec<Option<usize>>,
    /// The higher positions one search has already visited.
    seen: Vec<bool>,
}

impl Matching {
    /// `new` returns an empty matching over the free higher positions of `free`.
    fn new(free: &[u64], available: u64) -> Self {
        Matching {
            allowed: free.iter().map(|partners| *partners & available).collect(),
            holder: vec![None; free.len()],
            seen: vec![false; free.len()],
        }
    }

    /// `take` matches `lower` with a free higher position, moving an already
    /// matched lower end out of the way where it has to. It is `None` when no
    /// matching of every lower end it holds exists.
    fn take(&mut self, lower: usize) -> Option<()> {
        self.seen.fill(false);
        if self.matches(lower) { Some(()) } else { None }
    }

    /// `matches` gives `lower` one of its positions, taking it from whoever holds
    /// it, and reports whether it found one.
    fn matches(&mut self, lower: usize) -> bool {
        for higher in bits_of(self.allowed[lower]) {
            if self.seen[higher] {
                continue;
            }
            self.seen[higher] = true;
            if self.holder[higher].is_none_or(|held| self.matches(held)) {
                self.holder[higher] = Some(lower);
                return true;
            }
        }
        false
    }

    /// `pairs` returns the compare of each of `missing` with its partner, or `None`
    /// when the matching left one of them without a partner.
    fn pairs(&self, missing: &[usize]) -> Option<Vec<Pair>> {
        let mut held_by: Vec<Option<usize>> = vec![None; self.holder.len()];
        for (higher, holder) in self.holder.iter().enumerate() {
            if let Some(lower) = holder {
                held_by[*lower] = Some(higher);
            }
        }
        missing
            .iter()
            .map(|&lower| {
                let higher = held_by[lower]?;
                Pair::new(
                    u16::try_from(lower).expect("a position fits in 16 bits"),
                    u16::try_from(higher).expect("a position fits in 16 bits"),
                )
                .ok()
            })
            .collect()
    }
}

/// `fewest_groups` splits the layers into the fewest groups whose layers can share
/// one mask, each group lowest layer first. `own` are the lower ends of each layer,
/// `taken` the positions each layer pairs, and `free` the partners that never swap.
fn fewest_groups(own: &[u64], taken: &[u64], free: &[Vec<u64>]) -> Vec<Vec<usize>> {
    let layers = own.len();
    if layers == 0 {
        return Vec::new();
    }
    let sets = 1_usize << layers;
    // Whether one set of layers shares a mask, and which.
    let mut shared = vec![Share::Unknown; sets];
    // The fewest groups a set of layers splits into, and the group the search took
    // first. Taking bits away lowers the number, so every part of a set is known
    // before the set that holds it.
    let mut groups = vec![usize::MAX; sets];
    let mut first = vec![0_usize; sets];
    groups[0] = 0;
    for set in 1..sets {
        let lowest = set.isolate_lowest_one();
        let rest = set ^ lowest;
        let mut sub = rest;
        loop {
            let group = sub | lowest;
            if reaches(group, own, taken, free, &mut shared)
                && groups[set ^ group].saturating_add(1) < groups[set]
            {
                groups[set] = groups[set ^ group] + 1;
                first[set] = group;
            }
            if sub == 0 {
                break;
            }
            sub = sub.wrapping_sub(rest) & rest;
        }
    }
    let mut plan = Vec::new();
    let mut left = sets - 1;
    while left != 0 {
        let group = first[left];
        plan.push(bits_of(group as u64).collect());
        left ^= group;
    }
    plan
}

/// `reaches` reports whether the layers of `set` can share one mask, and records
/// the answer in `shared`. A set shares the union of its own lower ends exactly
/// when each of its layers reaches that union, because a layer that reaches a
/// wider mask reaches the narrower one too: the compares for the extra lower ends
/// of the wider mask are a superset of those the narrower mask asks for.
fn reaches(
    set: usize,
    own: &[u64],
    taken: &[u64],
    free: &[Vec<u64>],
    shared: &mut [Share],
) -> bool {
    match shared[set] {
        Share::Yes => true,
        Share::No => false,
        Share::Unknown => {
            let layers: Vec<usize> = bits_of(set as u64).collect();
            let union = shared_mask(&layers, own);
            let reached = |&layer: &usize| {
                shared_pairs(&free[layer], taken[layer], own[layer], union).is_some()
            };
            if !layers.iter().all(reached) {
                shared[set] = Share::No;
                return false;
            }
            shared[set] = Share::Yes;
            true
        }
    }
}

/// Whether the layers of one set of layers can share one select mask.
#[derive(Clone, Copy)]
enum Share {
    /// The search has not tried that set of layers.
    Unknown,
    /// The layers of the set reach no one mask.
    No,
    /// The layers of the set share the mask that is the union of their own lower
    /// ends.
    Yes,
}

/// `bits_of` returns the positions whose bit is set in `set`, lowest first.
fn bits_of(set: u64) -> impl Iterator<Item = usize> {
    let mut rest = set;
    std::iter::from_fn(move || {
        let bit = (rest != 0).then(|| rest.trailing_zeros() as usize)?;
        rest &= rest - 1;
        Some(bit)
    })
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_INPUTS, bits_of, free_partners, lower_ends, mask_count, share_masks, taken_ends,
    };
    use crate::repository_root;
    use sortnet_network::check::MAX_PROOF_INPUTS;
    use sortnet_network::data;
    use sortnet_network::{Network, Pair, Rng};

    fn network(name: &str) -> Network {
        let path = repository_root().join("data").join(name);
        data::read(&path)
            .unwrap_or_else(|e| panic!("{e}"))
            .network
            .network()
            .clone()
    }

    /// The network of six values that the project found shares two masks, and no
    /// layer of it is left out of one of them.
    #[test]
    fn the_masks_network_of_six_inputs_has_two_different_masks() {
        assert_eq!(mask_count(&network("sort-006-masks.txt")), 2);
        assert_eq!(mask_count(&network("sort-006.txt")), 4);
    }

    /// A pair of a layer is free exactly when no input of 0s and 1s that reaches the layer
    /// swaps the pair, for every layer and every two positions the layer leaves alone.
    #[test]
    fn a_free_pair_swaps_no_input_that_reaches_the_layer() {
        let mut found = 0;
        for name in ["sort-006.txt", "sort-008.txt", "sort-010.txt"] {
            let plain = network(name);
            let inputs = plain.inputs();
            let layers: Vec<Vec<Pair>> = plain
                .layers()
                .iter()
                .map(|layer| layer.pairs().to_vec())
                .collect();
            let free = free_partners(inputs, &layers);
            let mut reaching: Vec<u64> = (0..1_u64 << inputs).collect();
            for (depth, layer) in layers.iter().enumerate() {
                let taken = taken_ends(layer);
                for lower in 0..inputs {
                    for higher in lower + 1..inputs {
                        let left = (taken >> lower | taken >> higher) & 1 == 0;
                        let swaps = |input: &u64| input >> lower & 1 > input >> higher & 1;
                        let expected = left && !reaching.iter().any(swaps);
                        assert_eq!(
                            free[depth][usize::from(lower)] >> higher & 1 == 1,
                            expected,
                            "{name}: layer {depth}, positions {lower} and {higher}"
                        );
                        found += usize::from(expected);
                    }
                }
                for pair in layer {
                    for input in &mut reaching {
                        if *input >> pair.lo() & 1 > *input >> pair.hi() & 1 {
                            *input ^= 1 << pair.lo() | 1 << pair.hi();
                        }
                    }
                }
            }
        }
        assert!(found > 0, "the networks leave no free pair");
    }

    /// The search keeps what the network computes. A free compare never swaps, so
    /// the network with the shared masks answers every input as the network of
    /// `data/` does.
    #[test]
    fn sharing_the_masks_keeps_the_answer_of_every_input() {
        let mut rng = Rng::new(20_261_123);
        for name in [
            "sort-006.txt",
            "sort-008.txt",
            "sort-010.txt",
            "sort-012.txt",
        ] {
            let plain = network(name);
            let shared = share_masks(&plain).unwrap_or_else(|e| panic!("{name}: {e}"));
            let found = shared.network.network();
            assert_eq!(found.inputs(), plain.inputs(), "{name}");
            assert_eq!(found.layers().len(), plain.layers().len(), "{name}");
            assert!(
                shared.masks_after <= shared.masks_before,
                "{name}: {} masks before the search, {} after",
                shared.masks_before,
                shared.masks_after
            );
            for _ in 0..2_000 {
                let input: Vec<u8> = (0..plain.inputs()).map(|_| rng.next_u64() as u8).collect();
                let (mut before, mut after) = (input.clone(), input);
                plain.apply(&mut before);
                found.apply(&mut after);
                assert_eq!(before, after, "{name} answers an input another way");
            }
        }
    }

    /// The same search on the widest sizes a sort of one register reaches, so that
    /// a change that only shows at 16 or at 20 positions is still a failing test.
    /// Each run follows `2` to the power of the input count of inputs of 0s and 1s,
    /// which is why the test stops below [`MAX_INPUTS`].
    #[test]
    fn the_search_runs_on_every_width_it_takes() {
        for name in ["sort-016.txt", "sort-017.txt", "sort-020.txt"] {
            let plain = network(name);
            let shared = share_masks(&plain).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                shared.network.network().layers().len(),
                plain.layers().len(),
                "{name} changed its depth"
            );
        }
    }

    /// Every layer of the network the search writes holds the same pairs it had,
    /// and the compares the search added are compares of two positions the layer
    /// left alone.
    #[test]
    fn the_search_adds_no_pair_that_the_layer_already_pairs() {
        let plain = network("sort-008.txt");
        let shared = share_masks(&plain).expect("the search runs on eight inputs");
        let found = shared.network.network();
        for (depth, layer) in found.layers().iter().enumerate() {
            let pairs = layer.pairs();
            let (mut lo, mut hi) = (Vec::new(), Vec::new());
            for pair in pairs {
                lo.push(pair.lo());
                hi.push(pair.hi());
            }
            let mut seen = vec![false; usize::from(found.inputs())];
            for position in lo.iter().chain(hi.iter()) {
                assert!(
                    !seen[usize::from(*position)],
                    "layer {depth} pairs position {position} twice"
                );
                seen[usize::from(*position)] = true;
            }
            for pair in plain.layers()[depth].pairs() {
                assert!(
                    pairs.contains(pair),
                    "layer {depth} lost the compare {pair:?}"
                );
            }
        }
    }

    /// A mask names the lower ends of a layer, and a position the layer pairs
    /// holds either end of a pair. Both are bits of a word, and the search reads a
    /// set of layers the same way.
    #[test]
    fn a_mask_names_the_lower_ends_of_a_layer() {
        let pairs = [Pair::new(0, 3).unwrap(), Pair::new(1, 2).unwrap()];
        assert_eq!(lower_ends(&pairs), 0b0011);
        assert_eq!(taken_ends(&pairs), 0b1111);
        assert!(bits_of(0b1010).eq([1, 3]));
        assert_eq!(bits_of(0).count(), 0);
    }

    /// The search proves the network it writes with every input of 0s and 1s, so it
    /// takes no width it cannot prove: the widest network it follows is inside what
    /// the network library proves, and a wider network is an error, not an answer.
    #[test]
    fn the_search_takes_no_width_it_cannot_prove() {
        let widest = network("sort-026.txt");
        assert_eq!(widest.inputs(), MAX_INPUTS);
        assert!(u64::from(widest.inputs()) <= u64::from(MAX_PROOF_INPUTS));
        let error = match share_masks(&network("sort-028.txt")) {
            Ok(found) => panic!(
                "the search follows {} inputs, not {}",
                MAX_INPUTS,
                usize::from(found.network.network().inputs())
            ),
            Err(error) => error,
        };
        assert!(error.contains("too wide"), "{error}");
    }
}
