//! The proof of every CPU listing of the catalog: the compares of the listing are a network that
//! sorts, merges or selects, and the listing stays inside the arrays of the caller.
//!
//! The proof reads the listings of `generated/asm/` alone, so the proof covers `llc` and the
//! changes that [`crate::listing`] makes to the text. The crate `sortnet-prove` holds the method.
//! The module states what the caller of each function hands over: the arrays and the arguments of
//! every form, as the bindings pass both.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use sortnet_prove::{
    Access, Argument, Array, Call, Fault, Format, Keys, Place, Processor, Promise, Proofs, Ranking,
    Role,
};

use crate::catalog::{ARRAY_BYTES, Element, Form, Function, ListingId, ListingKind, Order};
use crate::fixtures;

/// The arrays of one call of a multi form. The second array shows that the listing moves on by the
/// stride and that the first array changes nothing in the second.
const SETS: u16 = 2;

/// The values between two arrays of a multi form, which the listing may not touch.
const GAP: u16 = 3;

/// `ranking` returns how the listings order the values of `element` (design decision D3).
fn ranking(element: Element) -> Ranking {
    match element {
        Element::F16 => Ranking::Number(Format::Half),
        Element::BF16 => Ranking::Number(Format::Brain),
        Element::N64 => Ranking::Number(Format::Double),
        Element::F32 | Element::F64 => Ranking::Total,
        Element::U8 | Element::U16 | Element::U32 | Element::U64 => Ranking::Unsigned,
        Element::I8 | Element::I16 | Element::I32 | Element::I64 => Ranking::Signed,
    }
}

/// `other` returns the opposite order.
fn other(order: Order) -> Order {
    match order {
        Order::Ascending => Order::Descending,
        Order::Descending => Order::Ascending,
    }
}

/// `array` returns the array of the values `places` of `element`. The array ends at the last
/// value.
fn array(name: &str, element: Element, access: Access, places: Vec<Option<Place>>) -> Array {
    Array {
        name: name.to_string(),
        width: usize::from(element.bits() / 8),
        access,
        aligned: false,
        places,
        room: 0,
        padding: Vec::new(),
        filler: None,
    }
}

/// `aligned` returns `array` as an `Aligned` object: the array starts at a multiple of 64 bytes,
/// and unused bytes fill the last block.
fn aligned(array: Array) -> Array {
    let bytes = array.places.len() * array.width;
    Array {
        aligned: true,
        room: bytes.next_multiple_of(ARRAY_BYTES) - bytes,
        ..array
    }
}

/// `places` returns the places `from..to` of the array `set`.
fn places(role: Role, set: u16, from: u16, to: u16) -> Vec<Option<Place>> {
    (from..to).map(|at| Some(Place { role, set, at })).collect()
}

/// `strided` returns the places of [`SETS`] arrays of `count` values with a gap behind each array.
fn strided(role: Role, count: u16) -> Vec<Option<Place>> {
    let array = |set| [places(role, set, 0, count), vec![None; GAP.into()]].concat();
    (0..SETS).flat_map(array).collect()
}

/// What the proof of a listing needs beside the text.
struct Claim {
    promise: Promise,
    keys: Keys,
    sets: u16,
    /// The calls. The first call hands over every value of the array.
    calls: Vec<Call>,
}

/// `claim` returns what the listing `listing` of `function` promises, and the calls that show the
/// promise.
fn claim(function: &Function, listing: &ListingId) -> Claim {
    use Access::{InPlace, Reads, Writes};
    use Argument::Number;
    use Role::{Carried, Key};
    let element = listing.element();
    let count = listing.kind.length();
    let carried = listing.kind.carried();
    let kept = listing.kind.k();
    let order = listing.order;
    let keys = Keys {
        count,
        width: usize::from(element.bits() / 8),
        ranking: ranking(element),
        descending: order == Order::Descending,
    };
    let promise = match listing.kind {
        ListingKind::Merge { part, .. } => Promise::Merges { left: part },
        ListingKind::TopK { .. } | ListingKind::TopKKeyValue { .. } => Promise::Selects,
        ListingKind::Sort { .. }
        | ListingKind::Experiment { .. }
        | ListingKind::KeyValue { .. }
        | ListingKind::StableKeyValue { .. } => Promise::Sorts,
        ListingKind::GpuSort { .. } => unreachable!("a GPU kernel has no CPU listing"),
    };
    // The keys first, then the values beside the keys, as every signature orders the arrays.
    let roles: Vec<(Role, Element)> = [(Key, element)]
        .into_iter()
        .chain(carried.map(|carried| (Carried, carried)))
        .collect();
    let access = if kept.is_some() { Reads } else { InPlace };
    let whole = |make: &dyn Fn(Role, Element) -> Array| -> Vec<Array> {
        roles.iter().map(|&(role, of)| make(role, of)).collect()
    };
    let answers = |set_count: u16| -> Vec<Array> {
        let Some(kept) = kept else { return Vec::new() };
        whole(&|role, of| {
            let places = if set_count == 1 {
                places(role, 0, 0, kept)
            } else {
                strided(role, kept)
            };
            array("answer", of, Writes, places)
        })
    };
    let in_order = |arrays: &[Array], numbers: &[u64]| -> Vec<Argument> {
        let arrays = (0..arrays.len()).map(Argument::Array);
        arrays.chain(numbers.iter().copied().map(Number)).collect()
    };
    let calls = match (listing.form, promise) {
        (Form::Aligned, Promise::Merges { left }) => {
            let part = |from, to| array("sorted part", element, Reads, places(Key, 0, from, to));
            let answer = array("answer", element, Writes, places(Key, 0, 0, count));
            let arrays = [part(0, left), part(left, count), answer].map(aligned);
            vec![Call {
                arguments: in_order(&arrays, &[]),
                arrays: arrays.into(),
            }]
        }
        (Form::Aligned, _) => {
            let mut arrays =
                whole(&|role, of| aligned(array("values", of, access, places(role, 0, 0, count))));
            arrays.extend(answers(1));
            vec![Call {
                arguments: in_order(&arrays, &[]),
                arrays,
            }]
        }
        (Form::Parts, _) => {
            let (front, _) = function.front().expect("the form has a front");
            let arrays: Vec<Array> = roles
                .iter()
                .flat_map(|&(role, of)| {
                    [(0, front), (front, count)].map(|(from, to)| {
                        array("part of the values", of, access, places(role, 0, from, to))
                    })
                })
                .collect();
            vec![Call {
                arguments: in_order(&arrays, &[]),
                arrays,
            }]
        }
        (Form::Multi, _) => {
            let mut arrays = whole(&|role, of| array("values", of, access, strided(role, count)));
            let stride = u64::from(count + GAP);
            let inputs = arrays.len();
            let mut arguments = in_order(&arrays, &[SETS.into(), stride]);
            if carried.is_some() {
                arguments.push(Number(stride));
            }
            if let Some(kept) = kept {
                arrays.extend(answers(SETS));
                arguments.push(Argument::Array(inputs));
                arguments.push(Number(u64::from(kept + GAP)));
            }
            vec![Call { arrays, arguments }]
        }
        (Form::Pointer, _) => {
            // A shorter slice would leave the padding in the answer.
            let shortest = kept.unwrap_or(function.above().map_or(0, |above| above + 1));
            // The padding of a selection never reaches the answer, and the padding of a sort stays
            // behind the values.
            let padding = if kept.is_some() { other(order) } else { order };
            let filler = element.last_bits(padding) as u64 & (u64::MAX >> (64 - element.bits()));
            let of_length = |length: u16| {
                let mut arrays = whole(&|role, of| Array {
                    padding: places(role, 0, length, count)
                        .into_iter()
                        .flatten()
                        .collect(),
                    filler: (role == Key).then_some(filler),
                    ..array("values", of, access, places(role, 0, 0, length))
                });
                let mut arguments = in_order(&arrays, &[length.into()]);
                if kept.is_some() {
                    arguments.push(Argument::Array(arrays.len()));
                    arrays.extend(answers(1));
                }
                Call { arrays, arguments }
            };
            (shortest..=count).rev().map(of_length).collect()
        }
    };
    Claim {
        promise,
        keys,
        sets: if listing.form == Form::Multi { SETS } else { 1 },
        calls,
    }
}

/// `path_of` returns the file of `listing`.
fn path_of(listing: &ListingId) -> PathBuf {
    let folder = fixtures::root().join("generated/asm");
    let folder = folder.join(listing.feature_set.name);
    folder.join(listing.stem() + ".s")
}

/// `text_of` returns the text of `listing`.
fn text_of(listing: &ListingId) -> String {
    let path = path_of(listing);
    let text = std::fs::read_to_string(&path);
    text.unwrap_or_else(|e| panic!("{}: {e}. Run `cargo xtask fetch`", path.display()))
}

/// `prove` proves `text`, the text of the listing `listing` of `function`.
fn prove(
    function: &Function,
    listing: &ListingId,
    text: &str,
    proofs: &Proofs,
) -> Result<(), Fault> {
    let Claim {
        promise,
        keys,
        sets,
        calls,
    } = claim(function, listing);
    let processor = match listing.feature_set.name {
        "neon" | "sve2" => Processor::Arm,
        _ => Processor::X86,
    };
    sortnet_prove::prove(text, processor, promise, keys, sets, &calls, proofs)
}

/// `every_listing` hands `each` every CPU listing of the catalog, on all processors.
fn every_listing(each: impl Fn(&Function, &ListingId) + Sync) {
    let functions = fixtures::cpu_families().into_iter().flatten();
    let mut listings: Vec<(&Function, ListingId)> = Vec::new();
    for function in functions {
        for feature_set in function.feature_sets() {
            for form in function.forms(feature_set) {
                let listing = function.listing(form, feature_set);
                // A listing of a larger size stands in where the folder holds no file.
                let listing = listing.filter(|listing| path_of(listing).is_file());
                listings.extend(listing.map(|listing| (function, listing)));
            }
        }
    }
    // The pointer forms and the long listings take the most time, so no thread starts one last.
    listings.sort_by_key(|(_, listing)| {
        std::cmp::Reverse((listing.form == Form::Pointer, listing.kind.length()))
    });
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some((function, listing)) =
                    listings.get(next.fetch_add(1, Ordering::Relaxed))
                {
                    each(function, listing);
                }
            });
        }
    });
}

/// Every listing of `generated/asm/` keeps the promise of the function, for every input.
#[test]
fn every_listing_is_proved() {
    let proofs = Proofs::default();
    let faults: Mutex<BTreeMap<String, Fault>> = Mutex::default();
    every_listing(|function, listing| {
        if let Err(fault) = prove(function, listing, &text_of(listing), &proofs) {
            let mut faults = faults.lock().expect("no proof panics");
            faults.insert(listing.stem(), fault);
        }
    });
    let faults = faults.into_inner().expect("no proof panics");
    let first = faults.first_key_value();
    assert!(
        faults.is_empty(),
        "{} listings have no proof, the first is {first:?}",
        faults.len()
    );
}

/// `found` returns the function and the listing with the name `stem`.
fn found(stem: &str) -> (&'static Function, ListingId) {
    let functions = fixtures::cpu_families().into_iter().flatten();
    let mut listings = functions.flat_map(|function| {
        crate::catalog::listing_map(std::slice::from_ref(function))
            .into_iter()
            .map(move |(name, listing)| (name, function, listing))
    });
    let (_, function, listing) = listings
        .find(|(name, ..)| name == stem)
        .unwrap_or_else(|| panic!("no function has the listing {stem}"));
    (function, listing)
}

/// A listing with one planted fault has no proof. Each row names a listing, a part of a line, and
/// the text in place of the first such part: one wrong bit of a select, two exchanged lanes, a
/// compare with the wrong sign, a value that never reaches the stack, a store beside the array, a
/// register that the caller loses, a lane of a constant, and a carried value that follows another
/// compare than the key does.
#[test]
fn a_planted_fault_has_no_proof() {
    let proofs = Proofs::default();
    for (stem, old, new) in [
        ("sort_i32_8_asc_avx2", "ymm2, ymm0, 170", "ymm2, ymm0, 171"),
        ("sort_i32_8_asc_avx2", "ymm0, 27 ", "ymm0, 30 "),
        ("sort_i32_8_asc_avx2", "vpminsd", "vpminud"),
        ("sort_i32_8_asc_avx2", "\t.long\t7 ", "\t.long\t6 "),
        (
            "sort_u64_64_asc_avx2",
            "ymmword ptr [rsp + 32], ymm",
            "ymmword ptr [rsp + 64], ymm",
        ),
        (
            "sort_u32_16_asc_multi_sse42",
            "xmmword ptr [rdi + rax], xmm",
            "xmmword ptr [rdi + rax + 4], xmm",
        ),
        ("sort_u64_64_asc_sse42", "\tadd\trsp, ", "\tadd\trsp, 8"),
        ("sort_u32_16_asc_ptr_avx512", "cmovl", "cmovge"),
        ("kv_u32_u32_16_asc_avx512", "vpcmpneqd", "vpcmpeqd"),
        ("sort_u32_16_asc_neon", "umin", "smin"),
        ("sort_u64_16_asc_sve2", "\tptrue\tp0.d, vl2\n", ""),
        (
            "sort_u64_16_asc_sve2",
            "\tumin\tz",
            "\tmov\tv0.16b, v0.16b\n\tumin\tz",
        ),
    ] {
        let stem = format!("sortnet_{stem}");
        let (function, listing) = found(&stem);
        let text = text_of(&listing);
        assert!(text.contains(old), "{stem} holds no {old:?}");
        let right = prove(function, &listing, &text, &proofs);
        assert_eq!(right, Ok(()), "{stem} without a fault");
        let wrong = prove(function, &listing, &text.replacen(old, new, 1), &proofs);
        assert!(wrong.is_err(), "{stem} with {new:?} in place of {old:?}");
    }
}

/// A listing that misses one instruction has no proof, whatever the instruction is. `vzeroupper`
/// only saves time, and a move between registers can serve a value that both registers hold.
#[test]
fn a_listing_without_one_instruction_has_no_proof() {
    let proofs = Proofs::default();
    for stem in [
        "sort_u32_8_asc_avx512",
        "sort_i64_8_desc_avx2",
        "sort_f32_8_asc_sse42",
        "sort_i16_16_asc_neon",
        "sort_f64_8_asc_sve2",
        "kv_u32_u32_16_asc_avx2",
        "merge_u32_8x8_asc_avx2",
    ] {
        let stem = format!("sortnet_{stem}");
        let (function, listing) = found(&stem);
        let text = text_of(&listing);
        let lines: Vec<&str> = text.lines().collect();
        let mut missed = 0;
        for (at, line) in lines.iter().enumerate() {
            let is_instruction = line.starts_with('\t') && !line.starts_with("\t.");
            if !is_instruction || line.contains("vzeroupper") {
                continue;
            }
            let without = [&lines[..at], &lines[at + 1..]].concat().join("\n");
            let proof = prove(function, &listing, &without, &proofs);
            assert!(proof.is_err(), "{stem} without line {}: {line}", at + 1);
            missed += 1;
        }
        assert!(missed > 10, "{stem} holds {missed} instructions");
    }
}
