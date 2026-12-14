//! The random order of a whole line, the order of `-R`.
//!
//! uutils orders the lines of `-R` by a hash of the line it reads, together with a 16-byte salt,
//! and asks the character filters of `-d`, `-f` and `-i` only to decide whether two lines are one
//! group: the compare of `random_shuffle` calls the filtered compare first, and hashes only what
//! that compare leaves apart. What a key has to hold is therefore one big-endian word of that
//! hash, so another salt gives another order and the eight bytes of the rank leave no key a
//! proper prefix of another. Where no filter stands, the rank of a line is the reference's own
//! hash of the line, and the key of eight bytes gives the whole order. Where a filter stands, the
//! reference hashes the bytes of the line untranslated and keeps only the equality that the
//! filtered comparison answers, so no key holds that order and [`compare_random`] answers the pair.
//!
//! The hash is `get_hash` of `sort.rs` of uutils commit 28b6856d (MIT licence): foldhash
//! 0.2.0 (`foldhash::fast::FoldHasher`) started from `SharedSeed::global_fixed`, which is
//! fixed at build time. A `--random-source` file therefore gives both programs the same salt
//! and the same order of the same lines.
//!
//! The salt of a run comes from the random device, or from the file of `--random-source`,
//! whose whole content [`salt_from_bytes`] folds into the 16 bytes. The order of the file is
//! repeatable because the same content gives the same salt.

use crate::trim_blanks;
use crate::{Options, SALT_LEN, filtered_byte};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

/// The bytes one read of a `--random-source` file asks for, which is `BUF_LEN` of the
/// reference. The bytes of a read reach the salt one read at a time, so the salt is folded
/// from pieces of this size.
const READ: usize = 8 * 1024;

/// The six words that foldhash folds bytes with, which are `FIXED_GLOBAL_SEED` of `seed.rs`:
/// `ARBITRARY6` to `ARBITRARY11` of `lib.rs`.
const SEEDS: [u64; 6] = [
    0xc0ac_29b7_c97c_50dd,
    0x3f84_d5b5_b547_0917,
    0x9216_d5d9_8979_fb1b,
    0xd131_0ba6_98df_b5ac,
    0x2ffd_72db_d01a_dfb7,
    0xb8e1_afed_6a26_7e96,
];

/// The number that starts each of the three hashings: the two of a salt and the one of a line.
const SOURCE_SEED: u64 = 1;
const TAG_SEED: u64 = 2;
const LINE_SEED: u64 = 0;

/// The bytes the reference writes before the first word of a salt, which keep this salt away
/// from the salt of any other hashing of a file.
const SOURCE_TAG: &[u8] = b"uutils-sort-random-source";

/// foldhash with a fixed seed, holding its state between one write and the next: the
/// accumulator, the sponge that the bytes not yet a whole word wait in, and how full that
/// sponge is.
struct FoldHasher {
    accumulator: u64,
    sponge: u128,
    sponge_len: u8,
}

impl FoldHasher {
    /// `new` starts a foldhash with the number `seed` that its caller's hashing stands for.
    fn new(seed: u64) -> Self {
        FoldHasher {
            accumulator: seed,
            sponge: 0,
            sponge_len: 0,
        }
    }

    /// `write_number` puts the bytes of a number into the sponge, or folds a sponge that is
    /// already full and starts a new one.
    fn write_number(&mut self, number: u128, bits: u8) {
        if usize::from(self.sponge_len) + usize::from(bits) > 128 {
            let (lo, hi) = (self.sponge as u64, (self.sponge >> 64) as u64);
            self.accumulator = folded_multiply(lo ^ self.accumulator, hi ^ SEEDS[0]);
            self.sponge = number;
            self.sponge_len = bits;
        } else {
            self.sponge |= number << self.sponge_len;
            self.sponge_len += bits;
        }
    }
}

impl Hasher for FoldHasher {
    fn write(&mut self, bytes: &[u8]) {
        self.accumulator = self.accumulator.rotate_right(bytes.len() as u32);
        self.accumulator = if bytes.len() <= 16 {
            hash_short(bytes, self.accumulator)
        } else {
            hash_long(bytes, self.accumulator)
        };
    }

    fn write_u8(&mut self, number: u8) {
        self.write_number(u128::from(number), 8);
    }

    fn write_u16(&mut self, number: u16) {
        self.write_number(u128::from(number), 16);
    }

    fn write_u32(&mut self, number: u32) {
        self.write_number(u128::from(number), 32);
    }

    fn write_u64(&mut self, number: u64) {
        self.write_number(u128::from(number), 64);
    }

    fn write_usize(&mut self, number: usize) {
        self.write_number(u128::from(number as u64), 64);
    }

    fn finish(&self) -> u64 {
        if self.sponge_len > 0 {
            let (lo, hi) = (self.sponge as u64, (self.sponge >> 64) as u64);
            folded_multiply(lo ^ self.accumulator, hi ^ SEEDS[0])
        } else {
            self.accumulator
        }
    }
}

/// `folded_multiply` returns the two halves of the product of two words folded into one.
fn folded_multiply(one: u64, two: u64) -> u64 {
    let product = (one as u128).wrapping_mul(two as u128);
    (product as u64) ^ ((product >> 64) as u64)
}

/// `word` returns the eight bytes of `bytes` that begin at `at`, as one word in the order of
/// the machine's bytes.
fn word(bytes: &[u8], at: usize) -> u64 {
    u64::from_ne_bytes(bytes[at..at + 8].try_into().expect("eight bytes asked for"))
}

/// `hash_short` folds up to 16 bytes, which are read twice over where they are long enough:
/// the first eight bytes and the last eight, or the first four and the last four, or the first
/// byte, the middle one and the last.
fn hash_short(bytes: &[u8], accumulator: u64) -> u64 {
    let len = bytes.len();
    let (mut one, mut two) = (accumulator, SEEDS[1]);
    if len >= 8 {
        one ^= word(bytes, 0);
        two ^= word(bytes, len - 8);
    } else if len >= 4 {
        one ^= u64::from(u32::from_ne_bytes(
            bytes[..4].try_into().expect("four bytes"),
        ));
        two ^= u64::from(u32::from_ne_bytes(
            bytes[len - 4..].try_into().expect("four bytes"),
        ));
    } else if len > 0 {
        one ^= u64::from(bytes[0]);
        two ^= (u64::from(bytes[len - 1]) << 8) | u64::from(bytes[len / 2]);
    }
    folded_multiply(one, two)
}

/// `hash_long` folds more than 16 bytes: six words at a time above 256 bytes, four words at a
/// time above 128, then the words at both ends of what is left, read from the front and from
/// the back towards the middle.
fn hash_long(bytes: &[u8], accumulator: u64) -> u64 {
    let mut one = accumulator;
    let mut two = accumulator.wrapping_add(SEEDS[1]);
    let mut rest = bytes;
    if rest.len() > 128 {
        let mut three = accumulator.wrapping_add(SEEDS[2]);
        let mut four = accumulator.wrapping_add(SEEDS[3]);
        if rest.len() > 256 {
            let mut five = accumulator.wrapping_add(SEEDS[4]);
            let mut six = accumulator.wrapping_add(SEEDS[5]);
            loop {
                one = folded_multiply(word(rest, 0) ^ one, word(rest, 48) ^ SEEDS[0]);
                two = folded_multiply(word(rest, 8) ^ two, word(rest, 56) ^ SEEDS[0]);
                three = folded_multiply(word(rest, 16) ^ three, word(rest, 64) ^ SEEDS[0]);
                four = folded_multiply(word(rest, 24) ^ four, word(rest, 72) ^ SEEDS[0]);
                five = folded_multiply(word(rest, 32) ^ five, word(rest, 80) ^ SEEDS[0]);
                six = folded_multiply(word(rest, 40) ^ six, word(rest, 88) ^ SEEDS[0]);
                rest = &rest[96..];
                if rest.len() <= 256 {
                    break;
                }
            }
            one ^= five;
            two ^= six;
        }
        loop {
            one = folded_multiply(word(rest, 0) ^ one, word(rest, 32) ^ SEEDS[0]);
            two = folded_multiply(word(rest, 8) ^ two, word(rest, 40) ^ SEEDS[0]);
            three = folded_multiply(word(rest, 16) ^ three, word(rest, 48) ^ SEEDS[0]);
            four = folded_multiply(word(rest, 24) ^ four, word(rest, 56) ^ SEEDS[0]);
            rest = &rest[64..];
            if rest.len() <= 128 {
                break;
            }
        }
        one ^= three;
        two ^= four;
    }
    let len = rest.len();
    one = folded_multiply(word(rest, 0) ^ one, word(rest, len - 16) ^ SEEDS[0]);
    two = folded_multiply(word(rest, 8) ^ two, word(rest, len - 8) ^ SEEDS[0]);
    if len >= 32 {
        one = folded_multiply(word(rest, 16) ^ one, word(rest, len - 32) ^ SEEDS[0]);
        two = folded_multiply(word(rest, 24) ^ two, word(rest, len - 24) ^ SEEDS[0]);
        if len >= 64 {
            one = folded_multiply(word(rest, 32) ^ one, word(rest, len - 48) ^ SEEDS[0]);
            two = folded_multiply(word(rest, 40) ^ two, word(rest, len - 40) ^ SEEDS[0]);
            if len >= 96 {
                one = folded_multiply(word(rest, 48) ^ one, word(rest, len - 64) ^ SEEDS[0]);
                two = folded_multiply(word(rest, 56) ^ two, word(rest, len - 56) ^ SEEDS[0]);
            }
        }
    }
    one ^ two
}

/// `salt_from_bytes` returns the salt of the content of a `--random-source` file: the foldhash
/// of `content` taken [`READ`] bytes at a time, and behind that word the foldhash of the name
/// of a source with that word in front of it.
pub fn salt_from_bytes(content: &[u8]) -> [u8; SALT_LEN] {
    let mut hasher = FoldHasher::new(SOURCE_SEED);
    for piece in content.chunks(READ) {
        hasher.write(piece);
    }
    let first = hasher.finish();
    let mut tagged = FoldHasher::new(TAG_SEED);
    tagged.write(SOURCE_TAG);
    tagged.write_u64(first);
    let second = tagged.finish();
    let mut salt = [0u8; SALT_LEN];
    salt[..8].copy_from_slice(&first.to_le_bytes());
    salt[8..].copy_from_slice(&second.to_le_bytes());
    salt
}

// The bytes of a line that the filters leave behind, held between the lines of a thread so
// that the rank of a filtered line costs no allocation of its own.
thread_local! {
    static FILTERED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// `append_random_key` appends the eight big-endian bytes of the rank of the group `line` is
/// in, which the filters of `options` and the salt of `options` pick. The bytes a key is built
/// from are the bytes the filters leave behind, so two lines of one group take one key and
/// stand together however the salt puts the groups.
pub(crate) fn append_random_key(options: &Options, line: &[u8], key: &mut Vec<u8>) {
    let selected = selection(options, line);
    let rank = if options.dictionary || options.ignore_case || options.ignore_nonprinting {
        group_rank(options, selected)
    } else {
        rank_of(selected, options.random_salt)
    };
    key.extend_from_slice(&rank.to_be_bytes());
}

/// `compare_random` returns the order the random branch of the reference gives a pair of lines.
/// The filters of `-d`, `-f` and `-i` answer whether the pair is one group, and only a pair the
/// filters leave apart is answered by the rank. The rank reads the bytes of a line as the line
/// stands in the file, so the order of two groups does not follow the bytes the filters keep.
///
/// The order has no key. Two lines of one group have to answer equal, while the rank that orders
/// the groups stands or falls on bytes that differ inside one group, so no byte string holds both
/// halves of the answer. The order is not transitive either: of three lines whose filtered bytes
/// make two groups, one pair answers equal, while the two lines of that pair answer apart once a
/// line of the other group stands between the two.
pub(crate) fn compare_random(options: &Options, one: &[u8], two: &[u8]) -> Ordering {
    let (one, two) = (selection(options, one), selection(options, two));
    if !one_group(options, one, two) {
        return rank_of(one, options.random_salt).cmp(&rank_of(two, options.random_salt));
    }
    Ordering::Equal
}

/// `selection` returns the bytes of `line` that the random order of `options` reads, which is
/// the line after the blanks that `-b` skips.
fn selection<'a>(options: &Options, line: &'a [u8]) -> &'a [u8] {
    if options.ignore_leading_blanks {
        trim_blanks(line)
    } else {
        line
    }
}

/// `rank_of` returns the hash that the reference draws the order of `selection` from: foldhash
/// over the bytes of the line as the line stands, with the 16 bytes of `salt` behind the bytes.
/// `random_shuffle` of the reference is handed the selection that `selection` returns, so a `-b`
/// run hashes the line after the blanks and nothing else is cut away.
fn rank_of(selection: &[u8], salt: [u8; SALT_LEN]) -> u64 {
    let mut hasher = FoldHasher::new(LINE_SEED);
    (selection, &salt[..]).hash(&mut hasher);
    hasher.finish()
}

/// `group_rank` returns the rank that a key of `-R` gives the group of `line`, which is the rank
/// of the bytes the filters leave behind. One group takes one key of eight bytes, which is what
/// lets the lines of one group share the answer of the sort.
fn group_rank(options: &Options, selected: &[u8]) -> u64 {
    FILTERED.with(|held| {
        let mut held = held.borrow_mut();
        held.clear();
        held.extend(
            selected
                .iter()
                .copied()
                .filter_map(|byte| filtered_byte(options, byte)),
        );
        rank_of(&held[..], options.random_salt)
    })
}

/// `one_group` tells whether the filters of `options` leave equal bytes behind for two lines,
/// which is the question that `custom_str_cmp` of the reference answers before the rank of a pair
/// is asked. Only the equality of that compare weighs there, so only the equality is found here.
fn one_group(options: &Options, one: &[u8], two: &[u8]) -> bool {
    if !(options.dictionary || options.ignore_case || options.ignore_nonprinting) {
        return one == two;
    }
    FILTERED.with(|held| {
        let mut held = held.borrow_mut();
        held.clear();
        held.extend(
            one.iter()
                .copied()
                .filter_map(|byte| filtered_byte(options, byte)),
        );
        let other = two
            .iter()
            .copied()
            .filter_map(|byte| filtered_byte(options, byte));
        held.iter().copied().eq(other)
    })
}
