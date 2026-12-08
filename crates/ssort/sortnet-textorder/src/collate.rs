//! The collation that takes the place of the byte order of a line in a UTF-8 locale,
//! and the two ways the bytes of a whole line break a tie between equal keys.
//!
//! The collator, its options and the sort key mirror `init_locale_collation`,
//! `try_init_collator` and `compute_sort_key_utf8` of
//! `uucore/src/lib/features/i18n/collator.rs`, and the two whole-line ties mirror the
//! compares of `compare_by` in `uu_sort/src/sort.rs`, all of uutils commit 28b6856d,
//! MIT licence.

use std::convert::Infallible;
use std::sync::Arc;

use icu_collator::options::{AlternateHandling, CollatorOptions, Strength};
use icu_collator::{CollationKeySink, CollatorBorrowed};
use icu_locale::Locale as LocaleTag;

/// The two bytes that end a collation sort key inside a key. Inside the part a zero
/// byte always has `FF` behind it, so nothing else reads as this end.
const END_OF_SORT_KEY: [u8; 2] = [0x00, 0x00];

/// The count of bytes a turn of the whole line takes at a time.
const WORD: usize = 8;

/// One in every byte of a word, so that a run of bytes that holds no zero byte lends
/// nothing to any byte it is taken from.
const ZERO_BORROW: u64 = 0x0101_0101_0101_0101;

/// The bit behind every byte of a word, which is the bit a borrow leaves standing
/// behind the byte that took it.
const SIGNED_BITS: u64 = 0x8080_8080_8080_8080;

/// `holds_a_zero_byte` tells whether the machine word `bytes` holds a zero byte, in
/// one test: only a byte that was zero leaves its `SIGNED_BITS` bit standing behind it
/// once every byte gave up one, and a byte that was not zero had that bit to give.
const fn holds_a_zero_byte(bytes: u64) -> bool {
    bytes.wrapping_sub(ZERO_BORROW) & !bytes & SIGNED_BITS != 0
}

/// The collation of one locale name.
#[derive(Clone, Debug)]
pub struct Collator {
    /// The name of the locale. One build of the collation data gives one name one
    /// order, so two collators of one name order lines the same way.
    name: String,
    /// The collator that writes the sort keys. The `Arc` lets a `Collator` be cloned
    /// and shared by the threads that build the keys.
    collator: Arc<CollatorBorrowed<'static>>,
}

impl Collator {
    /// `of` returns the collation of the locale `tag`, or None when its data is
    /// missing.
    pub(crate) fn of(tag: &LocaleTag) -> Option<Collator> {
        // Shifted alternate handling and quaternary strength are what the `sort` of
        // uutils asks the collator for, and the same pair must stand here for the two
        // programs to give one locale one order.
        let mut options = CollatorOptions::default();
        options.alternate_handling = Some(AlternateHandling::Shifted);
        options.strength = Some(Strength::Quaternary);
        let collator = CollatorBorrowed::try_new(tag.clone().into(), options).ok()?;
        Some(Collator {
            name: tag.to_string(),
            collator: Arc::new(collator),
        })
    }

    /// `append_sort_key` writes the collation sort key of `text` behind `key`. The
    /// bytes of two keys compare in the collation order of the two lines they came
    /// from, and no key starts another key.
    pub(crate) fn append_sort_key(&self, text: &[u8], key: &mut Vec<u8>) {
        self.collator
            .write_sort_key_utf8_to(text, &mut DoubleZero(key))
            .expect("a key that grows cannot fail to write");
        key.extend_from_slice(&END_OF_SORT_KEY);
    }

    /// `compare` returns how the collator orders two texts. The `sort` of uutils takes
    /// this path for a line that carries `-b`, so the tests use it to check that the
    /// sort key the other path writes gives the same order.
    #[cfg(test)]
    pub(crate) fn compare(&self, left: &[u8], right: &[u8]) -> std::cmp::Ordering {
        self.collator.compare_utf8(left, right)
    }
}

impl PartialEq for Collator {
    /// Two collators are equal when they name the same locale, because the order they
    /// give comes from that name alone.
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl Eq for Collator {}

/// `DoubleZero` is the sink of a collation sort key: it writes every byte behind the
/// bytes before it and adds a second zero byte behind each zero byte, so that a zero
/// byte of the key can never be read as the end of the key.
struct DoubleZero<'a>(&'a mut Vec<u8>);

impl CollationKeySink for DoubleZero<'_> {
    type Error = Infallible;
    type State = ();
    type Output = ();

    fn write(&mut self, _: &mut (), bytes: &[u8]) -> Result<(), Infallible> {
        for &byte in bytes {
            self.0.push(byte);
            if byte == 0 {
                self.0.push(0xFF);
            }
        }
        Ok(())
    }

    fn finish(&mut self, _: ()) -> Result<(), Infallible> {
        Ok(())
    }
}

/// How the bytes of a whole line order the lines whose keys are equal.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum WholeLine {
    /// The order of the line itself: a line that is a prefix of another comes first.
    #[default]
    Ascending,
    /// The order opposite to that of the line, which is what the `sort` of uutils puts
    /// behind a collation sort key.
    Descending,
}

/// `append_whole_line` writes the bytes of `line` behind `key`, in the form whose byte
/// order is the order `order` gives the lines that share the part before it.
pub fn append_whole_line(line: &[u8], order: WholeLine, key: &mut Vec<u8>) {
    match order {
        // The bytes of the line compare as the line itself does, and a shorter line
        // ends first, which is the order of a prefix.
        WholeLine::Ascending => key.extend_from_slice(line),
        // Every byte turns into the byte that counts before it. The last byte of a
        // line turns into `FF 00`, and the end of a line into `FF FF`, which counts
        // behind every byte, so a longer line comes first.
        WholeLine::Descending => {
            // The bytes of the line turn over eight at a time behind the bytes before
            // them, which is one load, one test and one store per eight bytes. A zero
            // byte takes a second byte behind it, which no word at a time can give, so
            // such a line is written over again one byte at a time. The room for the
            // whole tail is taken first, so that no turn of the loop asks for more.
            let start = key.len();
            key.reserve(line.len() + 2);
            let mut place = 0;
            let mut escapes = false;
            while place + WORD <= line.len() {
                let bytes = u64::from_le_bytes(line[place..place + WORD].try_into().unwrap());
                if holds_a_zero_byte(bytes) {
                    escapes = true;
                    break;
                }
                key.extend_from_slice(&(!bytes).to_le_bytes());
                place += WORD;
            }
            while place < line.len() {
                let byte = line[place];
                if byte == 0 {
                    escapes = true;
                    break;
                }
                key.push(!byte);
                place += 1;
            }
            if escapes {
                key.truncate(start);
                for &byte in line {
                    key.push(!byte);
                    if byte == 0 {
                        key.push(0x00);
                    }
                }
            }
            key.extend_from_slice(&[0xFF, 0xFF]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Collator, WholeLine, append_whole_line};
    use crate::{Compare, Locale, Options, append_key};
    use icu_locale::Locale as LocaleTag;
    use sortnet_testkit::Rng;

    /// The count of lines whose keys the check builds with each of the two ways.
    const DRAWN_LINES: usize = 100_000;

    /// The locale name the collation of the checked keys comes from.
    const TEST_LOCALE: &str = "en-US";

    /// `whole_line_byte_by_byte` writes the tail of a key one byte at a time. It is the
    /// plain statement of the key that the word at a time path of `append_whole_line`
    /// must reproduce.
    fn whole_line_byte_by_byte(line: &[u8], order: WholeLine, key: &mut Vec<u8>) {
        match order {
            WholeLine::Ascending => key.extend_from_slice(line),
            WholeLine::Descending => {
                for &byte in line {
                    key.push(!byte);
                    if byte == 0 {
                        key.push(0x00);
                    }
                }
                key.extend_from_slice(&[0xFF, 0xFF]);
            }
        }
    }

    /// `options` returns the options of a run of the collation `reverse` turns around.
    fn options(reverse: bool) -> Options {
        let tag = LocaleTag::try_from_str(TEST_LOCALE).expect("a tag the data holds");
        Options {
            compare: Compare::Bytes,
            locale: Locale {
                collation: Collator::of(&tag),
                ..Locale::default()
            },
            reverse,
            ..Options::default()
        }
    }

    /// `drawn_lines` returns `count` lines of the bytes a whole-line tail must survive,
    /// among them lines with a zero byte, lines of the text a locale sorts, and lines
    /// that end after no byte of their own.
    fn drawn_lines(rng: &mut Rng, count: usize) -> Vec<Vec<u8>> {
        const ALPHABETS: [&[u8]; 5] = [
            b"ab \t",
            b"abcdefghijklmnopqrstuvwxyz0123456789 ",
            b"\x00a\x00\xff",
            b"caf\xc3\xa9Caf\xcc\x81\x00\xe9",
            b"01,-.KkM\t\x00\x7f",
        ];
        (0..count)
            .map(|_| {
                let alphabet = ALPHABETS[(rng.next_u64() % ALPHABETS.len() as u64) as usize];
                let length = rng.next_u64() % 64;
                (0..length)
                    .map(|_| alphabet[(rng.next_u64() % alphabet.len() as u64) as usize])
                    .collect()
            })
            .collect()
    }

    #[test]
    fn the_whole_line_tail_of_a_key_holds_the_same_bytes_whether_a_line_carries_a_zero_byte_or_not()
    {
        let mut rng = Rng::new(0x0005_EED5);
        let lines = drawn_lines(&mut rng, DRAWN_LINES);
        let mut drawn_with_a_zero = 0;
        for line in &lines {
            drawn_with_a_zero += usize::from(line.contains(&0));
        }
        assert!(
            drawn_with_a_zero * 2 > lines.len(),
            "the draw puts a zero byte in too few lines to check the two ways"
        );
        for reverse in [false, true] {
            let options = options(reverse);
            assert!(
                options.needs_key(),
                "the collation of {TEST_LOCALE} is missing"
            );
            for line in &lines {
                for order in [WholeLine::Ascending, WholeLine::Descending] {
                    let mut together = Vec::new();
                    let mut apart = Vec::new();
                    append_key(&options, line, &mut together);
                    append_whole_line(line, order, &mut together);
                    append_key(&options, line, &mut apart);
                    whole_line_byte_by_byte(line, order, &mut apart);
                    assert_eq!(
                        together, apart,
                        "the tail of {line:?} in the {order:?} order of a key that \
                         {reverse} turns around differs between the two ways"
                    );
                }
            }
        }
    }
}
