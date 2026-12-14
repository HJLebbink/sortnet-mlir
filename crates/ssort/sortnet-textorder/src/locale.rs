//! The locale of a run: the collation that takes the place of the byte order of a
//! line, the two bytes a number is written with, and the month names `-M` reads.
//!
//! The reading of the environment mirrors `get_locale_from_env` of
//! `uucore/src/lib/features/i18n/mod.rs`, the two bytes of a number mirror
//! `detect_numeric_locale` of `uu_sort/src/sort.rs` and `get_decimal_separator` and
//! `get_grouping_separator` of `uucore/src/lib/features/i18n/decimal.rs`, all of uutils
//! commit 28b6856d, MIT licence.

use icu_decimal::provider::DecimalSymbolsV1;
use icu_locale::Locale as LocaleTag;
use icu_locale::locale;
use icu_provider::prelude::*;

use crate::collate::Collator;
use crate::months::MonthNames;

/// The locale name that answers nothing, which stands for the C locale. uutils holds
/// the same value under the name `DEFAULT_LOCALE`.
const UNDEFINED: LocaleTag = locale!("und");

/// The byte between the whole part and the fraction of a number in the C locale.
const C_DECIMAL_POINT: u8 = b'.';

/// The locale parts of a run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Locale {
    /// The collation that takes the place of the byte order of a line, or None while
    /// the byte order stands.
    pub collation: Option<Collator>,
    /// How a number is written, which `-n` and `-h` read.
    pub numbers: NumberFormat,
    /// The month names `-M` reads, or None for the English abbreviations.
    pub months: Option<MonthNames>,
}

impl Default for Locale {
    /// The C locale: the byte order of the lines, a `.` between the whole part and the
    /// fraction, thousands without a separator, and the English month abbreviations.
    fn default() -> Locale {
        Locale {
            collation: None,
            numbers: NumberFormat::default(),
            months: None,
        }
    }
}

impl Locale {
    /// `detect` returns the locale parts of the run. The collation comes from
    /// `LC_COLLATE`, the two bytes of a number from `LC_NUMERIC` and the month names
    /// from `LC_TIME`, each of them behind `LC_ALL` and in front of `LANG`. A run of
    /// the C locale reads the environment and asks nothing of the locale data, so the
    /// C path costs what three lookups cost.
    ///
    /// `reads_months` says whether an order of the run reads the month names, which only
    /// `-M` does. The C library answers those names for the locale of the whole process
    /// and asks for the locale data of `LC_TIME` to do it, so a run that reads no month
    /// name asks for none of that work. Call `detect` before the threads of a run start.
    pub fn detect(reads_months: bool) -> Locale {
        Locale {
            collation: setting("LC_COLLATE").and_then(|name| collation_of(spelling(&name))),
            numbers: setting("LC_NUMERIC")
                .map_or_else(NumberFormat::default, |name| numbers_of(spelling(&name))),
            months: reads_months
                .then(|| setting("LC_TIME"))
                .flatten()
                .and_then(|name| months_of(spelling(&name))),
        }
    }
}

/// `collating_name` returns the name that the note on the order of the text writes in
/// its quotes: the collating locale of the run with its `-` written as `_` and `.UTF-8`
/// behind it, as the reference spells the name it reads from the environment. Nothing
/// answers for a name without a UTF-8 encoding, the C locale included, because such a
/// run compares bytes. The name answers whatever the data holds for it or not, because
/// the note names what the run asked for.
pub fn collating_name() -> Option<String> {
    let (tag, utf8) = setting("LC_COLLATE").map(|name| spelling(&name))?;
    utf8.then(|| format!("{}.UTF-8", tag.to_string().replace('-', "_")))
}

/// `collation_failed` says whether the C library refuses the collating locale of the run,
/// which is the question `locale_failed_to_set` of the reference asks. A name the system
/// has no locale data for is refused, and the run then compares bytes.
#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "the answer of the C library names the locale it set"
)]
pub fn collation_failed() -> bool {
    // SAFETY: an empty string asks the C library to read the locale from the environment,
    // which is what the `sort` of uutils does for this very question, and hands back a
    // pointer that is null when the name cannot be set.
    unsafe { libc::setlocale(libc::LC_COLLATE, c"".as_ptr()) }.is_null()
}

/// A system without the C library has no locale to set and so none to fail on.
#[cfg(not(unix))]
pub fn collation_failed() -> bool {
    false
}

/// How a number of the locale is written.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NumberFormat {
    /// The byte between the whole part and the fraction of the number.
    pub decimal_point: u8,
    /// The byte that groups thousands, which the reader of a number skips, or None.
    pub thousands: Option<u8>,
}

impl Default for NumberFormat {
    /// The C locale: a `.` between the whole part and the fraction, and thousands that
    /// carry no separator at all.
    fn default() -> NumberFormat {
        NumberFormat {
            decimal_point: C_DECIMAL_POINT,
            thousands: None,
        }
    }
}

/// `setting` returns the value that names the locale of `category`: the first of
/// `LC_ALL`, `category` and `LANG` that the environment holds. A value that is no
/// valid text counts as no value, which is what uutils makes of it too.
fn setting(category: &str) -> Option<String> {
    ["LC_ALL", category, "LANG"]
        .into_iter()
        .find_map(|name| std::env::var(name).ok())
}

/// `spelling` returns the tag that the name `name` spells, and whether the part behind
/// its `.` or `@` spells UTF-8. A name that spells no tag gives the undefined one,
/// which is the C locale.
fn spelling(name: &str) -> (LocaleTag, bool) {
    let mut parts = name.split(&['.', '@']);
    let simple = parts.next().unwrap_or_default().replace('_', "-");
    let utf8 = parts.next().is_some_and(|encoding| {
        let lower = encoding.to_lowercase();
        lower == "utf-8" || lower == "utf8"
    });
    (LocaleTag::try_from_str(&simple).unwrap_or(UNDEFINED), utf8)
}

/// `collation_of` returns the collation of a spelled name, which stands only for a
/// UTF-8 name that names a locale. Every other name keeps the byte order, `C.UTF-8`
/// included.
fn collation_of((tag, utf8): (LocaleTag, bool)) -> Option<Collator> {
    if utf8 && tag != UNDEFINED {
        Collator::of(&tag)
    } else {
        None
    }
}

/// `numbers_of` returns the two bytes of a number for a spelled name. A name without
/// UTF-8 still asks for them, because the bytes come from the name alone.
fn numbers_of((tag, utf8): (LocaleTag, bool)) -> NumberFormat {
    if !utf8 && tag == UNDEFINED {
        return NumberFormat::default();
    }
    let separators = separators_of(&tag);
    let decimal_point = separators
        .as_ref()
        .and_then(|(decimal, _)| decimal.as_bytes().first().copied())
        .filter(|&byte| byte == b'.' || byte == b',')
        .unwrap_or(C_DECIMAL_POINT);
    let thousands = match separators.as_ref().map(|(_, grouping)| grouping) {
        // A separator of more than one byte is no separator, except the two bytes that
        // spell a non-breaking space in a name without UTF-8, where the line holds the
        // single byte 0xA0 instead.
        Some(grouping) => match grouping.as_bytes() {
            [byte] => Some(*byte),
            [0xC2, 0xA0] if !utf8 => Some(0xA0),
            _ => None,
        },
        None => None,
    };
    NumberFormat {
        decimal_point,
        thousands,
    }
}

/// `months_of` returns the month names of a spelled name, which the C library answers
/// for the locale of the process. A name the system does not hold leaves it with the
/// names of the C locale, the English abbreviations.
fn months_of((tag, _): (LocaleTag, bool)) -> Option<MonthNames> {
    (tag != UNDEFINED).then(MonthNames::of_system).flatten()
}

/// `separators_of` returns the decimal separator and the grouping separator of `tag`,
/// or None when the data gives nothing for it. The undefined locale, which only a name
/// with UTF-8 reaches, groups its thousands with nothing.
fn separators_of(tag: &LocaleTag) -> Option<(String, String)> {
    if tag == &UNDEFINED {
        return Some((String::new(), String::new()));
    }
    let wanted = DataLocale::from(tag.clone());
    let request = DataRequest {
        id: DataIdentifierBorrowed::for_locale(&wanted),
        metadata: DataRequestMetadata::default(),
    };
    let response: DataResponse<DecimalSymbolsV1> =
        icu_decimal::provider::Baked.load(request).ok()?;
    let symbols = response.payload.get();
    Some((
        symbols.decimal_separator().to_string(),
        symbols.grouping_separator().to_string(),
    ))
}
