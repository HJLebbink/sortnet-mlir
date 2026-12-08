//! The month names that `-M` reads.
//!
//! The names mirror `get_locale_months` and `get_locale_months_inner` of
//! `uucore/src/lib/features/i18n/datetime.rs`, and the match mirrors `month_parse` of
//! `uu_sort/src/sort.rs`, all of uutils commit 28b6856d, MIT licence. The C library
//! answers the abbreviated names of the locale, so a name the system does not hold
//! leaves the C answers of the C library: the English abbreviations.

#![allow(
    unsafe_code,
    reason = "the names come from nl_langinfo of the C library"
)]

#[cfg(unix)]
use std::ffi::CStr;

/// The abbreviated month names of one locale, January first, each of them without its
/// blanks and with its upper case bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MonthNames(Vec<Vec<u8>>);

impl MonthNames {
    /// `of_system` returns the twelve abbreviated names that the C library gives for
    /// the locale the environment names, or None when it gives none for one of them.
    ///
    /// Call it once, before the threads of a run start: `setlocale` chooses the locale
    /// of the whole process.
    #[cfg(unix)]
    pub(crate) fn of_system() -> Option<MonthNames> {
        const ABBREVIATIONS: [libc::nl_item; 12] = [
            libc::ABMON_1,
            libc::ABMON_2,
            libc::ABMON_3,
            libc::ABMON_4,
            libc::ABMON_5,
            libc::ABMON_6,
            libc::ABMON_7,
            libc::ABMON_8,
            libc::ABMON_9,
            libc::ABMON_10,
            libc::ABMON_11,
            libc::ABMON_12,
        ];
        // SAFETY: an empty string asks the C library to read the locale from the
        // environment, which is what the `sort` of uutils does for this very question.
        unsafe { libc::setlocale(libc::LC_TIME, c"".as_ptr()) };
        let mut months = Vec::with_capacity(ABBREVIATIONS.len());
        for item in ABBREVIATIONS {
            // SAFETY: for a valid item the C library answers a string that it keeps
            // for the life of the process, and the copy below is made before anything
            // else runs.
            let name = unsafe { libc::nl_langinfo(item) };
            if name.is_null() {
                return None;
            }
            // SAFETY: the pointer above is not null and stands at a string.
            let name = unsafe { CStr::from_ptr(name) }.to_bytes();
            if name.is_empty() {
                return None;
            }
            months.push(
                name.iter()
                    .filter(|&&byte| !byte.is_ascii_whitespace())
                    .map(u8::to_ascii_uppercase)
                    .collect(),
            );
        }
        Some(MonthNames(months))
    }

    /// A system without `nl_langinfo` gives no names, so `-M` reads the English ones.
    #[cfg(not(unix))]
    pub(crate) fn of_system() -> Option<MonthNames> {
        None
    }

    /// `month_of` returns the number of the longest name `line` starts with, January at
    /// `1`, or None when no name of the locale fits. The case of the bytes does not
    /// matter; the blanks inside a name do, because `line` is compared as it stands.
    pub(crate) fn month_of(&self, line: &[u8]) -> Option<u8> {
        self.longest_match(line).map(|(_, month)| month)
    }

    /// `longest_name` returns the count of bytes of the longest name of the locale that
    /// `line` starts with, or None when no name fits. The `--debug` marking of `-M`
    /// underlines just those bytes.
    pub(crate) fn longest_name(&self, line: &[u8]) -> Option<usize> {
        self.longest_match(line).map(|(length, _)| length)
    }

    /// `longest_match` returns the byte count and the month number of the longest name
    /// of the locale that `line` starts with.
    fn longest_match(&self, line: &[u8]) -> Option<(usize, u8)> {
        let mut longest: Option<(usize, u8)> = None;
        for (index, name) in self.0.iter().enumerate() {
            if line.len() >= name.len()
                && line[..name.len()].eq_ignore_ascii_case(name)
                && longest.is_none_or(|(length, _)| name.len() > length)
            {
                longest = Some((name.len(), index as u8 + 1));
            }
        }
        longest
    }

    /// `of_names` returns the names of a locale, in the order of the months they name.
    /// The tests hold the names their own way, because the C library answers those of
    /// the machine and not the ones a test means.
    #[cfg(test)]
    pub(crate) fn of_names(names: &[&str]) -> MonthNames {
        MonthNames(
            names
                .iter()
                .map(|name| {
                    name.as_bytes()
                        .iter()
                        .filter(|&&byte| !byte.is_ascii_whitespace())
                        .map(u8::to_ascii_uppercase)
                        .collect()
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::MonthNames;

    /// The abbreviated names of the `ja` locale, where the name of one month starts
    /// with the name of another.
    const JAPANESE: [&str; 12] = [
        "1月", "2月", "3月", "4月", "5月", "6月", "7月", "8月", "9月", "10月", "11月", "12月",
    ];

    /// The abbreviated names of the `fr` locale, blanks and case aside as the C library
    /// hands them over.
    const FRENCH: [&str; 12] = [
        "janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.",
        "déc.",
    ];

    #[test]
    fn the_longest_name_of_the_locale_names_the_month() {
        let months = MonthNames::of_names(&JAPANESE);
        for (number, name) in JAPANESE.iter().enumerate() {
            assert_eq!(months.month_of(name.as_bytes()), Some(number as u8 + 1));
            assert_eq!(
                months.month_of(&[name.as_bytes(), b" 3"].concat()),
                Some(number as u8 + 1),
                "{name} with a day behind it"
            );
        }
        assert_eq!(months.month_of(b"1"), None, "a number is no name");
        assert_eq!(months.month_of(b""), None, "an empty line names no month");
    }

    #[test]
    fn a_name_of_the_locale_names_its_month_and_no_other() {
        let months = MonthNames::of_names(&FRENCH);
        assert_eq!(months.month_of("Mars".as_bytes()), Some(3));
        assert_eq!(months.month_of("MAI".as_bytes()), Some(5));
        assert_eq!(months.month_of("juin".as_bytes()), Some(6));
        assert_eq!(months.month_of("mARS".as_bytes()), Some(3));
        assert_eq!(
            months.month_of("mai".as_bytes()),
            Some(5),
            "the name of mai is no prefix of another name"
        );
        assert_eq!(
            months.month_of(b"january"),
            None,
            "an English name fits none"
        );
        assert_eq!(
            months.month_of(b"MAR S"),
            None,
            "a blank inside the line breaks the match, as in uutils"
        );
    }

    #[test]
    fn the_names_of_no_locale_leave_the_line_to_the_english_abbreviations() {
        assert!(MonthNames::of_names(&[]).month_of(b"JAN").is_none());
    }
}
