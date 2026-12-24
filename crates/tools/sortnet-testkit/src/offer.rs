//! The detect-and-offer code that the test files of a family share.
//!
//! A family runs one function at every CPU feature set that builds it, and a machine
//! runs only some of those sets. [`offer_at!`] is the one table of those sets. It names
//! each of them by the word its generated list carries, and gives the capability token
//! that proves this processor runs it, the name an assertion prints for it, the width of
//! one of its registers, and the target that assembles its listing (rule 10 of
//! `docs/design-rules.md`). A caller that walks the feature sets of one function names
//! the words of that function and writes the entry of its own list.
//!
//! The words `x86` and `arm` say which target the set belongs to, because
//! `global_asm!` assembles a listing of the other set nowhere: an instruction set offers
//! its methods on its own target alone, so the walk leaves out the sets of the other
//! one. [`offer_table!`], which the checks read, is the file `cargo xtask gen` writes from
//! the rows of `xtask/src/generation/feature_sets.rs`, which is where a listing is lowered from, so the
//! token, the printed name and the width of a register are those of the row.

/// `offer_at!` hands one CPU feature set and the work to do with it to [`offer_table!`],
/// the table that `cargo xtask gen` writes from those rows. Its first word names one of
/// them by the word that the generated lists carry, and the table holds what a caller
/// would otherwise write out itself: the token type, the name an assertion prints for the
/// set, the width of one of its registers, and the target that assembles its listing. A new
/// feature set is therefore one row of that table, and a word the table lacks is a compile
/// error, which is how a name that no listing should carry is caught before a run. The
/// token types are those that `sortnet-mlir` re-exports, the one crate a program depends on
/// (design decision D20).
///
/// What follows the word says what to do with the feature set:
///
/// - `into <list>, report <method>, |token, name| <entry>` adds `entry` to `list`,
///   beside the name of the set, when this processor runs it. When it does not, the
///   macro reports to standard error that the method is not run at that feature set,
///   which is how a check says that this machine left a listing untested rather than
///   passed. Leave `report` out when the caller reports once for the whole list. A
///   caller that reads the width of the registers names a third parameter beside the
///   other two, which holds it.
/// - `on_target <caller>!(<arguments>)` hands the token and the word to a macro of the
///   caller, on the target that assembles the listing of the set and nowhere else. A
///   benchmark writes the row of a listing that way.
///
/// ```text
/// sortnet_testkit::offer_at!(avx512, into feature_sets, report stringify!(sort_u32_16_asc),
///     |token, name| (name, Box::new(move |v| token.sort_u32_16_asc(v))));
/// ```
#[macro_export]
macro_rules! offer_at {
    ($feature_set:ident, $($work:tt)*) => {
        $crate::offer_table!($feature_set, $($work)*);
    };
}

// The table itself. `build.rs` copies it from `generated/rust/offer_table.rs`, which
// `cargo xtask gen` writes from the rows of `xtask/src/generation/feature_sets.rs`
// (`docs/design-rules.md` rule 8).
include!(concat!(env!("OUT_DIR"), "/offer_table.rs"));

/// `offer!` is the mechanism behind [`offer_at!`]: it asks one token whether this
/// processor runs its feature set and hands the outcome to the caller's work. Its first
/// word says which target assembles the listing of the set, and callers come to it
/// through the table rather than naming these arguments.
#[macro_export]
macro_rules! offer {
    (@of x86, $token:path, $label:literal, $bits:literal, $word:ident, $($work:tt)*) => {
        $crate::offer!(@x86 $token, $label, $bits, $word, $($work)*);
    };
    (@of arm, $token:path, $label:literal, $bits:literal, $word:ident, $($work:tt)*) => {
        $crate::offer!(@arm $token, $label, $bits, $word, $($work)*);
    };

    // The walk of a check runs only where the target assembles the listing.
    (@x86 $token:path, $label:literal, $bits:literal, $word:ident, into $($walk:tt)*) => {
        #[cfg(sortnet_asm_x86)]
        $crate::offer!(@walk $token, $label, $bits, $($walk)*);
        #[cfg(not(sortnet_asm_x86))]
        $crate::offer!(@absent $label, $($walk)*);
    };
    (@arm $token:path, $label:literal, $bits:literal, $word:ident, into $($walk:tt)*) => {
        #[cfg(sortnet_asm_arm)]
        $crate::offer!(@walk $token, $label, $bits, $($walk)*);
        #[cfg(not(sortnet_asm_arm))]
        $crate::offer!(@absent $label, $($walk)*);
    };

    // The row of a listing stands on the target that assembles the listing.
    (@x86 $token:path, $label:literal, $bits:literal, $word:ident,
     on_target $call:ident ! ($($arg:tt)*)) => {
        #[cfg(sortnet_asm_x86)]
        $call!($token, $word, $($arg)*);
    };
    (@arm $token:path, $label:literal, $bits:literal, $word:ident,
     on_target $call:ident ! ($($arg:tt)*)) => {
        #[cfg(sortnet_asm_arm)]
        $call!($token, $word, $($arg)*);
    };

    // The walk of a check, on either target.
    (@walk $token:path, $label:literal, $bits:literal, $list:ident,
     $(report $subject:expr,)? |$tok:ident, $name:ident $(, $reg:ident)?| $entry:expr $(,)?) => {
        match <$token>::detect() {
            Some($tok) => {
                let $name = $label;
                $(let $reg = $bits;)?
                $list.push($entry);
            }
            None => $crate::offer!(@absent $label, $list, $(report $subject,)?),
        }
    };

    // The report of a feature set that this processor does not run.
    (@absent $label:literal, $list:ident, report $subject:expr, $($entry:tt)*) => {
        eprintln!("no {}: {} is not run at that feature set", $label, $subject)
    };
    (@absent $($walk:tt)*) => {{}};
}
