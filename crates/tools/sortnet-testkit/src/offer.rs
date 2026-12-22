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
/// - `facts <caller>!(<arguments>)` hands the target, the token, the name of the set,
///   the width of its registers and the word itself to a macro of the caller, which
///   writes what a closure cannot: a field of a struct, the implementation of a trait,
///   one row of a benchmark. That macro then keeps its own `#[cfg]`, because it knows
///   which build compiles the code around it.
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
    (@x86 $token:path, $label:literal, $bits:literal, $word:ident, into $list:ident,
     report $subject:expr, |$tok:ident, $name:ident $(, $reg:ident)?| $entry:expr $(,)?) => {
        #[cfg(not(sortnet_asm_arm))]
        $crate::offer!(@ask $list, $token, $label, $bits, report $subject,
                        |$tok, $name $(, $reg)?| $entry);
    };
    (@arm $token:path, $label:literal, $bits:literal, $word:ident, into $list:ident,
     report $subject:expr, |$tok:ident, $name:ident $(, $reg:ident)?| $entry:expr $(,)?) => {
        #[cfg(sortnet_asm_arm)]
        $crate::offer!(@ask $list, $token, $label, $bits, report $subject,
                        |$tok, $name $(, $reg)?| $entry);
    };
    (@x86 $token:path, $label:literal, $bits:literal, $word:ident, into $list:ident,
     |$tok:ident, $name:ident $(, $reg:ident)?| $entry:expr $(,)?) => {
        #[cfg(not(sortnet_asm_arm))]
        $crate::offer!(@silent $list, $token, $label, $bits, |$tok, $name $(, $reg)?| $entry);
    };
    (@arm $token:path, $label:literal, $bits:literal, $word:ident, into $list:ident,
     |$tok:ident, $name:ident $(, $reg:ident)?| $entry:expr $(,)?) => {
        #[cfg(sortnet_asm_arm)]
        $crate::offer!(@silent $list, $token, $label, $bits, |$tok, $name $(, $reg)?| $entry);
    };

    // The facts go to the caller's macro on every target, because that macro keeps the
    // `#[cfg]` of the code it stands in.
    (@x86 $token:path, $label:literal, $bits:literal, $word:ident,
     facts $call:ident ! ($($arg:tt)*)) => {
        $call!(x86, $token, $label, $bits, $word, $($arg)*);
    };
    (@arm $token:path, $label:literal, $bits:literal, $word:ident,
     facts $call:ident ! ($($arg:tt)*)) => {
        $call!(arm, $token, $label, $bits, $word, $($arg)*);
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

    // The two walks of a check, on either target.
    (@ask $list:ident, $token:path, $label:literal, $bits:literal, report $subject:expr,
     |$tok:ident, $name:ident $(, $reg:ident)?| $entry:expr) => {
        match <$token>::detect() {
            Some($tok) => {
                let $name = $label;
                $(let $reg = $bits;)?
                $list.push($entry)
            }
            None => {
                eprintln!(
                    "no {}: {} is not run at that feature set",
                    $label, $subject
                );
            }
        }
    };
    (@silent $list:ident, $token:path, $label:literal, $bits:literal,
     |$tok:ident, $name:ident $(, $reg:ident)?| $entry:expr) => {
        if let Some($tok) = <$token>::detect() {
            let $name = $label;
            $(let $reg = $bits;)?
            $list.push($entry);
        }
    };
}

/// `with_token!` runs a block with the token of one CPU feature set while this
/// processor has that set, and reports to standard error that the check is not run at
/// that feature set while it has not, followed by what the caller does instead. A
/// family whose listings stand at one feature set alone uses it once per test, where
/// [`offer_at!`] walks the sets of a function: the walk has a name to print beside the
/// method, and this has only the token to hand over.
///
/// What stands untested is said after the words `no` and the name of the set: either a
/// sentence of its own, or a sentence that follows a name the caller gives with `for`.
/// The block after `otherwise` says what the check does when the processor lacks the
/// set. Where the whole check stands inside the block, that block is empty: the check
/// then runs nothing. Where the caller takes a value from the macro, it is `return`,
/// which stands for any value the caller needs.
///
/// ```text
/// with_token!(Avx512 as "AVX-512", report "stands untested here" for stringify!(name),
///             otherwise {}, |token| {
///                 run_with(token);
///             });
/// with_token!(Avx512 as "AVX-512", report "the pointer form stands untested here",
///             otherwise {}, |token| {
///                 run_with(token);
///             });
/// ```
#[macro_export]
macro_rules! with_token {
    ($token:ident as $label:expr, report $tail:literal for $subject:expr,
     otherwise $otherwise:block, |$tok:ident| $then:block $(,)?) => {
        match $token::detect() {
            Some($tok) => $then,
            None => {
                eprintln!("no {}: {} {}", $label, $subject, $tail);
                $otherwise
            }
        }
    };
    ($token:ident as $label:expr, report $tail:literal,
     otherwise $otherwise:block, |$tok:ident| $then:block $(,)?) => {
        match $token::detect() {
            Some($tok) => $then,
            None => {
                eprintln!("no {}: {}", $label, $tail);
                $otherwise
            }
        }
    };
}
