//! The initializers that ask the capability tokens of a benchmark program, which every
//! program of this crate shares beside its own.
//!
//! A program names the CPU feature sets whose listings it times and writes no target word
//! and no token type of its own: the table of `sortnet_testkit::offer_at` gives the token
//! type of a word, the way to ask it, and the target that assembles its listing, so a new
//! feature set is named in that table and in the lists of its family, not in the body that
//! fills the tokens of a run.

/// `feature_sets!` writes the struct that holds the capability tokens of a run and the
/// `detect` that fills them: one of each per architecture that assembles a listing, and a
/// struct of no field on the architecture that assembles none.
///
/// The program names the words of the feature sets it times on either architecture, the
/// words the generated lists carry. The field of a feature set is the option of its token,
/// and the alias of [`token_alias!`] gives that token the word of the field, so a program
/// names no token type of its own. Beside each architecture the program may add the fields
/// of a token that the table of `offer_at` does not hold, such as that of the library of
/// another vendor which is the baseline of its architecture, and the name of a macro that
/// fills one; `detect` calls that macro with its own local of `feature_sets`.
///
/// The arm `@half` writes the struct and the `detect` of one architecture, behind the
/// `cfg` it is given, so the two architectures share one body.
macro_rules! feature_sets {
    (
        struct $name:ident;
        $(#[$x86_meta:meta])*
        x86 [$($x86:ident),* $(,)?]
            fields { $($x86_field:tt)* }
            $(fill $x86_fill:ident)?
        $(#[$arm_meta:meta])*
        arm [$($arm:ident),* $(,)?]
            fields { $($arm_field:tt)* }
            $(fill $arm_fill:ident)?
    ) => {
        feature_sets!(@half sortnet_asm_x86, $name, [$(#[$x86_meta])*], [$($x86),*],
                      { $($x86_field)* } $(, $x86_fill)?);
        feature_sets!(@half sortnet_asm_arm, $name, [$(#[$arm_meta])*], [$($arm),*],
                      { $($arm_field)* } $(, $arm_fill)?);

        /// On an architecture that assembles no listing there is no feature set to time.
        #[cfg(not(any(
            sortnet_asm_x86,
            sortnet_asm_arm
        )))]
        struct $name;

        #[cfg(not(any(
            sortnet_asm_x86,
            sortnet_asm_arm
        )))]
        impl $name {
            /// `detect` returns the run that times nothing, because this architecture
            /// assembles no listing.
            fn detect() -> $name {
                $name
            }
        }
    };
    (@half $cfg:ident, $name:ident, [$(#[$meta:meta])*], [$($feature_set:ident),*],
     { $($field:tt)* } $(, $fill:ident)?) => {
        $(
            #[cfg($cfg)]
            sortnet_testkit::offer_at!($feature_set, facts token_alias!(this));
        )*

        $(#[$meta])*
        #[cfg($cfg)]
        #[derive(Default)]
        struct $name {
            $($feature_set: ::std::option::Option<$feature_set>,)*
            $($field)*
        }

        #[cfg($cfg)]
        impl $name {
            /// `detect` asks the `sortnet` crate which feature sets this processor runs,
            /// the token of rule 10 that its listings may run here. The table of
            /// `sortnet_testkit::offer_at` gives the type of each token and the way to
            /// ask it.
            #[allow(
                clippy::field_reassign_with_default,
                reason = "the table of offer_at writes the field of every feature set"
            )]
            fn detect() -> $name {
                let mut feature_sets = $name::default();
                token_detect!(feature_sets, $($feature_set),*);
                $($fill!(feature_sets);)?
                feature_sets
            }
        }
    };
}

/// `token_alias!` is the handler of the table that names the capability token of one
/// feature set by the word the generated lists carry, which is the name of the field that
/// holds it.
macro_rules! token_alias {
    ($target:ident, $token:path, $label:literal, $bits:literal, $word:ident, $this:ident) => {
        type $word = $token;
    };
}

/// `token_detect!` asks each named token whether this processor runs its feature set,
/// and writes the answer into the field of that name of the struct it is given.
macro_rules! token_detect {
    ($feature_sets:ident, $($feature_set:ident),* $(,)?) => {
        $(sortnet_testkit::offer_at!($feature_set, facts token_ask!(($feature_sets)));)*
    };
}

/// `token_ask!` is the handler of the table that asks one token.
macro_rules! token_ask {
    ($target:ident, $token:path, $label:literal, $bits:literal, $word:ident,
     ($feature_sets:ident)) => {
        $feature_sets.$word = <$token>::detect();
    };
}
