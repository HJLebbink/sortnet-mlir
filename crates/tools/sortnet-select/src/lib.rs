//! The timing program of the candidate search of design decision D22.
//!
//! `cargo xtask search` writes the listing of every candidate
//! network of a function, each under a name of its own, and builds this
//! program around them. The program times each candidate in the throughput
//! mode of design decision D9, at every CPU feature set the processor has. It prints
//! one CSV row per candidate, with the columns of [`HEADER`]: the floor of its
//! repetitions over all the passes, which `floor` of the module `timed` keeps to a duration the code
//! can take. It alternates the candidates of one function from one pass to the
//! next, so that a slow phase of the machine slows them all alike. Its progress
//! goes to stderr.
//!
//! `--seed <n>` names the seed that draws the random input of the rows, so that a
//! run can be repeated. Without the option the run draws from [`SEED`]
//! (`docs/design-rules.md` rule 12).

use sortnet_testkit::Rng;
use sortnet_testkit::timing::{SEED, seed_of};

/// The settings the run reads from its command line.
#[derive(Debug, clap::Parser)]
struct Line {
    /// The seed the run draws its random input from, in decimal or in hexadecimal
    /// behind `0x`.
    #[arg(long, default_value_t = SEED, value_parser = |text: &str| seed_of("--seed", text))]
    seed: u64,
}

#[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
#[allow(
    dead_code,
    reason = "the candidate list calls the items, and the list is empty unless xtask is timing"
)]
mod timed;

/// The candidate listings and the list of them, which `cargo xtask search` writes
/// into `generated/select/` (design decision D22). Each candidate is the listing
/// of one CPU feature set of the machine, x86-64 or Arm, so the timing program has
/// candidates to time on both processor families.
#[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
#[allow(
    unsafe_code,
    reason = "each candidate is a generated listing, reached as an external function"
)]
mod candidates;

/// A build for another target assembles no x86 listing, so it holds no candidate
/// to time and needs no linker. The program prints its header and no row.
#[cfg(not(any(sortnet_asm_x86, sortnet_asm_arm)))]
mod candidates {
    /// `time_all` times nothing, because the build holds no candidate listing.
    pub(crate) fn time_all(_rng: &mut ::sortnet_testkit::Rng) {}
}

/// The columns this program prints. `cargo xtask search` reads them in this
/// order. The `form` column names the form whose listing the row timed, and the `row`
/// column is the index of the listing within the listings that the search gave the
/// program for one function, feature set and form.
const HEADER: &str = "function,feature_set,form,row,min_ns";

/// `run` reads the command line, times every candidate and prints the rows. The library
/// holds the program, so a build of the program in another layout costs one link and no
/// compilation (design decision D9).
pub fn run() {
    let seed = <Line as clap::Parser>::parse().seed;
    let mut rng = Rng::new(seed);
    println!("{HEADER}");
    candidates::time_all(&mut rng);
}

#[cfg(test)]
mod line {
    use clap::Parser;
    use sortnet_testkit::timing::SEED;

    use super::Line;

    /// `parse` reads `words`, the command line after the program name, as the run reads
    /// its seed, or returns the message of `clap` for a line it refuses.
    fn parse(words: &[&str]) -> Result<u64, String> {
        Line::try_parse_from(std::iter::once("sortnet-select").chain(words.iter().copied()))
            .map(|line| line.seed)
            .map_err(|error| error.to_string())
    }

    /// A run that names no seed option draws from [`SEED`], so two runs of one command
    /// draw an identical input (rule 12 of `docs/design-rules.md`).
    #[test]
    fn a_run_without_the_seed_option_draws_from_the_fixed_seed() {
        assert_eq!(parse(&[]).unwrap(), SEED);
    }

    /// `--seed` reads a decimal number and a hexadecimal one behind `0x`, which is how a
    /// failing run is typed back into the program.
    #[test]
    fn the_seed_option_reads_a_decimal_and_a_hexadecimal_number() {
        assert_eq!(parse(&["--seed", "1234"]).unwrap(), 1234);
        assert_eq!(parse(&["--seed", "0x5EED"]).unwrap(), 0x5EED);
    }

    /// A seed that is not a number stops the run with a message that names the option,
    /// rather than timing the rows of another input.
    #[test]
    fn the_seed_option_refuses_a_word_that_is_not_a_number() {
        let message = parse(&["--seed", "seven"]).unwrap_err();
        assert!(
            message.contains("--seed takes a number"),
            "the refusal does not name the option: {message}"
        );
    }
}
