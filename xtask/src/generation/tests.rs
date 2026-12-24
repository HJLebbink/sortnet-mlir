use super::*;
use crate::counts;
use crate::fixtures;
use crate::listing::Align;
use sortnet_cli::Filter;

mod delegation;
mod forms;
mod llc_flags;
mod ranking;
mod run;

/// One compare of two registers, as the listings of the tests hold the compare: over a
/// register of 512 bits, and over a register of 256 bits.
const ZMM: &str = "vpminud\tzmm0, zmm0, zmm1";
const YMM: &str = "vpminud\tymm0, ymm0, ymm1";

/// `two` is the function of the tests that make listings by hand: two `u32` values, ascending.
fn two() -> catalog::Function {
    catalog::two(catalog::Order::Ascending)
}

/// `made` returns a candidate of `form` of `function` at the feature set `name`: the listing
/// that `llc` writes for the instruction `line`, at `cycles` modelled cycles per call.
fn made<'a>(
    function: &'a catalog::Function,
    name: &str,
    form: Form,
    line: &str,
    cycles: Option<f64>,
) -> Built<'a> {
    let variant = fixtures::first_at(function, name);
    let raw = format!("{}:\n\t{line}\n\tret\n", function.form_symbol(form));
    Built::fake(variant, &raw, cycles, false, None)
}

/// `priced` returns a candidate without code whose listing makes `trips` memory trips and
/// holds `instructions` instructions, at `cycles` modelled cycles per call.
fn priced(trips: usize, cycles: Option<f64>, instructions: usize) -> Built<'static> {
    let variant = &fixtures::sorts()[0].candidates()[0][0];
    let mut built = Built::fake(variant, "", cycles, false, None).with_trips(trips);
    built.listings[0].instructions = instructions;
    built
}

/// `emitted` returns the files that a run without timings writes for `builds`.
fn emitted(function: &catalog::Function, builds: &[FeatureSetBuild<'_>]) -> Lowered {
    emit(function, builds, &select::TimedWinners::new())
}

/// `listing_of` returns the text of the listing of `form` that `lowered` writes for
/// `function` at `feature_set`, or `None` when `lowered` holds no such listing.
fn listing_of<'a>(
    lowered: &'a Lowered,
    feature_set: &str,
    function: &catalog::Function,
    form: Form,
) -> Option<&'a str> {
    let name = format!("{}_{feature_set}.s", function.form_symbol(form));
    let path = Path::new(ASM_DIR).join(feature_set).join(name);
    let mut outputs = lowered.outputs.iter();
    let output = outputs.find(|output| output.path == path)?;
    Some(&output.text)
}

/// `kept_of` returns the candidate that the row of `generated/selection.md` with the title
/// `feature_set` names for `function`, or `None` without such a row.
fn kept_of(lowered: &Lowered, feature_set: &str, function: &str) -> Option<usize> {
    let mut choices = lowered.choices.iter();
    let choice = choices.find(|row| row.feature_set == feature_set && row.function == function)?;
    Some(choice.kept)
}

/// `compared` returns how many of `networks` a run lowers at `feature_set` to compare the
/// networks: every network where a model chooses, and the network of the rule alone elsewhere.
fn compared(feature_set: &FeatureSet, networks: &[catalog::Variant]) -> usize {
    if feature_set.mca.is_some() {
        networks.len()
    } else {
        1
    }
}
