//! Many inputs in one run of a tool.
//!
//! `sortnet-opt` and `mlir-translate` both take `--split-input-file`: one run reads
//! several inputs that a marker line divides, lowers each input as a separate module,
//! and writes the outputs in the order of the inputs. The start of a process costs
//! more than the lowering of a short network, so a run of many inputs takes a fraction
//! of the time that as many runs of one input take.
//!
//! The output of an input in a batch equals the output of a run of that input alone,
//! which `cargo xtask test-mlir` checks. A caller may therefore keep an output of a
//! batch under the cache entry of the single run. [`run`] hands out an output of a
//! batch only after three checks, and runs every input of the batch alone when a check
//! fails, so a batch that went wrong costs time and never gives a wrong output:
//!
//! 1. The tool ended without a failure.
//! 2. The run wrote as many outputs as the batch holds inputs.
//! 3. Every output names the function of the input at the place of the output.
//!
//! The module starts no process and reads no cache. A caller hands [`run`] the two ways
//! to run the tool, and [`crate::cache::cached_many`] keeps the outputs.

use std::ops::Range;

/// The line that divides the inputs of a batch, and the outputs of a batch.
const MARKER: &str = "// -----";

/// The flags that make a tool read a batch and divide the outputs by [`MARKER`].
/// `mlir-translate` writes no marker between two outputs unless a flag names the
/// marker, so the run of either tool names the marker.
pub(crate) const FLAGS: [&str; 2] = ["--split-input-file", "--output-split-marker=// -----"];

/// The most inputs of one batch. A batch runs on one thread, so a longer batch keeps
/// the other threads of the run waiting for work at the end of a block.
const MOST_INPUTS: usize = 64;

/// The most bytes of the inputs of one batch, which bounds the memory that the text
/// of a batch and the outputs of the batch take.
const MOST_BYTES: usize = 4 << 20;

/// One input of a batch: the text the tool reads, and the symbol of the function in
/// the text, which the output of the input has to name.
#[derive(Clone, Copy)]
pub(crate) struct Input<'a> {
    pub(crate) text: &'a str,
    pub(crate) symbol: &'a str,
}

/// `run` returns what a tool writes for each input of `inputs`, in the order of
/// `inputs`. `many` runs the tool once over the text of a batch, under [`FLAGS`], and
/// `one` runs the tool over one input. A batch whose run fails one of the checks of the
/// module runs every input of the batch through `one`, whose answer is the answer of
/// the input, an error included. A batch of one input runs through `one` at once.
pub(crate) fn run<M, O>(inputs: &[Input<'_>], many: M, one: O) -> Vec<Result<String, String>>
where
    M: Fn(&str) -> Result<String, String>,
    O: Fn(&str) -> Result<String, String>,
{
    let mut made = Vec::with_capacity(inputs.len());
    for batch in batches(inputs) {
        let members = &inputs[batch];
        let trusted = if members.len() > 1 {
            many(&joined(members))
                .ok()
                .and_then(|text| outputs_of(&text, members))
        } else {
            None
        };
        match trusted {
            Some(outputs) => made.extend(outputs.into_iter().map(Ok)),
            None => made.extend(members.iter().map(|input| one(input.text))),
        }
    }
    made
}

/// `batches` cuts `inputs` into batches that follow one another: each batch holds at
/// most [`MOST_INPUTS`] inputs and at most [`MOST_BYTES`] bytes of text. An input
/// longer than that many bytes stands alone in a batch.
fn batches(inputs: &[Input<'_>]) -> Vec<Range<usize>> {
    let mut batches = Vec::new();
    let (mut from, mut bytes) = (0, 0);
    for (at, input) in inputs.iter().enumerate() {
        let full = at - from == MOST_INPUTS || bytes + input.text.len() > MOST_BYTES;
        if full && at > from {
            batches.push(from..at);
            (from, bytes) = (at, 0);
        }
        bytes += input.text.len();
    }
    if from < inputs.len() {
        batches.push(from..inputs.len());
    }
    batches
}

/// `joined` returns the text of the batch of `inputs`: the texts of the inputs with
/// one line of [`MARKER`] between two texts.
fn joined(inputs: &[Input<'_>]) -> String {
    let bytes: usize = inputs.iter().map(|input| input.text.len()).sum();
    let mut text = String::with_capacity(bytes + inputs.len() * (MARKER.len() + 2));
    for (at, input) in inputs.iter().enumerate() {
        if at > 0 {
            text.push('\n');
            text.push_str(MARKER);
            text.push('\n');
        }
        text.push_str(input.text);
    }
    text
}

/// `outputs_of` returns the outputs that `text`, the output of a batch, holds for
/// `inputs`, in the order of `inputs`. `None` is a text the caller cannot trust: the
/// text holds another count of outputs than the batch holds inputs, or an output
/// that does not name the function of the input at the place of the output.
fn outputs_of(text: &str, inputs: &[Input<'_>]) -> Option<Vec<String>> {
    let divider = format!("{MARKER}\n");
    let outputs: Vec<&str> = text.split(divider.as_str()).collect();
    if outputs.len() != inputs.len() {
        return None;
    }
    let named = outputs
        .iter()
        .zip(inputs)
        .all(|(output, input)| output.contains(&format!("@{}", input.symbol)));
    named.then(|| outputs.into_iter().map(str::to_string).collect())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::{FLAGS, Input, MARKER, MOST_BYTES, MOST_INPUTS, batches, run};

    /// `lowered` is what the stand-in tool of the tests writes for one input.
    fn lowered(text: &str) -> String {
        format!("lowered {}\n", text.trim())
    }

    /// `tool` is a stand-in tool that reads a batch: one output per input, with a
    /// line of the marker between two outputs.
    fn tool(batch: &str) -> Result<String, String> {
        let outputs: Vec<String> = batch.split(&format!("\n{MARKER}\n")).map(lowered).collect();
        Ok(outputs.join(&format!("{MARKER}\n")))
    }

    /// `texts` returns `count` texts, each with the symbol of the single function in
    /// the text. No symbol is the start of another symbol.
    fn texts(count: usize) -> Vec<(String, String)> {
        (0..count)
            .map(|at| (format!("func @f{at}_end()\n"), format!("f{at}_end")))
            .collect()
    }

    fn inputs(texts: &[(String, String)]) -> Vec<Input<'_>> {
        texts
            .iter()
            .map(|(text, symbol)| Input { text, symbol })
            .collect()
    }

    #[test]
    fn the_flags_name_the_marker_that_divides_the_outputs() {
        assert!(FLAGS.contains(&"--split-input-file"));
        assert!(FLAGS.contains(&format!("--output-split-marker={MARKER}").as_str()));
    }

    #[test]
    fn a_batch_gives_each_input_the_output_of_a_single_run() {
        let texts = texts(5);
        let alone = Cell::new(0);
        let made = run(&inputs(&texts), tool, |text| {
            alone.set(alone.get() + 1);
            Ok(lowered(text))
        });
        let wanted: Vec<Result<String, String>> =
            texts.iter().map(|(text, _)| Ok(lowered(text))).collect();
        assert_eq!(made, wanted);
        assert_eq!(
            alone.get(),
            0,
            "a batch that passes every check runs no input alone"
        );
    }

    #[test]
    fn one_input_runs_alone() {
        let texts = texts(1);
        let made = run(
            &inputs(&texts),
            |_| panic!("one input is no batch"),
            |text| Ok(lowered(text)),
        );
        assert_eq!(made, vec![Ok(lowered(&texts[0].0))]);
    }

    #[test]
    fn a_batch_that_fails_runs_every_input_alone() {
        let texts = texts(3);
        let made = run(
            &inputs(&texts),
            |_| Err("the tool failed".to_string()),
            |text| {
                if text.contains("@f1_end") {
                    Err("f1 does not lower".to_string())
                } else {
                    Ok(lowered(text))
                }
            },
        );
        assert_eq!(
            made,
            vec![
                Ok(lowered(&texts[0].0)),
                Err("f1 does not lower".to_string()),
                Ok(lowered(&texts[2].0)),
            ]
        );
    }

    #[test]
    fn a_batch_with_a_missing_output_is_not_trusted() {
        let texts = texts(3);
        let alone = Cell::new(0);
        let made = run(
            &inputs(&texts),
            |batch| {
                let whole = tool(batch)?;
                let cut = whole.rfind(MARKER).expect("three outputs hold a marker");
                Ok(whole[..cut].to_string())
            },
            |text| {
                alone.set(alone.get() + 1);
                Ok(lowered(text))
            },
        );
        assert_eq!(alone.get(), 3);
        assert_eq!(made.len(), 3);
        assert!(made.iter().all(Result::is_ok));
    }

    #[test]
    fn an_output_that_names_another_function_is_not_trusted() {
        let texts = texts(2);
        let alone = Cell::new(0);
        let made = run(
            &inputs(&texts),
            |batch| {
                let whole = tool(batch)?;
                let outputs: Vec<&str> = whole.split(&format!("{MARKER}\n")).collect();
                Ok(format!("{}{MARKER}\n{}", outputs[1], outputs[0]))
            },
            |text| {
                alone.set(alone.get() + 1);
                Ok(lowered(text))
            },
        );
        assert_eq!(alone.get(), 2);
        assert_eq!(
            made,
            vec![Ok(lowered(&texts[0].0)), Ok(lowered(&texts[1].0))]
        );
    }

    #[test]
    fn a_batch_stays_within_the_two_limits() {
        let texts = texts(MOST_INPUTS * 2 + 3);
        let cut = batches(&inputs(&texts));
        assert_eq!(
            cut,
            vec![
                0..MOST_INPUTS,
                MOST_INPUTS..MOST_INPUTS * 2,
                MOST_INPUTS * 2..MOST_INPUTS * 2 + 3
            ]
        );
        let long = "x".repeat(MOST_BYTES / 2 + 1);
        let longs: Vec<(String, String)> =
            (0..3).map(|at| (long.clone(), format!("f{at}"))).collect();
        assert_eq!(batches(&inputs(&longs)), vec![0..1, 1..2, 2..3]);
        assert!(batches(&[]).is_empty());
    }
}
