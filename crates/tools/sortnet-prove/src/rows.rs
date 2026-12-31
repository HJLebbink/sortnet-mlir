//! The answers of the vector instructions of earlier calls.
//!
//! A pointer form runs once for every length, and the runs differ in the masks of the loads and of
//! the stores alone. Every register content therefore gets a number, and an instruction that meets
//! the numbers of an earlier run takes the answer of the earlier run.

use crate::values::{Byte, Map};

/// The bytes of the longest vector register.
pub(crate) const VECTOR: usize = 64;

/// The content of a register, or of a source in the memory with unused bytes behind the source.
pub(crate) type Row = [Byte; VECTOR];

/// The most inputs of an instruction: the old target, three sources and a mask.
pub(crate) const INPUTS: usize = 5;

/// An instruction by the place in the listing, with the numbers of the inputs.
pub(crate) type Step = (usize, [u32; INPUTS]);

/// Every register content that the calls of one listing have seen, and the answers.
#[derive(Default)]
pub(crate) struct Rows {
    rows: Vec<Row>,
    numbers: Map<Row, u32>,
    answers: Map<Step, u32>,
}

impl Rows {
    /// `number` returns the number of `row`. No row has the number 0.
    pub(crate) fn number(&mut self, row: &Row) -> u32 {
        if let Some(&number) = self.numbers.get(row) {
            return number;
        }
        self.rows.push(*row);
        let number = self.rows.len() as u32;
        self.numbers.insert(*row, number);
        number
    }

    /// `answer` returns the number and the content of the answer of `step`, where an earlier call
    /// ran the step.
    pub(crate) fn answer(&self, step: &Step) -> Option<(u32, Row)> {
        let &number = self.answers.get(step)?;
        Some((number, self.rows[number as usize - 1]))
    }

    /// `keep` keeps `row` as the answer of `step`, and returns the number of `row`.
    pub(crate) fn keep(&mut self, step: Step, row: &Row) -> u32 {
        let number = self.number(row);
        self.answers.insert(step, number);
        number
    }
}
