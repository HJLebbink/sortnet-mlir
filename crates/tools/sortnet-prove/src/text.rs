//! Reads the text of an assembly listing: the instructions, the constant tables and the labels.

use std::collections::HashMap;
use std::ops::Range;

use crate::error::Fault;

/// One instruction: the line of the listing, the name and the operands.
#[derive(Clone, Debug)]
pub(crate) struct Instruction<'a> {
    pub(crate) line: &'a str,
    pub(crate) name: &'a str,
    /// The places of the operands in `Text::operands`.
    operands: Range<usize>,
}

/// Where a label stands. The label of a constant uses the first place, and the label of a jump uses
/// the second.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Label {
    /// The byte of `Text::constants` behind the label.
    pub(crate) constant: i64,
    /// The instruction of `Text::instructions` behind the label.
    pub(crate) instruction: usize,
}

/// A listing without the comments and the directives.
#[derive(Clone, Debug)]
pub(crate) struct Text<'a, Operand> {
    pub(crate) instructions: Vec<Instruction<'a>>,
    operands: Vec<Operand>,
    pub(crate) constants: Vec<u8>,
    labels: HashMap<&'a str, Label>,
}

/// `integer` reads a number of an assembly text, in decimal or in hexadecimal digits.
pub(crate) fn integer(text: &str) -> Option<i128> {
    let (negative, digits) = match text.strip_prefix('-') {
        Some(digits) => (true, digits),
        None => (false, text),
    };
    let value = match digits.strip_prefix("0x") {
        Some(digits) => i128::from_str_radix(digits, 16),
        None => digits.parse(),
    };
    value
        .ok()
        .map(|value| if negative { -value } else { value })
}

/// `split_operands` splits the operands of an instruction at the commas outside every bracket.
fn split_operands(text: &str) -> impl Iterator<Item = &str> {
    let mut depth = 0;
    text.split(move |letter| {
        match letter {
            '[' | '{' => depth += 1,
            ']' | '}' => depth -= 1,
            _ => {}
        }
        letter == ',' && depth == 0
    })
    .map(str::trim)
    .filter(|operand| !operand.is_empty())
}

impl<'a, Operand> Text<'a, Operand> {
    /// `read` reads `listing`, whose comments start with `comment`. `operand` reads one operand.
    pub(crate) fn read(
        listing: &'a str,
        comment: &str,
        operand: impl Fn(&'a str) -> Option<Operand>,
    ) -> Result<Text<'a, Operand>, Fault> {
        let mut text = Text {
            instructions: Vec::new(),
            operands: Vec::new(),
            constants: Vec::new(),
            labels: HashMap::new(),
        };
        // The first line of a listing carries the comment sign of x86 on every target.
        for line in listing.lines().filter(|line| !line.starts_with('#')) {
            let code = line.split(comment).next().unwrap_or_default().trim();
            if let Some(label) = code.strip_suffix(':') {
                let here = Label {
                    constant: text.constants.len() as i64,
                    instruction: text.instructions.len(),
                };
                text.labels.insert(label, here);
            } else if code.starts_with('.') {
                text.directive(code)
                    .ok_or_else(|| Fault::Line(code.to_string()))?;
            } else if !code.is_empty() {
                let (name, operands) = code.split_once(char::is_whitespace).unwrap_or((code, ""));
                let start = text.operands.len();
                for own in split_operands(operands) {
                    let own = operand(own).ok_or_else(|| Fault::Line(code.to_string()))?;
                    text.operands.push(own);
                }
                text.instructions.push(Instruction {
                    line: code,
                    name,
                    operands: start..text.operands.len(),
                });
            }
        }
        Ok(text)
    }

    /// `directive` adds the bytes of a line that writes a constant, and passes over every other
    /// directive. The answer is nothing where a constant is no number.
    fn directive(&mut self, code: &str) -> Option<()> {
        let (name, values) = code.split_once(char::is_whitespace).unwrap_or((code, ""));
        let bytes = match name {
            ".byte" => 1,
            ".short" | ".hword" => 2,
            ".long" | ".word" => 4,
            ".quad" | ".xword" => 8,
            // The alignment of a constant, so the place of the constant shows the alignment.
            ".p2align" => {
                let power = integer(values.split(',').next()?.trim())?;
                let filled = self.constants.len().next_multiple_of(1 << power);
                self.constants.resize(filled, 0);
                return Some(());
            }
            ".zero" => {
                let mut values = values.split(',').map(|value| integer(value.trim()));
                let count = values.next()??;
                let fill = values.next().unwrap_or(Some(0))?;
                let filled = self.constants.len() + usize::try_from(count).ok()?;
                self.constants.resize(filled, fill as u8);
                return Some(());
            }
            _ => return Some(()),
        };
        for value in values.split(',') {
            let value = integer(value.trim())?;
            self.constants.extend(&value.to_le_bytes()[..bytes]);
        }
        Some(())
    }

    /// `operands` returns the operands of `instruction`.
    pub(crate) fn operands(&self, instruction: &Instruction<'_>) -> &[Operand] {
        &self.operands[instruction.operands.clone()]
    }

    /// `label` returns where the label `name` stands.
    pub(crate) fn label(&self, name: &str) -> Result<Label, Fault> {
        let label = self.labels.get(name).copied();
        label.ok_or_else(|| Fault::Label(name.to_string()))
    }
}
