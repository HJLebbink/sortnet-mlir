//! Draws the compares of a network as an SVG image: one horizontal wire per
//! input, and two circles joined by a line for every compare. Each layer gets a
//! column of its own. Within a column, a compare that crosses another one steps
//! aside. A gray background marks the first layer, the third, the fifth and
//! every further odd layer, so that two neighboring layers are easy to tell
//! apart, and the number of each layer stands below its column. For a matrix
//! network, a colored band runs behind the wires of each register, and the
//! number of the register stands at its left ([`Wires::Registers`]).
//!
//! [`draw_layers`] is the entry point for a caller that holds the layers, such
//! as the layers of a network file. [`draw`] is the entry point for a caller
//! that holds one flat list: it cuts the list itself, so that every compare
//! lands in the earliest layer its two inputs allow. With [`Wires::Plain`], the
//! compares and wires of [`draw`] are byte for byte what the script
//! `sortingnetwork.py` of `github.com/brianpursley/sorting-network` printed
//! with its layout optimization. The reference files under
//! `crates/tools/sortnet-draw/tests/svg/` pin that text.

use std::fmt::Write as _;
use std::num::NonZeroU16;

use sortnet_network::Pair;

/// `DrawError` is the one way [`draw`] refuses its input.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DrawError {
    /// The height of the image comes from the inputs the compares use, so an
    /// empty list leaves it unknown.
    #[error("nothing to draw: the compares use no input, so the image has no size")]
    Empty,
}

/// The x distance, in the user units of the image, from the left edge to the
/// first column of compares, and from one column to the next.
const X_SCALE: u32 = 105;

/// The x distance a compare moves right to clear one of its column that it
/// would otherwise cross.
const X_SCALE_THIN: u32 = 35;

/// The y of the wire of input 0, and the y distance from one wire to the next.
const Y_SCALE: u32 = 60;

/// The stroke width of an input wire.
const INPUT_LINE_WIDTH: u32 = 3;

/// The stroke width of the circles and the line of a compare.
const COMPARATOR_LINE_WIDTH: u32 = 3;

/// The radius of each circle of a compare.
const COMPARATOR_RADIUS: u32 = 9;

/// The divisor that turns the user units of the picture into the size the
/// image reports for itself.
const REDUCE: u32 = 3;

/// The opacity of the black that shades every odd layer. Shading rather than
/// a solid gray keeps the color of a register band visible beneath it.
const LAYER_SHADE: &str = "0.08";

/// How far the background of a layer reaches beyond its leftmost and its
/// rightmost compare: half the distance between two columns, rounded down.
const LAYER_MARGIN: u32 = X_SCALE / 2;

/// The font size of the layer numbers and the register numbers.
const NUMBER_SIZE: u32 = 36;

/// The colors of the register bands: the first for register 0, 2, 4 and so
/// on, the second for register 1, 3, 5 and so on.
const REGISTER_FILLS: [&str; 2] = ["#dbe8f5", "#fbe6c8"];

/// The width of the margin at the left that holds the register numbers.
const REGISTER_LABEL_WIDTH: u32 = X_SCALE;

/// `Wires` says whether [`draw`] marks the registers of a matrix network
/// (`docs/design-rules.md` rule 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wires {
    /// The wires lie on a white background.
    Plain,
    /// The wires form one group per register, of `lanes` wires each. A colored
    /// band runs behind each group, and the number of the register stands in a
    /// margin at its left. Input `r * lanes + l` is lane `l` of register `r`, the
    /// numbering `SortingNetwork::matrix` builds.
    Registers {
        /// The number of lanes of one register.
        lanes: NonZeroU16,
    },
}

/// `wire_y` returns the height of the wire of `input`.
fn wire_y(input: u16) -> u32 {
    Y_SCALE + u32::from(input) * Y_SCALE
}

/// `draw` returns the SVG text of `compares`, with the registers marked as
/// `wires` says. It cuts the list into layers itself, and draws each layer in a
/// column of its own, placing the compares within a column so that ones that
/// would cross step aside for one another. The cut can use fewer columns than a
/// network file states, because it moves each compare as early as its two inputs
/// allow. A caller that holds a network calls [`draw_layers`] instead, so that
/// the columns are the layers of the file.
/// Every compare names its smaller position first, which [`Pair`] guarantees.
///
/// The text is one line and ends without a newline. It fails with
/// [`DrawError::Empty`] when `compares` is empty, because then no compare
/// names an input for the image to span.
pub fn draw(compares: &[Pair], wires: Wires) -> Result<String, DrawError> {
    draw_layers(&greedy_layers(compares), wires)
}

/// `draw_layers` returns the SVG text of `layers`, with the registers marked as
/// `wires` says. Each layer becomes one column, so the columns are the caller's
/// and not a regrouping of the compares. A caller that holds a network wants
/// this: its picture then agrees with the layer count in the header of the file
/// it read.
///
/// The compares within a column are placed so that ones that would cross step
/// aside for one another. An empty layer holds nothing and takes a column of its
/// own, which also decides which later columns are shaded and what number each
/// one carries. Every compare names its smaller position first, which [`Pair`]
/// guarantees. The text is one line and ends without a newline. It fails with
/// [`DrawError::Empty`] when no layer holds a compare, because then no compare
/// names an input for the image to span.
pub fn draw_layers(layers: &[Vec<Pair>], wires: Wires) -> Result<String, DrawError> {
    let Some(last_input) = layers.iter().flatten().map(|compare| compare.hi()).max() else {
        return Err(DrawError::Empty);
    };
    // The wires and the compares start right of the register numbers.
    let left = match wires {
        Wires::Plain => 0,
        Wires::Registers { .. } => REGISTER_LABEL_WIDTH,
    };

    let mut paths = String::new();
    // The x of the leftmost and of the rightmost compare of every column drawn
    // so far.
    let mut columns: Vec<(u32, u32)> = Vec::new();
    let mut column_start = left + X_SCALE;
    for layer in layers {
        if let Some(&(_, previous_right)) = columns.last() {
            column_start = previous_right + X_SCALE;
        }
        // The compares of this column drawn so far, each with its x position.
        let mut column: Vec<(Pair, u32)> = Vec::new();
        for compare in order_within_layer(layer) {
            // A compare that crosses one of the column steps aside for each of
            // them in turn, in the order they joined.
            let mut x = column_start;
            for &(other, other_x) in &column {
                if other_x >= x && crosses(compare, other) {
                    x = other_x + X_SCALE_THIN;
                }
            }
            // The circles sit on the two wires the compare joins, and the line
            // between them starts at the center of the first circle.
            let y_lo = wire_y(compare.lo());
            let y_hi = wire_y(compare.hi());
            let diameter = 2 * COMPARATOR_RADIUS;
            let arc = format!(
                "a{COMPARATOR_RADIUS} {COMPARATOR_RADIUS} 0 1 1 {diameter} 0\
                 a{COMPARATOR_RADIUS} {COMPARATOR_RADIUS} 0 1 1-{diameter} 0z"
            );
            // Writing to a String cannot fail.
            let _ = write!(
                paths,
                "M{} {y_lo}{arc}m{COMPARATOR_RADIUS} 0V{y_hi}m-{COMPARATOR_RADIUS} 0{arc}",
                x - COMPARATOR_RADIUS,
            );
            column.push((compare, x));
        }
        let right = column
            .iter()
            .fold(column_start, |widest, &(_, x)| widest.max(x));
        columns.push((column_start, right));
    }

    // The picture spans the wire of every input, from input 0 to the highest
    // one a compare uses, then a row for the layer numbers and an empty row.
    // Its width ends one column distance after the start of the last column.
    let width = column_start + X_SCALE;
    let numbers_y = wire_y(last_input) + Y_SCALE;
    let height = numbers_y + Y_SCALE;
    let mut lines = String::new();
    for input in 0..=last_input {
        // Writing to a String cannot fail.
        let _ = write!(lines, "M{left} {}H{width}", wire_y(input));
    }

    // The band of a register runs across the whole picture, from half a row
    // above its first wire to half a row below its last one. Its number stands
    // in the middle of the margin, feature set with the middle of the band.
    let mut bands = [String::new(), String::new()];
    let mut numbers = String::new();
    if let Wires::Registers { lanes } = wires {
        let lanes = lanes.get();
        for register in 0..=last_input / lanes {
            let first = register * lanes;
            let last = first.saturating_add(lanes - 1).min(last_input);
            let (top, bottom) = (wire_y(first) - Y_SCALE / 2, wire_y(last) + Y_SCALE / 2);
            // Writing to a String cannot fail.
            let _ = write!(
                bands[usize::from(register % 2)],
                "M0 {top}H{width}V{bottom}H0z"
            );
            let _ = write!(
                numbers,
                "<text x='{}' y='{}'>{register}</text>",
                left / 2,
                (top + bottom) / 2
            );
        }
    }
    let mut band_elements = String::new();
    for (fill, band) in REGISTER_FILLS.iter().zip(&bands) {
        if !band.is_empty() {
            // Writing to a String cannot fail.
            let _ = write!(band_elements, "<path fill='{fill}' d='{band}'/>");
        }
    }

    // The background of every odd layer runs from half a row above the first
    // wire to half a row below the last one. It stops at the right edge of the
    // picture, which a last layer with compares stepped aside can reach.
    let (top, bottom) = (Y_SCALE / 2, wire_y(last_input) + Y_SCALE / 2);
    let mut backgrounds = String::new();
    for &(leftmost, rightmost) in columns.iter().step_by(2) {
        let left = leftmost - LAYER_MARGIN;
        let right = (rightmost + LAYER_MARGIN).min(width);
        // Writing to a String cannot fail.
        let _ = write!(backgrounds, "M{left} {top}H{right}V{bottom}H{left}z");
    }

    // The number of each layer, counted from 1, sits below the middle of its
    // column.
    for (index, &(leftmost, rightmost)) in columns.iter().enumerate() {
        // Writing to a String cannot fail.
        let _ = write!(
            numbers,
            "<text x='{}' y='{numbers_y}'>{}</text>",
            (leftmost + rightmost) / 2,
            index + 1
        );
    }

    Ok(format!(
        "<?xml version='1.0' encoding='utf-8'?><!DOCTYPE svg><svg \
         width='{shown_width}' height='{shown_height}' viewBox='0 0 {width} {height}' \
         xmlns='http://www.w3.org/2000/svg'>\
         <rect width='{width}' height='{height}' fill='#fff'/>{band_elements}\
         <path fill='#000' fill-opacity='{LAYER_SHADE}' d='{backgrounds}'/>\
         <path style='stroke:#000;stroke-width:{COMPARATOR_LINE_WIDTH};fill:#000' d='{paths}'/>\
         <path style='stroke:#000;stroke-width:{INPUT_LINE_WIDTH}' d='{lines}'/>\
         <g font-family='sans-serif' font-size='{NUMBER_SIZE}' text-anchor='middle' \
         dominant-baseline='central'>{numbers}</g></svg>",
        shown_width = reported(width),
        shown_height = reported(height),
    ))
}

/// `reported` returns a length as the image states it: the user units divided
/// by [`REDUCE`], printed with a fraction, so a whole number keeps a trailing
/// `.0`.
fn reported(length: u32) -> String {
    let text = format!("{}", f64::from(length) / f64::from(REDUCE));
    if text.contains('.') {
        text
    } else {
        format!("{text}.0")
    }
}

/// `greedy_layers` cuts the compares into layers, the compares that can run at
/// the same depth, and returns them for [`draw`]. Each compare goes into the
/// first layer after the last one that uses either of its inputs, so a compare
/// always lands after every earlier compare it shares an input with. Within a
/// layer, the compares keep the order of the list. The cut never uses more
/// layers than the list needs, and it can use fewer than a file states.
fn greedy_layers(compares: &[Pair]) -> Vec<Vec<Pair>> {
    // `free_from[i]` is the first layer in which input `i` is not used yet.
    let mut free_from: Vec<usize> = Vec::new();
    let mut layers: Vec<Vec<Pair>> = Vec::new();
    for &compare in compares {
        let (lo, hi) = (usize::from(compare.lo()), usize::from(compare.hi()));
        if free_from.len() <= hi {
            free_from.resize(hi + 1, 0);
        }
        let layer = free_from[lo].max(free_from[hi]);
        if layer == layers.len() {
            layers.push(Vec::new());
        }
        layers[layer].push(compare);
        free_from[lo] = layer + 1;
        free_from[hi] = layer + 1;
    }
    layers
}

/// `order_within_layer` orders the compares of one layer, whose members share
/// no input, so that the ones crossing the fewest others lead. Of those it
/// takes the one that spans the most inputs, and of those again the one whose
/// smaller position is lowest.
fn order_within_layer(layer: &[Pair]) -> Vec<Pair> {
    let mut left: Vec<Pair> = layer.to_vec();
    // The counts are taken over the whole layer and never updated: a compare
    // is placed against the layer as it was, not against what is left of it.
    let mut crossings: Vec<usize> = left
        .iter()
        .map(|&compare| {
            left.iter()
                .filter(|&&other| crosses(compare, other))
                .count()
        })
        .collect();
    let mut order = Vec::with_capacity(layer.len());
    while !left.is_empty() {
        let fewest = *crossings
            .iter()
            .min()
            .expect("the layer holds a compare, so it holds a crossing count");
        let mut candidates: Vec<usize> = (0..left.len())
            .filter(|&at| crossings[at] == fewest)
            .collect();
        if candidates.len() > 1 {
            let widest = candidates
                .iter()
                .map(|&at| span(left[at]))
                .max()
                .expect("the candidates hold a compare");
            candidates.retain(|&at| span(left[at]) == widest);
        }
        // An empty `candidates` is impossible: the compare with the fewest
        // crossings is in it.
        let chosen = candidates
            .into_iter()
            .min_by_key(|&at| left[at].lo())
            .expect("a compare has the fewest crossings");
        order.push(left[chosen]);
        // Both lists lose the same compare, so their entries stay in step.
        left.remove(chosen);
        crossings.remove(chosen);
    }
    order
}

/// `span` returns how far apart the two positions of a compare are.
fn span(compare: Pair) -> u16 {
    compare.hi() - compare.lo()
}

/// `crosses` is true when a position of one compare lies strictly between the
/// two positions of the other, so the two lines would run over each other
/// without sharing a wire. Two compares that share a position do not cross.
fn crosses(first: Pair, second: Pair) -> bool {
    let (a, b) = (u32::from(first.lo()), u32::from(first.hi()));
    let (c, d) = (u32::from(second.lo()), u32::from(second.hi()));
    (a < c && c < b) || (a < d && d < b) || (c < a && a < d) || (c < b && b < d)
}
