//! The drawing of a network as an SVG image. The compares and wires of the drawing are
//! compared byte for byte with the text that `sortingnetwork.py` of
//! `github.com/brianpursley/sorting-network` printed for the same compares with
//! the layout optimization of the script. The gray backgrounds of the odd layers and the
//! layer numbers are additions, and the picture is one row taller for the
//! numbers. `tests/svg/` holds the text of the script for four inputs.

use std::num::NonZeroU16;
use std::path::Path;

use sortnet_draw::{DrawError, Wires, draw_layers};
use sortnet_network::{Network, Pair};
use sortnet_testkit::data::{self, pair};

/// `reference` returns the SVG text the script printed for one case, named after the file
/// that holds the text without the extension of the file.
fn reference(name: &str) -> String {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/svg");
    let path = folder.join(format!("{name}.svg"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The start of the element that holds the gray backgrounds of the odd layers.
const BACKGROUNDS: &str = "<path fill='#000' fill-opacity='0.08' d='";

/// The path data of the gray backgrounds in `image`: one closed rectangle,
/// starting with `M`, per odd layer.
fn backgrounds(image: &str) -> &str {
    let (_, data) = image
        .split_once(BACKGROUNDS)
        .expect("the image holds the backgrounds");
    data.split('\'').next().unwrap_or_default()
}

/// The start of the element that holds the compares. The element of the wires
/// follows the element of the compares.
const COMPARES: &str = "<path style='stroke:#000;stroke-width:3;fill:#000'";

/// The elements of the compares and of the wires in `image`, which fix where
/// every compare and every wire is drawn.
fn compares_and_wires(image: &str) -> &str {
    let start = image.find(COMPARES).expect("the image holds the compares");
    let end = image.find("<g ").or_else(|| image.find("</svg>"));
    &image[start..end.expect("the image ends")]
}

/// The picture of a flat list of compares, whose every compare stands in the earliest layer
/// that the two inputs of the compare allow.
fn draw(compares: &[Pair]) -> String {
    let inputs = compares.iter().map(|pair| pair.hi() + 1).max().unwrap_or(0);
    let network = Network::from_compares(inputs, compares.iter().copied()).expect("a network");
    let layers: Vec<Vec<Pair>> = network
        .layers()
        .iter()
        .map(|layer| layer.pairs().to_vec())
        .collect();
    draw_layers(&layers, Wires::Plain).expect("the list holds a compare")
}

/// `has_layers` checks that `image` holds the number of each of the `layers` layers in order,
/// and one gray background for the first layer and every second layer behind the first.
fn has_layers(image: &str, layers: usize) {
    let numbers = image.split("<text ").skip(1);
    let numbers: Vec<&str> = numbers
        .filter_map(|text| text.split(['>', '<']).nth(1))
        .collect();
    let expected: Vec<String> = (1..=layers).map(|layer| layer.to_string()).collect();
    assert_eq!(numbers, expected, "{image}");
    let shaded = backgrounds(image).matches('M').count();
    assert_eq!(shaded, layers.div_ceil(2), "{image}");
}

/// The compares of `issue2.in.txt`: not a sorting network, and two compares
/// share an input inside one line, which is what starts a new layer.
fn issue2() -> Vec<Pair> {
    vec![pair(2, 5), pair(0, 1), pair(4, 5), pair(0, 3)]
}

/// The compares of `pr7.in.txt`: not a sorting network, and every compare
/// crosses an earlier compare, which is what steps a compare aside.
fn pr7() -> Vec<Pair> {
    vec![pair(0, 2), pair(1, 5), pair(3, 4)]
}

/// Two networks of `data/`, compares that share a position, and compares that cross.
#[test]
fn every_reference_draws_like_the_script() {
    for (name, compares) in [
        ("sort-004", data::compares("sort-004.txt")),
        ("sort-016", data::compares("sort-016.txt")),
        ("issue2", issue2()),
        ("pr7", pr7()),
    ] {
        assert_eq!(
            compares_and_wires(&draw(&compares)),
            compares_and_wires(&reference(name)),
            "{name} does not match the script"
        );
    }
}

/// `shape` returns the text one compare contributes to the image: two circles, each on the
/// wire of one of the positions of the compare, joined by a line. The two wires fix the shape, so
/// counting the shape counts the compares of the list that the drawing holds.
fn shape(compare: Pair) -> String {
    let wire = |position: u16| 60 + u32::from(position) * 60;
    let (y_lo, y_hi) = (wire(compare.lo()), wire(compare.hi()));
    format!("{y_lo}a9 9 0 1 1 18 0a9 9 0 1 1-18 0zm9 0V{y_hi}m-9 0a9 9 0 1 1 18 0a9 9 0 1 1-18 0z")
}

#[test]
fn the_drawing_holds_every_compare_of_the_list_once() {
    for compares in [issue2(), pr7(), data::compares("sort-016.txt")] {
        let drawn = draw(&compares);
        assert_eq!(
            drawn.matches("m9 0V").count(),
            compares.len(),
            "the drawing does not hold one line per compare"
        );
        for &compare in &compares {
            let in_list = compares.iter().filter(|&&other| other == compare).count();
            assert_eq!(
                drawn.matches(&shape(compare)).count(),
                in_list,
                "the drawing loses or adds the compare {compare:?}"
            );
        }
    }
}

/// The columns of a picture are the layers of the caller, so the numbers below the picture agree
/// with the layer count in the header of a file. A file can keep three compares that share no
/// input in three layers. A cut that moves each compare as early as the two inputs of the
/// compare allow would draw one column.
#[test]
fn every_layer_of_the_caller_is_a_numbered_column() {
    // issue2 has two layers, because two compares share an input, and pr7 has one.
    has_layers(&draw(&issue2()), 2);
    has_layers(&draw(&pr7()), 1);
    let three = vec![vec![pair(0, 1)], vec![pair(2, 3)], vec![pair(4, 5)]];
    let files =
        ["sort-004", "sort-008", "sort-016"].map(|stem| data::layers(&format!("{stem}.txt")));
    for layers in files.into_iter().chain([three]) {
        let drawn = draw_layers(&layers, Wires::Plain).expect("the layers hold a compare");
        has_layers(&drawn, layers.len());
    }
}

#[test]
fn every_register_gets_a_colored_band_and_its_number_at_the_left() {
    // Inputs 0 and 1 form register 0, with wires at 60 and 120. Inputs 2 and 3
    // form register 1, with wires at 180 and 240. A band reaches half a row
    // past the wires of the register, and the two registers get two colors.
    // The wires start right of the margin of 105 that holds the numbers.
    let lanes = NonZeroU16::new(2).expect("2 is not zero");
    let drawn = draw_layers(&[vec![pair(0, 3), pair(1, 2)]], Wires::Registers { lanes })
        .expect("the list holds a compare");
    for (fill, top, bottom) in [("#dbe8f5", 30, 150), ("#fbe6c8", 150, 270)] {
        let band = format!("<path fill='{fill}' d='M0 {top}H");
        assert!(drawn.contains(&band), "no band {band}: {drawn}");
        assert!(drawn.contains(&format!("V{bottom}H0z")), "{drawn}");
    }
    for (register, y) in [(0, 90), (1, 210)] {
        let number = format!("<text x='52' y='{y}'>{register}</text>");
        assert!(drawn.contains(&number), "no number {number}: {drawn}");
    }
    assert_eq!(drawn.matches("M105 ").count(), 4, "one wire per input");
}

/// The last layer of a selection network joins two candidates with compares that all cross
/// one another, so each compare steps aside for the compares before. The picture spans every
/// compare of such a last column.
#[test]
fn the_picture_spans_a_last_column_whose_compares_all_step_aside() {
    let join: Vec<Pair> = (0..8).map(|at| pair(at, 15 - at)).collect();
    let drawn = draw_layers(&[join], Wires::Plain).expect("the layer holds a compare");
    let after = |text: &str, mark: &str| -> u32 {
        let start = text.find(mark).expect("the image holds the mark") + mark.len();
        let digits: String = text[start..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        digits.parse().expect("a number follows the mark")
    };
    let width = after(&drawn, "viewBox='0 0 ");
    // A compare starts at the left edge of a circle of radius 9.
    let rightmost = drawn[drawn.find(COMPARES).expect("the image holds the compares")..]
        .split('M')
        .skip(1)
        .take(8)
        .map(|compare| after(compare, "") + 2 * 9)
        .max()
        .expect("the layer holds a compare");
    assert_eq!(rightmost, 105 + 7 * 35 + 9, "{drawn}");
    assert!(
        rightmost < width,
        "{rightmost} lies outside {width}: {drawn}"
    );
}

/// The height comes from the inputs the compares use, so layers that hold no
/// compare at all leave the image without a size.
#[test]
fn no_layer_holding_a_compare_leaves_nothing_to_draw() {
    for layers in [&[][..], &[vec![], vec![]]] {
        assert_eq!(draw_layers(layers, Wires::Plain), Err(DrawError::Empty));
    }
}
