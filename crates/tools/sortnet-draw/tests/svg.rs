//! The drawing of a network as an SVG image. Its compares and wires are
//! compared byte for byte with the text that `sortingnetwork.py` of
//! `github.com/brianpursley/sorting-network` printed for the same compares with
//! its layout optimization. The gray backgrounds of the odd layers and the
//! layer numbers are additions, and the picture is one row taller for the
//! numbers. `tests/svg/` holds the text of the script for four inputs.

use std::num::NonZeroU16;
use std::path::PathBuf;

use sortnet_draw::{DrawError, Wires, draw_layers};
use sortnet_network::{Network, Pair};
use sortnet_testkit::data;

fn folder(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(name)
}

/// The SVG text the script printed for one case, named after the file that
/// holds it without its extension.
fn reference(name: &str) -> String {
    let path = folder("tests/svg").join(format!("{name}.svg"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn pair(lo: u16, hi: u16) -> Pair {
    Pair::new(lo, hi).expect("a compare has its smaller position first")
}

/// The start of the element that holds the gray backgrounds of the odd layers.
const BACKGROUNDS: &str = "<path fill='#000' fill-opacity='0.08' d='";

/// The path data of the gray backgrounds in `image`: one closed rectangle,
/// starting with `M`, per odd layer.
fn backgrounds(image: &str) -> &str {
    let start = image
        .find(BACKGROUNDS)
        .expect("the image holds the backgrounds")
        + BACKGROUNDS.len();
    let length = image[start..]
        .find('\'')
        .expect("the path data ends with a quote");
    &image[start..start + length]
}

/// The start of the element that holds the compares. The element of the wires
/// follows it.
const COMPARES: &str = "<path style='stroke:#000;stroke-width:3;fill:#000'";

/// The elements of the compares and of the wires in `image`, which fix where
/// every compare and every wire is drawn.
fn compares_and_wires(image: &str) -> &str {
    let start = image.find(COMPARES).expect("the image holds the compares");
    let end = image
        .find("<g ")
        .or_else(|| image.find("</svg>"))
        .expect("the image ends");
    &image[start..end]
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

/// The port draws the compares and wires of `compares` the way the script did.
fn assert_draws(name: &str, compares: &[Pair]) {
    let drawn = draw(compares);
    assert_eq!(
        compares_and_wires(&drawn),
        compares_and_wires(&reference(name)),
        "{name} does not match the script"
    );
}

/// The layer numbers in `image`, in the order they are drawn.
fn layer_numbers(image: &str) -> Vec<String> {
    image
        .split("<text ")
        .skip(1)
        .map(|text| {
            let start = text.find('>').expect("a number follows its attributes") + 1;
            let end = text.find("</text>").expect("a number ends");
            text[start..end].to_string()
        })
        .collect()
}

/// The compares of `issue2.in.txt`: not a sorting network, and two of them
/// share an input inside one line, which is what starts a new layer.
fn issue2() -> Vec<Pair> {
    vec![pair(2, 5), pair(0, 1), pair(4, 5), pair(0, 3)]
}

/// The compares of `pr7.in.txt`: not a sorting network, and every one of them
/// crosses the ones before it, which is what steps a compare aside.
fn pr7() -> Vec<Pair> {
    vec![pair(0, 2), pair(1, 5), pair(3, 4)]
}

#[test]
fn a_network_from_data_files_draws_like_the_script() {
    for stem in ["sort-004", "sort-016"] {
        let compares = data::compares(&format!("{stem}.txt"));
        assert_draws(stem, &compares);
    }
}

#[test]
fn compares_that_share_a_position_draw_like_the_script() {
    for (stem, compares) in [("issue2", issue2()), ("pr7", pr7())] {
        assert_draws(stem, &compares);
    }
}

/// The text one compare contributes to the image: two circles, each on the
/// wire of one of its positions, joined by a line. The two wires fix it, so
/// counting it counts the compares of the list that the drawing holds.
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

#[test]
fn the_first_layer_and_every_second_layer_after_it_get_a_gray_background() {
    for (compares, layers) in with_layers() {
        let drawn = draw(&compares);
        assert_eq!(
            backgrounds(&drawn).matches('M').count(),
            layers.div_ceil(2),
            "a network of {layers} layers gets one background per odd layer"
        );
    }
}

#[test]
fn every_layer_has_its_number_below_it() {
    for (compares, layers) in with_layers() {
        let drawn = draw(&compares);
        let expected: Vec<String> = (1..=layers).map(|layer| layer.to_string()).collect();
        assert_eq!(layer_numbers(&drawn), expected, "{drawn}");
    }
}

/// Three lists of compares, each with its number of layers. issue2 has 2
/// layers and pr7 has 1. data/sort-016.txt has 9 layers, and none of its
/// compares could move to an earlier one.
fn with_layers() -> [(Vec<Pair>, usize); 3] {
    [
        (issue2(), 2),
        (pr7(), 1),
        (data::compares("sort-016.txt"), 9),
    ]
}

#[test]
fn every_register_gets_a_colored_band_and_its_number_at_the_left() {
    // Inputs 0 and 1 form register 0, with wires at 60 and 120. Inputs 2 and 3
    // form register 1, with wires at 180 and 240. A band reaches half a row
    // past the wires of its register, and the two registers get two colors.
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

/// A file can keep three compares that share no input in three layers of its
/// own, and each layer of the caller becomes a column. A cut that moves each compare as
/// early as the two inputs of the compare allow would draw one column.
#[test]
fn the_layers_of_the_caller_are_the_columns() {
    let layers = [vec![pair(0, 1)], vec![pair(2, 3)], vec![pair(4, 5)]];
    let drawn = draw_layers(&layers, Wires::Plain).expect("the layers hold a compare");
    assert_eq!(layer_numbers(&drawn), ["1", "2", "3"], "{drawn}");
    // The first and the third column are the odd ones, so two are shaded.
    assert_eq!(backgrounds(&drawn).matches('M').count(), 2, "{drawn}");
}

/// The columns of a drawn file are the layers of the file, so the numbers below
/// the picture agree with the layer count the header states. A cut that moved a
/// compare into an earlier layer would drop a column, and the picture would then
/// show fewer layers than its own file claims.
#[test]
fn a_drawn_file_gets_one_column_per_layer_of_the_file() {
    for stem in ["sort-004", "sort-008", "sort-016"] {
        let layers = data::layers(&format!("{stem}.txt"));
        let drawn = draw_layers(&layers, Wires::Plain).expect("the file holds a compare");
        let expected: Vec<String> = (1..=layers.len()).map(|layer| layer.to_string()).collect();
        assert_eq!(
            layer_numbers(&drawn),
            expected,
            "{stem} does not draw one column per layer of the file"
        );
    }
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
    assert_eq!(draw_layers(&[], Wires::Plain), Err(DrawError::Empty));
    assert_eq!(
        draw_layers(&[vec![], vec![]], Wires::Plain),
        Err(DrawError::Empty)
    );
}
