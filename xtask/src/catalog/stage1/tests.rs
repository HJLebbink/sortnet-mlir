use super::*;
use crate::fixtures;
use sortnet_network::Pair;

/// A function of 3 values with a network of 4 pads the keys of the function to 4,
/// sorts the padded keys, and stores only the 3 values of the function.
fn padded_function(element: Element) -> (Function, Variant) {
    let pairs = |list: &[(u16, u16)]| -> Vec<Pair> {
        list.iter()
            .map(|&(lo, hi)| Pair::new(lo, hi).unwrap())
            .collect()
    };
    let network = Network::new(
        4,
        vec![
            pairs(&[(0, 2), (1, 3)]),
            pairs(&[(0, 1), (2, 3)]),
            pairs(&[(1, 2)]),
        ],
    )
    .unwrap();
    let variant = Variant {
        network,
        source: Source::Matrix {
            columns: Columns::File {
                path: "data/sort-002.txt".to_string(),
            },
            registers: 2,
            lanes: 2,
        },
        selection: None,
    };
    let feature_sets = feature_sets_of(element);
    let count = feature_sets.len();
    let function = Function::base(
        ListingKind::Sort { element, length: 3 },
        Order::Ascending,
        true,
        feature_sets,
        Function::single_candidate(variant.clone(), count),
    );
    (function, variant)
}

/// The drop-in form pads a masked read in the bits domain, where the read
/// of a float stays before the key map of design decision D3. Applying the map
/// twice gives the key back, so the padding of the read is the key flipped back
/// into bits, not the plain key.
#[test]
fn the_padding_bits_of_a_masked_read_map_to_the_key_that_sorts_last() {
    for element in Element::ALL {
        for order in Order::ALL {
            let bits = element.last_bits(order);
            assert_eq!(
                element.key_of(bits),
                element.last_key(order),
                "{} in {} order pads a masked read with the bits {bits}",
                element.name(),
                order.word(),
            );
        }
    }
}

/// The drop-in form of a padded function reads and writes at the width of the
/// slice, under a mask of the length, and pads the read values up to the width of
/// the network, so the network never sees a lane the caller does not own (design
/// decisions D4 and D21).
#[test]
fn the_drop_in_form_moves_only_the_values_of_the_slice() {
    let (function, variant) = padded_function(Element::U32);
    let text = function.stage1(&variant, Form::Pointer);
    assert!(text.contains(
        "func.func @sortnet_sort_u32_3_asc_ptr(%values: memref<3xi32>, %length: index) {"
    ));
    assert!(text.contains("  %mask = vector.create_mask %length : vector<3xi1>\n"));
    assert!(text.contains("  %pad = arith.constant -1 : i32\n"));
    assert!(text.contains("  %input = vector.transfer_read %values[%c0], %pad, %mask {in_bounds = [true]} : memref<3xi32>, vector<3xi32>\n"));
    assert!(text.contains("  %padded = vector.insert_strided_slice %input, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>\n"));
    assert!(text.contains("  %sorted_padded = sortnet.apply %padded {network = #network4, order = ascending, signedness = unsigned} : vector<4xi32>\n"));
    assert!(text.contains("  %sorted = vector.extract_strided_slice %sorted_padded {offsets = [0], sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>\n"));
    assert!(text.contains("  vector.transfer_write %sorted, %values[%c0], %mask {in_bounds = [true]} : vector<3xi32>, memref<3xi32>\n"));
}

/// The drop-in form of a float reads the bits of the values of the float, which
/// is what the key map of design decision D3 maps, so the form needs no bitcast at
/// either end.
#[test]
fn the_drop_in_form_of_a_float_sorts_the_bits_it_reads() {
    let (function, variant) = padded_function(Element::F32);
    let text = function.stage1(&variant, Form::Pointer);
    assert!(text.contains("  %input_bits = vector.transfer_read %values[%c0], %pad, %mask {in_bounds = [true]} : memref<3xi32>, vector<3xi32>\n"));
    assert!(text.contains("  %pad = arith.constant 2147483647 : i32\n"));
    assert!(text.contains("  %padded_keys = vector.insert_strided_slice %keys, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>\n"));
    assert!(text.contains(
        "  %sorted_keys = vector.extract_strided_slice %sorted_padded_keys {offsets = [0], \
         sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>\n"
    ));
    assert!(text.contains("  vector.transfer_write %sorted_bits, %values[%c0], %mask {in_bounds = [true]} : vector<3xi32>, memref<3xi32>\n"));
    assert!(
        !text.contains("arith.bitcast"),
        "the drop-in form reads the bits of a float, so nothing bitcasts\n{text}"
    );
}

/// The multi form of design decision D17 sorts every array inside the body of
/// one loop. The pointer arrives as the static memref of the first array,
/// because the bare-pointer calling convention passes a pointer and nothing
/// else, and the cast widens the memref to the `count * stride` values the multi
/// spans. Each array is read and written unaligned at the offset of the array,
/// always exactly the `n` values the array owns (design decision D4).
#[test]
fn the_multi_form_sorts_every_array_of_its_loop() {
    let (function, variant) = padded_function(Element::U32);
    let text = function.stage1(&variant, Form::Multi);
    assert!(
        text.contains(
            "func.func @sortnet_sort_u32_3_asc_multi(%first: memref<3xi32>, %count: index, \
             %stride: index) {\n"
        ),
        "{text}"
    );
    assert!(
        text.contains("  %span = arith.muli %count, %stride : index\n"),
        "{text}"
    );
    assert!(
        text.contains(
            "  %values = memref.reinterpret_cast %first to offset: [0], sizes: [%span], \
             strides: [1] : memref<3xi32> to memref<?xi32>\n"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "  scf.for %array = %c0 to %count step %c1 {\n    \
             %offset = arith.muli %array, %stride : index\n"
        ),
        "{text}"
    );
    assert!(
        text.contains("    %input = vector.load %values[%offset] : memref<?xi32>, vector<3xi32>\n"),
        "{text}"
    );
    assert!(
        text.contains(
            "    %padded = vector.insert_strided_slice %input, %filler {offsets = [0], \
             strides = [1]} : vector<3xi32> into vector<4xi32>\n"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "    %sorted = vector.extract_strided_slice %sorted_padded {offsets = [0], \
             sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>\n"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "    vector.store %sorted, %values[%offset] : memref<?xi32>, vector<3xi32>\n  \
             }\n  return\n}\n"
        ),
        "{text}"
    );
}

/// What the loop moves stays outside the loop: the constants of the network are
/// loop invariants, so the loop holds the load, the network, and the store
/// of one array and nothing else that the aligned form does not hold too.
#[test]
fn the_multi_form_keeps_the_constants_out_of_its_loop() {
    let (function, variant) = padded_function(Element::U32);
    let text = function.stage1(&variant, Form::Multi);
    let (_, loop_body) = text
        .split_once("scf.for %array")
        .expect("the multi form holds a loop");
    let body = loop_body
        .split_once('{')
        .unwrap()
        .1
        .split_once('}')
        .unwrap()
        .0;
    for invariant in ["%c0 = ", "%c1 = ", "%filler = ", "#network4 = "] {
        assert!(
            !body.contains(invariant),
            "the loop of the multi form recomputes {invariant}:\n{text}"
        );
    }
}

/// The multi form reads the values of an array and bitcasts the values to the
/// paired keys, the way the aligned form does: unlike the drop-in form, the multi
/// form moves exactly the values of one array rather than a masked register of
/// bits.
#[test]
fn the_multi_form_of_a_float_bitcasts_the_values_it_reads() {
    let (function, variant) = padded_function(Element::F32);
    let text = function.stage1(&variant, Form::Multi);
    assert!(
        text.contains(
            "    %input = vector.load %values[%offset] : memref<?xf32>, vector<3xf32>\n    \
             %input_bits = arith.bitcast %input : vector<3xf32> to vector<3xi32>\n"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "    %sorted = arith.bitcast %sorted_bits : vector<3xi32> to vector<3xf32>\n    \
             vector.store %sorted, %values[%offset] : memref<?xf32>, vector<3xf32>\n"
        ),
        "{text}"
    );
}

#[test]
fn a_padded_integer_sort_stores_only_its_own_values() {
    let (function, variant) = padded_function(Element::I32);
    let text = function.stage1(&variant, Form::Aligned);
    assert!(text.contains("  %filler = arith.constant dense<2147483647> : vector<4xi32>\n"));
    assert!(text.contains(
        "  %padded = vector.insert_strided_slice %input, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>\n"
    ));
    assert!(text.contains("  %sorted_padded = sortnet.apply %padded {network = #network4, order = ascending, signedness = signed} : vector<4xi32>\n"));
    assert!(text.contains(
        "  %sorted = vector.extract_strided_slice %sorted_padded {offsets = [0], sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>\n"
    ));
    assert!(text.contains(
        "vector.store %sorted, %values[%c0] {alignment = 64} : memref<3xi32>, vector<3xi32>"
    ));
}

#[test]
fn a_padded_float_sort_pads_its_keys() {
    let (function, variant) = padded_function(Element::F32);
    let text = function.stage1(&variant, Form::Aligned);
    assert!(text.contains(
        "  %padded_keys = vector.insert_strided_slice %keys, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>\n"
    ));
    assert!(text.contains("  %sorted_keys = vector.extract_strided_slice %sorted_padded_keys"));
    assert!(
        text.contains("  %sorted = arith.bitcast %sorted_bits : vector<3xi32> to vector<3xf32>\n")
    );
}

/// The three lists of a selection are permission for the pass to leave a
/// position behind (design decision D26). A list may reach a listing only with the
/// store that writes the kept positions alone: a store of the whole array
/// needs every position of every layer. `cargo xtask gen` makes both store
/// forms of one selection network, so the test checks both store forms.
#[test]
fn the_lists_of_a_selection_travel_with_the_store_of_its_kept_values() {
    let root = fixtures::root();
    let file = data::read(&root.join("data/sort-004.txt")).unwrap();
    let DataNetwork::Sorting(kept) = file.network else {
        panic!("data/sort-004.txt holds a sorting network");
    };
    let selection = kept
        .selection(NonZeroU16::new(4).unwrap(), NonZeroU16::new(4).unwrap())
        .unwrap();
    let text = |network: DataNetwork| {
        let function = Function::experiment(
            network,
            Element::U32,
            Order::Ascending,
            "select-16",
            "data/sort-004.txt".into(),
        );
        function.stage1(&function.candidates[0][0], Form::Aligned)
    };
    let whole = text(DataNetwork::Plain(selection.network().clone()));
    assert!(!whole.contains("keeps="), "{whole}");
    assert!(
        whole.contains(
            "  vector.store %sorted, %values[%c0] {alignment = 64} : memref<16xi32>, vector<16xi32>\n"
        ),
        "{whole}"
    );
    let kept = text(DataNetwork::Selecting(selection));
    assert!(
        kept.contains("keeps=[12,13,14,15], upper_only=[3,6]>"),
        "{kept}"
    );
    assert!(
        kept.contains(
            "  %answer = vector.extract_strided_slice %sorted {offsets = [12], sizes = [4], strides = [1]} : vector<16xi32> to vector<4xi32>\n"
        ),
        "{kept}"
    );
    assert!(
        kept.contains("  vector.store %answer, %values[%c12] : memref<16xi32>, vector<4xi32>\n"),
        "{kept}"
    );
}
