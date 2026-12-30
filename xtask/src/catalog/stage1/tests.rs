use super::*;
use crate::fixtures;
use sortnet_network::Pair;

/// `padded_sort` returns the stage-1 function of `form` of a sort of 3 values with a network of
/// 4: the function pads the keys to 4, sorts the padded keys, and stores the 3 values alone.
fn padded_sort(element: Element, form: Form) -> String {
    let layers = [&[(0, 2), (1, 3)][..], &[(0, 1), (2, 3)], &[(1, 2)]];
    let pairs = |layer: &[(u16, u16)]| -> Vec<Pair> {
        let pairs = layer.iter().map(|&(lo, hi)| Pair::new(lo, hi).unwrap());
        pairs.collect()
    };
    let columns = Columns::File {
        path: "data/sort-002.txt".to_string(),
    };
    let variant = Variant::new(
        Network::new(4, layers.map(pairs).to_vec()).unwrap(),
        Source::Matrix {
            columns,
            registers: 2,
            lanes: 2,
        },
    );
    let feature_sets = feature_sets_of(element);
    let candidates = Function::single_candidate(variant.clone(), feature_sets.len());
    let kind = ListingKind::Sort { element, length: 3 };
    let function = Function::base(kind, Order::Ascending, true, feature_sets, candidates);
    let text = function.stage1(&variant, form);
    let at = text.find("func.func").expect("the text holds a function");
    text[at..].trim_end().to_string() + "\n"
}

/// The drop-in form pads a masked read in the bits domain, where the read
/// of a float stays before the key map of design decision D3. Applying the map
/// twice gives the key back, so the padding of the read is the key flipped back
/// into bits, not the plain key.
#[test]
fn the_padding_bits_of_a_masked_read_map_to_the_key_that_sorts_last() {
    // A type that the hardware compares pads with an infinity, which has no key.
    let keyed = Element::ALL
        .into_iter()
        .filter(|element| element.hardware().is_none());
    for element in keyed {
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

/// The aligned form reads and stores exactly the values of the array at the 64-byte boundary
/// of design decision D6, and the filler holds the key that sorts last.
#[test]
fn a_padded_sort_stores_only_its_own_values() {
    assert_eq!(
        padded_sort(Element::I32, Form::Aligned),
        r#"func.func @sortnet_sort_i32_3_asc(%values: memref<3xi32>) {
  %c0 = arith.constant 0 : index
  %filler = arith.constant dense<2147483647> : vector<4xi32>
  %input = vector.load %values[%c0] {alignment = 64} : memref<3xi32>, vector<3xi32>
  %padded = vector.insert_strided_slice %input, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>
  %sorted_padded = sortnet.apply %padded {network = #network4, order = ascending, signedness = signed} : vector<4xi32>
  %sorted = vector.extract_strided_slice %sorted_padded {offsets = [0], sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>
  vector.store %sorted, %values[%c0] {alignment = 64} : memref<3xi32>, vector<3xi32>
  return
}
"#
    );
}

/// The drop-in form of a padded function reads and writes at the width of the
/// slice, under a mask of the length, and pads the read values up to the width of
/// the network, so the network never sees a lane the caller does not own (design
/// decisions D4 and D21). The form of a float reads and writes the bits of the values, which
/// the key map of design decision D3 takes, so the form holds no bitcast.
#[test]
fn the_drop_in_form_moves_only_the_values_of_the_slice() {
    for (element, expected) in [
        (
            Element::U32,
            r#"func.func @sortnet_sort_u32_3_asc_ptr(%values: memref<3xi32>, %length: index) {
  %c0 = arith.constant 0 : index
  %filler = arith.constant dense<-1> : vector<4xi32>
  %pad = arith.constant -1 : i32
  %mask = vector.create_mask %length : vector<3xi1>
  %input = vector.transfer_read %values[%c0], %pad, %mask {in_bounds = [true]} : memref<3xi32>, vector<3xi32>
  %padded = vector.insert_strided_slice %input, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>
  %sorted_padded = sortnet.apply %padded {network = #network4, order = ascending, signedness = unsigned} : vector<4xi32>
  %sorted = vector.extract_strided_slice %sorted_padded {offsets = [0], sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>
  vector.transfer_write %sorted, %values[%c0], %mask {in_bounds = [true]} : vector<3xi32>, memref<3xi32>
  return
}
"#,
        ),
        (
            Element::F32,
            r#"func.func @sortnet_sort_f32_3_asc_ptr(%values: memref<3xi32>, %length: index) {
  %c0 = arith.constant 0 : index
  %sign_shift = arith.constant dense<31> : vector<3xi32>
  %one = arith.constant dense<1> : vector<3xi32>
  %filler = arith.constant dense<2147483647> : vector<4xi32>
  %pad = arith.constant 2147483647 : i32
  %mask = vector.create_mask %length : vector<3xi1>
  %input_bits = vector.transfer_read %values[%c0], %pad, %mask {in_bounds = [true]} : memref<3xi32>, vector<3xi32>
  %input_sign = arith.shrsi %input_bits, %sign_shift : vector<3xi32>
  %input_flip = arith.shrui %input_sign, %one : vector<3xi32>
  %keys = arith.xori %input_bits, %input_flip : vector<3xi32>
  %padded_keys = vector.insert_strided_slice %keys, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>
  %sorted_padded_keys = sortnet.apply %padded_keys {network = #network4, order = ascending, signedness = signed} : vector<4xi32>
  %sorted_keys = vector.extract_strided_slice %sorted_padded_keys {offsets = [0], sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>
  %sorted_sign = arith.shrsi %sorted_keys, %sign_shift : vector<3xi32>
  %sorted_flip = arith.shrui %sorted_sign, %one : vector<3xi32>
  %sorted_bits = arith.xori %sorted_keys, %sorted_flip : vector<3xi32>
  vector.transfer_write %sorted_bits, %values[%c0], %mask {in_bounds = [true]} : vector<3xi32>, memref<3xi32>
  return
}
"#,
        ),
    ] {
        assert_eq!(padded_sort(element, Form::Pointer), expected);
    }
}

/// The multi form of design decision D17 sorts every array inside the body of
/// one loop, and the constants of the network stay outside the loop. The pointer arrives as
/// the static memref of the first array, because the bare-pointer calling convention passes a
/// pointer and nothing else, and the cast widens the memref to the `count * stride` values
/// that the arrays span. Each array is read and written unaligned at the offset of the array,
/// always exactly the values the array owns (design decision D4). The form of a float moves
/// floats and bitcasts, because no mask selects the lanes of the move.
#[test]
fn the_multi_form_sorts_every_array_of_its_loop() {
    for (element, expected) in [
        (
            Element::U32,
            r#"func.func @sortnet_sort_u32_3_asc_multi(%first: memref<3xi32>, %count: index, %stride: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %filler = arith.constant dense<-1> : vector<4xi32>
  %span = arith.muli %count, %stride : index
  %values = memref.reinterpret_cast %first to offset: [0], sizes: [%span], strides: [1] : memref<3xi32> to memref<?xi32>
  scf.for %array = %c0 to %count step %c1 {
    %offset = arith.muli %array, %stride : index
    %input = vector.load %values[%offset] : memref<?xi32>, vector<3xi32>
    %padded = vector.insert_strided_slice %input, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>
    %sorted_padded = sortnet.apply %padded {network = #network4, order = ascending, signedness = unsigned} : vector<4xi32>
    %sorted = vector.extract_strided_slice %sorted_padded {offsets = [0], sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>
    vector.store %sorted, %values[%offset] : memref<?xi32>, vector<3xi32>
  }
  return
}
"#,
        ),
        (
            Element::F32,
            r#"func.func @sortnet_sort_f32_3_asc_multi(%first: memref<3xf32>, %count: index, %stride: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %sign_shift = arith.constant dense<31> : vector<3xi32>
  %one = arith.constant dense<1> : vector<3xi32>
  %filler = arith.constant dense<2147483647> : vector<4xi32>
  %span = arith.muli %count, %stride : index
  %values = memref.reinterpret_cast %first to offset: [0], sizes: [%span], strides: [1] : memref<3xf32> to memref<?xf32>
  scf.for %array = %c0 to %count step %c1 {
    %offset = arith.muli %array, %stride : index
    %input = vector.load %values[%offset] : memref<?xf32>, vector<3xf32>
    %input_bits = arith.bitcast %input : vector<3xf32> to vector<3xi32>
    %input_sign = arith.shrsi %input_bits, %sign_shift : vector<3xi32>
    %input_flip = arith.shrui %input_sign, %one : vector<3xi32>
    %keys = arith.xori %input_bits, %input_flip : vector<3xi32>
    %padded_keys = vector.insert_strided_slice %keys, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>
    %sorted_padded_keys = sortnet.apply %padded_keys {network = #network4, order = ascending, signedness = signed} : vector<4xi32>
    %sorted_keys = vector.extract_strided_slice %sorted_padded_keys {offsets = [0], sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>
    %sorted_sign = arith.shrsi %sorted_keys, %sign_shift : vector<3xi32>
    %sorted_flip = arith.shrui %sorted_sign, %one : vector<3xi32>
    %sorted_bits = arith.xori %sorted_keys, %sorted_flip : vector<3xi32>
    %sorted = arith.bitcast %sorted_bits : vector<3xi32> to vector<3xf32>
    vector.store %sorted, %values[%offset] : memref<?xf32>, vector<3xf32>
  }
  return
}
"#,
        ),
    ] {
        assert_eq!(padded_sort(element, Form::Multi), expected);
    }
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
    let kept = text(DataNetwork::Selecting(selection));
    for (text, part) in [
        (
            &whole,
            "  vector.store %sorted, %values[%c0] {alignment = 64} : memref<16xi32>, vector<16xi32>\n",
        ),
        (&kept, "keeps=[12,13,14,15], upper_only=[3,6]>"),
        (
            &kept,
            "  %answer = vector.extract_strided_slice %sorted {offsets = [12], sizes = [4], strides = [1]} : vector<16xi32> to vector<4xi32>\n",
        ),
        (
            &kept,
            "  vector.store %answer, %values[%c12] : memref<16xi32>, vector<4xi32>\n",
        ),
    ] {
        assert!(text.contains(part), "{part}\n{text}");
    }
}
