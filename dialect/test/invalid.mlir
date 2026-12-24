// Each broken network or op fails with the message that names the broken rule.
// A valid case sits beside several broken cases, so the reader sees where the
// rule stops. The lowering pass runs too, so one run checks two kinds of rule:
// the verifier stops a chunk that holds a broken op before the pass reads the
// chunk, and the pass answers for the rules of what the pass lowers.

// RUN: sortnet-opt %s --sortnet-to-vector -split-input-file -verify-diagnostics

func.func @pair_order(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{pair (2,1) in layer 1 does not have its first position below its second}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(2,1)]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @out_of_range(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{position 4 in layer 1 is not below the input count 4}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(1,4)]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @repeated(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{position 1 appears twice in layer 1}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1),(1,3)]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @empty_layer(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{layer 2 holds no pair}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1)], []>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @width(%values: vector<8xi32>) -> vector<8xi32> {
  // expected-error @+1 {{'sortnet.apply' op has a network of 4 inputs, but its vector holds 8 values}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1)]>, order = ascending, signedness = signed} : vector<8xi32>
  return %sorted : vector<8xi32>
}

// -----

func.func @order(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+2 {{expected ::mlir::sortnet::Order to be one of: ascending, descending}}
  // expected-error @+1 {{failed to parse Sortnet_OrderAttr}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1)]>, order = upward, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @signedness(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+2 {{expected ::mlir::sortnet::Signedness to be one of: signed, unsigned}}
  // expected-error @+1 {{failed to parse Sortnet_SignednessAttr}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1)]>, order = ascending, signedness = positive} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @expect(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+2 {{expected ::mlir::sortnet::Expect to be one of: sorted}}
  // expected-error @+1 {{failed to parse Sortnet_ExpectAttr}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1)]>, order = ascending, signedness = signed, expect = ordered} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @scalable(%values: vector<[4]xi32>) -> vector<[4]xi32> {
  // expected-error @+1 {{operand #0 must be}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1)]>, order = ascending, signedness = signed} : vector<[4]xi32>
  return %sorted : vector<[4]xi32>
}

// -----

func.func @kept_out_of_range(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{keeps names 4, which is not below the count 4}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], keeps=[4], upper_only=[1]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @kept_out_of_order(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{keeps names 3 out of order}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], keeps=[3,3], upper_only=[1]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @one_sided_without_keeps(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{names layers that need only one side of a pair without naming any kept position}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], upper_only=[1]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @one_sided_layer_missing(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{upper_only names 7, which is not below the count 3}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], keeps=[3], upper_only=[7]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @one_sided_out_of_order(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{upper_only names 1 out of order}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], keeps=[3], upper_only=[2,1]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @both_sides(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{layer 1 is named by upper_only and by lower_only}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], keeps=[3], upper_only=[1], lower_only=[1]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// A layer that needs one side only makes a claim about the rest of the network,
// and a pass writes code on the strength of the claim, so the attribute checks
// the claim. The two cases below break the claim: layer 1 reads position 0,
// which the pair (0,2) of layer 0 leaves behind, and the last layer reads
// position 1, which the pair (0,1) of layer 1 leaves behind.

// -----

func.func @upper_claim_that_is_false(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{upper_only names layer 0, but something after that layer reads position 0 of its pair (0,2)}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], keeps=[3], upper_only=[0]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @lower_claim_that_is_false(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{lower_only names layer 1, but something after that layer reads position 1 of its pair (0,1)}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], keeps=[0], lower_only=[1]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// The payload travels with the keys through every compare, so the two vectors
// hold an equal number of values. The element widths may differ: a payload of
// bytes beside keys of doublewords is the cheaper argsort (design decision D18).

// -----

func.func @payload_of_another_length(%keys: vector<4xi32>,
                                     %index: vector<8xi8>)
    -> (vector<4xi32>, vector<8xi8>) {
  // expected-error @+1 {{'sortnet.apply' op carries a payload of 8 values, but its keys hold 4 values}}
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xi32>, vector<8xi8>
  return %sorted, %carried : vector<4xi32>, vector<8xi8>
}

// -----

func.func @payload_of_the_same_length(%keys: vector<4xi32>,
                                      %index: vector<4xi8>)
    -> (vector<4xi32>, vector<4xi8>) {
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xi32>, vector<4xi8>
  return %sorted, %carried : vector<4xi32>, vector<4xi8>
}

// The type list after the colon names the operands: the keys, plus the payload
// when the op carries one. The first two cases below spell the list and the
// operands apart, and the third case lacks the operand behind the comma. The
// printer can never produce the three texts.

// -----

func.func @a_payload_type_without_an_operand(%keys: vector<4xi32>)
    -> vector<4xi32> {
  // expected-error @+1 {{operation defines 2 results but was provided 1 to bind}}
  %sorted = sortnet.apply %keys {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xi32>, vector<4xi8>
  return %sorted : vector<4xi32>
}

// -----

func.func @a_payload_operand_without_a_type(%keys: vector<4xi32>,
                                            %index: vector<4xi8>)
    -> vector<4xi32> {
  // expected-error @+1 {{number of operands and types do not match: got 1 operands and 0 types}}
  %sorted = sortnet.apply %keys, %index {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @a_comma_without_a_payload(%keys: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{expected SSA operand}}
  %sorted = sortnet.apply %keys, {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// The second result holds the payload reordered by the compares of the keys, so
// the second result holds what the payload holds. The text form takes both
// result types from the operands, which is why the cases below name the op in
// the generic form: the generic form is the single form that can spell the
// payload and the carried answer apart.

// -----

func.func @carried_of_another_type(%keys: vector<4xi32>, %index: vector<4xi8>)
    -> (vector<4xi32>, vector<4xi16>) {
  // expected-error @+1 {{'sortnet.apply' op returns a carried vector of 'vector<4xi16>', but its payload is 'vector<4xi8>'}}
  %sorted, %carried = "sortnet.apply"(%keys, %index) <{network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = #sortnet<order ascending>, signedness = #sortnet<signedness signed>}> : (vector<4xi32>, vector<4xi8>) -> (vector<4xi32>, vector<4xi16>)
  return %sorted, %carried : vector<4xi32>, vector<4xi16>
}

// -----

func.func @carried_of_the_payload_type(%keys: vector<4xi32>,
                                       %index: vector<4xi8>)
    -> (vector<4xi32>, vector<4xi8>) {
  %sorted, %carried = "sortnet.apply"(%keys, %index) <{network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = #sortnet<order ascending>, signedness = #sortnet<signedness signed>}> : (vector<4xi32>, vector<4xi8>) -> (vector<4xi32>, vector<4xi8>)
  return %sorted, %carried : vector<4xi32>, vector<4xi8>
}

// The payload and the reordered payload come together: an apply either sorts the
// keys alone or carries one payload beside the keys and returns the payload
// reordered.

// -----

func.func @payload_without_an_answer(%keys: vector<4xi32>, %index: vector<4xi8>)
    -> vector<4xi32> {
  // expected-error @+1 {{'sortnet.apply' op carries a payload without returning a carried vector}}
  %sorted = "sortnet.apply"(%keys, %index) <{network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = #sortnet<order ascending>, signedness = #sortnet<signedness signed>}> : (vector<4xi32>, vector<4xi8>) -> (vector<4xi32>)
  return %sorted : vector<4xi32>
}

// -----

func.func @an_answer_without_a_payload(%keys: vector<4xi32>)
    -> (vector<4xi32>, vector<4xi8>) {
  // expected-error @+1 {{'sortnet.apply' op returns a carried vector without a payload}}
  %sorted, %carried = "sortnet.apply"(%keys) <{network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = #sortnet<order ascending>, signedness = #sortnet<signedness signed>}> : (vector<4xi32>) -> (vector<4xi32>, vector<4xi8>)
  return %sorted, %carried : vector<4xi32>, vector<4xi8>
}

// The decision that moves a carried value compares the keys as integers. A float
// layer takes the hardware minimum and maximum of the float type. The two
// instructions answer with the second source for both results of a pair that
// holds a NaN or two zeros of opposite sign, so a float sort keeps every value
// only under the promise of design decision D3. A carried value beside a float
// key can carry no such promise (design decision D18).

// -----

func.func @payload_beside_float_keys(%keys: vector<4xf32>, %index: vector<4xi32>)
    -> (vector<4xf32>, vector<4xi32>) {
  // expected-error @+1 {{'sortnet.apply' op does not lower a payload beside keys of floats}}
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xf32>, vector<4xi32>
  return %sorted, %carried : vector<4xf32>, vector<4xi32>
}

// -----

func.func @payload_beside_integer_keys(%keys: vector<4xi32>, %index: vector<4xi32>)
    -> (vector<4xi32>, vector<4xi32>) {
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xi32>, vector<4xi32>
  return %sorted, %carried : vector<4xi32>, vector<4xi32>
}

// A float sort of keys alone lowers, with the payload left out: the promise of
// design decision D3 is the promise the op already makes about float keys.

// -----

func.func @float_keys_without_a_payload(%keys: vector<4xf32>)
    -> vector<4xf32> {
  %sorted = sortnet.apply %keys {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xf32>
  return %sorted : vector<4xf32>
}

// The hint `expect = sorted` holds for integer keys alone: no read of float keys
// under the hardware minimum and maximum can say that the keys stand in order.

// -----

func.func @float_keys_expected_sorted(%keys: vector<4xf32>) -> vector<4xf32> {
  // expected-error @+1 {{'sortnet.apply' op expects sorted keys, but the keys are floats}}
  %sorted = sortnet.apply %keys {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed, expect = sorted} : vector<4xf32>
  return %sorted : vector<4xf32>
}

// -----

func.func @integer_keys_expected_sorted(%keys: vector<4xi32>) -> vector<4xi32> {
  %sorted = sortnet.apply %keys {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed, expect = sorted} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// A lowering divides a register into lanes of one key, so a key has 8, 16, 32 or
// 64 bits.

// -----

func.func @keys_without_bits(%keys: vector<4xi0>) -> vector<4xi0> {
  // expected-error @+1 {{operand #0 must be}}
  %sorted = sortnet.apply %keys {network = #sortnet.network<4, [(0,1)]>, order = ascending, signedness = signed} : vector<4xi0>
  return %sorted : vector<4xi0>
}

// -----

func.func @keys_wider_than_a_register(%keys: vector<2xi1024>) -> vector<2xi1024> {
  // expected-error @+1 {{operand #0 must be}}
  %sorted = sortnet.apply %keys {network = #sortnet.network<2, [(0,1)]>, order = ascending, signedness = signed} : vector<2xi1024>
  return %sorted : vector<2xi1024>
}

// A second dictionary holds attributes of other dialects, never a second value for
// an attribute of the op.

// -----

func.func @two_networks(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{names 'network' a second time}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1)]>, order = ascending, signedness = signed} {network = #sortnet.network<4, [(2,3)]>} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @a_hint_behind_the_braces(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{names 'expect' a second time}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1)]>, order = ascending, signedness = signed} {expect = 0 : i32} : vector<4xi32>
  return %sorted : vector<4xi32>
}
