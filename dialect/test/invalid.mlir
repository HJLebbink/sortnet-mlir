// Each broken network or op fails with the message that names the rule it
// breaks. A valid case sits beside each rule, so the reader sees where the
// rule stops. The lowering pass runs too, so the two kinds of rule are checked
// in one run: the verifier stops a chunk that holds a broken op before the pass
// sees it, and the pass answers for the rules of what it lowers.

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
  // expected-error @+1 {{expected ascending or descending}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1)]>, order = upward, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @signedness(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{expected signed or unsigned}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1)]>, order = ascending, signedness = positive} : vector<4xi32>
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
  // expected-error @+1 {{kept position 4 is not below the input count 4}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], keeps=[4], upper_only=[1]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @kept_out_of_order(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{kept position 3 is not above the one before it}}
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
  // expected-error @+1 {{upper_only names layer 7, but the network has 3 layers}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], keeps=[3], upper_only=[7]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @one_sided_out_of_order(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{upper_only names layer 1 out of order}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], keeps=[3], upper_only=[2,1]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// -----

func.func @both_sides(%values: vector<4xi32>) -> vector<4xi32> {
  // expected-error @+1 {{layer 1 is named by upper_only and by the list of the other side}}
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)], keeps=[3], upper_only=[1], lower_only=[1]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// A layer that needs one side only is a claim about the rest of the network, and
// the pass writes code on the strength of it, so the attribute checks it. The
// last layer of the sort of four values reads what its pair leaves at position
// 1, and the kept position 3 makes the second layer read what its pair leaves
// at position 1 as well.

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
// hold the same number of values. Their element widths may differ: a payload of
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

// The second result is the payload reordered by the same compares, so it holds
// what the payload holds. The text form takes both result types from the two
// operands, which is why these four cases name the op in the generic form: it
// is the only form that can spell the payload and its answer apart.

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

// The payload and its answer come together: an apply either sorts the keys
// alone or carries one payload beside them and returns it reordered.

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

// The decision that moves a carried value asks the keys whether they differ,
// which is an integer compare. A float layer takes the hardware minimum and
// maximum of its type, and those answer with the second value for both results
// of a pair that holds a NaN or two zeros of opposite sign, so a float sort
// keeps its values only under the promise of design decision D3, and a carried
// value beside it cannot be promised to stay beside its key (design decision D18).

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

// The keys of a float sort lower on their own, with the payload left out: the
// promise of design decision D3 is the one the op already makes about them.

// -----

func.func @float_keys_without_a_payload(%keys: vector<4xf32>)
    -> vector<4xf32> {
  %sorted = sortnet.apply %keys {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xf32>
  return %sorted : vector<4xf32>
}
