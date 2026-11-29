// The GPU lowering answers the cases design decision D11 picked for it, and a
// module outside them has to be told so rather than get a kernel that sorts
// something else. Each chunk below breaks one rule of those cases and prints the
// reason the pass gives; docs/gpu-lowering.md names the cases they come from.
// The pass reads the apply and the function that holds it, so a chunk shows an
// apply of the size, the key, or the network that breaks the rule, and nothing
// else. Only the input count of a network matters here, so each network holds one
// pair, and every chunk names it again, since a chunk is a module of its own.

// RUN: sortnet-opt %s --sortnet-to-gpu -split-input-file -verify-diagnostics

#network8 = #sortnet.network<8, [(0,1)]>

// An array of 8 keys is smaller than the smallest size the trials won at 16 keys,
// and the kernel would give its two threads four keys each, which is not the
// shape the trials measured (design decision D11).
func.func @eight_keys(%input: vector<8xi32>) -> vector<8xi32> {
  // expected-error @+1 {{lowers 16, 32 or 64 keys per array alone}}
  %sorted = sortnet.apply %input {network = #network8, order = ascending, signedness = unsigned} : vector<8xi32>
  return %sorted : vector<8xi32>
}

// -----
#network128 = #sortnet.network<128, [(0,1)]>

// Above 64 keys the kernel would need eight registers of 16 keys on four threads
// and a second warp for the array, which the measurement hands to mapping C
// instead, with shared memory and a barrier.
func.func @a_hundred_twenty_eight_keys(%input: vector<128xi32>)
    -> vector<128xi32> {
  // expected-error @+1 {{lowers 16, 32 or 64 keys per array alone}}
  %sorted = sortnet.apply %input {network = #network128, order = ascending, signedness = unsigned} : vector<128xi32>
  return %sorted : vector<128xi32>
}

// -----
#network32 = #sortnet.network<32, [(0,1)]>

// A 64-bit key is answered at 64 keys, the one 64-bit size the trials of
// docs/research-cuda.md timed, and at no other size.
func.func @sixty_four_bit_keys(%input: vector<32xi64>) -> vector<32xi64> {
  // expected-error @+1 {{lowers 64-bit keys at 64 keys alone}}
  %sorted = sortnet.apply %input {network = #network32, order = ascending, signedness = unsigned} : vector<32xi64>
  return %sorted : vector<32xi64>
}

// -----
#network32 = #sortnet.network<32, [(0,1)]>

// A float key sorts in the order of Rust's total_cmp, which needs the bit mapping
// the CPU path gets from design decision D3 and the kernel path does not have.
func.func @float_keys(%input: vector<32xf32>) -> vector<32xf32> {
  // expected-error @+1 {{lowers integer keys alone}}
  %sorted = sortnet.apply %input {network = #network32, order = ascending, signedness = unsigned} : vector<32xf32>
  return %sorted : vector<32xf32>
}

// -----
#network32 = #sortnet.network<32, [(0,1)]>

// A key of 16 bits is narrower than a warp shuffle carries, and the rule that
// says how the keys of two lanes share one shuffle does not exist yet.
func.func @narrow_keys(%input: vector<32xi16>) -> vector<32xi16> {
  // expected-error @+1 {{lowers keys of 32 or 64 bits alone}}
  %sorted = sortnet.apply %input {network = #network32, order = ascending, signedness = unsigned} : vector<32xi16>
  return %sorted : vector<32xi16>
}

// -----
#network32 = #sortnet.network<32, [(0,1)]>

// A carried payload travels with its key, so a compare that crosses the threads
// of an array would need a second shuffle to move it and a rule naming who writes
// it.
func.func @carried(%keys: vector<32xi32>, %payload: vector<32xi32>)
    -> (vector<32xi32>, vector<32xi32>) {
  // expected-error @+1 {{carries a payload}}
  %sorted, %carried = sortnet.apply %keys, %payload {network = #network32, order = ascending, signedness = unsigned} : vector<32xi32>, vector<32xi32>
  return %sorted, %carried : vector<32xi32>, vector<32xi32>
}

// -----

// A selection network leaves one end of a pair unwritten, which saves an
// instruction in a register and not in a lane, so the kernel path has no use for
// it. The attribute names the kept position, which is what makes a network a
// selection (design decision D26).
func.func @selection(%input: vector<32xi32>) -> vector<32xi32> {
  // expected-error @+1 {{lowers no selection network}}
  %sorted = sortnet.apply %input {network = #sortnet.network<32, [(0,1)], keeps=[1], upper_only=[0]>, order = ascending, signedness = unsigned} : vector<32xi32>
  return %sorted : vector<32xi32>
}

// -----
#network32 = #sortnet.network<32, [(0,1)]>

// A module that holds two applies describes two batches, and the kernel takes the
// name and the shape of one function. The first apply carries the message.
func.func @first_of_two(%input: vector<32xi32>) -> vector<32xi32> {
  // expected-error @+1 {{lowers one sortnet.apply alone; this module holds 2 of them}}
  %sorted = sortnet.apply %input {network = #network32, order = ascending, signedness = unsigned} : vector<32xi32>
  return %sorted : vector<32xi32>
}

func.func @second_of_two(%input: vector<32xi32>) -> vector<32xi32> {
  %sorted = sortnet.apply %input {network = #network32, order = ascending, signedness = unsigned} : vector<32xi32>
  return %sorted : vector<32xi32>
}

// -----
#network32 = #sortnet.network<32, [(0,1)]>

// An apply of the module itself describes no batch at all: the kernel takes the
// name of the function it came from, and there is none.
%keys = arith.constant dense<0> : vector<32xi32>
// expected-error @+1 {{lowers an apply of a function of the module alone}}
%sorted = sortnet.apply %keys {network = #network32, order = ascending, signedness = unsigned} : vector<32xi32>
