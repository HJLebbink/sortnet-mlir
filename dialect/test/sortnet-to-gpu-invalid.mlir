// The GPU lowering answers the cases of design decision D11, and a module outside
// the cases needs a message rather than a kernel that sorts something else. Each
// chunk below breaks one rule of the cases and prints the reason the pass gives;
// docs/gpu-lowering.md names the cases that the chunks come from. The pass reads
// the apply and the function holding the apply, so a chunk shows an apply of the
// size, the key, or the network that breaks the rule, and nothing else. Only the
// input count of a network matters here, so each network holds one pair, and
// every chunk names the network again, because a chunk is one module.

// RUN: sortnet-opt %s --sortnet-to-gpu -split-input-file -verify-diagnostics

#network8 = #sortnet.network<8, [(0,1)]>

// An array of 8 keys is smaller than the smallest size the trials won at, which is
// 16 keys, and the kernel would give the two threads of the array four keys each,
// which is not the shape the trials measured (design decision D11).
func.func @eight_keys(%input: vector<8xi32>) -> vector<8xi32> {
  // expected-error @+1 {{lowers 16, 32 or 64 keys per array alone}}
  %sorted = sortnet.apply %input {network = #network8, order = ascending, signedness = unsigned} : vector<8xi32>
  return %sorted : vector<8xi32>
}

// -----
#network128 = #sortnet.network<128, [(0,1)]>

// Above 64 keys an array would need eight threads of sixteen values each, twice
// the threads the largest measured size puts on an array, and the measurement
// hands such arrays to mapping C of design decision D11, with shared memory and a
// barrier.
func.func @a_hundred_twenty_eight_keys(%input: vector<128xi32>)
    -> vector<128xi32> {
  // expected-error @+1 {{lowers 16, 32 or 64 keys per array alone}}
  %sorted = sortnet.apply %input {network = #network128, order = ascending, signedness = unsigned} : vector<128xi32>
  return %sorted : vector<128xi32>
}

// -----
#network32 = #sortnet.network<32, [(0,1)]>

// The pass answers a 64-bit key at 64 keys alone, the single 64-bit size the
// trials of docs/research-cuda.md timed.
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

// A key of 16 bits is narrower than a warp shuffle carries, and no rule says how
// the keys of two lanes share one shuffle.
func.func @narrow_keys(%input: vector<32xi16>) -> vector<32xi16> {
  // expected-error @+1 {{lowers keys of 32 or 64 bits alone}}
  %sorted = sortnet.apply %input {network = #network32, order = ascending, signedness = unsigned} : vector<32xi16>
  return %sorted : vector<32xi16>
}

// -----
#network32 = #sortnet.network<32, [(0,1)]>

// A carried payload travels beside the key of the payload, so a compare that
// crosses the threads of an array would need a second shuffle to move the payload,
// and a rule naming the thread that writes the payload.
func.func @carried(%keys: vector<32xi32>, %payload: vector<32xi32>)
    -> (vector<32xi32>, vector<32xi32>) {
  // expected-error @+1 {{carries a payload}}
  %sorted, %carried = sortnet.apply %keys, %payload {network = #network32, order = ascending, signedness = unsigned} : vector<32xi32>, vector<32xi32>
  return %sorted, %carried : vector<32xi32>, vector<32xi32>
}

// -----

// A selection network leaves one end of a pair unwritten, which saves an
// instruction in a register and not in a lane, so the kernel path gains nothing
// from the short layers. The kept positions named by the attribute are what make a
// network a selection (design decision D26).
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

// An apply directly in the module describes no batch at all: the kernel takes the
// name of the function that held the apply, and no function holds the apply.
%keys = arith.constant dense<0> : vector<32xi32>
// expected-error @+1 {{lowers an apply of a function of the module alone}}
%sorted = sortnet.apply %keys {network = #network32, order = ascending, signedness = unsigned} : vector<32xi32>

// -----
#network32 = #sortnet.network<32, [(0,1)]>

// The kernel replaces the holder of the apply. A module inside the module is no
// function, and can hold other functions beside the one with the apply.
gpu.module @helpers {
  func.func @sort(%input: vector<32xi32>) -> vector<32xi32> {
    // expected-error @+1 {{lowers an apply of a function of the module alone}}
    %sorted = sortnet.apply %input {network = #network32, order = ascending, signedness = unsigned} : vector<32xi32>
    return %sorted : vector<32xi32>
  }
}
