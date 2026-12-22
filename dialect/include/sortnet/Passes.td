//===- Passes.td - The passes of the sortnet dialect --------*- tablegen -*-===//
//
// One lowering pass per target, and no pass that chooses a network (design
// decision D14).
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_PASSES_TD
#define SORTNET_PASSES_TD

include "mlir/Pass/PassBase.td"

// The answers of an option that two passes take stand once below, so two
// passes cannot name two lists of answers for one option.

// The answers of the option `register-bits`.
defvar RegisterWidthAnswers = [{::llvm::cl::values(
  clEnumValN(::mlir::sortnet::RegisterWidth::Whole, "0",
             "no register width"),
  clEnumValN(::mlir::sortnet::RegisterWidth::Bits128, "128",
             "one register of 128 bits"),
  clEnumValN(::mlir::sortnet::RegisterWidth::Bits256, "256",
             "one register of 256 bits"),
  clEnumValN(::mlir::sortnet::RegisterWidth::Bits512, "512",
             "one register of 512 bits")
)}];

// The answers of the option `share-select-masks`.
defvar SelectMaskSharingAnswers = [{::llvm::cl::values(
  clEnumValN(::mlir::sortnet::SelectMaskSharing::OwnMask, "own",
             "every layer writes a mask of its own"),
  clEnumValN(::mlir::sortnet::SelectMaskSharing::SharedMask, "shared",
             "several layers take one written mask")
)}];

// The answers of the option `lowering`.
defvar LoweringChoiceAnswers = [{::llvm::cl::values(
  clEnumValN(::mlir::sortnet::LoweringChoice::Auto, "auto",
             "the measured limits of the pass choose"),
  clEnumValN(::mlir::sortnet::LoweringChoice::Tracked, "tracked",
             "the tracked rules of design decision D5"),
  clEnumValN(::mlir::sortnet::LoweringChoice::Whole, "whole",
             "the whole-vector lowering")
)}];

def SortnetToVector : Pass<"sortnet-to-vector"> {
  let summary = "Lowers sortnet.apply to vector and arith ops";
  let description = [{
    Each layer of the network becomes four ops: a `vector.shuffle` that pairs
    every value with its partner, a minimum, a maximum, and an `arith.select`
    that keeps the minimum at one position of each pair and the maximum at the
    other. A position without a partner is its own partner, so it keeps its
    value. An integer vector takes `arith.minsi` or `arith.minui` and the
    matching maximum, chosen by the `signedness` of the op. A float vector
    takes `arith.minnumf` and `arith.maxnumf` with the `nnan` flag, which is
    the pair LLVM lowers to one hardware minimum and one hardware maximum of
    the type, such as `vminbf16` (design decision D3).

    With `register-bits` set to a register width, a vector wider than one
    register is lowered one register at a time. The pass then keeps the table
    of the array position that each lane of each register holds, so a register
    may hold its values in any lane order between the layers and the next
    shuffle absorbs that order (design decision D5). An array of an element
    narrower than 16 bits is still lowered whole, and so is an array of fewer
    than three registers, unless its element is 64 bits and its second
    register holds at least half a register of values. At 256 bits the pass
    splits only an array of 16-bit values in three to sixteen registers, and
    an array of 32-bit or 64-bit values in eight registers or more. At 128
    bits the pass splits only an array of eight registers or more, the count
    where the models of all three 128-bit levels agree that the split pays.
    For the arrays it lowers whole, the split that LLVM chooses is the faster
    one.

    With `lowering` set to `tracked` or `whole`, the pass takes that lowering of
    design decision D5 for every array of the run, whatever the limits above
    say. Both lowerings sort every network, so the option picks a route and never
    a result. The generator lowers the two forced answers beside the automatic
    one at the listings where one of the limits above is the only thing that
    keeps an array out of the tracked lowering, and keeps the answer that the
    model of the feature set measures cheaper; `auto`, which every listing of a
    run keeps by default, leaves the choice to the limits.

    With `share-select-masks` set to `shared`, a layer whose pairs leave a
    position alone takes
    the bit of that position from a select mask the run has already written, so
    one mask register serves several layers. The copy changes no value of the
    sort: at a position no pair touches, the minimum and the maximum are both the
    value the position holds, so either bit of the mask keeps it. A mask is taken
    only where it holds the bit that the pairs do decide, and where the run would
    build it the way it builds the plain mask, so the sharing neither gains nor
    loses a hidden mask. Only a 512-bit register writes a mask of its own, so the
    pass shares there alone; at the narrower widths the select folds into the
    compares of the layer and no mask is written.

    Every value the pass creates has a name location such as `layer3_min`, or
    `layer3_r2_min` for one register, so `mlir-opt
    --mlir-use-nameloc-as-prefix` prints readable names.

    An apply that carries a payload moves the carried vector beside the keys of
    every layer. Three ops per layer do it, after the key ops: a compare that says
    which lane took a new key, a shuffle of the carried vector with the same
    pattern as the keys, and a select of the two on that mask. The answer comes
    from the keys alone, so both positions of a pair take one decision, and a pair
    of equal keys moves nothing, which is what keeps every carried value. Where a
    layer pairs two whole registers, the compare reads the two keys of a pair
    against each other and says which side kept its minimum, and the two blends
    that read that one mask are inverses, so each register takes the carried
    values beside the keys it holds. LLVM folds the select into the write mask of
    the permute, so the carried vector costs two instructions per layer where a
    plain layer costs three. The carried vector may be narrower or wider than the
    keys: a register of the carried vector holds one register of keys, whatever its
    element width (design decision D18). A payload beside keys of floats is an error,
    because the hardware minimum and maximum of a float type cannot keep a value
    beside its key.

    An apply that carries the hint `expect = sorted` and whose keys fill at most
    two 512-bit registers first reads the order of the keys: one shift of the
    keys by a lane, one compare with the next key and one test. An `scf.if`
    returns the input unchanged when every key stands in order, and runs the
    network otherwise. Other register widths and longer arrays ignore the hint,
    because the drop-in sort reads the order of a longer slice before the
    listing runs.

    A network that names kept positions promises a selection, and the caller
    stores those positions alone. The pass then shuffles a register to the
    natural order only when the kept positions lie in it. A layer that the
    attribute lists in `upper_only` or `lower_only` needs one position of its
    pairs only, so the pass builds it from a permute and one compare instead of
    four instructions; the value at the position nothing reads is whatever the
    compare left there. Both belong to a selection network (design decision D26).
    The pass lowers an array of fewer registers than those limits whole, and
    there it reads neither list: the ordinary lowering of a layer is correct for
    a selection as well, and costs only the two instructions the list would have
    saved.
  }];
  let options = [
    Option<"avx512Permute", "avx512-permute",
           "::mlir::sortnet::PermuteChoice",
           /*default=*/"::mlir::sortnet::PermuteChoice::Shuffle",
           "Pair the lanes of a layer of 8-bit or 16-bit values with the "
           "AVX-512 byte permute intrinsic, where LLVM lowers a shuffle of "
           "8-bit or 16-bit values slowly (docs/llvm-workarounds.md); with shuffle "
           "leave the pairing to LLVM",
           [{::llvm::cl::values(
             clEnumValN(::mlir::sortnet::PermuteChoice::Shuffle, "shuffle",
                        "leave the pairing to LLVM"),
             clEnumValN(::mlir::sortnet::PermuteChoice::Intrinsic, "intrinsic",
                        "pair the lanes with the AVX-512 byte permute intrinsic")
           )}]>,
    Option<"avx512HideMask", "avx512-hide-mask",
           "::mlir::sortnet::HalfMask",
           /*default=*/"::mlir::sortnet::HalfMask::Written",
           "Hide the select mask of a 512-bit register that splits a minimum "
           "half and a maximum half behind an empty mask, where LLVM "
           "turns the select into a shuffle (docs/llvm-workarounds.md); with "
           "written keep the mask that the select reads",
           [{::llvm::cl::values(
             clEnumValN(::mlir::sortnet::HalfMask::Written, "written",
                        "write the mask the select reads"),
             clEnumValN(::mlir::sortnet::HalfMask::Hidden, "hidden",
                        "hide the mask behind an empty mask")
           )}]>,
    Option<"shareSelectMasks", "share-select-masks",
           "::mlir::sortnet::SelectMaskSharing",
           /*default=*/"::mlir::sortnet::SelectMaskSharing::OwnMask",
           "Let a layer whose pairs leave a position alone take the bit of that "
           "position from a select mask the run already writes, so one mask "
           "register serves several layers. Only a 512-bit register writes a "
           "mask of its own, so only a run of that register width shares",
           SelectMaskSharingAnswers>,
    Option<"registerBits", "register-bits", "::mlir::sortnet::RegisterWidth",
           /*default=*/"::mlir::sortnet::RegisterWidth::Whole",
           "Lower a vector of an element of at least 16 bits one register at a "
           "time, tracking the lane order of each register (design decision "
           "D5), from the register count that llvm-mca measured to pay at that "
           "width: three registers, two registers of 64-bit values whose "
           "second holds at least half a register, eight registers of an "
           "element of 32 or 64 bits at 256 bits, at most 16 registers of "
           "16-bit values at 256 bits, and eight registers of any element at "
           "128 bits; with 0 lower the whole vector at once",
           RegisterWidthAnswers>,
    Option<"lowering", "lowering", "::mlir::sortnet::LoweringChoice",
           /*default=*/"::mlir::sortnet::LoweringChoice::Auto",
           "Take the tracked lowering or the whole-vector lowering of design "
           "decision D5 for every array of a run of a register width, whatever "
           "the measured limits of the pass say; with auto the limits choose",
           LoweringChoiceAnswers>
  ];
  let dependentDialects = [
    "::mlir::LLVM::LLVMDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::vector::VectorDialect"
  ];
}

def SortnetSplitRegisterMoves : Pass<"sortnet-split-register-moves"> {
  let summary = "Gives every register of an array a read and a write of that register alone";
  let description = [{
    A read or a write of a whole array becomes one move per register of
    `register-bits` bits, where the code reads the array one register at a
    time. A masked move becomes one masked move per register, each with the
    mask of the register. The pass then replaces a strided slice that reads
    back an inserted slice with the inserted value, so a load of one register
    feeds the first op that reads the register, and the last op that writes a
    register feeds the store of the register.

    `--sortnet-order-for-registers` runs after the pass and places each load
    and each store beside the compares.
  }];
  let options = [
    Option<"registerBits", "register-bits", "::mlir::sortnet::RegisterWidth",
           /*default=*/"::mlir::sortnet::RegisterWidth::Whole",
           "The width of one vector register in bits, which says how many "
           "registers a vector occupies; with 0 the pass changes nothing",
           RegisterWidthAnswers>
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::vector::VectorDialect"
  ];
}

def SortnetOrderForRegisters : Pass<"sortnet-order-for-registers"> {
  let summary = "Orders the ops of each block for the fewest memory trips";
  let description = [{
    A value leaves the registers when more values are alive than the registers
    hold: the code stores the value to memory and loads the value again before
    the next op that reads it. The pass puts the ops of every block of
    straight-line code in the order with the fewest such memory trips that the
    search of `RegisterOrder.h` finds, and keeps the order of the block where
    the search finds no order with fewer trips. The search counts the trips of
    an order by Belady's rule: the value that leaves the registers is the
    value whose next read lies farthest ahead.

    `--sortnet-split-register-moves` runs before the pass, so a load of one
    register feeds the first op that reads the register, and the last op that
    writes a register feeds the store of the register. The search runs each
    load right before the first op that reads its value, and each store as soon
    as its value is ready. A store
    stays after every load and store of its array that comes before the store,
    a load stays after every store of its array that comes before the load, and
    an op whose effects the pass cannot read keeps the place of the op among the
    loads and the stores. An op that frees a memref value stays after every load
    and store through the memref value.

    LLVM keeps the order only when its machine scheduler does not run, so the
    `llc` run of a listing that this pass orders passes
    `-enable-misched=false`.
  }];
  let options = [
    Option<"registers", "registers", "unsigned", /*default=*/"0",
           "The count of vector registers of the feature set; with 0 the pass "
           "changes nothing">,
    Option<"maskRegisters", "mask-registers", "unsigned", /*default=*/"0",
           "The count of mask registers that a mask may occupy, 7 at AVX-512; "
           "with 0 a mask occupies a vector register">,
    Option<"registerBits", "register-bits", "::mlir::sortnet::RegisterWidth",
           /*default=*/"::mlir::sortnet::RegisterWidth::Whole",
           "The width of one vector register in bits, which says how many "
           "registers a vector occupies; with 0 the pass changes nothing",
           RegisterWidthAnswers>,
    Option<"overlap", "overlap", "::mlir::sortnet::TieBreak",
           /*default=*/"::mlir::sortnet::TieBreak::Trips",
           "Break a tie of the trips by the wait for a result and then by the "
           "longest path left in the block, the ranking of list scheduling; "
           "with trips the trips alone decide",
           [{::llvm::cl::values(
             clEnumValN(::mlir::sortnet::TieBreak::Trips, "trips",
                        "the count of trips alone decides"),
             clEnumValN(::mlir::sortnet::TieBreak::Schedule, "schedule",
                        "the wait for a result and the longest path break the tie")
           )}]>
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::vector::VectorDialect"
  ];
}

def SortnetSetCallingConvention : Pass<"sortnet-set-calling-convention"> {
  let summary = "Names the calling convention of every function with a body";
  let description = [{
    The pass puts the `cc` attribute of the LLVM dialect on every `llvm.func`
    with a body, which is where `mlir-translate --mlir-to-llvmir` and then `llc`
    read the convention of a function from (design decision D6). A module carries
    no convention of its own, so the attribute on the function is the only place
    a run can name one. A call of such a function gets the attribute too, because
    a call has to name the convention of the function. A declaration keeps the
    convention of the module that holds the body, and a call through a pointer
    names no function, so both stay unchanged.

    An x86 listing follows the System V convention of x86-64 on every target,
    which is the convention the Linux C compiler of that processor uses. The C
    convention of the Windows triple makes a function that names one of the
    registers `xmm6` to `xmm15` save all ten of them on entry and load them back
    on exit: twenty memory trips per listing call. The System V convention leaves
    every vector register caller-saved on both systems, so the listing saves none
    of them and the Rust caller saves only the few it holds alive across the call
    (design decision D6). The Rust declaration of a listing reads
    `unsafe extern "sysv64"`, which Rust accepts on both x86-64 targets, so one
    listing still serves both systems.

    The pass changes attributes alone, so the pass neither adds nor removes an
    instruction of the listing.
  }];
  let options = [
    Option<"convention", "convention", "::mlir::LLVM::cconv::CConv",
           /*default=*/"::mlir::LLVM::cconv::CConv::X86_64_SysV",
           "The calling convention the pass names on every function with a body, "
           "which the pipeline of an x86 feature set takes from the row of that "
           "feature set",
           [{::llvm::cl::values(
             clEnumValN(::mlir::LLVM::cconv::CConv::X86_64_SysV,
                        "x86_64_sysvcc",
                        "the System V convention of x86-64 (design decision D6)")
           )}]>
  ];
  let dependentDialects = [
    "::mlir::LLVM::LLVMDialect"
  ];
}

def SortnetLowerCpu : Pass<"sortnet-lower-cpu", "mlir::ModuleOp"> {
  let summary = "Lowers one CPU listing to the LLVM dialect of its feature set";
  let description = [{
    The pass runs the pass pipeline of design decision D14 for one CPU listing,
    so the order of the passes and their options live in the dialect beside the
    register facts they read, and `sortnet-opt` lowers a function without the
    generator. The pipeline holds, in this order:

    1. `--sortnet-to-vector` with the register width and the LLVM workarounds of
       `feature-set`, beside the two answers the candidate gives:
       `share-select-masks` and `lowering`.
    2. `--sortnet-split-register-moves` and `--sortnet-order-for-registers` with
       the register counts and the register width of `feature-set`, when
       `ordering` asks for an order. The first pass gives every register of an
       array a read and a write of that register alone, and the second orders the
       operations for the fewest memory trips (design decision D5); the `llc` run
       keeps that order only with its machine scheduler off, which is a flag of
       the `llc` run and stays with the generator.
    3. The upstream conversion passes to the LLVM dialect: `vector`, `memref`,
       `arith` and `func`, and the reconciling of the unrealized casts that the
       conversions leave behind. A listing holds `scf` ops in the multi form,
       which walks the arrays with an `scf.for`, and in any form where the hint
       `expect = sorted` puts an `scf.if` around a network. The pipeline then
       holds `--convert-scf-to-cf` and `--convert-cf-to-llvm` before the `arith`
       conversion, which sees the index arithmetic that a loop brings. A listing
       without `scf` ops leaves the two passes out: `--convert-cf-to-llvm` would
       hand the `llvm` dialect to every earlier pass and change the input that
       the earlier passes check.
    4. `--sortnet-set-calling-convention` for an x86 feature set, which names the
       convention on the function (design decision D6).

    The row of `feature-set` in the table of the pass holds the register width,
    the count of vector registers, the count of mask registers and the LLVM
    workarounds of the feature set, in one place, so the run that writes a listing
    and the `llvm-mca` run that models it cannot name two different widths for one
    listing (design decision D22). The generator names `feature-set` and
    `ordering` and the two answers of the candidate, and keeps no pass order of its
    own. The `llc` flags stay in the generator (design decision D8).
  }];
  let options = [
    Option<"featureSet", "feature-set", "::mlir::sortnet::CpuFeatureSet",
           /*default=*/"::mlir::sortnet::CpuFeatureSet::Avx512",
           "The CPU feature set of the listing, which names the row of the "
           "register table the passes read; a run always names it, and AVX-512 "
           "is the answer of a run that leaves the option out",
           [{::llvm::cl::values(
             clEnumValN(::mlir::sortnet::CpuFeatureSet::Avx512, "avx512",
                        "512-bit registers of AVX-512"),
             clEnumValN(::mlir::sortnet::CpuFeatureSet::Avx512Fp16,
                        "avx512fp16",
                        "512-bit registers that add the FP16 instructions"),
             clEnumValN(::mlir::sortnet::CpuFeatureSet::Avx102, "avx102",
                        "512-bit registers that add AVX10.2"),
             clEnumValN(::mlir::sortnet::CpuFeatureSet::Avx2, "avx2",
                        "256-bit registers of AVX2"),
             clEnumValN(::mlir::sortnet::CpuFeatureSet::Sse42, "sse42",
                        "128-bit registers of SSE4.2"),
             clEnumValN(::mlir::sortnet::CpuFeatureSet::Neon, "neon",
                        "128-bit NEON registers"),
             clEnumValN(::mlir::sortnet::CpuFeatureSet::Sve2, "sve2",
                        "128-bit SVE2 registers")
           )}]>,
    Option<"ordering", "ordering", "::mlir::sortnet::OrderingChoice",
           /*default=*/"::mlir::sortnet::OrderingChoice::Machine",
           "Who puts the operations of the listing in their order: the machine "
           "scheduler of llc, or the order pass of design decision D5 with its "
           "tie broken by the trips alone or by the wait for a result",
           [{::llvm::cl::values(
             clEnumValN(::mlir::sortnet::OrderingChoice::Machine, "machine",
                        "no order pass: the machine scheduler of llc decides"),
             clEnumValN(::mlir::sortnet::OrderingChoice::Trips, "trips",
                        "the order pass, and the trips alone decide"),
             clEnumValN(::mlir::sortnet::OrderingChoice::Overlap, "overlap",
                        "the order pass, and the wait for a result breaks a tie")
           )}]>,
    Option<"shareSelectMasks", "share-select-masks",
           "::mlir::sortnet::SelectMaskSharing",
           /*default=*/"::mlir::sortnet::SelectMaskSharing::OwnMask",
           "The answer the candidate gives to the `share-select-masks` option of "
           "`--sortnet-to-vector`, which the pipeline hands on",
           SelectMaskSharingAnswers>,
    Option<"lowering", "lowering", "::mlir::sortnet::LoweringChoice",
           /*default=*/"::mlir::sortnet::LoweringChoice::Auto",
           "The answer the candidate gives to the `lowering` option of "
           "`--sortnet-to-vector`, which the pipeline hands on",
           LoweringChoiceAnswers>
  ];
  let dependentDialects = [
    "::mlir::LLVM::LLVMDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::cf::ControlFlowDialect",
    "::mlir::func::FuncDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::vector::VectorDialect"
  ];
}

def SortnetToGpu : Pass<"sortnet-to-gpu", "mlir::ModuleOp"> {
  let summary = "Lowers sortnet.apply to one GPU kernel";
  let description = [{
    The pass lowers the cases design decision D11 picked for the GPU target: 16, 32 or 64
    keys of 32 bits, and 64 keys of 64 bits, each in both orders and
    both signednesses. It reads one `sortnet.apply` of the module, in the form the
    generator writes for a batch sort, and answers a `gpu.module` with one `gpu.func`
    kernel of the same name, which sorts every array of one launch in place. The
    function that held the apply is the spec of the kernel and does not survive the
    pass: a caller of a GPU sort calls a kernel and not a host function.

    Several threads of a warp hold one array, and each thread holds at most 16 of its
    keys in its own registers, so one key never leaves a register. An array of 16 or 32
    keys takes two threads and an array of 64 keys takes four. Position `r * n + lane`
    of the array is register `r` of thread `lane`, where `n` is the number of threads
    per array. Thread `t` of the grid sorts array `t / n`, so the host launches `n`
    threads per array. The kernel reads `blockDim.x` and runs at every block size that
    is a multiple of `n`: at another block size a block starts inside an array, and
    `gpu.shuffle xor` then pairs threads of two arrays. The kernel counts the position
    of a key as a signed 32-bit number, so one launch sorts at most 2^31 keys. A
    compare whose two positions lie in one thread costs a minimum and a maximum and no
    shuffle. A compare that crosses two threads of its array costs one `gpu.shuffle
    xor`, which serves both of its ends because all 32 threads of the warp run it. Where
    the threads have to do different things with the same register, the lane's own
    number picks the difference; where they do the same thing, no select is written.

    Every value the pass creates has a name location with its layer and its register in
    it, such as `layer7_r3_min`, so `mlir-opt --mlir-use-nameloc-as-prefix` prints
    readable names, as the CPU pass does.

    Anything outside those cases is an error that names the rule it breaks: another
    array size or element width, a float key, a carried payload (design decision D18), a
    selection network (design decisions D24 and D26), an apply that is not held by a
    function of the module, or a second apply beside the first. Sizes above 64 keys
    belong to mapping C of design decision D11, which pays for shared memory
    and a barrier instead of for registers.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::gpu::GPUDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::scf::SCFDialect"
  ];
}

#endif // SORTNET_PASSES_TD
