//===- Passes.td - The passes of the sortnet dialect --------*- tablegen -*-===//
//
// One lowering pass per target, and no pass that chooses a network (design
// decision D14).
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_PASSES_TD
#define SORTNET_PASSES_TD

include "mlir/Pass/PassBase.td"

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

    With `share-select-masks`, a layer whose pairs leave a position alone takes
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
    Option<"avx512Permute", "avx512-permute", "bool", /*default=*/"false",
           "Use the AVX-512 byte permute intrinsic where LLVM 23.1.3 lowers a "
           "shuffle of 8-bit or 16-bit values slowly "
           "(docs/llvm-workarounds.md)">,
    Option<"avx512HideMask", "avx512-hide-mask", "bool", /*default=*/"false",
           "Hide a select mask that splits a 512-bit register into a minimum "
           "half and a maximum half, where LLVM 23.1.3 turns the select into "
           "a shuffle (docs/llvm-workarounds.md)">,
    Option<"shareSelectMasks", "share-select-masks", "bool", /*default=*/"false",
           "Let a layer whose pairs leave a position alone take the bit of that "
           "position from a select mask the run already writes, so one mask "
           "register serves several layers. Only a 512-bit register writes a "
           "mask of its own, so only a run of that register width shares">,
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
           [{::llvm::cl::values(
             clEnumValN(::mlir::sortnet::RegisterWidth::Whole, "0",
                        "lower the whole vector at once"),
             clEnumValN(::mlir::sortnet::RegisterWidth::Bits128, "128",
                        "one register of 128 bits"),
             clEnumValN(::mlir::sortnet::RegisterWidth::Bits256, "256",
                        "one register of 256 bits"),
             clEnumValN(::mlir::sortnet::RegisterWidth::Bits512, "512",
                        "one register of 512 bits")
           )}]>
  ];
  let dependentDialects = [
    "::mlir::LLVM::LLVMDialect",
    "::mlir::arith::ArithDialect",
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
    threads per array; the kernel reads `blockDim.x` and runs at any block size. A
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
