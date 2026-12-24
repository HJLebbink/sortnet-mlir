//===- Workarounds.h - The LLVM workarounds of the lowering ------*- C++
//-*-===//
//
// The two temporary LLVM workarounds of `docs/llvm-workarounds.md`, which says
// when to remove each. Both workarounds answer one question about one layer. A
// path reaches the permute workaround through the pass option, and the mask
// workaround through the mask policy of `MaskPolicy.h`. The module chooses no
// lowering.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_WORKAROUNDS_H
#define SORTNET_LIB_WORKAROUNDS_H

#include "Facets.h"
#include "Lowering.h"
#include "MaskPolicy.h"

#include "sortnet/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::sortnet::workarounds {

namespace {

/// `permuteLaneBits` is the width of one lane of an x86 register. LLVM moves a
/// byte or a word inside a lane with one shuffle, and across two lanes with a
/// permute.
constexpr int64_t permuteLaneBits = 128;

/// `keepsDoublewords` reports whether `partner` moves whole doublewords of
/// 16-bit values, with each doubleword keeping the order of the two words of
/// the doubleword. LLVM lowers a shuffle that keeps doublewords with one
/// `vpermd`, `vpermq` or `vshufi64x2` of the doublewords, instead of the
/// `vpermw` that a shuffle of single words needs.
[[nodiscard]] bool keepsDoublewords(ArrayRef<int64_t> partner) {
  const int64_t width = partner.size();
  if (width % 2 != 0 && partner[width - 1] != width - 1) {
    return false;
  }
  return llvm::all_of(llvm::seq<int64_t>(0, width / 2), [&](int64_t pair) {
    return partner[2 * pair] % 2 == 0 &&
           partner[2 * pair + 1] == partner[2 * pair] + 1;
  });
}

} // namespace

// NOTE: temporary workaround for a slow lowering of LLVM.
// `docs/llvm-workarounds.md` says when to remove the workaround, and holds the
// release of LLVM that was checked last and the measured gain.
//
// LLVM lowers a one-source shuffle of 8-bit or 16-bit values slowly when
// the shuffle moves a value between the 128-bit lanes of a register: LLVM emits
// a two-source permute and a separate blend, or one `vpermw`. `vpermw` takes
// two micro-operations, one on port 0 and one on port 5, and the minimum and
// the maximum of the layer also run on port 0, so port 0 decides how long a
// sort takes. `vpermb` takes one micro-operation, on port 5. A shuffle that
// LLVM lowers to one instruction costs at most one micro-operation too, so the
// lowering keeps such a `vector.shuffle`: `vpshufb` or `vpshufd` for a shuffle
// within a 128-bit lane, and `vpermd`, `vpermq`, `vshufi64x2` or `vprold` for a
// shuffle that moves whole doublewords.
//
/// `buildAvx512Permute` returns `current` shuffled by `partner` with the
/// permute intrinsic, or a null value when the shuffle does not need the
/// intrinsic or when `partner` holds another count of lanes than `current`.
/// The tracked lowering asks for such a count where the array fills a register
/// in part.
///
/// The intrinsic takes a full register, so `buildAvx512Permute` widens a
/// shorter vector first and narrows the result after. The intrinsic takes the
/// register and the index as one integer vector type, so floats, and words that
/// permute as bytes, go to the intrinsic as bits and come back as values.
[[nodiscard]] inline Value buildAvx512Permute(OpBuilder &builder,
                                              lowering::NamedLoc named,
                                              Value current,
                                              ArrayRef<int64_t> partner) {
  const auto type = cast<VectorType>(current.getType());
  const int64_t bits = type.getElementTypeBitWidth();
  const int64_t width = type.getDimSize(0);
  if (bits != 8 && bits != 16) {
    return {};
  }
  // The values of the register that LLVM keeps the vector in: up to a 256-bit
  // register of 8-bit values, up to a 512-bit register of 16-bit values. LLVM
  // splits a longer vector into separate registers, and keeps a vector of at
  // most 128 bits in one lane of a register.
  const int64_t lanes = bits == 8 || width > 16 ? 32 : 16;
  const int64_t inLane = permuteLaneBits / bits;
  const auto crosses = [&](int64_t at) {
    return at / inLane != partner[at] / inLane;
  };
  if (width <= inLane || width > lanes || int64_t(partner.size()) != width ||
      llvm::none_of(llvm::seq<int64_t>(0, width), crosses) ||
      (bits == 16 && keepsDoublewords(partner))) {
    return {};
  }

  // The intrinsic permutes bytes, because the byte permute of a 512-bit
  // register costs port 0 nothing: word `w` is the bytes `2w` and `2w + 1`. The
  // exception is a 256-bit register of 16-bit values. There `vpermw` costs one
  // micro-operation per port, as `vpermb` does, and the model of every sort of
  // 16 values gives the word permute 17.29 cycles against the 17.51 of the byte
  // permute.
  const bool words = bits == 16 && lanes == 16;
  const int64_t permuteBits = words ? 16 : 8;
  const int64_t parts = bits / permuteBits;
  const auto wideType = VectorType::get({lanes}, type.getElementType());
  const auto permuteType =
      VectorType::get({lanes * parts}, builder.getIntegerType(permuteBits));
  // A value past the end of `partner` keeps the place of the value. A lane that
  // the shuffle leaves undefined holds the poison index of `vector.shuffle`, a
  // negative number. No later op reads such a lane, so the index of the lane
  // keeps the low bits of the number.
  SmallVector<APInt> pattern;
  for (int64_t at : llvm::seq<int64_t>(0, lanes * parts)) {
    const int64_t value = at / parts;
    const int64_t from = value < width ? partner[value] : value;
    pattern.push_back(APInt(permuteBits, from * parts + at % parts,
                            /*isSigned=*/false, /*implicitTrunc=*/true));
  }
  const Value index = arith::ConstantOp::create(
      builder, named("_partner_index"),
      DenseIntElementsAttr::get(permuteType, pattern));

  Value wide = current;
  if (width < lanes) {
    auto widen = llvm::to_vector(llvm::seq<int64_t>(0, width));
    widen.resize(lanes, vector::ShuffleOp::kPoisonIndex);
    wide = vector::ShuffleOp::create(builder, named("_wide"), current, current,
                                     widen);
  }
  const bool casts = parts != 1 || isa<FloatType>(type.getElementType());
  if (casts) {
    wide = vector::BitCastOp::create(
        builder, named(parts == 1 ? "_as_bits" : "_as_bytes"), permuteType,
        wide);
  }
  const StringRef intrinsic = words        ? "llvm.x86.avx512.permvar.hi.256"
                              : parts == 1 ? "llvm.x86.avx512.permvar.qi.256"
                                           : "llvm.x86.avx512.permvar.qi.512";
  const StringRef permutedName = parts != 1       ? "_partner_bytes"
                                 : width == lanes ? "_partner"
                                                  : "_partner_wide";
  Value permuted =
      LLVM::CallIntrinsicOp::create(builder, named(permutedName), permuteType,
                                    builder.getStringAttr(intrinsic),
                                    ValueRange{wide, index})
          ->getResult(0);
  if (casts) {
    permuted = vector::BitCastOp::create(
        builder, named(width == lanes ? "_partner" : "_partner_words"),
        wideType, permuted);
  }
  if (width < lanes) {
    permuted = vector::ShuffleOp::create(
        builder, named("_partner"), permuted, permuted,
        llvm::to_vector(llvm::seq<int64_t>(0, width)));
  }
  return permuted;
}

/// `shuffle` returns the lanes of `first` and `second` that `mask` names, under
/// the name `suffix`: with the permute intrinsic where `permute` asks for the
/// workaround and the shuffle needs the intrinsic, and as a `vector.shuffle`
/// everywhere else.
[[nodiscard]] inline Value shuffle(OpBuilder &builder, lowering::NamedLoc named,
                                   StringRef suffix, Value first, Value second,
                                   ArrayRef<int64_t> mask,
                                   PermuteChoice permute) {
  if (permute == PermuteChoice::Intrinsic && first == second) {
    if (Value permuted = buildAvx512Permute(builder, named, first, mask)) {
      return permuted;
    }
  }
  return vector::ShuffleOp::create(builder, named(suffix), first, second, mask);
}

// NOTE: temporary workaround for a slow lowering of LLVM.
// `docs/llvm-workarounds.md` says when to remove the workaround, and holds the
// release of LLVM that was checked last and the measured gain.
//
// LLVM lowers a select in a 512-bit register whose mask keeps the
// minimum in one 256-bit half and the maximum in the other half as a shuffle of
// 128-bit lanes, `vshufi64x2`. LLVM then cannot fold the select into a masked
// maximum, so the layer costs one instruction more per register. The cause is
// the order in which `lowerV4X128Shuffle` in `X86ISelLowering.cpp` comes before
// `lowerShuffleAsBlend`. An empty inline assembly statement that passes the
// mask through a mask register hides the value of the mask from the lowering.
//
/// `hiddenHalfMask` returns the mask `bits` of one 512-bit register, made as a
/// constant read through an empty inline assembly statement.
[[nodiscard]] inline Value hiddenHalfMask(OpBuilder &builder,
                                          lowering::NamedLoc named,
                                          ArrayRef<bool> bits) {
  const Value constant =
      facets::maskConstant(builder, named("_half_mask"), bits);
  return LLVM::InlineAsmOp::create(builder, named("_half_mask_hidden"),
                                   constant.getType(), ValueRange{constant},
                                   /*asm_string=*/"", /*constraints=*/"=k,0",
                                   /*has_side_effects=*/false,
                                   /*is_align_stack=*/false,
                                   LLVM::tailcallkind::TailCallKind::None,
                                   LLVM::AsmDialectAttr(), ArrayAttr())
      .getRes();
}

/// `hideHalfMasks` returns the select mask `mask` of a layer with the part of
/// every register that splits taken from a hidden constant, where `policy` asks
/// for that. `bits` are the bits of `mask`.
[[nodiscard]] inline Value hideHalfMasks(OpBuilder &builder,
                                         lowering::NamedLoc named, Value mask,
                                         const maskpolicy::MaskPolicy &policy,
                                         ArrayRef<bool> bits) {
  const int64_t lanes = policy.splitLanes();
  for (const SmallVector<int64_t> &starts : policy.halfSplits(bits)) {
    if (starts.empty()) {
      continue;
    }
    const Value hidden =
        hiddenHalfMask(builder, named, bits.slice(starts[0], lanes));
    SmallVector<int64_t> repeat;
    SmallVector<int64_t> select;
    for (int64_t at : llvm::seq<int64_t>(0, bits.size())) {
      repeat.push_back(at % lanes);
      const bool splits = llvm::is_contained(starts, at - at % lanes);
      select.push_back(splits ? int64_t(bits.size()) + at : at);
    }
    const Value wide = vector::ShuffleOp::create(
        builder, named("_half_mask_wide"), hidden, hidden, repeat);
    mask = vector::ShuffleOp::create(builder, named("_mask_hidden"), mask, wide,
                                     select);
  }
  return mask;
}

} // namespace mlir::sortnet::workarounds

#endif // SORTNET_LIB_WORKAROUNDS_H
