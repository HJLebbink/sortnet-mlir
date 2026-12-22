//===- Workarounds.h - The LLVM workarounds of the lowering ------*- C++
//-*-===//
//
// The two temporary LLVM workarounds of `docs/llvm-workarounds.md`, which says
// when to remove each. Both workarounds answer one question about one layer. A
// path reaches the permute workaround through the pass option alone, and the
// mask workaround through the mask policy of `MaskPolicy.h`, which the pass
// builds from the option. The module builds the constant of a workaround and
// names the register the constant applies to. `HalfSplits.h` holds the
// questions about the bits of a mask that the mask workaround answers. The
// module reads no pass option, chooses no lowering and emits no ops of a layer.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_WORKAROUNDS_H
#define SORTNET_LIB_WORKAROUNDS_H

#include "Facets.h"
#include "HalfSplits.h"
#include "Lowering.h"
#include "MaskPolicy.h"

#include "mlir/IR/Builders.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <optional>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "llvm/ADT/Sequence.h"
#include <algorithm>

namespace mlir::sortnet::workarounds {

namespace {

/// `keepsDoublewords` reports whether `partner` moves whole doublewords of
/// 16-bit values, with each doubleword keeping the order of the two words of
/// the doubleword. LLVM lowers a shuffle that keeps doublewords with one
/// `vpermd`, `vpermq` or `vshufi64x2` of the doublewords, instead of the
/// `vpermw` that a shuffle of single words needs.
[[nodiscard]] bool keepsDoublewords(ArrayRef<int64_t> partner) {
  int64_t width = partner.size();
  if (width % 2 != 0 && partner[width - 1] != width - 1) {
    return false;
  }
  for (int64_t pair : llvm::seq<int64_t>(0, width / 2)) {
    if (partner[2 * pair] % 2 != 0 ||
        partner[2 * pair + 1] != partner[2 * pair] + 1) {
      return false;
    }
  }
  return true;
}

/// `intrinsicLanes` returns how many values of `bits` bits the register of the
/// intrinsic permutes, or 0 when the shuffle does not need the intrinsic.
///
/// The register LLVM keeps the values in, in values of `bits` bits: up to a
/// 256-bit register of 8-bit values, up to a 512-bit register of 16-bit values.
/// Beyond that LLVM splits the vector into separate registers, and a register
/// of the intrinsic would reach past the values.
[[nodiscard]] int64_t intrinsicLanes(unsigned bits, int64_t width) {
  return bits == 8 ? 32 : bits == 16 ? (width <= 16 ? 16 : 32) : 0;
}

/// `permuteLaneBits` is the width of one lane of an x86 byte or word permute:
/// the intrinsic permutes inside each 128-bit lane, or across lanes by a
/// separate instruction.
constexpr unsigned permuteLaneBits = 128;

/// `crossesLanes` reports whether `partner` moves one of the `width` values of
/// `bits` bits between the 128-bit lanes of a register.
[[nodiscard]] bool crossesLanes(ArrayRef<int64_t> partner, unsigned bits,
                                int64_t width) {
  return llvm::any_of(llvm::seq<int64_t>(0, width), [&](int64_t at) {
    return at / (permuteLaneBits / bits) !=
           partner[at] / (permuteLaneBits / bits);
  });
}

/// `permuteIndex` returns the constant index of the intrinsic: the element
/// positions the shuffle of `partner` names, in units of `permuteBits` bits, in
/// a register of `lanes` values of the type of `current`. The intrinsic takes a
/// full register, so a position past the end of `partner` keeps the element of
/// the position. A lane that the shuffle leaves undefined holds the poison
/// index of `vector.shuffle`, a negative number. No later op reads such a
/// lane, so the index of the lane keeps the low bits of the number.
[[nodiscard]] Value permuteIndex(OpBuilder &builder, lowering::NamedLoc named,
                                 VectorType type, ArrayRef<int64_t> partner,
                                 unsigned permuteBits, int64_t lanes) {
  int64_t width = type.getDimSize(0);
  int64_t valuesOf = type.getElementTypeBitWidth() / permuteBits;
  int64_t elements = lanes * valuesOf;
  auto permuteType =
      VectorType::get({elements}, builder.getIntegerType(permuteBits));
  SmallVector<APInt> pattern;
  for (int64_t at : llvm::seq<int64_t>(0, elements)) {
    int64_t value = at / valuesOf;
    int64_t from = value < width ? partner[value] : value;
    pattern.push_back(APInt(permuteBits, from * valuesOf + at % valuesOf,
                            /*isSigned=*/false, /*implicitTrunc=*/true));
  }
  return arith::ConstantOp::create(
      builder, named("_partner_index"),
      cast<TypedAttr>(DenseElementsAttr::get(permuteType, pattern)));
}

/// `narrowToValues` returns the permuted register as the `width` values of the
/// layer before the permute. A matching bitcast turns the register back into
/// the element type of the layer, so the minimum and the maximum of the layer
/// see floats, and a final shuffle drops the lanes that the intrinsic filled.
[[nodiscard]] Value narrowToValues(OpBuilder &builder, lowering::NamedLoc named,
                                   Value permuted, VectorType wideType,
                                   bool casts, int64_t width, int64_t lanes) {
  if (casts) {
    permuted =
        vector::BitCastOp::create(
            builder, named(width == lanes ? "_partner" : "_partner_words"),
            wideType, permuted)
            .getResult();
  }
  if (width == lanes) {
    return permuted;
  }
  return vector::ShuffleOp::create(builder, named("_partner"), permuted,
                                   permuted,
                                   builder.getDenseI64ArrayAttr(llvm::to_vector(
                                       llvm::seq<int64_t>(0, width))));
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
/// The intrinsic returns as many lanes as the intrinsic reads, so a shuffle
/// that narrows a register keeps the `vector.shuffle`. `buildAvx512Permute`
/// permutes 16-bit values as bytes, whose index takes the bytes `2w` and
/// `2w + 1` of the register for word `w`, because the byte permute of a
/// 512-bit register costs port 0 nothing. The intrinsic takes a full register,
/// so `buildAvx512Permute` widens a shorter vector first and narrows the
/// result after, and casts the bytes to and from the words.
[[nodiscard]] inline Value buildAvx512Permute(OpBuilder &builder,
                                              lowering::NamedLoc named,
                                              Value current,
                                              ArrayRef<int64_t> partner) {
  const auto type = cast<VectorType>(current.getType());
  const unsigned bits = type.getElementTypeBitWidth();
  int64_t width = type.getDimSize(0);
  int64_t lanes = intrinsicLanes(bits, width);
  // Below half a 256-bit register LLVM uses a 128-bit register, and the
  // intrinsic takes a full register.
  if (lanes == 0 || width <= permuteLaneBits / bits || width > lanes) {
    return {};
  }
  // The tracked lowering gathers the partners of a register that the array
  // fills in part from a whole register, with a pattern of fewer lanes than
  // the whole register holds.
  if (int64_t(partner.size()) != width) {
    return {};
  }
  if (!crossesLanes(partner, bits, width) ||
      (bits == 16 && keepsDoublewords(partner))) {
    return {};
  }

  // The element type the intrinsic permutes: bytes, except for 16-bit values
  // of one 256-bit register. There `vpermw` costs one micro-operation per port,
  // as `vpermb` does, and the model of every sort of 16 values gives the word
  // permute 17.29 cycles against the 17.51 of the byte permute.
  const unsigned permuteBits = bits == 16 && lanes == 16 ? 16 : 8;
  int64_t elements = lanes * (bits / permuteBits);
  const auto wideType = VectorType::get({lanes}, type.getElementType());
  auto permuteType =
      VectorType::get({elements}, builder.getIntegerType(permuteBits));
  const Value index =
      permuteIndex(builder, named, type, partner, permuteBits, lanes);
  SmallVector<int64_t> widen = llvm::to_vector(llvm::seq<int64_t>(0, width));
  widen.resize(lanes, vector::ShuffleOp::kPoisonIndex);
  // The intrinsic takes the register operand and the index operand as one
  // integer vector type, so a vector of floats goes to the intrinsic as the
  // bits of the values and comes back as floats again. Casting only when the
  // width changes would leave a float layer holding an integer vector, which
  // `arith.minnumf` rejects.
  const bool casts =
      permuteBits != bits || isa<FloatType>(type.getElementType());
  Value wide = current;
  if (width < lanes) {
    wide = vector::ShuffleOp::create(builder, named("_wide"), current, current,
                                     builder.getDenseI64ArrayAttr(widen));
  }
  if (casts) {
    wide = vector::BitCastOp::create(
               builder, named(permuteBits == bits ? "_as_bits" : "_as_bytes"),
               permuteType, wide)
               .getResult();
  }
  const StringRef name =
      permuteBits != 8 ? "llvm.x86.avx512.permvar.hi.256"
                       : (elements == 32 ? "llvm.x86.avx512.permvar.qi.256"
                                         : "llvm.x86.avx512.permvar.qi.512");
  // A byte permute of 8-bit values already returns the partners, because a
  // value is one byte there.
  const StringRef permutedName =
      permuteBits == bits ? (width == lanes ? "_partner" : "_partner_wide")
                          : "_partner_bytes";
  const Value permuted =
      LLVM::CallIntrinsicOp::create(builder, named(permutedName), permuteType,
                                    builder.getStringAttr(name),
                                    ValueRange{wide, index})
          ->getResult(0);
  return narrowToValues(builder, named, permuted, wideType, casts, width,
                        lanes);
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
/// `hiddenHalfMask` returns the mask of one 512-bit register of `lanes` lanes
/// that holds one value in the half `lowIsTrue` names and the other value in
/// the other half, made as the constant of that pattern read through an empty
/// inline assembly statement.
[[nodiscard]] inline Value hiddenHalfMask(OpBuilder &builder,
                                          lowering::NamedLoc named,
                                          bool lowIsTrue, int64_t lanes) {
  SmallVector<bool> halves(lanes, !lowIsTrue);
  std::fill_n(halves.begin(), lanes / 2, lowIsTrue);
  const Value constant =
      facets::maskConstant(builder, named("_half_mask"), halves);
  return LLVM::InlineAsmOp::create(
             builder, named("_half_mask_hidden"),
             cast<VectorType>(constant.getType()), ValueRange{constant},
             /*asm_string=*/"", /*constraints=*/"=k,0",
             /*has_side_effects=*/false,
             /*is_align_stack=*/false, LLVM::tailcallkind::TailCallKind::None,
             LLVM::AsmDialectAttr(), ArrayAttr())
      .getRes();
}

/// `hideHalfMasks` returns `mask` with the part of every register in `splits`
/// taken from that statement. `keys` is the kind of key the layer compares,
/// which says how many keys fill a register. The mask holds one bit per lane of
/// the layer, so the width of the mask is the width the hidden parts join into.
[[nodiscard]] inline Value hideHalfMasks(OpBuilder &builder,
                                         lowering::NamedLoc named, Value mask,
                                         const halfsplits::HalfSplits &splits,
                                         const facets::ElementKind &keys) {
  int64_t lanes = halfsplits::splitLanes(keys);
  int64_t width = cast<VectorType>(mask.getType()).getDimSize(0);
  SmallVector<int64_t> repeat;
  for (int64_t at : llvm::seq<int64_t>(0, width)) {
    repeat.push_back(at % lanes);
  }
  for (bool lowIsTrue : {false, true}) {
    ArrayRef<int64_t> starts = splits[lowIsTrue];
    if (starts.empty()) {
      continue;
    }
    const Value hidden = hiddenHalfMask(builder, named, lowIsTrue, lanes);
    Value wide =
        vector::ShuffleOp::create(builder, named("_half_mask_wide"), hidden,
                                  hidden, builder.getDenseI64ArrayAttr(repeat));
    SmallVector<int64_t> select = llvm::to_vector(llvm::seq<int64_t>(0, width));
    for (int64_t start : starts) {
      for (int64_t at : llvm::seq<int64_t>(start, start + lanes)) {
        select[at] = width + at;
      }
    }
    mask = vector::ShuffleOp::create(builder, named("_mask_hidden"), mask, wide,
                                     builder.getDenseI64ArrayAttr(select));
  }
  return mask;
}

/// `hideHalfMasks(builder, named, mask, policy, bits)` returns the select mask
/// `mask` of a layer as the mask policy `policy` of the run asks for the mask:
/// with the part of every register that splits taken from the hidden constant
/// of that half. `bits` are the bits of `mask`, which say which registers
/// split. A run that hides no mask, and a layer whose mask splits no register,
/// get `mask` back.
[[nodiscard]] inline Value hideHalfMasks(OpBuilder &builder,
                                         lowering::NamedLoc named, Value mask,
                                         const maskpolicy::MaskPolicy &policy,
                                         ArrayRef<bool> bits) {
  if (!policy.hidesHalfMasks()) {
    return mask;
  }
  return hideHalfMasks(builder, named, mask,
                       halfsplits::findHalfSplits(bits, policy.keyKind()),
                       policy.keyKind());
}

} // namespace mlir::sortnet::workarounds

#endif // SORTNET_LIB_WORKAROUNDS_H
