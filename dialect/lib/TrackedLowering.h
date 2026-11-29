//===- TrackedLowering.h - The tracked lowering of an apply ------*- C++
//-*-===//
//
// The entry of the tracked lowering of design decision D5. The pass hands an
// apply to it and gets the two values that replace its results, and the module
// builds the ops of every layer on registers of one lane count. It does not
// decide which lowering an array takes: that is the measured policy of the
// pass.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_TRACKEDLOWERING_H
#define SORTNET_LIB_TRACKEDLOWERING_H

#include "Lowering.h"

#include "sortnet/Sortnet.h"

#include "mlir/IR/Builders.h"

#include <cstdint>

#include "Facets.h"
#include "MaskPolicy.h"
#include "Payload.h"
#include "Plan.h"
#include "Workarounds.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallString.h"

namespace mlir::sortnet::tracked {

namespace {

//===----------------------------------------------------------------------===//
// TrackedLowering
//===----------------------------------------------------------------------===//

/// `TrackedLowering` builds the ops of the layers of one `sortnet.apply` on
/// registers of `lanes` lanes. It shares each constant of a layer between the
/// registers that use the same pattern: LLVM cannot merge two inline assembly
/// statements, so the hidden select masks in particular need the sharing.
struct TrackedLowering {
  /// `NameOf` names the values of one register of one layer: it is the name
  /// location maker of `named` with the label and the register fixed.
  class NameOf {
  public:
    NameOf(const TrackedLowering &owner, StringRef label, int64_t r)
        : owner(owner), label(label), r(r) {}

    Location operator()(StringRef suffix) const {
      return owner.named(label, r, suffix);
    }

  private:
    const TrackedLowering &owner;
    StringRef label;
    int64_t r;
  };

  OpBuilder &builder;
  ApplyOp op;
  /// The location of `op`, which the name locations of the values nest in.
  Location opLoc;
  int64_t lanes;
  int64_t width;
  /// How many registers of `lanes` lanes hold the `width` positions.
  int64_t registers;
  /// The type of the keys, which answers what a comparison of two of them is.
  facets::ElementKind keys;
  /// The order of the sort, which says which position of a pair keeps the
  /// smaller value.
  facets::Direction order;
  lowering::Workarounds workarounds;
  /// What the run asks of the mask of a layer's select, which the pass built
  /// from its option.
  maskpolicy::MaskPolicy masks;
  /// The carried vector of an apply that carries one, or an empty `Payload`.
  mlir::sortnet::payload::Payload payload;

  /// What a shared constant of a layer is.
  enum class Kind {
    /// A shuffle mask, which belongs to its two source vectors.
    Shuffle,
    /// A short register widened to the width of the register that gathers from
    /// it.
    Widen,
    /// A select mask.
    Select,
    /// A mask of the low half of a 512-bit register, kept in a mask register by
    /// an empty inline assembly statement.
    HiddenLow,
    /// The same for the high half of a 512-bit register.
    HiddenHigh,
  };

  /// A constant of the layer that is being lowered.
  struct Constant {
    Kind kind;
    /// The shuffle mask, or the bits of a select mask.
    SmallVector<int64_t> pattern;
    /// The two sources of a shuffle, or null values for another kind.
    Value first;
    Value second;
    Value value;
  };

  /// A constant that a register of any layer may use again. LLVM cannot merge
  /// two inline assembly statements, so every hidden mask of a layer that is
  /// not shared this way costs the function one more mask register.
  SmallVector<Constant> constants;

  /// The bits of every select mask this op has written as a constant, in the
  /// order it wrote them, which is what the mask policy copies the free bits of
  /// a later layer from. A mask the run hides is no candidate: its register
  /// splits, and only a mask that splits the same way could copy it, which then
  /// shares that hidden constant through `lookUp` without the copy.
  SmallVector<SmallVector<bool>> selectBits;

  /// Index of `constants` by a hash of what each constant holds, so that a
  /// lookup reads the entries of one hash instead of every constant the op made
  /// so far. The widest sorts make thousands of them, and the map is only ever
  /// read: the order the constants are emitted in stays the order of
  /// `constants`, which is the layer order (`docs/design-rules.md` rule 8).
  llvm::DenseMap<llvm::hash_code, SmallVector<unsigned, 1>> cache;

  TrackedLowering(OpBuilder &builder, ApplyOp op, int64_t lanes,
                  lowering::Workarounds workarounds,
                  const maskpolicy::MaskPolicy &masks)
      : builder(builder), op(op), opLoc(op.getLoc()), lanes(lanes),
        width(facets::Array(op).width()),
        registers(planner::registerCount(lanes, width)), keys(op), order(op),
        workarounds(workarounds), masks(masks), payload(op, keys) {}

  /// `named` returns the name location of a value of register `r` of `label`,
  /// such as `layer3_r2_min`.
  [[nodiscard]] Location named(StringRef label, int64_t r,
                               StringRef suffix) const {
    return NameLoc::get(
        builder.getStringAttr(Twine(label) + "_r" + Twine(r) + suffix), opLoc);
  }

  /// `naming` binds the name locations of one register of one layer, so that a
  /// helper below needs no label and no register number.
  [[nodiscard]] NameOf naming(StringRef label, int64_t r) const {
    return NameOf(*this, label, r);
  }

  /// `length` returns how many positions register `r` holds.
  [[nodiscard]] int64_t length(int64_t r) const {
    return planner::registerLength(r * lanes, lanes, width);
  }

  /// `shuffle` returns the lanes of `first` and `second` that `mask` names, or
  /// `first` itself where the mask moves nothing, which is the case of a
  /// compare whose two registers already hold the same lane order.
  [[nodiscard]] Value shuffle(Value first, Value second, ArrayRef<int64_t> mask,
                              lowering::NamedLoc named, StringRef suffix) {
    const int64_t length = cast<VectorType>(first.getType()).getDimSize(0);
    const bool keepsOwnLanes =
        int64_t(mask.size()) == length &&
        llvm::all_of(llvm::enumerate(mask), [](const auto &lane) {
          return lane.value() == int64_t(lane.index());
        });
    if (keepsOwnLanes) {
      return first;
    }
    if (Value shared = lookUp(Kind::Shuffle, first, second, mask)) {
      return shared;
    }
    Value result;
    if (workarounds.permute && first == second) {
      result = mlir::sortnet::workarounds::buildAvx512Permute(builder, named,
                                                              first, mask);
    }
    if (!result) {
      result = vector::ShuffleOp::create(builder, named(suffix), first, second,
                                         builder.getDenseI64ArrayAttr(mask))
                   .getResult();
    }
    remember(Kind::Shuffle, SmallVector<int64_t>(mask), first, second, result);
    return result;
  }

  /// `atWidth` returns `source` as a vector of `length` lanes, the width of the
  /// register that gathers from it. Only the last register is shorter than the
  /// others. A shuffle returns no more lanes than its operands hold, so a short
  /// source is widened with an insert, where `base` stands for the lanes past
  /// the end of `source`. No gather mask reads those lanes, so `base` may hold
  /// anything there, and the register that gathers is the cheapest value at
  /// hand.
  [[nodiscard]] Value atWidth(Value source, Value base, int64_t length,
                              lowering::NamedLoc named) {
    if (cast<VectorType>(source.getType()).getDimSize(0) >= length) {
      return source;
    }
    if (Value shared = lookUp(Kind::Widen, source, base, {})) {
      return shared;
    }
    const Value widened = vector::InsertStridedSliceOp::create(
                              builder, named("_widened"), source, base,
                              ArrayRef<int64_t>{0}, ArrayRef<int64_t>{1})
                              .getResult();
    remember(Kind::Widen, {}, source, base, widened);
    return widened;
  }

  /// `selectMask` returns the constant that makes a select of the minimum and
  /// the maximum keep the minimum where `keep` is true, with every bit that
  /// `free` marks taken from a mask the op already wrote where the policy lets
  /// it, so that one written mask serves several layers.
  ///
  /// The mask policy of the run says whether a mask that fills one 256-bit half
  /// of a 512-bit register with the minimum and the other half with the maximum
  /// goes through an empty inline assembly statement rather than standing as a
  /// constant, judged per register: a register whose lanes the table has moved
  /// splits where the whole vector does not. The policy answers that question
  /// the same way for the bits it hands back as for `keep`, so the two build
  /// the same way.
  [[nodiscard]] Value selectMask(ArrayRef<bool> keep, ArrayRef<bool> free,
                                 lowering::NamedLoc named) {
    const SmallVector<bool> bits = masks.sharedMask(keep, free, selectBits);
    SmallVector<int64_t> pattern(bits.size());
    for (size_t at : llvm::seq<size_t>(0, bits.size())) {
      pattern[at] = bits[at] ? 1 : 0;
    }
    const std::optional<bool> split = masks.halfSplitOf(bits);
    Kind kind =
        split ? (*split ? Kind::HiddenLow : Kind::HiddenHigh) : Kind::Select;
    if (Value shared = lookUp(kind, {}, {}, pattern)) {
      return shared;
    }

    Value result;
    if (split) {
      result = mlir::sortnet::workarounds::hiddenHalfMask(
          builder, named, *split, int64_t(bits.size()));
    } else {
      result = facets::maskConstant(builder, named("_keep_min"), bits);
    }
    if (kind == Kind::Select) {
      selectBits.push_back(bits);
    }
    remember(kind, std::move(pattern), {}, {}, result);
    return result;
  }

  /// `minimum` returns the minimum of two vectors of one register, and
  /// `maximum` the maximum.
  [[nodiscard]] Value minimum(Value a, Value b,
                              lowering::NamedLoc named) const {
    return keys.minimum(builder, named("_min"), a, b);
  }

  [[nodiscard]] Value maximum(Value a, Value b,
                              lowering::NamedLoc named) const {
    return keys.maximum(builder, named("_max"), a, b);
  }

  /// `compareExchange` returns the register value after one layer whose lanes
  /// pair with the lanes of `partners`: the minimum and the maximum of `before`
  /// and `partners`, joined by the select that keeps the minimum where
  /// `keepMin` is true, whose mask takes the bits that `free` marks from a mask
  /// of an earlier layer where the policy lets it. Where the layer needs one
  /// side of its compares only, the one compare of that side does the work: a
  /// lane without a partner takes the extreme of itself, so it keeps its value,
  /// and both lanes of a pair hold the value that is kept.
  [[nodiscard]] Value compareExchange(ArrayRef<bool> keepMin,
                                      ArrayRef<bool> free, Value before,
                                      Value partners, facets::OneSided side,
                                      lowering::NamedLoc named) {
    if (!side.readsBoth()) {
      return side.keepsMaximum(order) ? maximum(before, partners, named)
                                      : minimum(before, partners, named);
    }
    const Value min = minimum(before, partners, named);
    const Value max = maximum(before, partners, named);
    const Value maskValue = selectMask(keepMin, free, named);
    return arith::SelectOp::create(builder, named(""), maskValue, min, max);
  }

  /// `lower` builds the ops of every layer of `op` before `op` and returns the
  /// value after the last layer, in the natural order, beside the reordered
  /// carried vector.
  [[nodiscard]] lowering::Lowered lower() {
    NetworkAttr network = op.getNetwork();
    const auto plans = planner::planLayers(network, lanes, width);

    SmallVector<Value> values;
    SmallVector<Value> carriedValues;
    loadRegisters(values, carriedValues);

    SmallVector<int64_t> laneOf = planner::naturalTable(lanes, width);
    for (size_t index : llvm::seq<size_t>(0, plans.size())) {
      SmallString<16> label;
      ("layer" + Twine(index + 1)).toVector(label);
      lowerLayer(plans[index], network.getLayer(index), label,
                 facets::OneSided::forLayer(network, uint32_t(index)), laneOf,
                 values, carriedValues);
    }
    return storeRegisters(network, laneOf, values, carriedValues);
  }

  /// `loadRegisters` extracts the register of each block of positions, and the
  /// carried register beside it where the apply carries one.
  void loadRegisters(SmallVectorImpl<Value> &values,
                     SmallVectorImpl<Value> &carriedValues) {
    values.assign(registers, {});
    carriedValues.assign(registers, {});
    for (int64_t r : llvm::seq<int64_t>(0, registers)) {
      int64_t start = r * lanes;
      int64_t held = length(r);
      values[r] = vector::ExtractStridedSliceOp::create(
                      builder, named("load", r, ""), op.getInput(),
                      ArrayRef<int64_t>{start}, ArrayRef<int64_t>{held},
                      ArrayRef<int64_t>{1})
                      .getResult();
      if (payload) {
        carriedValues[r] = vector::ExtractStridedSliceOp::create(
                               builder, named("load", r, "_carried"),
                               payload.input(), ArrayRef<int64_t>{start},
                               ArrayRef<int64_t>{held}, ArrayRef<int64_t>{1})
                               .getResult();
      }
    }
  }

  /// `storeRegisters` writes the value of each register back into the result
  /// vector at the block of positions it holds, beside the carried value of the
  /// layer.
  ///
  /// The store holds the natural order. Where planning did not reach it, the
  /// register gets the one shuffle that does. A register the caller does not
  /// read has no order to reach, and the value that reaches its lanes is the
  /// one that happens to be there (design decision D26).
  [[nodiscard]] lowering::Lowered
  storeRegisters(const NetworkAttr &network, ArrayRef<int64_t> laneOf,
                 ArrayRef<Value> values, ArrayRef<Value> carriedValues) {
    Value result = op.getInput();
    Value carriedResult = payload.input();
    for (int64_t r : llvm::seq<int64_t>(0, registers)) {
      int64_t start = r * lanes;
      int64_t held = length(r);
      SmallVector<int64_t> mask(held);
      bool natural = true;
      for (int64_t at : llvm::seq<int64_t>(0, held)) {
        mask[at] = laneOf[start + at];
        natural &= mask[at] == at;
      }
      const bool restores =
          !natural && planner::stores(network, r, lanes, width);
      result = joinRegister(values[r], mask, restores, result, r, start, "");
      if (payload) {
        carriedResult = joinRegister(carriedValues[r], mask, restores,
                                     carriedResult, r, start, "_carried");
      }
    }
    return {result, carriedResult};
  }

  /// `lowerLayer` builds the ops of one layer: the rule of every register in
  /// register order. The values and the table of the layer are only read, so
  /// that a register never reads a partner that another register has already
  /// replaced. The carried vector of a layer moves with the keys of that layer,
  /// so its registers are read and written the same way.
  void lowerLayer(const planner::LayerPlan &plan, ArrayRef<uint16_t> layer,
                  StringRef label, facets::OneSided side,
                  SmallVector<int64_t> &laneOf, SmallVector<Value> &values,
                  SmallVector<Value> &carriedValues) {
    // The gather rule needs the partner of every position; the other two rules
    // read the pairs of their group.
    SmallVector<int64_t> partner = planner::partnerTable(layer, width);

    SmallVector<int64_t> nextTable(laneOf.begin(), laneOf.end());
    SmallVector<Value> nextValues = values;
    SmallVector<Value> nextCarried = carriedValues;
    for (int64_t r : llvm::seq<int64_t>(0, registers)) {
      switch (plan.rules[r]) {
      case planner::RegisterRule::Untouched:
        break;
      case planner::RegisterRule::Inside:
        emitInside(
            plan,
            size_t(planner::findGroup(plan.groups, r) - plan.groups.data()), r,
            label, side, laneOf, values, nextValues, nextTable, carriedValues,
            nextCarried);
        break;
      case planner::RegisterRule::Cross:
        if (const planner::Group *group = planner::findGroup(plan.groups, r);
            group && group->low == r) {
          emitCross(plan, size_t(group - plan.groups.data()), label, side,
                    laneOf, values, nextValues, nextTable, carriedValues,
                    nextCarried);
        }
        break;
      case planner::RegisterRule::Gather:
        emitGather(r, partner, label, side, laneOf, values, nextValues,
                   carriedValues, nextCarried);
        break;
      }
    }
    // The layer is over, so what its compares leave behind becomes the table
    // and the set of register values.
    values.swap(nextValues);
    carriedValues.swap(nextCarried);
    laneOf.swap(nextTable);
  }

  /// `emitInside` builds the ops of a group whose pairs all stay inside the
  /// register: one shuffle to the partner lanes, a minimum, a maximum and a
  /// select. A lane without a pair is its own partner, which the full pairing
  /// of the rule excludes. Where the layer needs one side of its compares only,
  /// the shuffle and the one compare of that side do the work: a lane without a
  /// pair takes the maximum or the minimum of itself, so it keeps its value,
  /// and both lanes of a pair hold the value that is kept.
  void emitInside(const planner::LayerPlan &plan, size_t groupAt, int64_t r,
                  StringRef label, facets::OneSided side,
                  ArrayRef<int64_t> laneOf, ArrayRef<Value> values,
                  MutableArrayRef<Value> nextValues,
                  MutableArrayRef<int64_t> nextTable,
                  ArrayRef<Value> carriedValues,
                  MutableArrayRef<Value> nextCarried) {
    const planner::Group &group = plan.groups[groupAt];
    int64_t held = length(r);
    const auto named = naming(label, r);
    SmallVector<int64_t> mask = llvm::to_vector(llvm::seq<int64_t>(0, held));
    // The shuffle brings each lane the value of the other lane of its pair, and
    // the select keeps the minimum in the lane that reaches the position the
    // order gives it. `planner::selectLanes` is the one rule of those two
    // lanes, and `recordGroup` writes the same pair into the lane table below.
    const bool swapped = plan.swapsSelect[groupAt];
    SmallVector<bool> keepMin(held, false);
    for (const auto &[lo, hi] : group.pairs) {
      auto [lowerLane, upperLane] =
          planner::selectLanes(lo, hi, swapped, laneOf);
      mask[lowerLane] = upperLane;
      mask[upperLane] = lowerLane;
      keepMin[order.minLane(lowerLane, upperLane)] = true;
    }
    const Value partners =
        shuffle(values[r], values[r], mask, named, "_partner");
    Value keysAfter =
        compareExchange(keepMin, /*free=*/{}, values[r], partners, side, named);
    nextValues[r] = keysAfter;
    if (payload) {
      nextCarried[r] = payload.movedWithinRegister(
          builder, named, keysAfter, values[r], carriedValues[r],
          shuffle(carriedValues[r], carriedValues[r], mask, named,
                  "_carried_partner"));
    }
    planner::recordGroup(group, true, swapped, laneOf, nextTable);
  }

  /// `emitCross` builds the ops of a group that pairs each lane of one register
  /// with a lane of one other register: one shuffle that brings one of the two
  /// onto the lanes of their partners, a minimum and a maximum, and no select,
  /// because the minimum belongs to the lower register and the maximum to the
  /// higher one. Where the layer needs one side of its compares only, the other
  /// register keeps the values it already holds: its lanes either have no pair
  /// and are unchanged, or hold a value nothing reads. The carried registers
  /// follow with the compare mask of the pair and two blends.
  void emitCross(const planner::LayerPlan &plan, size_t groupAt,
                 StringRef label, facets::OneSided side,
                 ArrayRef<int64_t> laneOf, ArrayRef<Value> values,
                 MutableArrayRef<Value> nextValues,
                 MutableArrayRef<int64_t> nextTable,
                 ArrayRef<Value> carriedValues,
                 MutableArrayRef<Value> nextCarried) {
    const planner::Group &group = plan.groups[groupAt];
    int64_t held = length(group.low);
    const bool shufflesLow = plan.shufflesLow[groupAt];
    int64_t sourceReg = shufflesLow ? group.low : group.high;
    int64_t otherReg = shufflesLow ? group.high : group.low;
    const Value source = values[sourceReg];
    SmallVector<int64_t> mask(held, 0);
    for (const auto &[lo, hi] : group.pairs) {
      mask[shufflesLow ? laneOf[hi] : laneOf[lo]] =
          shufflesLow ? laneOf[lo] : laneOf[hi];
    }
    Value partners =
        shuffle(source, source, mask, naming(label, sourceReg), "_partner");
    const Value other = values[otherReg];
    const NameOf low = naming(label, group.low);
    // The register that keeps what reaches the lower position of a pair is the
    // lower one, and the register that keeps what reaches the upper position is
    // the higher one, whichever of the two the shuffle moved.
    if (!side.readsBoth()) {
      // The layer keeps one position of every pair, in the register that holds
      // that position: the lower register for the lower position, the higher
      // register for the upper one. `OneSided::keepsMaximum` is the one place
      // that says which extreme the kept position holds, so the kept register
      // asks for that compare alone.
      int64_t kept = side.onlyUpper() ? group.high : group.low;
      nextValues[kept] = side.keepsMaximum(order)
                             ? maximum(partners, other, low)
                             : minimum(partners, other, low);
    } else {
      const Value min = minimum(partners, other, low);
      const Value max = maximum(partners, other, low);
      nextValues[group.low] = order.lowerSide(min, max);
      nextValues[group.high] = order.upperSide(min, max);
    }
    if (payload) {
      blendCarried(group, mask, sourceReg, otherReg, partners, other, side,
                   label, carriedValues, nextCarried);
    }
    planner::recordGroup(group, shufflesLow, false, laneOf, nextTable);
  }

  /// `blendCarried` moves the carried values of a two-register compare.
  ///
  /// The two keys of the group answer once for both positions of every pair.
  /// The register the shuffle left alone keeps its lanes, and the shuffled one
  /// takes their numbering, so each register takes its carried values by side:
  /// the one compare of the pair says which side its minimum came from, and the
  /// two blends read that one mask inversely, so the lanes of a pair always
  /// take opposite sides and a pair of equal keys keeps both of its carried
  /// values.
  void blendCarried(const planner::Group &group, ArrayRef<int64_t> mask,
                    int64_t sourceReg, int64_t otherReg, Value partners,
                    Value other, facets::OneSided side, StringRef label,
                    ArrayRef<Value> carriedValues,
                    MutableArrayRef<Value> nextCarried) {
    Value carriedPartners =
        shuffle(carriedValues[sourceReg], carriedValues[sourceReg], mask,
                naming(label, sourceReg), "_carried_partner");
    const Value sourceWon = arith::CmpIOp::create(
        builder, named(label, group.low, "_won"),
        order.lowerPredicate(keys.isSigned()), partners, other);
    if (side.writesLower()) {
      nextCarried[group.low] =
          payload.blended(builder, naming(label, group.low), sourceWon,
                          carriedPartners, carriedValues[otherReg]);
    }
    if (side.writesUpper()) {
      nextCarried[group.high] =
          payload.blended(builder, naming(label, group.high), sourceWon,
                          carriedValues[otherReg], carriedPartners);
    }
  }

  /// `sourceMask` returns the mask of the shuffle that brings each lane of a
  /// gathered register the partner of the position it holds: lane `at` reads
  /// `laneInSource[at]` of the source `source[at]` names, and `offset` is added
  /// for every lane that does not come from `first`, because the lanes of the
  /// second source of a shuffle sit behind those of the first.
  [[nodiscard]] static SmallVector<int64_t>
  sourceMask(ArrayRef<int64_t> laneInSource, ArrayRef<int64_t> source,
             int64_t first, int64_t offset) {
    SmallVector<int64_t> mask(laneInSource.size());
    for (size_t at : llvm::seq<size_t>(0, laneInSource.size())) {
      mask[at] =
          source[at] == first ? laneInSource[at] : offset + laneInSource[at];
    }
    return mask;
  }

  /// `buildPartners` returns the vector that holds the partner of every lane of
  /// gathered register `r`, read out of the registers `regs`, which are either
  /// the key registers or the carried registers of the layer: one shuffle when
  /// the partners come from one register, one two-source shuffle when they come
  /// from two registers of the same length, and one shuffle per source, joined
  /// after that, when they come from more. `suffix` names the shuffles, so that
  /// the carried vector of a layer prints apart from its keys.
  [[nodiscard]] Value buildPartners(int64_t r,
                                    const planner::GatherSources &gathered,
                                    ArrayRef<Value> regs,
                                    lowering::NamedLoc named, StringRef suffix,
                                    StringRef partSuffix) {
    int64_t held = length(r);
    ArrayRef<int64_t> source = gathered.source;
    ArrayRef<int64_t> laneInSource = gathered.laneInSource;
    ArrayRef<int64_t> sources = gathered.sources;
    if (sources.size() == 1) {
      SmallVector<int64_t> mask =
          sourceMask(laneInSource, source, sources[0], 0);
      const Value wideSource = atWidth(regs[sources[0]], regs[r], held, named);
      return shuffle(wideSource, wideSource, mask, named, suffix);
    }
    if (sources.size() == 2 && length(sources[0]) == length(sources[1])) {
      const Value first = atWidth(regs[sources[0]], regs[r], held, named);
      const Value second = atWidth(regs[sources[1]], regs[r], held, named);
      // The lanes of the second source follow those of the first in the mask of
      // a two-source shuffle.
      int64_t offset = cast<VectorType>(first.getType()).getDimSize(0);
      SmallVector<int64_t> mask =
          sourceMask(laneInSource, source, sources[0], offset);
      return shuffle(first, second, mask, named, suffix);
    }
    // Each source fills the lanes it owns of a vector as wide as the
    // register, and the shuffles after it join those parts.
    SmallVector<Value> parts;
    for (int64_t from : sources) {
      SmallVector<int64_t> mask(held, vector::ShuffleOp::kPoisonIndex);
      for (int64_t lane : llvm::seq<int64_t>(0, held)) {
        if (source[lane] == from) {
          mask[lane] = laneInSource[lane];
        }
      }
      const Value wideSource = atWidth(regs[from], regs[r], held, named);
      parts.push_back(shuffle(wideSource, wideSource, mask, named, partSuffix));
    }
    Value partners = parts[0];
    for (size_t at : llvm::seq<size_t>(1, parts.size())) {
      SmallVector<int64_t> mask(held);
      for (int64_t lane : llvm::seq<int64_t>(0, held)) {
        mask[lane] = source[lane] == sources[at] ? held + lane : lane;
      }
      partners = shuffle(partners, parts[at], mask, named, suffix);
    }
    return partners;
  }

  /// `emitGather` builds the ops of a register that neither the inside rule nor
  /// the two-register rule covers, such as one that meets two or more registers
  /// in the layer: each lane gathers the partner of the position it holds, then
  /// a minimum, a maximum and a select. The register keeps its lane order, as
  /// the whole-vector lowering does. A lane without a partner gathers itself
  /// and so keeps its value. Where the layer needs one side of its compares
  /// only, the gather and the one compare of that side do the work: a lane
  /// without a partner takes the extreme of itself, and a paired lane holds the
  /// value that is kept in both of its lanes. The carried vector of the layer
  /// is gathered by the same patterns and moved by the same decision as the
  /// keys.
  void emitGather(int64_t r, ArrayRef<int64_t> partner, StringRef label,
                  facets::OneSided side, ArrayRef<int64_t> laneOf,
                  ArrayRef<Value> values, MutableArrayRef<Value> nextValues,
                  ArrayRef<Value> carriedValues,
                  MutableArrayRef<Value> nextCarried) {
    const auto named = naming(label, r);
    planner::GatherSources gathered =
        planner::gatherSources(r, partner, laneOf, lanes, width, order);
    Value partners =
        buildPartners(r, gathered, values, named, "_partner", "_part");
    Value keysAfter = compareExchange(gathered.keepMin, gathered.free,
                                      values[r], partners, side, named);
    nextValues[r] = keysAfter;
    if (payload) {
      Value carriedPartners =
          buildPartners(r, gathered, carriedValues, named, "_carried_partner",
                        "_carried_part");
      nextCarried[r] =
          payload.movedWithinRegister(builder, named, keysAfter, values[r],
                                      carriedValues[r], carriedPartners);
    }
  }

private:
  /// `joinRegister` writes `value` into `into` at the block of positions
  /// `start` names, after the one shuffle that brings it back to the natural
  /// order where planning did not leave it there. `suffix` names what the
  /// register holds, so that the carried vector prints apart from the keys of
  /// the layer.
  [[nodiscard]] Value joinRegister(Value value, ArrayRef<int64_t> mask,
                                   bool restores, Value into,
                                   int64_t registerAt, int64_t start,
                                   StringRef suffix) {
    SmallString<32> natural;
    SmallString<32> joined;
    if (restores) {
      value = shuffle(value, value, mask, naming("join", registerAt),
                      (Twine(suffix) + "_natural").toStringRef(natural));
    }
    return vector::InsertStridedSliceOp::create(
               builder,
               named("join", registerAt,
                     (Twine(suffix) + "_joined").toStringRef(joined)),
               value, into, ArrayRef<int64_t>{start}, ArrayRef<int64_t>{1})
        .getResult();
  }

  /// `constKey` hashes what makes two constants the same value.
  static llvm::hash_code constKey(Kind kind, Value first, Value second,
                                  ArrayRef<int64_t> pattern) {
    return llvm::hash_combine(
        static_cast<unsigned>(kind), first, second,
        llvm::hash_combine_range(pattern.begin(), pattern.end()));
  }

  /// `lookUp` returns the value of the constant of `kind` that holds `pattern`
  /// between `first` and `second`, or a null value when the op holds none.
  [[nodiscard]] Value lookUp(Kind kind, Value first, Value second,
                             ArrayRef<int64_t> pattern) const {
    const auto found = cache.find(constKey(kind, first, second, pattern));
    if (found == cache.end()) {
      return {};
    }
    for (unsigned at : found->second) {
      const Constant &constant = constants[at];
      if (constant.kind == kind && constant.first == first &&
          constant.second == second && constant.pattern == pattern) {
        return constant.value;
      }
    }
    return {};
  }

  /// `remember` adds a constant of the op to `constants` and to `cache`.
  void remember(Kind kind, SmallVector<int64_t> pattern, Value first,
                Value second, Value value) {
    const unsigned at = constants.size();
    constants.push_back({kind, std::move(pattern), first, second, value});
    cache[constKey(kind, first, second, constants[at].pattern)].push_back(at);
  }
};

} // namespace

/// `lowerTracked` lowers `op` one register of `lanes` lanes at a time, with the
/// table of design decision D5. `masks` is the mask policy the pass built for
/// the run, which says what the mask of a layer's select is made of.
[[nodiscard]] inline lowering::Lowered
lowerTracked(OpBuilder &builder, ApplyOp op, int64_t lanes,
             lowering::Workarounds workarounds,
             const maskpolicy::MaskPolicy &masks) {
  return TrackedLowering(builder, op, lanes, workarounds, masks).lower();
}

} // namespace mlir::sortnet::tracked

#endif // SORTNET_LIB_TRACKEDLOWERING_H
