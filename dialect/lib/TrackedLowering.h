//===- TrackedLowering.h - The tracked lowering of an apply ------*- C++
//-*-===//
//
// `lowerTracked` is the entry of the tracked lowering of design decision D5.
// The pass hands an apply to `lowerTracked`, and `lowerTracked` returns the
// two values that replace the results of the apply. The module builds the ops
// of every layer on registers of one lane count. `lowerTracked` does not
// decide which lowering an array takes: the measured policy of the pass holds
// that choice.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_TRACKEDLOWERING_H
#define SORTNET_LIB_TRACKEDLOWERING_H

#include "Facets.h"
#include "Lowering.h"
#include "MaskPolicy.h"
#include "Payload.h"
#include "Plan.h"
#include "Workarounds.h"

#include "sortnet/Passes.h"
#include "sortnet/Sortnet.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallString.h"

#include <cstdint>
#include <string>
#include <tuple>

namespace mlir::sortnet::tracked {

namespace {

/// `TrackedLowering` builds the ops of the layers of one `sortnet.apply` on
/// registers of `layout`.
class TrackedLowering {
public:
  TrackedLowering(OpBuilder &builder, ApplyOp op, int64_t lanes,
                  PermuteChoice permute, const maskpolicy::MaskPolicy &masks)
      : builder(builder), op(op), layout{lanes, facets::width(op)}, keys(op),
        order(op), permute(permute), masks(masks) {}

  /// `lower` builds the ops of every layer of `op` before `op` and returns the
  /// value after the last layer, in the natural order, beside the reordered
  /// carried vector.
  [[nodiscard]] lowering::Lowered lower() {
    NetworkAttr network = op.getNetwork();
    State state = loadRegisters();
    for (const auto &[index, plan] :
         llvm::enumerate(planner::planLayers(network, layout))) {
      SmallString<16> label;
      ("layer" + Twine(index + 1)).toVector(label);
      state = lowerLayer(
          plan, network.getLayer(index),
          LayerStep{label, {network, uint32_t(index)}, state, state});
    }
    return storeRegisters(network, state);
  }

private:
  OpBuilder &builder;
  ApplyOp op;
  planner::Layout layout;
  facets::ElementKind keys;
  facets::Direction order;
  PermuteChoice permute;
  const maskpolicy::MaskPolicy &masks;

  /// The shuffles, the widened registers and the select masks that a register
  /// of any layer may use again, each under the values that the constant reads
  /// and the pattern of the constant. A select mask reads no value, and a
  /// widened register has no pattern, so no two kinds share a key. LLVM cannot
  /// merge two inline assembly statements, so a hidden mask that no register
  /// shares costs the function one more mask register. Nothing walks the map,
  /// so the order of the keys reaches no op.
  llvm::DenseMap<std::tuple<Value, Value, SmallVector<int64_t>>, Value> shared;

  /// The bits of every select mask that stands as a constant, in the order of
  /// writing, out of which the mask policy fills the free bits of a later
  /// layer. A hidden mask is no candidate: only a mask that splits alike could
  /// copy a hidden mask, and such a copy is the hidden constant itself.
  SmallVector<SmallVector<bool>> written;

  /// `State` is what the registers hold between two layers.
  struct State {
    /// The register lane that holds the value of each position.
    SmallVector<int64_t> laneOf;
    /// The value of each key register.
    SmallVector<Value> keys;
    /// The value of each carried register, which is null where the apply
    /// carries nothing.
    SmallVector<Value> carried;
  };

  /// `LayerStep` is one layer while `lowerLayer` builds the ops of the layer.
  struct LayerStep {
    /// The name of the layer, such as `layer3`.
    StringRef label;
    /// The side of the compares that the rest of the network reads.
    facets::OneSided side;
    /// The state before the layer. The rule of every register reads the state
    /// `before` alone, so no register reads a partner that another register has
    /// already replaced.
    const State &before;
    /// The state after the layer.
    State after;
  };

  /// `naming` returns the maker of the name locations of register `r` of
  /// `label`, such as `layer3_r2_min`.
  [[nodiscard]] auto naming(StringRef label, int64_t r) {
    return [this, label, r](StringRef suffix) -> Location {
      return NameLoc::get(
          builder.getStringAttr(Twine(label) + "_r" + Twine(r) + suffix),
          op.getLoc());
    };
  }

  /// `once` returns the shared constant of `first`, `second` and `pattern`,
  /// which `build` makes on the first use.
  [[nodiscard]] Value once(Value first, Value second, ArrayRef<int64_t> pattern,
                           llvm::function_ref<Value()> build) {
    const std::tuple key(first, second, SmallVector<int64_t>(pattern));
    if (const Value made = shared.lookup(key)) {
      return made;
    }
    const Value made = build();
    shared[key] = made;
    return made;
  }

  /// `shuffle` returns the lanes of `first` and `second` that `mask` names.
  /// `shuffle` returns `first` where the mask moves nothing, which is the case
  /// of a compare whose two registers already hold an equal lane order.
  [[nodiscard]] Value shuffle(Value first, Value second, ArrayRef<int64_t> mask,
                              lowering::NamedLoc named, StringRef suffix) {
    if (llvm::equal(mask, llvm::seq<int64_t>(0, lengthOf(first)))) {
      return first;
    }
    return once(first, second, mask, [&] {
      return workarounds::shuffle(builder, named, suffix, first, second, mask,
                                  permute);
    });
  }

  /// `lengthOf` returns how many lanes the vector `value` holds.
  [[nodiscard]] static int64_t lengthOf(Value value) {
    return cast<VectorType>(value.getType()).getDimSize(0);
  }

  /// `selectMask` returns the constant that makes a select of the minimum and
  /// the maximum keep the minimum where `keep` is true. The mask policy fills
  /// the bits that `free` marks out of a mask the op already wrote, and says
  /// whether the mask goes through an empty inline assembly statement. The
  /// policy judges per register: a register whose lanes the table has moved
  /// splits where the whole vector does not.
  [[nodiscard]] Value selectMask(ArrayRef<bool> keep, ArrayRef<bool> free,
                                 lowering::NamedLoc named) {
    const SmallVector<bool> bits = masks.sharedMask(keep, free, written);
    return once({}, {}, SmallVector<int64_t>(bits.begin(), bits.end()), [&] {
      if (masks.halfSplits(bits) != maskpolicy::HalfSplits()) {
        return workarounds::hiddenHalfMask(builder, named, bits);
      }
      written.push_back(bits);
      return facets::maskConstant(builder, named("_keep_min"), bits);
    });
  }

  /// `keptSide` returns the one extreme of `a` and `b` that a layer keeps where
  /// the rest of the network reads one side of the compares only.
  [[nodiscard]] Value keptSide(facets::OneSided side, Value a, Value b,
                               lowering::NamedLoc named) {
    return side.keepsMaximum(order)
               ? keys.maximum(builder, named("_max"), a, b)
               : keys.minimum(builder, named("_min"), a, b);
  }

  /// `compareExchange` returns the register value after one layer whose lanes
  /// pair with the lanes of `partners`: the minimum and the maximum of `before`
  /// and `partners`, joined by the select that keeps the minimum where
  /// `keepMin` is true. Where the layer needs one side of the compares only,
  /// one compare of that side does the work, and both lanes of a pair hold the
  /// kept value. A lane without a partner compares two equal inputs, so the
  /// lane keeps the value already there.
  [[nodiscard]] Value compareExchange(ArrayRef<bool> keepMin,
                                      ArrayRef<bool> free, Value before,
                                      Value partners, facets::OneSided side,
                                      lowering::NamedLoc named) {
    if (!side.readsBoth()) {
      return keptSide(side, before, partners, named);
    }
    const Value min = keys.minimum(builder, named("_min"), before, partners);
    const Value max = keys.maximum(builder, named("_max"), before, partners);
    const Value mask = selectMask(keepMin, free, named);
    return arith::SelectOp::create(builder, named(""), mask, min, max);
  }

  /// `loadRegisters` extracts the register of each block of positions, in the
  /// natural lane order, and the carried register beside the key register.
  [[nodiscard]] State loadRegisters() {
    State state{layout.naturalTable(), {}, {}};
    for (int64_t r : llvm::seq<int64_t>(0, layout.count())) {
      const auto extract = [&](Value array, StringRef suffix) -> Value {
        return vector::ExtractStridedSliceOp::create(
            builder, naming("load", r)(suffix), array,
            ArrayRef<int64_t>{r * layout.lanes},
            ArrayRef<int64_t>{layout.length(r)}, ArrayRef<int64_t>{1});
      };
      state.keys.push_back(extract(op.getInput(), ""));
      state.carried.push_back(
          op.getPayload() ? extract(op.getPayload(), "_carried") : Value());
    }
    return state;
  }

  /// `storeRegisters` writes the value of each register back into the result
  /// vector at the block of positions of the register, beside the carried
  /// value.
  ///
  /// The store holds the natural order. Where planning did not reach the
  /// natural order, the register gets the single shuffle that does. A register
  /// the caller does not read has no order to reach, and any value may reach
  /// the lanes of such a register (design decision D26).
  [[nodiscard]] lowering::Lowered storeRegisters(const NetworkAttr &network,
                                                 const State &state) {
    lowering::Lowered result{op.getInput(), op.getPayload()};
    for (int64_t r : llvm::seq<int64_t>(0, layout.count())) {
      const int64_t start = r * layout.lanes;
      const auto named = naming("join", r);
      const auto join = [&](Value value, Value into,
                            StringRef suffix) -> Value {
        if (planner::stores(network, r, layout)) {
          value = shuffle(value, value,
                          ArrayRef(state.laneOf).slice(start, layout.length(r)),
                          named, (suffix + "_natural").str());
        }
        return vector::InsertStridedSliceOp::create(
            builder, named((suffix + "_joined").str()), value, into,
            ArrayRef<int64_t>{start}, ArrayRef<int64_t>{1});
      };
      result.keys = join(state.keys[r], result.keys, "");
      if (result.carried) {
        result.carried = join(state.carried[r], result.carried, "_carried");
      }
    }
    return result;
  }

  /// `lowerLayer` builds the ops of one layer, the rule of every register in
  /// register order, and returns the state after the layer. The carried
  /// registers are read and written like the key registers.
  [[nodiscard]] State lowerLayer(const planner::LayerPlan &plan,
                                 ArrayRef<uint16_t> layer, LayerStep step) {
    const auto partner = planner::partnerTable(layer, layout.width);
    for (auto [r, rule] : llvm::enumerate(plan.rules)) {
      switch (rule) {
      case planner::RegisterRule::Untouched:
        break;
      case planner::RegisterRule::Inside:
        emitInside(step, *plan.groupOf(r));
        break;
      case planner::RegisterRule::Cross:
        if (const planner::Group &group = *plan.groupOf(r);
            group.low == int64_t(r)) {
          emitCross(step, group);
        }
        break;
      case planner::RegisterRule::Gather:
        emitGather(step, r, partner);
        break;
      }
    }
    step.after.laneOf = plan.after(step.before.laneOf);
    return std::move(step.after);
  }

  /// `emitInside` builds the ops of a group whose pairs all stay inside the
  /// register: one shuffle to the partner lanes, a minimum, a maximum and a
  /// select.
  void emitInside(LayerStep &step, const planner::Group &group) {
    const State &before = step.before;
    const int64_t r = group.low;
    const auto named = naming(step.label, r);
    SmallVector<int64_t> mask(layout.length(r));
    SmallVector<bool> keepMin(layout.length(r), false);
    for (const auto &[lo, hi] : group.pairs) {
      const auto [lower, upper] = group.selectLanes(lo, hi, before.laneOf);
      mask[lower] = upper;
      mask[upper] = lower;
      keepMin[order.minEnd(lower, upper)] = true;
    }
    const Value partners =
        shuffle(before.keys[r], before.keys[r], mask, named, "_partner");
    step.after.keys[r] = compareExchange(keepMin, /*free=*/{}, before.keys[r],
                                         partners, step.side, named);
    if (before.carried[r]) {
      moveCarried(step, r, named,
                  shuffle(before.carried[r], before.carried[r], mask, named,
                          "_carried_partner"));
    }
  }

  /// `moveCarried` moves the carried values of register `r` with the keys that
  /// the layer moved inside the register. `partners` holds the carried value of
  /// the partner of each lane.
  void moveCarried(LayerStep &step, int64_t r, lowering::NamedLoc named,
                   Value partners) {
    step.after.carried[r] =
        payload::moved(builder, named, step.after.keys[r], step.before.keys[r],
                       step.before.carried[r], [&] { return partners; });
  }

  /// `emitCross` builds the ops of a group that pairs each lane of one register
  /// with a lane of one other register: one shuffle that brings one register
  /// onto the lanes of the partners, a minimum and a maximum, and no select,
  /// because the minimum belongs to one register and the maximum to the other.
  /// Where the layer needs one side of the compares only, the other register
  /// keeps the values already there, which nothing reads.
  void emitCross(LayerStep &step, const planner::Group &group) {
    const State &before = step.before;
    const bool shufflesLow = group.shufflesLow;
    const int64_t sourceReg = shufflesLow ? group.low : group.high;
    const int64_t otherReg = shufflesLow ? group.high : group.low;
    SmallVector<int64_t> mask(layout.length(group.low));
    for (const auto &[lo, hi] : group.pairs) {
      mask[before.laneOf[shufflesLow ? hi : lo]] =
          before.laneOf[shufflesLow ? lo : hi];
    }
    const auto partnersOf = [&](Value source, StringRef suffix) {
      return shuffle(source, source, mask, naming(step.label, sourceReg),
                     suffix);
    };
    const Value partners = partnersOf(before.keys[sourceReg], "_partner");
    const Value other = before.keys[otherReg];
    const auto low = naming(step.label, group.low);
    if (step.side.readsBoth()) {
      const Value min = keys.minimum(builder, low("_min"), partners, other);
      const Value max = keys.maximum(builder, low("_max"), partners, other);
      step.after.keys[group.low] = order.lowerSide(min, max);
      step.after.keys[group.high] = order.upperSide(min, max);
    } else {
      const int64_t kept = step.side.writesLower() ? group.low : group.high;
      step.after.keys[kept] = keptSide(step.side, partners, other, low);
    }
    if (!before.carried[otherReg]) {
      return;
    }

    // One compare of the two keys of each pair says which side the lower value
    // of the pair came from, and two blends read that mask inversely. The lanes
    // of a pair therefore take opposite sides, so a pair of equal keys keeps
    // both carried values.
    const Value carriedPartners =
        partnersOf(before.carried[sourceReg], "_carried_partner");
    const Value carriedOther = before.carried[otherReg];
    const Value sourceWon = arith::CmpIOp::create(
        builder, low("_won"), order.lowerPredicate(keys.isSigned()), partners,
        other);
    if (step.side.writesLower()) {
      step.after.carried[group.low] = arith::SelectOp::create(
          builder, low("_carried"), sourceWon, carriedPartners, carriedOther);
    }
    if (step.side.writesUpper()) {
      step.after.carried[group.high] = arith::SelectOp::create(
          builder, naming(step.label, group.high)("_carried"), sourceWon,
          carriedOther, carriedPartners);
    }
  }

  /// `buildPartners` returns the vector that holds the partner of every lane of
  /// gathered register `r`, read out of the registers `regs`, which are either
  /// the key registers or the carried registers of the layer. One source
  /// register costs one shuffle; two registers of equal length cost one
  /// two-source shuffle; more sources cost one shuffle per source, joined after
  /// the per-source shuffles. `prefix` names the shuffles, so the carried
  /// vector of a layer prints apart from the keys of the layer.
  [[nodiscard]] Value buildPartners(int64_t r,
                                    const planner::GatherSources &gathered,
                                    ArrayRef<Value> regs,
                                    lowering::NamedLoc named,
                                    StringRef prefix) {
    const int64_t held = layout.length(r);
    const std::string suffix = (prefix + "_partner").str();
    const ArrayRef<int64_t> source = gathered.source;
    const ArrayRef<int64_t> sources = gathered.sources;
    // Only the last register is shorter than the rest, and a shuffle returns no
    // more lanes than the operands of the shuffle hold. An insert into the
    // gathering register widens the short register. No gather mask reads the
    // added lanes, so the gathering register is the cheapest value at hand.
    const auto wide = [&](int64_t from) -> Value {
      if (lengthOf(regs[from]) >= held) {
        return regs[from];
      }
      return once(regs[from], regs[r], {}, [&] {
        return vector::InsertStridedSliceOp::create(
                   builder, named("_widened"), regs[from], regs[r],
                   ArrayRef<int64_t>{0}, ArrayRef<int64_t>{1})
            .getResult();
      });
    };
    if (sources.size() == 1) {
      const Value only = wide(sources[0]);
      return shuffle(only, only, gathered.laneInSource, named, suffix);
    }
    if (sources.size() == 2 &&
        layout.length(sources[0]) == layout.length(sources[1])) {
      const Value first = wide(sources[0]);
      const Value second = wide(sources[1]);
      // The lanes of the second source follow the lanes of the first source in
      // the mask of a two-source shuffle.
      SmallVector<int64_t> mask = gathered.laneInSource;
      for (auto [at, lane] : llvm::enumerate(mask)) {
        lane += source[at] == sources[0] ? 0 : lengthOf(first);
      }
      return shuffle(first, second, mask, named, suffix);
    }
    // Each source fills the lanes of the register that the source owns, and
    // the joins after the per-source shuffles merge the parts.
    SmallVector<Value> parts;
    for (int64_t from : sources) {
      SmallVector<int64_t> mask = gathered.laneInSource;
      for (auto [at, lane] : llvm::enumerate(mask)) {
        lane = source[at] == from ? lane : vector::ShuffleOp::kPoisonIndex;
      }
      const Value part = wide(from);
      parts.push_back(
          shuffle(part, part, mask, named, (prefix + "_part").str()));
    }
    Value partners = parts[0];
    for (size_t at : llvm::seq<size_t>(1, parts.size())) {
      SmallVector<int64_t> mask;
      for (int64_t lane : llvm::seq<int64_t>(0, held)) {
        mask.push_back(source[lane] == sources[at] ? held + lane : lane);
      }
      partners = shuffle(partners, parts[at], mask, named, suffix);
    }
    return partners;
  }

  /// `emitGather` builds the ops of a register that neither the inside rule nor
  /// the two-register rule covers: each lane gathers the partner of the
  /// position of the lane, then a minimum, a maximum and a select. The register
  /// keeps the lane order of the register, as the whole-vector lowering does.
  void emitGather(LayerStep &step, int64_t r, ArrayRef<int64_t> partner) {
    const State &before = step.before;
    const auto named = naming(step.label, r);
    const planner::GatherSources gathered =
        planner::gatherSources(r, partner, before.laneOf, layout, order);
    const Value partners = buildPartners(r, gathered, before.keys, named, "");
    step.after.keys[r] =
        compareExchange(gathered.keepMin, gathered.free, before.keys[r],
                        partners, step.side, named);
    if (before.carried[r]) {
      moveCarried(
          step, r, named,
          buildPartners(r, gathered, before.carried, named, "_carried"));
    }
  }
};

} // namespace

/// `lowerTracked` lowers `op` one register of `lanes` lanes at a time, with the
/// table of design decision D5. `masks` is the mask policy the pass built for
/// the run, which says what the mask of a layer's select is made of.
[[nodiscard]] inline lowering::Lowered
lowerTracked(OpBuilder &builder, ApplyOp op, int64_t lanes,
             PermuteChoice permute, const maskpolicy::MaskPolicy &masks) {
  return TrackedLowering(builder, op, lanes, permute, masks).lower();
}

} // namespace mlir::sortnet::tracked

#endif // SORTNET_LIB_TRACKEDLOWERING_H
