//===- Plan.h - What a layer does, as data -----------------------*- C++
//-*-===//
//
// The plan of a layer, free of any builder: the groups of a layer, the rule of
// every register, the lane order the compares leave behind, and the two choices
// that cost no instruction. An emitter reads the plan data and builds the ops,
// so a reader can read a rule with no op in sight. The module answers what a
// layer does to a register and never how a value is built: the module holds no
// builder, names no op and reads no pass option.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_PLAN_H
#define SORTNET_LIB_PLAN_H

#include "Facets.h"
#include "MaskPolicy.h"

#include "sortnet/Sortnet.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <utility>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include <algorithm>
#include <tuple>

namespace mlir::sortnet::planner {

/// `Group` is the set of pairs of one layer that touch one register, or the set
/// of pairs that touch two registers.
struct Group {
  /// The lower register of the group, which for a group inside one register is
  /// the higher register as well.
  int64_t low = -1;
  int64_t high = -1;
  /// The pairs as (lower position, upper position), in network order.
  SmallVector<std::pair<uint16_t, uint16_t>> pairs;
  /// Whether each lane of both registers sits in exactly one pair, which the
  /// inside rule and the two-register rule both need: a minimum and a maximum
  /// would else drop the value of a lane without a partner.
  bool allPaired = false;

  /// `inside` reports whether every pair of the group stays in one register.
  [[nodiscard]] bool inside() const { return low == high; }
};

/// `RegisterRule` is the rule that the tracked lowering applies to one
/// register in one layer.
enum class RegisterRule {
  /// No pair of the layer touches the register, so the lowering emits nothing
  /// for the register.
  Untouched,
  /// Every pair stays inside the register: one shuffle to the partner lanes, a
  /// minimum, a maximum and a select.
  Inside,
  /// Each lane of the register pairs with a lane of one other register, and
  /// each lane of that register pairs back: one shuffle of one of the two, a
  /// minimum and a maximum, and no select.
  Cross,
  /// Any other case: a register that meets two or more registers in the layer,
  /// including the register alone, or a group that leaves lanes without a
  /// partner. The gather rule gathers the partner of each lane from the
  /// registers that hold the partner, then takes a minimum, a maximum and a
  /// select. The gather rule leaves the lane order of the register alone.
  Gather,
};

/// `LayerPlan` holds what the emitter needs of one layer: the groups, the rule
/// of every register, and the two choices that cost no instruction.
struct LayerPlan {
  SmallVector<Group> groups;
  SmallVector<RegisterRule> rules;
  /// Per group: shuffle the lower register of a two-register group onto the
  /// lanes of the higher register. Only a two-register group reads the flag.
  SmallVector<bool> shufflesLow;
  /// Per group: invert the select mask, so the minimum of each pair lands in
  /// the other lane of the pair. Only a group inside one register reads the
  /// flag.
  SmallVector<bool> swapsSelect;

  /// `indexOf` returns the place of `group`, one of `groups`, in the lists that
  /// hold one entry per group.
  [[nodiscard]] size_t indexOf(const Group &group) const {
    return size_t(&group - groups.data());
  }

  /// `movesLanes` reports whether group `at` changes the lane order: the inside
  /// rule and the two-register rule do, and the gather rule leaves the lane
  /// order of the register alone.
  [[nodiscard]] bool movesLanes(size_t at) const {
    return rules[groups[at].low] != RegisterRule::Gather;
  }
};

/// `GatherSources` says where the partner of each lane of a gathered register
/// comes from, and what the select of the layer does with the partner.
struct GatherSources {
  /// The register the partner of each lane sits in.
  SmallVector<int64_t> source;
  /// The lane of that register holding the partner.
  SmallVector<int64_t> laneInSource;
  /// Whether each lane keeps the minimum of the pair of the lane.
  SmallVector<bool> keepMin;
  /// Whether no pair of the layer touches the lane. The bit of the select mask
  /// may take either value for such a lane: an unpaired lane is the partner of
  /// the lane, so the lane keeps the value of the lane.
  SmallVector<bool> free;
  /// The registers the partners come from, in register order.
  SmallVector<int64_t> sources;
};

/// `WholeLayerPlan` holds what the whole-vector lowering needs of one layer:
/// the partner of every position and the two choices of the select. The plan
/// holds the choices so that the emitter only builds ops. The mask policy of
/// the run decides which of the minimum and the maximum the select keeps.
struct WholeLayerPlan {
  /// The partner of every position. A position that the layer leaves alone gets
  /// the position as partner.
  SmallVector<int64_t> partner;
  /// The mask of the select: the select keeps the minimum where a bit is true,
  /// or the maximum where `selectsMax` is true.
  SmallVector<bool> selectMask;
  /// Whether the select keeps the maximum rather than the minimum.
  bool selectsMax = false;
};

/// `registerLength` returns how many positions a register holds: `lanes` for
/// every register but the last, which holds what is left of `width`.
[[nodiscard]] inline int64_t registerLength(int64_t start, int64_t lanes,
                                            int64_t width) {
  return std::min(lanes, width - start);
}

/// `registerCount` returns how many registers of `lanes` lanes hold `width`
/// positions.
[[nodiscard]] inline int64_t registerCount(int64_t lanes, int64_t width) {
  return (width + lanes - 1) / lanes;
}

/// `naturalTable` returns the table of the natural order: the entry for
/// position `p` is the lane that holds `p` when every register holds the
/// positions of the register in order.
[[nodiscard]] inline SmallVector<int64_t> naturalTable(int64_t lanes,
                                                       int64_t width) {
  SmallVector<int64_t> laneOf(width);
  for (int64_t p : llvm::seq<int64_t>(0, width)) {
    laneOf[p] = p % lanes;
  }
  return laneOf;
}

/// `findGroup` returns the group that touches register `r`, or null when no
/// pair of the layer touches the register. Only a group that is the single
/// group of `r` has a meaning, and there the set of pairs behind the group does
/// not matter.
inline const Group *findGroup(ArrayRef<Group> groups, int64_t r) {
  const auto group = llvm::find_if(groups, [&](const Group &held) {
    return held.low == r || held.high == r;
  });
  return group == groups.end() ? nullptr : &*group;
}

/// `selectLanes` returns the two lanes of pair (`lo`, `hi`) by the position
/// each reaches: the lane whose value ends up at `lo`, and the lane whose value
/// ends up at `hi`. Before the select both lanes of a pair hold both the
/// minimum and the maximum of the pair, so the select alone decides which lane
/// keeps which value, and `swapsSelect` sends the value of each position to the
/// other lane of the pair. The lane table of the tracked path and the mask of
/// the select of the tracked path are both answers of the rule, so the planner
/// and the emitter cannot drift apart.
[[nodiscard]] inline std::pair<int64_t, int64_t>
selectLanes(uint16_t lo, uint16_t hi, bool swapsSelect,
            ArrayRef<int64_t> laneOf) {
  int64_t lowLane = laneOf[lo];
  int64_t highLane = laneOf[hi];
  return swapsSelect ? std::make_pair(highLane, lowLane)
                     : std::make_pair(lowLane, highLane);
}

/// `recordGroup` writes the lane order that the compares of `group` leave
/// behind into `newLaneOf`, reading the order at the start of the layer from
/// `laneOf`. The planner and the emitter share `recordGroup`, so the two cannot
/// drift apart. A register that keeps the lane order needs no line:
/// `newLaneOf` starts as a copy of `laneOf`.
inline void recordGroup(const Group &group, bool shufflesLow, bool swapsSelect,
                        ArrayRef<int64_t> laneOf,
                        MutableArrayRef<int64_t> newLaneOf) {
  for (const auto &[lo, hi] : group.pairs) {
    if (group.inside()) {
      auto [lowerLane, upperLane] = selectLanes(lo, hi, swapsSelect, laneOf);
      newLaneOf[lo] = lowerLane;
      newLaneOf[hi] = upperLane;
    } else if (shufflesLow) {
      newLaneOf[lo] = laneOf[hi];
    } else {
      newLaneOf[hi] = laneOf[lo];
    }
  }
}

/// `stores` tells whether the caller of `network` reads a position of register
/// `r`. A sorting network reads every position, so the answer is always true. A
/// selection reads only the kept positions of the selection, and the lane order
/// of an unread register interests no one (design decision D26).
[[nodiscard]] inline bool stores(const NetworkAttr &network, int64_t r,
                                 int64_t lanes, int64_t width) {
  if (!network.selects()) {
    return true;
  }
  int64_t start = r * lanes;
  int64_t length = registerLength(start, lanes, width);
  return llvm::any_of(llvm::seq<int64_t>(0, length), [&](int64_t at) {
    return network.isKept(uint16_t(start + at));
  });
}

namespace {

/// `buildGroups` splits the pairs of `layer` by the registers that the pairs
/// touch, in register order.
[[nodiscard]] SmallVector<Group> buildGroups(ArrayRef<uint16_t> layer,
                                             int64_t lanes) {
  SmallVector<Group> groups;
  for (size_t at = 0; at < layer.size(); at += 2) {
    uint16_t lo = layer[at];
    uint16_t hi = layer[at + 1];
    const auto key = std::make_pair(int64_t(lo) / lanes, int64_t(hi) / lanes);
    auto group = llvm::find_if(groups, [&](const Group &held) {
      return std::make_pair(held.low, held.high) == key;
    });
    if (group == groups.end()) {
      groups.push_back(Group{});
      groups.back().low = key.first;
      groups.back().high = key.second;
      group = std::prev(groups.end());
    }
    group->pairs.push_back({lo, hi});
  }
  llvm::stable_sort(groups, [](const Group &a, const Group &b) {
    return std::tie(a.low, a.high) < std::tie(b.low, b.high);
  });
  return groups;
}

/// `naturalLanes` counts the lanes of register `r` that already hold the
/// position the natural order gives the lane.
[[nodiscard]] int64_t naturalLanes(int64_t r, int64_t lanes, int64_t width,
                                   ArrayRef<int64_t> laneOf) {
  int64_t start = r * lanes;
  int64_t length = registerLength(start, lanes, width);
  return llvm::count_if(llvm::seq<int64_t>(0, length),
                        [&](int64_t at) { return laneOf[start + at] == at; });
}

/// `holdsNaturalOrder` tells whether register `r` holds every position of the
/// register in the lane that the natural order gives the lane, reading the lane
/// order `laneOf`. Whether the register is worth asking is the caller's
/// question: a register the caller does not read has no order to reach.
[[nodiscard]] bool holdsNaturalOrder(int64_t r, int64_t lanes, int64_t width,
                                     ArrayRef<int64_t> laneOf) {
  return naturalLanes(r, lanes, width, laneOf) ==
         registerLength(r * lanes, lanes, width);
}

/// `assignRules` fills the `allPaired` flag of every group and returns the rule
/// of every register, reading the lane table at the start of the layer.
[[nodiscard]] SmallVector<RegisterRule>
assignRules(MutableArrayRef<Group> groups, int64_t registers, int64_t lanes,
            int64_t width, ArrayRef<int64_t> laneOf) {
  SmallVector<RegisterRule> rules(registers, RegisterRule::Untouched);
  SmallVector<unsigned> touches(registers, 0);
  for (Group &group : groups) {
    // A group inside one register marks both lanes of a pair in that one
    // register.
    SmallVector<bool> lowUsed(registerLength(group.low * lanes, lanes, width),
                              false);
    SmallVector<bool> highUsed(registerLength(group.high * lanes, lanes, width),
                               false);
    SmallVector<bool> &hiUsed = group.inside() ? lowUsed : highUsed;
    for (const auto &[lo, hi] : group.pairs) {
      lowUsed[laneOf[lo]] = true;
      hiUsed[laneOf[hi]] = true;
    }
    const auto used = [](bool lane) { return lane; };
    group.allPaired = llvm::all_of(lowUsed, used) && llvm::all_of(hiUsed, used);
    ++touches[group.low];
    if (group.high != group.low) {
      ++touches[group.high];
    }
  }
  for (const Group &group : groups) {
    if (!group.allPaired) {
      continue;
    }
    if (group.inside()) {
      if (touches[group.low] == 1) {
        rules[group.low] = RegisterRule::Inside;
      }
      continue;
    }
    if (touches[group.low] == 1 && touches[group.high] == 1) {
      rules[group.low] = RegisterRule::Cross;
      rules[group.high] = RegisterRule::Cross;
    }
  }
  for (const Group &group : groups) {
    if (rules[group.low] == RegisterRule::Untouched) {
      rules[group.low] = RegisterRule::Gather;
    }
    if (rules[group.high] == RegisterRule::Untouched) {
      rules[group.high] = RegisterRule::Gather;
    }
  }
  return rules;
}

/// `replay` returns the table after the last layer of `plans`, starting from
/// `table` at layer `from`. With `tableAt`, `replay` also stores the table at
/// the start of every layer that `replay` passes.
SmallVector<int64_t>
replay(ArrayRef<LayerPlan> plans, size_t from, SmallVector<int64_t> table,
       SmallVectorImpl<SmallVector<int64_t>> *tableAt = nullptr) {
  for (size_t index : llvm::seq<size_t>(from, plans.size())) {
    if (tableAt) {
      (*tableAt)[index] = table;
    }
    const LayerPlan &plan = plans[index];
    SmallVector<int64_t> next = table;
    for (size_t at : llvm::seq<size_t>(0, plan.groups.size())) {
      if (plan.movesLanes(at)) {
        recordGroup(plan.groups[at], plan.shufflesLow[at], plan.swapsSelect[at],
                    table, next);
      }
    }
    table = std::move(next);
  }
  return table;
}

/// The most inside layers that the search for the natural order tries per
/// register. The search costs 2 to the power of `TAIL_LIMIT` table simulations
/// per register. A matrix network ends a merge round with `log2(lanes)` layers,
/// a count well below `TAIL_LIMIT`.
constexpr int64_t TAIL_LIMIT = 8;

/// `chooseInitialPlans` fills the plan of every layer of `network`, including
/// the two choices of a layer that cost no instruction, and returns the lane
/// table the last layer leaves behind. `chooseInitialPlans` fills `tableAt`
/// with the table at the start of every layer, and `lastCross` with the last
/// layer in which each register compared with another register, a table the
/// search for the natural order reads.
SmallVector<int64_t>
chooseInitialPlans(const NetworkAttr &network, int64_t lanes, int64_t width,
                   SmallVectorImpl<LayerPlan> &plans,
                   SmallVectorImpl<SmallVector<int64_t>> &tableAt,
                   MutableArrayRef<int64_t> lastCross) {
  int64_t registers = registerCount(lanes, width);
  SmallVector<int64_t> laneOf = naturalTable(lanes, width);
  for (size_t index : llvm::seq<size_t>(0, plans.size())) {
    tableAt[index] = laneOf;
    LayerPlan &plan = plans[index];
    plan.groups = buildGroups(network.getLayer(index), lanes);
    plan.rules = assignRules(plan.groups, registers, lanes, width, laneOf);
    plan.shufflesLow.resize(plan.groups.size(), true);
    plan.swapsSelect.resize(plan.groups.size(), false);
    SmallVector<int64_t> next = laneOf;
    for (size_t at : llvm::seq<size_t>(0, plan.groups.size())) {
      const Group &group = plan.groups[at];
      if (!plan.movesLanes(at)) {
        continue;
      }
      if (!group.inside()) {
        // Keep the order of the register that already holds more positions in
        // the natural order, and shuffle the other register onto the lanes of
        // the kept register.
        plan.shufflesLow[at] = naturalLanes(group.high, lanes, width, laneOf) >=
                               naturalLanes(group.low, lanes, width, laneOf);
        lastCross[group.low] = index;
        lastCross[group.high] = index;
      }
      recordGroup(group, plan.shufflesLow[at], plan.swapsSelect[at], laneOf,
                  next);
    }
    laneOf = std::move(next);
  }
  return laneOf;
}

/// `Naturalizer` improves the choices of `plans`, one register at a time, so
/// that as many registers as the search can reach hold the values of the
/// register in the natural order at the store. `Naturalizer` starts from the
/// table the initial plans leave behind, and reads and updates the table at the
/// start of every layer.
class Naturalizer {
public:
  Naturalizer(const NetworkAttr &network, int64_t lanes, int64_t width,
              SmallVectorImpl<LayerPlan> &plans,
              SmallVectorImpl<SmallVector<int64_t>> &tableAt,
              SmallVector<int64_t> laneOf, ArrayRef<int64_t> lastCross)
      : network(network), lanes(lanes), width(width), plans(plans),
        tableAt(tableAt), laneOf(std::move(laneOf)), lastCross(lastCross),
        registers(registerCount(lanes, width)),
        targets(llvm::count_if(llvm::seq<int64_t>(0, registers),
                               [&](int64_t r) { return wanted(r); })),
        best(naturalCount(this->laneOf)) {}

  /// `run` improves one register at a time, and stops once every register the
  /// caller reads holds the positions of the register in order.
  void run() {
    for (int64_t r = 0; r < registers && best < targets; ++r) {
      if (wanted(r) && !holdsOwnLanes(r)) {
        improveRegister(r);
      }
    }
  }

private:
  const NetworkAttr &network;
  int64_t lanes;
  int64_t width;
  SmallVectorImpl<LayerPlan> &plans;
  SmallVectorImpl<SmallVector<int64_t>> &tableAt;
  /// The lane table after the last layer, which the search improves.
  SmallVector<int64_t> laneOf;
  ArrayRef<int64_t> lastCross;
  int64_t registers;
  /// How many registers the caller reads, and so has a natural order to reach.
  int64_t targets;
  /// How many of the read registers hold the positions of the register in
  /// order, in the best candidate that the search has seen.
  int64_t best;

  /// `wanted` tells whether the caller reads register `r`. A register that the
  /// caller does not read has no natural order to reach, so `Naturalizer`
  /// leaves such a register out of the count and out of the search.
  [[nodiscard]] bool wanted(int64_t r) const {
    return stores(network, r, lanes, width);
  }

  /// `naturalCount` counts the registers that the caller reads and that hold,
  /// in `table`, the positions the natural order gives the lanes.
  [[nodiscard]] int64_t naturalCount(ArrayRef<int64_t> table) const {
    return llvm::count_if(llvm::seq<int64_t>(0, registers), [&](int64_t r) {
      return wanted(r) && holdsNaturalOrder(r, lanes, width, table);
    });
  }

  /// `holdsOwnLanes` tells whether register `r` already holds the positions of
  /// the register in order in the table the search reached.
  [[nodiscard]] bool holdsOwnLanes(int64_t r) const {
    return holdsNaturalOrder(r, lanes, width, laneOf);
  }

  /// `improveRegister` tries the free choices of register `r`: the two choices
  /// of the last two-register compare of the register, and the choices of the
  /// inside layers after the compare. The choice of a two-register group
  /// belongs to both registers of the group, so the search weighs both against
  /// the whole set of registers. A choice stays only when the choice leaves
  /// more registers natural than the plan holds.
  void improveRegister(int64_t r) {
    SmallVector<size_t> tail = insideTailOf(r);
    if (tail.empty()) {
      return;
    }
    // The layers replay from the last two-register compare of `r`, where the
    // choice of the register to shuffle is the other free choice. A register
    // that never compares with a second register replays from the first layer
    // of the register.
    const size_t first = lastCross[r] >= 0 ? size_t(lastCross[r]) : tail[0];
    SmallVector<std::pair<size_t, size_t>> flips = flipsOf(r, first, tail);
    // Take the candidate that leaves the most registers natural, when the
    // candidate leaves more than the plan does.
    unsigned bestCandidate = 0;
    for (unsigned candidate = 1; candidate < (1u << flips.size());
         ++candidate) {
      flip(flips, candidate);
      int64_t held = naturalCount(replay(plans, first, tableAt[first]));
      flip(flips, candidate);
      if (held > best) {
        best = held;
        bestCandidate = candidate;
      }
    }
    if (bestCandidate != 0) {
      flip(flips, bestCandidate);
      laneOf = replay(plans, first, tableAt[first], &tableAt);
    }
  }

  /// `insideTailOf` returns the inside layers of `r` that may still swap: the
  /// layers after the last two-register compare of the register, where no later
  /// compare overwrites the order that the select of the layer leaves behind.
  [[nodiscard]] SmallVector<size_t> insideTailOf(int64_t r) const {
    SmallVector<size_t> tail;
    const size_t after = lastCross[r] >= 0 ? size_t(lastCross[r]) + 1 : 0;
    for (size_t index : llvm::seq<size_t>(after, plans.size())) {
      if (plans[index].rules[r] == RegisterRule::Inside) {
        tail.push_back(index);
      }
    }
    if (int64_t(tail.size()) > TAIL_LIMIT) {
      tail.erase(tail.begin(), tail.end() - TAIL_LIMIT);
    }
    return tail;
  }

  /// `flipsOf` returns the groups whose choice the search flips, as (layer,
  /// group): the group of `r` in the last two-register compare of the register,
  /// and in each layer of `tail`. Under the inside rule and the two-register
  /// rule, `r` has one group.
  SmallVector<std::pair<size_t, size_t>> flipsOf(int64_t r, size_t first,
                                                 ArrayRef<size_t> tail) const {
    const auto groupOf = [&](size_t index) {
      return plans[index].indexOf(*findGroup(plans[index].groups, r));
    };
    SmallVector<std::pair<size_t, size_t>> flips;
    if (lastCross[r] >= 0) {
      flips.push_back({first, groupOf(first)});
    }
    for (size_t index : tail) {
      flips.push_back({index, groupOf(index)});
    }
    return flips;
  }

  /// `flip` turns the choice of every group whose bit `candidate` sets, so a
  /// second call undoes the first.
  void flip(ArrayRef<std::pair<size_t, size_t>> flips, unsigned candidate) {
    for (size_t at : llvm::seq<size_t>(0, flips.size())) {
      if ((candidate >> at & 1u) == 0) {
        continue;
      }
      auto [index, group] = flips[at];
      LayerPlan &plan = plans[index];
      if (plan.groups[group].inside()) {
        plan.swapsSelect[group] = !plan.swapsSelect[group];
      } else {
        plan.shufflesLow[group] = !plan.shufflesLow[group];
      }
    }
  }
};

} // namespace

/// `planLayers` returns the plan of every layer of `network`. The two choices
/// of a layer cost nothing, and `planLayers` uses the choices so that as many
/// registers as possible hold the values of the register in the natural order
/// at the store. For every register that does not, `planLayers` tries the
/// operand swaps of the inside layers after the last two-register compare of
/// the register, and the other choice of that compare. Where no combination
/// reaches the natural order, the emitter shuffles the register once before the
/// store.
[[nodiscard]] inline SmallVector<LayerPlan, 1>
planLayers(const NetworkAttr &network, int64_t lanes, int64_t width) {
  int64_t registers = registerCount(lanes, width);
  const size_t layerCount = network.getLayerCount();
  SmallVector<LayerPlan, 1> plans(layerCount);
  SmallVector<SmallVector<int64_t>> tableAt(layerCount);
  SmallVector<int64_t> lastCross(registers, -1);
  SmallVector<int64_t> laneOf =
      chooseInitialPlans(network, lanes, width, plans, tableAt, lastCross);
  Naturalizer(network, lanes, width, plans, tableAt, std::move(laneOf),
              lastCross)
      .run();
  return plans;
}

/// `partnerTable` returns the partner of every position of `layer`, or -1 where
/// the layer leaves the position alone.
[[nodiscard]] inline SmallVector<int64_t> partnerTable(ArrayRef<uint16_t> layer,
                                                       int64_t width) {
  SmallVector<int64_t> partner(width, -1);
  for (size_t at = 0; at < layer.size(); at += 2) {
    partner[layer[at]] = layer[at + 1];
    partner[layer[at + 1]] = layer[at];
  }
  return partner;
}

/// `gatherSources` returns, for every lane of register `r`, the register and
/// lane that hold the partner of the position the lane holds, whether the lane
/// keeps the minimum of the pair of the lane, and whether no pair touches the
/// lane. A lane that no pair touches is the partner of the lane, and the bit of
/// the select mask of the lane is free. `partner` is the partner of every
/// position of the layer, or -1 where the layer leaves the position alone.
inline GatherSources gatherSources(int64_t r, ArrayRef<int64_t> partner,
                                   ArrayRef<int64_t> laneOf, int64_t lanes,
                                   int64_t width, facets::Direction order) {
  int64_t start = r * lanes;
  int64_t length = registerLength(start, lanes, width);
  // The position that each lane of the register holds.
  SmallVector<int64_t> position(length, -1);
  for (int64_t at : llvm::seq<int64_t>(0, length)) {
    position[laneOf[start + at]] = start + at;
  }

  GatherSources gathered;
  gathered.source.assign(length, -1);
  gathered.laneInSource.assign(length, 0);
  gathered.keepMin.assign(length, false);
  gathered.free.assign(length, false);
  const auto addSource = [&](int64_t from) {
    if (!llvm::is_contained(gathered.sources, from)) {
      gathered.sources.push_back(from);
    }
  };
  for (int64_t at : llvm::seq<int64_t>(0, length)) {
    int64_t held = position[at];
    int64_t other = partner[held];
    if (other < 0) {
      // A lane without a partner is the partner of the lane, so the lane keeps
      // the value of the lane.
      gathered.source[at] = r;
      gathered.laneInSource[at] = at;
      gathered.free[at] = true;
      addSource(r);
      continue;
    }
    int64_t from = other / lanes;
    gathered.source[at] = from;
    gathered.laneInSource[at] = laneOf[other];
    uint16_t lo = uint16_t(std::min(held, other));
    uint16_t hi = uint16_t(std::max(held, other));
    gathered.keepMin[at] = held == int64_t(order.minPosition(lo, hi));
    addSource(from);
  }
  llvm::stable_sort(gathered.sources);
  return gathered;
}

namespace {

/// `freePositions` marks the positions a layer leaves alone, which no pair of
/// the layer touches. An unpaired position is the partner of the position, so
/// the minimum and the maximum of a compare are both the value of the position,
/// and the position keeps the value whatever the bit of the select mask says.
/// `partner` is the partner table of a layer, where an unpaired position holds
/// -1, or the table of `planWholeLayer`, where an unpaired position holds the
/// position.
[[nodiscard]] SmallVector<bool> freePositions(ArrayRef<int64_t> partner) {
  SmallVector<bool> free;
  free.reserve(partner.size());
  for (const auto [position, to] : llvm::enumerate(partner)) {
    free.push_back(to < 0 || to == int64_t(position));
  }
  return free;
}

} // namespace

/// `planWholeLayer` returns the plan of `layer` of a sort of `width` values, in
/// the order `order`, beside the masks that the run already writes in
/// `written`. `planWholeLayer` extends `written` by the mask of the layer. The
/// mask policy `masks` of the run decides whether the select keeps the minimum
/// where the bit of the select is true or the maximum, for the reason the
/// policy gives. The policy also picks the bits of the positions that no pair
/// of the layer touches, so one written mask serves several layers.
inline WholeLayerPlan
planWholeLayer(ArrayRef<uint16_t> layer, int64_t width, facets::Direction order,
               const maskpolicy::MaskPolicy &masks,
               SmallVectorImpl<SmallVector<bool>> &written) {
  WholeLayerPlan plan;
  plan.partner = partnerTable(layer, width);
  SmallVector<bool> keepMin(width, false);
  for (size_t at = 0; at < layer.size(); at += 2) {
    uint16_t lo = layer[at];
    uint16_t hi = layer[at + 1];
    keepMin[order.minPosition(lo, hi)] = true;
  }
  // A position outside every pair is the partner of the position: the minimum
  // and the maximum are both the value of the position, so the position keeps
  // the value.
  for (int64_t position : llvm::seq<int64_t>(0, width)) {
    if (plan.partner[position] < 0) {
      plan.partner[position] = position;
    }
  }
  plan.selectMask = keepMin;
  if (masks.prefersMaximum(keepMin)) {
    for (bool &select : plan.selectMask) {
      select = !select;
    }
    plan.selectsMax = true;
  }
  plan.selectMask =
      masks.sharedMask(plan.selectMask, freePositions(plan.partner), written);
  written.push_back(plan.selectMask);
  return plan;
}

/// `planWholeLayer(layer, width, order, masks)` plans one layer of a run that
/// offers no mask of an earlier layer to borrow free bits from, which is the
/// GPU form. A run that lowers to instructions asks the other form, which
/// carries the masks the run has written.
inline WholeLayerPlan planWholeLayer(ArrayRef<uint16_t> layer, int64_t width,
                                     facets::Direction order,
                                     const maskpolicy::MaskPolicy &masks) {
  SmallVector<SmallVector<bool>> written;
  return planWholeLayer(layer, width, order, masks, written);
}

} // namespace mlir::sortnet::planner

#endif // SORTNET_LIB_PLAN_H
