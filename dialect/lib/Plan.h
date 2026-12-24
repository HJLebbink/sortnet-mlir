//===- Plan.h - What a layer does, as data -----------------------*- C++
//-*-===//
//
// The plan of a layer, free of any builder: the groups of a layer, the rule of
// every register, the lane order the compares leave behind, and the free choice
// of a group. An emitter reads the plan data and builds the ops, so a reader
// can read a rule with no op in sight. The module holds no builder, names no op
// and reads no pass option.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_PLAN_H
#define SORTNET_LIB_PLAN_H

#include "Facets.h"
#include "MaskPolicy.h"

#include "sortnet/Sortnet.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <utility>

namespace mlir::sortnet::planner {

/// `Layout` says how the `width` positions of an array lie in registers of
/// `lanes` lanes. Only the last register may hold fewer positions than lanes.
struct Layout {
  int64_t lanes;
  int64_t width;

  /// `count` returns how many registers hold the array.
  [[nodiscard]] int64_t count() const { return (width + lanes - 1) / lanes; }

  /// `length` returns how many positions register `r` holds.
  [[nodiscard]] int64_t length(int64_t r) const {
    return std::min(lanes, width - r * lanes);
  }

  /// `positions` returns the positions that register `r` holds.
  [[nodiscard]] auto positions(int64_t r) const {
    return llvm::seq<int64_t>(r * lanes, r * lanes + length(r));
  }

  /// `naturalTable` returns the lane of each position when every register holds
  /// the positions of the register in order.
  [[nodiscard]] SmallVector<int64_t> naturalTable() const {
    return llvm::map_to_vector(llvm::seq<int64_t>(0, width),
                               [&](int64_t p) { return p % lanes; });
  }
};

/// `Group` is the set of pairs of one layer that touch one register, or the set
/// of pairs that touch two registers.
struct Group {
  /// The lower register of the group, which for a group inside one register is
  /// the higher register as well.
  int64_t low = -1;
  int64_t high = -1;
  /// The pairs as (lower position, upper position), in network order.
  SmallVector<std::pair<uint16_t, uint16_t>> pairs;
  /// The free choice of a group inside one register: the select sends the value
  /// of each position to the other lane of the pair.
  bool swapsSelect = false;
  /// The free choice of a group of two registers: the shuffle moves the lower
  /// register onto the lanes of the higher register, or the reverse.
  bool shufflesLow = true;

  /// `inside` tells whether every pair of the group stays in one register.
  [[nodiscard]] bool inside() const { return low == high; }

  /// `turn` takes the other answer of the free choice of the group.
  void turn() {
    bool &choice = inside() ? swapsSelect : shufflesLow;
    choice = !choice;
  }

  /// `selectLanes` returns the lane whose value ends up at `lo` and the lane
  /// whose value ends up at `hi`, for a pair inside one register. Before the
  /// select both lanes hold the minimum and the maximum of the pair, so the
  /// select alone decides. The lane table and the mask of the select both ask
  /// `selectLanes`, so the planner and the emitter cannot drift apart.
  [[nodiscard]] std::pair<int64_t, int64_t>
  selectLanes(uint16_t lo, uint16_t hi, ArrayRef<int64_t> laneOf) const {
    return swapsSelect ? std::make_pair(laneOf[hi], laneOf[lo])
                       : std::make_pair(laneOf[lo], laneOf[hi]);
  }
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

/// `LayerPlan` holds what the emitter needs of one layer: the groups and the
/// rule of every register.
struct LayerPlan {
  SmallVector<Group> groups;
  SmallVector<RegisterRule> rules;

  /// `groupOf` returns the first group that touches register `r`, which is the
  /// one group of a register under the inside rule and the two-register rule.
  [[nodiscard]] const Group *groupOf(int64_t r) const {
    return llvm::find_if(groups, [&](const Group &group) {
      return group.low == r || group.high == r;
    });
  }

  /// `after` returns the lane table that the compares of the layer leave
  /// behind, where `laneOf` is the table at the start of the layer.
  [[nodiscard]] SmallVector<int64_t> after(ArrayRef<int64_t> laneOf) const {
    SmallVector<int64_t> next(laneOf);
    for (const Group &group : groups) {
      if (rules[group.low] == RegisterRule::Gather) {
        continue;
      }
      for (const auto &[lo, hi] : group.pairs) {
        if (group.inside()) {
          std::tie(next[lo], next[hi]) = group.selectLanes(lo, hi, laneOf);
        } else if (group.shufflesLow) {
          next[lo] = laneOf[hi];
        } else {
          next[hi] = laneOf[lo];
        }
      }
    }
    return next;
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
  /// may take either value for such a lane, because the lane is the partner of
  /// the lane.
  SmallVector<bool> free;
  /// The registers the partners come from, in register order.
  SmallVector<int64_t> sources;
};

/// `WholeLayerPlan` holds what the whole-vector lowering needs of one layer.
struct WholeLayerPlan {
  /// The partner of every position.
  SmallVector<int64_t> partner;
  /// The mask of the select: the select keeps the minimum where a bit is true,
  /// or the maximum where `selectsMax` is true.
  SmallVector<bool> selectMask;
  /// Whether the select keeps the maximum rather than the minimum.
  bool selectsMax = false;
};

/// `stores` tells whether the caller of `network` reads a position of register
/// `r`. A selection reads only the kept positions of the selection, and the
/// lane order of an unread register interests no one (design decision D26).
[[nodiscard]] inline bool stores(const NetworkAttr &network, int64_t r,
                                 const Layout &layout) {
  return llvm::any_of(layout.positions(r), [&](int64_t position) {
    return network.isKept(uint16_t(position));
  });
}

namespace {

/// `buildGroups` splits the pairs of `layer` by the registers that the pairs
/// touch, in register order.
[[nodiscard]] SmallVector<Group> buildGroups(ArrayRef<uint16_t> layer,
                                             int64_t lanes) {
  SmallVector<Group> groups;
  for (size_t at = 0; at < layer.size(); at += 2) {
    const int64_t low = layer[at] / lanes;
    const int64_t high = layer[at + 1] / lanes;
    auto *group = llvm::find_if(groups, [&](const Group &held) {
      return held.low == low && held.high == high;
    });
    if (group == groups.end()) {
      groups.push_back(Group{low, high, {}});
      group = &groups.back();
    }
    group->pairs.push_back({layer[at], layer[at + 1]});
  }
  llvm::sort(groups, [](const Group &a, const Group &b) {
    return std::tie(a.low, a.high) < std::tie(b.low, b.high);
  });
  return groups;
}

/// `assignRules` returns the rule of every register. The inside rule and the
/// two-register rule both need a group that meets no other group and that
/// leaves no lane without a partner, because a minimum and a maximum would drop
/// the value of such a lane. A layer names a position once at most, so the
/// count of pairs tells whether a group fills the registers of the group.
[[nodiscard]] SmallVector<RegisterRule> assignRules(ArrayRef<Group> groups,
                                                    const Layout &layout) {
  SmallVector<unsigned> touches(layout.count(), 0);
  for (const Group &group : groups) {
    ++touches[group.low];
    touches[group.high] += !group.inside();
  }
  SmallVector<RegisterRule> rules(layout.count(), RegisterRule::Untouched);
  for (const Group &group : groups) {
    const int64_t pairs = group.pairs.size();
    const bool alone = touches[group.low] == 1 && touches[group.high] == 1;
    RegisterRule rule = RegisterRule::Gather;
    if (alone && group.inside() && 2 * pairs == layout.length(group.low)) {
      rule = RegisterRule::Inside;
    } else if (alone && !group.inside() && pairs == layout.length(group.low) &&
               pairs == layout.length(group.high)) {
      rule = RegisterRule::Cross;
    }
    rules[group.low] = rules[group.high] = rule;
  }
  return rules;
}

/// The most inside layers that the search for the natural order tries per
/// register. The search costs 2 to the power of `TAIL_LIMIT` table simulations
/// per register. A matrix network ends a merge round with `log2(lanes)` layers,
/// a count well below `TAIL_LIMIT`.
constexpr size_t TAIL_LIMIT = 8;

/// `LayerPlanner` plans the layers of one network, and picks the free choice of
/// every group so that as many registers as the search can reach hold the
/// natural order at the store.
class LayerPlanner {
public:
  LayerPlanner(const NetworkAttr &network, const Layout &layout)
      : network(network), layout(layout), plans(network.getLayerCount()),
        lastCross(layout.count(), -1) {}

  [[nodiscard]] SmallVector<LayerPlan, 1> plan() {
    tables.push_back(layout.naturalTable());
    for (auto [index, plan] : llvm::enumerate(plans)) {
      const ArrayRef<int64_t> laneOf = tables.back();
      plan.groups = buildGroups(network.getLayer(index), layout.lanes);
      plan.rules = assignRules(plan.groups, layout);
      for (Group &group : plan.groups) {
        if (plan.rules[group.low] == RegisterRule::Cross) {
          // The register that holds more positions in the natural order keeps
          // the order.
          group.shufflesLow = naturalLanes(group.high, laneOf) >=
                              naturalLanes(group.low, laneOf);
          lastCross[group.low] = lastCross[group.high] = index;
        }
      }
      tables.push_back(plan.after(laneOf));
    }
    for (int64_t r : llvm::seq<int64_t>(0, layout.count())) {
      if (stores(network, r, layout) && !holdsNaturalOrder(r, tables.back())) {
        improveRegister(r);
      }
    }
    return std::move(plans);
  }

private:
  const NetworkAttr &network;
  const Layout &layout;
  SmallVector<LayerPlan, 1> plans;
  /// The lane table at the start of every layer, and after the last layer.
  SmallVector<SmallVector<int64_t>> tables;
  /// The last layer in which each register compared with another register, or
  /// -1 for a register that never does.
  SmallVector<int64_t> lastCross;

  /// `naturalLanes` counts the lanes of register `r` that hold the position the
  /// natural order gives the lane.
  [[nodiscard]] int64_t naturalLanes(int64_t r, ArrayRef<int64_t> table) const {
    return llvm::count_if(layout.positions(r), [&](int64_t position) {
      return table[position] == position % layout.lanes;
    });
  }

  [[nodiscard]] bool holdsNaturalOrder(int64_t r,
                                       ArrayRef<int64_t> table) const {
    return naturalLanes(r, table) == layout.length(r);
  }

  /// `naturalCount` counts the registers that the caller reads and that hold
  /// the natural order when the layers from `first` on run as planned.
  [[nodiscard]] int64_t naturalCount(size_t first) const {
    SmallVector<int64_t> table = tables[first];
    for (const LayerPlan &plan : llvm::drop_begin(plans, first)) {
      table = plan.after(table);
    }
    return llvm::count_if(
        llvm::seq<int64_t>(0, layout.count()), [&](int64_t r) {
          return stores(network, r, layout) && holdsNaturalOrder(r, table);
        });
  }

  /// `improveRegister` tries every combination of the free choices that decide
  /// the lane order of register `r` at the store: the choice of the last
  /// two-register compare of the register, and the choices of the inside layers
  /// after that compare. The choice of a two-register group belongs to both
  /// registers, so a combination stays only when more registers of the whole
  /// array end natural.
  void improveRegister(int64_t r) {
    SmallVector<size_t> layers;
    for (size_t index : llvm::seq<size_t>(lastCross[r] + 1, plans.size())) {
      if (plans[index].rules[r] == RegisterRule::Inside) {
        layers.push_back(index);
      }
    }
    if (layers.empty()) {
      return;
    }
    if (layers.size() > TAIL_LIMIT) {
      layers.erase(layers.begin(), layers.end() - TAIL_LIMIT);
    }
    if (lastCross[r] >= 0) {
      layers.insert(layers.begin(), lastCross[r]);
    }
    // Turns the choice of every layer whose bit `candidate` sets, so a second
    // call undoes the first.
    const auto turn = [&](unsigned candidate) {
      for (auto [bit, index] : llvm::enumerate(layers)) {
        if (candidate >> bit & 1u) {
          LayerPlan &plan = plans[index];
          plan.groups[plan.groupOf(r) - plan.groups.begin()].turn();
        }
      }
    };
    const size_t first = layers.front();
    int64_t best = naturalCount(first);
    unsigned bestCandidate = 0;
    for (unsigned candidate : llvm::seq<unsigned>(1, 1u << layers.size())) {
      turn(candidate);
      if (const int64_t held = naturalCount(first); held > best) {
        best = held;
        bestCandidate = candidate;
      }
      turn(candidate);
    }
    turn(bestCandidate);
    for (size_t index : llvm::seq<size_t>(first, plans.size())) {
      tables[index + 1] = plans[index].after(tables[index]);
    }
  }
};

} // namespace

/// `planLayers` returns the plan of every layer of `network`. The free choice
/// of a group costs no instruction, and `planLayers` uses the choices so that
/// as many registers as possible hold the natural order at the store. The
/// emitter shuffles every other register once before the store.
[[nodiscard]] inline SmallVector<LayerPlan, 1>
planLayers(const NetworkAttr &network, const Layout &layout) {
  return LayerPlanner(network, layout).plan();
}

/// `partnerTable` returns the partner of every position of `layer`. A position
/// that the layer leaves alone is the partner of the position, so the minimum
/// and the maximum of the compare are both the value already there.
[[nodiscard]] inline SmallVector<int64_t> partnerTable(ArrayRef<uint16_t> layer,
                                                       int64_t width) {
  auto partner = llvm::to_vector(llvm::seq<int64_t>(0, width));
  for (size_t at = 0; at < layer.size(); at += 2) {
    std::swap(partner[layer[at]], partner[layer[at + 1]]);
  }
  return partner;
}

/// `gatherSources` returns the `GatherSources` of register `r`, where `partner`
/// is the partner table of the layer.
[[nodiscard]] inline GatherSources
gatherSources(int64_t r, ArrayRef<int64_t> partner, ArrayRef<int64_t> laneOf,
              const Layout &layout, facets::Direction order) {
  const int64_t length = layout.length(r);
  GatherSources gathered;
  gathered.source.resize(length);
  gathered.laneInSource.resize(length);
  gathered.keepMin.resize(length);
  gathered.free.resize(length);
  for (int64_t position : layout.positions(r)) {
    const int64_t at = laneOf[position];
    const int64_t other = partner[position];
    const auto [lo, hi] = std::minmax(position, other);
    gathered.source[at] = other / layout.lanes;
    gathered.laneInSource[at] = laneOf[other];
    gathered.free[at] = other == position;
    gathered.keepMin[at] = lo != hi && position == order.minEnd(lo, hi);
  }
  gathered.sources = gathered.source;
  llvm::sort(gathered.sources);
  gathered.sources.erase(llvm::unique(gathered.sources),
                         gathered.sources.end());
  return gathered;
}

/// `planWholeLayer` returns the plan of `layer` of a sort of `width` values in
/// the order `order`. The mask policy `masks` of the run decides whether the
/// select keeps the minimum or the maximum where a bit is true. The policy also
/// picks the bits of the positions that no pair of the layer touches out of
/// `written`, the masks the run already writes, so one written mask serves
/// several layers. `planWholeLayer` adds the mask of the layer to `written`.
[[nodiscard]] inline WholeLayerPlan
planWholeLayer(ArrayRef<uint16_t> layer, int64_t width, facets::Direction order,
               const maskpolicy::MaskPolicy &masks,
               SmallVectorImpl<SmallVector<bool>> &written) {
  WholeLayerPlan plan;
  plan.partner = partnerTable(layer, width);
  plan.selectMask.assign(width, false);
  for (size_t at = 0; at < layer.size(); at += 2) {
    plan.selectMask[order.minEnd(layer[at], layer[at + 1])] = true;
  }
  plan.selectsMax = masks.prefersMaximum(plan.selectMask);
  SmallVector<bool> free;
  for (auto [position, bit] : llvm::enumerate(plan.selectMask)) {
    bit = bit != plan.selectsMax;
    free.push_back(plan.partner[position] == int64_t(position));
  }
  plan.selectMask = masks.sharedMask(plan.selectMask, free, written);
  written.push_back(plan.selectMask);
  return plan;
}

} // namespace mlir::sortnet::planner

#endif // SORTNET_LIB_PLAN_H
