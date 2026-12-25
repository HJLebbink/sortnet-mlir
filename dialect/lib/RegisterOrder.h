//===- RegisterOrder.h - The order of steps with the fewest memory trips -*- C++
//-*-===//
//
// `registerorder` answers one question about a block of straight-line code: in
// which order do the steps run so that the fewest values leave the registers? A
// value leaves the registers when more values are alive than the registers
// hold. The code then stores the value to memory and loads the value again
// before the next step that reads the value: two memory trips that compute
// nothing. LLVM decides the order and the registers of a listing by rules that
// leave values on the stack, although a better order keeps the values in
// registers, so the project decides the order of the block.
//
// The module is data and nothing else: the module holds no builder, names no
// op and reads no pass option. The pass of SortnetOrderForRegistersPass.cpp
// turns a block into a `Program`, asks `GreedySearch` for an order, and moves
// the ops.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_REGISTERORDER_H
#define SORTNET_LIB_REGISTERORDER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>

namespace mlir::sortnet::registerorder {

/// `RegisterClass` names the file of registers that a value occupies. AVX-512
/// keeps a mask in a mask register, and every other feature set keeps a mask in
/// a vector register.
enum class RegisterClass {
  /// A vector register of the feature set.
  Vector,
  /// A mask register, which only AVX-512 has.
  Mask,
};

/// `ValueInfo` is what the search needs to know of one value of the block.
struct ValueInfo {
  /// The file of registers that the value occupies.
  RegisterClass file = RegisterClass::Vector;
  /// How many registers the value occupies. A value of weight 0 costs no
  /// register: a scalar, a value from outside the block, or a value the code
  /// computes again from such values wherever the value is read.
  unsigned weight = 0;
};

/// `Placement` says where the search puts a step that holds no choice of place.
enum class Placement {
  /// The search chooses the place of the step.
  Chosen,
  /// The step runs right before the first step that reads one of the values of
  /// the step: a load, or a value the code computes from values of weight 0.
  /// The value then occupies a register for the shortest time.
  Late,
  /// The step runs as soon as every earlier step that the step waits for has
  /// run: a store, which frees the register of the value the store writes.
  Early,
};

/// `Step` is one operation of the block.
struct Step {
  /// The values that the step reads.
  llvm::SmallVector<unsigned, 4> reads;
  /// The values that the step writes.
  llvm::SmallVector<unsigned, 2> writes;
  /// The earlier steps that must run before the step besides the steps that
  /// write the values the step reads: the order of the loads and stores of one
  /// array, and of the steps whose effects the pass cannot see.
  llvm::SmallVector<unsigned, 2> after;
  /// Where the search puts the step.
  Placement placement = Placement::Chosen;
  /// The cycles from the issue of the step to the earliest cycle at which a
  /// step that reads the value of the step can issue; see `latencyOf` of
  /// BlockProgram.h. The count of trips ignores the number: the cost of a
  /// memory trip does not depend on when the trip happens.
  unsigned latency = 1;
};

/// `Program` is a block of straight-line code in the form that the search
/// reads. A step reads only values from outside and values that an earlier step
/// writes.
struct Program {
  llvm::SmallVector<ValueInfo> values;
  llvm::SmallVector<Step> steps;
  /// The values that the code after the block reads, which stay alive to the
  /// end of the block.
  llvm::SmallVector<unsigned> liveOut;
};

/// `Registers` is the count of registers of each file that the values may
/// occupy.
struct Registers {
  unsigned vector = 0;
  /// The count of mask registers, or 0 when the masks share the vector
  /// registers.
  unsigned mask = 0;
};

namespace {

/// The place of the next read of a value that no step reads again.
constexpr unsigned never = std::numeric_limits<unsigned>::max();

} // namespace

/// `tripsOf` returns the memory trips of `order` in registers of `registers`:
/// the stores of a value that leaves the registers, and the loads that bring a
/// value back. The count assumes the best choice of the value that leaves the
/// registers: the value whose next read lies farthest ahead (Belady's rule). A
/// value that leaves the registers twice is stored once, because the copy in
/// memory stays valid. `order` names every step of `program` once.
[[nodiscard]] inline unsigned tripsOf(const Program &program,
                                      llvm::ArrayRef<unsigned> order,
                                      const Registers &registers) {
  // The places in `order` of the steps that read each value, last read first,
  // so the next read stands at the end.
  llvm::SmallVector<llvm::SmallVector<unsigned, 4>> readsAt(
      program.values.size());
  for (unsigned value : program.liveOut) {
    readsAt[value].push_back(order.size());
  }
  for (unsigned at : llvm::reverse(llvm::seq<unsigned>(0, order.size()))) {
    for (unsigned value : program.steps[order[at]].reads) {
      readsAt[value].push_back(at);
    }
  }
  const auto upcoming = [&](unsigned value) {
    return readsAt[value].empty() ? never : readsAt[value].back();
  };
  // A mask shares the vector registers where no mask register exists.
  const unsigned limits[2] = {registers.vector, registers.mask};
  const auto fileOf = [&](unsigned value) {
    return registers.mask == 0
               ? 0
               : static_cast<unsigned>(program.values[value].file);
  };
  unsigned used[2] = {0, 0};
  unsigned trips = 0;
  llvm::SmallVector<bool> stored(program.values.size(), false);
  llvm::SmallVector<unsigned> held;
  const auto release = [&](unsigned value) {
    used[fileOf(value)] -= program.values[value].weight;
    llvm::erase(held, value);
  };
  // `hold` puts `value` in registers at place `now`, and first sends other
  // values of the file to memory until the value fits, farthest next read
  // first. A value that the step at `now` reads stays.
  const auto hold = [&](unsigned value, unsigned now) {
    const unsigned file = fileOf(value);
    const unsigned weight = program.values[value].weight;
    while (used[file] + weight > limits[file]) {
      unsigned victim = never;
      unsigned farthest = 0;
      for (unsigned other : held) {
        const unsigned next = upcoming(other);
        if (fileOf(other) == file && next != now && next >= farthest) {
          farthest = next;
          victim = other;
        }
      }
      if (victim == never) {
        break;
      }
      if (!stored[victim]) {
        trips += program.values[victim].weight;
        stored[victim] = true;
      }
      release(victim);
    }
    used[file] += weight;
    held.push_back(value);
  };
  for (auto [now, step] : llvm::enumerate(order)) {
    const Step &current = program.steps[step];
    for (unsigned value : current.reads) {
      const unsigned weight = program.values[value].weight;
      if (weight != 0 && !llvm::is_contained(held, value)) {
        hold(value, now);
        trips += weight;
      }
    }
    for (unsigned value : current.reads) {
      readsAt[value].pop_back();
    }
    for (unsigned value : current.reads) {
      if (upcoming(value) == never && llvm::is_contained(held, value)) {
        release(value);
      }
    }
    for (unsigned value : current.writes) {
      if (program.values[value].weight != 0 && upcoming(value) != never) {
        hold(value, now);
      }
    }
  }
  return trips;
}

/// `Found` is the order a search found, beside the memory trips of the order.
struct Found {
  llvm::SmallVector<unsigned> order;
  unsigned trips = never;
};

namespace {

/// `Graph` is what every walk of one program reads and no walk changes.
struct Graph {
  /// The steps that each step waits for: the steps that write the values the
  /// step reads, and the steps of `Step::after`.
  llvm::SmallVector<llvm::SmallVector<unsigned, 4>> waitsFor;
  /// The steps that wait for each step.
  llvm::SmallVector<llvm::SmallVector<unsigned, 4>> waitedBy;
  /// The cycles of the longest path from each step to the end of the block, the
  /// step itself included.
  llvm::SmallVector<unsigned> height;
  /// The count of reads of each value.
  llvm::SmallVector<unsigned> reads;

  explicit Graph(const Program &program)
      : waitsFor(program.steps.size()), waitedBy(program.steps.size()),
        height(program.steps.size(), 0), reads(program.values.size(), 0) {
    // The step that writes each value, or `never` for a value from outside.
    llvm::SmallVector<unsigned> writer(program.values.size(), never);
    for (auto [index, step] : llvm::enumerate(program.steps)) {
      llvm::SmallVector<unsigned, 4> &before = waitsFor[index];
      before.append(step.after.begin(), step.after.end());
      for (unsigned value : step.reads) {
        ++reads[value];
        if (writer[value] != never) {
          before.push_back(writer[value]);
        }
      }
      llvm::sort(before);
      before.erase(llvm::unique(before), before.end());
      for (unsigned earlier : before) {
        waitedBy[earlier].push_back(index);
      }
      for (unsigned value : step.writes) {
        writer[value] = index;
      }
    }
    for (unsigned value : program.liveOut) {
      ++reads[value];
    }
    // Every step waits for earlier steps alone, so one walk in the reverse of
    // the program order sees every successor first.
    for (size_t step : llvm::reverse(llvm::seq(program.steps.size()))) {
      for (unsigned later : waitedBy[step]) {
        height[step] = std::max(height[step], height[later]);
      }
      height[step] += program.steps[step].latency;
    }
  }
};

/// `Walk` builds one order of the steps of a program, one step at a time.
class Walk {
public:
  /// Walk `number` 0 ranks without noise. A walk with `readsLatencies` ranks
  /// the steps that tie on the terms of the trips by the wait for a result and
  /// by the height; every other walk leaves both terms empty. `seed` is the
  /// state of the random number generator, which the walks of a program share.
  Walk(const Program &program, const Graph &graph, const Registers &registers,
       unsigned number, bool readsLatencies, std::uint64_t &seed)
      : program(program), graph(graph), keep(registers.vector + registers.mask),
        number(number), readsLatencies(readsLatencies), seed(seed),
        remainingReads(graph.reads), done(program.steps.size(), false),
        earliest(program.steps.size(), 0) {
    const unsigned longest =
        *std::max_element(graph.height.begin(), graph.height.end());
    stride = std::max(1u, longest / 16);
  }

  [[nodiscard]] llvm::SmallVector<unsigned> order() {
    for (const auto &before : graph.waitsFor) {
      blocking.push_back(before.size());
    }
    for (auto [step, before] : llvm::enumerate(graph.waitsFor)) {
      if (before.empty()) {
        makeReady(step);
      }
    }
    runEarlySteps();
    while (result.size() < program.steps.size()) {
      unsigned next = never;
      std::uint64_t lowest = std::numeric_limits<std::uint64_t>::max();
      for (unsigned step : chosenReady) {
        if (const std::uint64_t rank = rankOf(step); rank < lowest) {
          lowest = rank;
          next = step;
        }
      }
      if (next == never) {
        // Only late and early steps are left, which nothing reads. The first
        // step left in the order of the program waits for no step.
        next = llvm::find(done, false) - done.begin();
      }
      run(next);
      runEarlySteps();
    }
    return std::move(result);
  }

private:
  const Program &program;
  const Graph &graph;
  /// How many of the values read or written last the ranking takes for held.
  unsigned keep;
  unsigned number;
  bool readsLatencies;
  std::uint64_t &seed;

  llvm::SmallVector<unsigned> result;
  /// The reads of each value by the steps that have not run.
  llvm::SmallVector<unsigned> remainingReads;
  llvm::SmallVector<bool> done;
  /// How many of the steps that each step waits for still hold the step back. A
  /// late step that may run holds no step back, because the step that reads the
  /// value of the late step brings the late step along.
  llvm::SmallVector<unsigned> blocking;
  /// The chosen steps and the early steps that may run and have not run, in
  /// the order of the program.
  std::set<unsigned> chosenReady;
  std::set<unsigned> earlyReady;
  /// The values in registers, most recently read or written last.
  llvm::SmallVector<unsigned> recent;
  /// The earliest cycle at which each step can issue, counted from the results
  /// of the steps that have run. A late step does not count here: the late step
  /// runs right before the first step that reads the value, so no choice waits.
  llvm::SmallVector<unsigned> earliest;
  /// The cycle at which the next step of the order issues.
  unsigned clock = 0;
  /// The cycles that one step of the random ranking shifts the height of a
  /// step: a sixteenth of the longest path of the block, which moves a step
  /// past a step of similar height but not past a step on a much longer path.
  unsigned stride;

  /// `makeReady` notes that `step` may run.
  void makeReady(unsigned step) {
    switch (program.steps[step].placement) {
    case Placement::Chosen:
      chosenReady.insert(step);
      break;
    case Placement::Early:
      earlyReady.insert(step);
      break;
    case Placement::Late:
      unblock(step);
      break;
    }
  }

  /// `unblock` notes that `step` holds no step back any longer.
  void unblock(unsigned step) {
    for (unsigned later : graph.waitedBy[step]) {
      if (--blocking[later] == 0) {
        makeReady(later);
      }
    }
  }

  /// `run` puts `step` next in the order, behind the late steps that `step`
  /// waits for.
  void run(unsigned step) {
    for (unsigned earlier : graph.waitsFor[step]) {
      if (!done[earlier]) {
        run(earlier);
      }
    }
    const Step &current = program.steps[step];
    done[step] = true;
    result.push_back(step);
    clock = std::max(clock + 1, earliest[step]);
    for (unsigned later : graph.waitedBy[step]) {
      earliest[later] = std::max(earliest[later], clock + current.latency);
    }
    chosenReady.erase(step);
    earlyReady.erase(step);
    if (current.placement != Placement::Late) {
      unblock(step);
    }
    for (unsigned value : current.reads) {
      --remainingReads[value];
      llvm::erase(recent, value);
      touch(value);
    }
    llvm::for_each(current.writes, [&](unsigned value) { touch(value); });
    if (recent.size() > keep) {
      recent.erase(recent.begin(), recent.end() - keep);
    }
  }

  /// `touch` makes `value` the value read or written last, unless no step reads
  /// the value again or the value costs no register.
  void touch(unsigned value) {
    if (remainingReads[value] > 0 && program.values[value].weight > 0) {
      recent.push_back(value);
    }
  }

  /// `runEarlySteps` runs every early step that may run. A sweep runs the steps
  /// in the order of the program, and a step that comes free behind the place
  /// of the sweep runs in the same sweep; the sweeps repeat until none is left.
  void runEarlySteps() {
    while (!earlyReady.empty()) {
      for (auto next = earlyReady.begin(); next != earlyReady.end();) {
        const unsigned step = *next;
        run(step);
        next = earlyReady.upper_bound(step);
      }
    }
  }

  /// `random` steps the random number generator of the walks (SplitMix64).
  std::uint64_t random() {
    seed += 0x9E3779B97F4A7C15ull;
    std::uint64_t mixed = seed;
    mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ull;
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBull;
    return mixed ^ (mixed >> 31);
  }

  /// `rankOf` ranks a step that may run: lower runs first. The two fields of
  /// the trips come first: the registers that the step would have to load, and
  /// the registers that the step takes beyond the registers the step frees.
  /// Nothing outranks the two trip fields, because a memory trip computes
  /// nothing. Below the two trip fields, and only for a walk that reads the
  /// latencies, the rank prefers the step that issues without waiting for the
  /// result of a step that has run, and then the step with the longest path
  /// left to the end of the block, which is the ranking of list scheduling:
  /// independent work fills the wait of a dependent step. Below the trip
  /// fields and the latency fields, the rank counts how long ago the values of
  /// the step were read, then the place of the step in the program.
  std::uint64_t rankOf(unsigned step) {
    const Step &current = program.steps[step];
    unsigned missing = 0;
    unsigned age = 64;
    int freed = 0;
    for (unsigned value : current.reads) {
      const unsigned weight = program.values[value].weight;
      if (weight == 0) {
        continue;
      }
      const auto *found = llvm::find(recent, value);
      if (found == recent.end()) {
        missing += weight;
      } else {
        age = std::min<unsigned>(age, recent.end() - found);
      }
      if (remainingReads[value] == 1) {
        freed += static_cast<int>(weight);
      }
    }
    for (unsigned value : current.writes) {
      freed -= static_cast<int>(program.values[value].weight);
    }
    const std::uint64_t noise = number > 0 ? random() % (1 + number % 7) : 0;

    // Appends a field of `bits` bits below the fields so far. A value too large
    // for the field is saturated rather than wrapped, so that a large value
    // never ranks below a small one. The widths sum to 64.
    std::uint64_t rank = 0;
    const auto field = [&](std::uint64_t value, unsigned bits,
                           bool largestFirst = false) {
      const std::uint64_t most = (std::uint64_t{1} << bits) - 1;
      value = std::min(value, most);
      rank = rank << bits | (largestFirst ? most - value : value);
    };
    field(missing, 12);
    field(static_cast<unsigned>(16 - std::clamp(freed, -15, 15)), 5);
    field(readsLatencies && earliest[step] > clock, 1);
    field(readsLatencies ? graph.height[step] + noise * stride : 0, 16,
          /*largestFirst=*/true);
    field(age + noise, 7);
    field(step, 23);
    return rank;
  }
};

} // namespace

/// `GreedySearch` finds an order of the steps of a program with few memory
/// trips. An order runs every step after the steps that the step waits for. The
/// search builds an order one step at a time (`Walk`). Of the steps that may
/// run, the search takes the step whose values the registers hold, which frees
/// the most registers, and whose values were read last. The search repeats the
/// walk with small random changes of the ranking and keeps the order with the
/// fewest trips. The count of walks and the seed are fixed, so one program
/// always gets one order.
class GreedySearch final {
public:
  /// `walks` is the count of walks with a changed ranking, beside the first
  /// walk that changes nothing. `weighWaits` adds the walks that read the
  /// latencies; without such walks the search ranks by the terms of the trips
  /// alone.
  GreedySearch(unsigned walks, bool weighWaits)
      : walks(walks), weighWaits(weighWaits) {}

  /// `order` returns the best order of `program`, which holds a step.
  [[nodiscard]] Found order(const Program &program,
                            const Registers &registers) const {
    const Graph graph(program);
    Found best;
    bool bestReadsLatencies = false;
    // The search walks the program twice with the same seeds: once ranking by
    // the terms of the trips alone, and once with the wait for a result and the
    // height of the step below the terms of the trips. The fewest trips of
    // every walk wins, and the walk that reads the latencies wins a tie of
    // equal trips, so no walk buys a shorter wait with a memory trip.
    for (const bool readsLatencies : {false, true}) {
      if (readsLatencies && !weighWaits) {
        break;
      }
      std::uint64_t seed = 0x9E3779B97F4A7C15ull;
      for (unsigned number : llvm::seq<unsigned>(0, walks + 1)) {
        Found found;
        found.order =
            Walk(program, graph, registers, number, readsLatencies, seed)
                .order();
        found.trips = tripsOf(program, found.order, registers);
        const bool winsTie = readsLatencies && !bestReadsLatencies;
        if (found.trips < best.trips ||
            (found.trips == best.trips && winsTie)) {
          best = std::move(found);
          bestReadsLatencies = readsLatencies;
        }
        // No order has fewer trips, so the walks that are left cannot win.
        if (best.trips == 0 && bestReadsLatencies == readsLatencies) {
          break;
        }
      }
    }
    return best;
  }

private:
  unsigned walks;
  bool weighWaits;
};

} // namespace mlir::sortnet::registerorder

#endif // SORTNET_LIB_REGISTERORDER_H
