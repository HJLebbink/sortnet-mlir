//===- RegisterOrder.h - The order of steps with the fewest memory trips -*- C++
//-*-===//
//
// `registerorder` answers one question about a block of straight-line code:
// in which order do the steps run so that the fewest values leave the
// registers? A value leaves the registers when more values are alive than the
// registers hold. The code then stores the value to memory and loads the value
// again before the next step that reads it: two memory trips that compute
// nothing. LLVM decides the order and the registers of a listing by rules of
// its own, which leave values on the stack that a better order keeps in
// registers, so the project decides the order itself.
//
// The module is data and nothing else: it holds no builder, names no op and
// reads no pass option. The pass of SortnetOrderForRegistersPass.cpp turns a
// block into a `Program`, asks a `Search` for an order, and moves the ops.
// Each method of search sits behind the one interface `Search`, so a better
// method replaces the greedy one without a change to the pass.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_REGISTERORDER_H
#define SORTNET_LIB_REGISTERORDER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>

namespace mlir::sortnet::registerorder {

/// `RegisterClass` names the file of registers that a value occupies. AVX-512
/// keeps a mask in one of its own mask registers, and every other feature set
/// keeps a mask in a vector register.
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

/// `Placement` says where the search puts a step that holds no choice of its
/// own.
enum class Placement {
  /// The search chooses the place of the step.
  Chosen,
  /// The step runs right before the first step that reads one of its values:
  /// a load, or a value the code computes from values of weight 0. The value
  /// then occupies a register for the shortest time.
  Late,
  /// The step runs as soon as every step it waits for has run: a store, which
  /// frees the register of the value it writes.
  Early,
};

/// `Step` is one operation of the block.
struct Step {
  /// The values that the step reads.
  llvm::SmallVector<unsigned, 4> reads;
  /// The values that the step writes.
  llvm::SmallVector<unsigned, 2> writes;
  /// The steps that must run before this step besides the steps that write
  /// its values: the order of the loads and stores of one array, and of the
  /// steps whose effects the pass cannot see.
  llvm::SmallVector<unsigned, 2> after;
  /// Where the search puts the step.
  Placement placement = Placement::Chosen;
  /// The cycles from the issue of the step to the earliest cycle at which a
  /// step that reads the value of the step can issue. The pass fills the
  /// number per class of instruction; see `latencyOf` of BlockProgram.h. The
  /// count of trips ignores the number: the cost of a memory trip does not
  /// depend on when the trip happens.
  unsigned latency = 1;
};

/// `Program` is a block of straight-line code as the search sees it.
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

/// `fileOf` returns the file of registers that `info` occupies when `registers`
/// holds the files: a mask shares the vector registers where no mask register
/// exists.
[[nodiscard]] RegisterClass fileOf(const ValueInfo &info,
                                   const Registers &registers) {
  return registers.mask == 0 ? RegisterClass::Vector : info.file;
}

/// `capacity` returns the count of registers of `file`.
[[nodiscard]] unsigned capacity(RegisterClass file,
                                const Registers &registers) {
  switch (file) {
  case RegisterClass::Vector:
    return registers.vector;
  case RegisterClass::Mask:
    return registers.mask;
  }
  llvm_unreachable("a register class names no file");
}

/// `Never` is the place of the next read of a value that no step reads again.
constexpr unsigned never = std::numeric_limits<unsigned>::max();

/// The width of each field of the rank of `rankOf`, from the most significant
/// field to the least. The fields hold the registers a step would have to
/// load, the registers the step takes beyond the ones it frees, whether the
/// step would wait for a result, the height of the step, how long ago the
/// values of the step were read, and the step itself. The widths sum to 64.
constexpr unsigned loadedField = 12;
constexpr unsigned takenField = 5;
constexpr unsigned stallField = 1;
constexpr unsigned heightField = 16;
constexpr unsigned ageField = 7;
constexpr unsigned stepField = 23;

/// `cap` returns the largest value that a rank field of `bits` bits holds.
[[nodiscard]] constexpr std::uint64_t cap(unsigned bits) {
  return (std::uint64_t{1} << bits) - 1;
}

/// `field` returns `value` moved to the rank field of `bits` bits that starts
/// at `shift`. A value too large for the field is saturated rather than
/// wrapped, so that a large value never ranks below a small one.
[[nodiscard]] constexpr std::uint64_t field(unsigned value, unsigned bits,
                                            unsigned shift) {
  const std::uint64_t held = std::min<std::uint64_t>(value, cap(bits));
  return held << shift;
}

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
  const unsigned valueCount = program.values.size();
  // The places in `order` of the steps that read each value, in order.
  llvm::SmallVector<llvm::SmallVector<unsigned, 4>> readsAt(valueCount);
  for (auto [at, step] : llvm::enumerate(order)) {
    for (unsigned value : program.steps[step].reads) {
      readsAt[value].push_back(at);
    }
  }
  for (unsigned value : program.liveOut) {
    readsAt[value].push_back(order.size());
  }
  llvm::SmallVector<unsigned> nextRead(valueCount, 0);
  llvm::SmallVector<bool> held(valueCount, false);
  llvm::SmallVector<bool> stored(valueCount, false);
  llvm::SmallVector<unsigned> heldValues;
  unsigned used[2] = {0, 0};
  unsigned trips = 0;
  auto fileIndex = [&](unsigned value) -> unsigned {
    return fileOf(program.values[value], registers) == RegisterClass::Vector
               ? 0
               : 1;
  };
  auto upcoming = [&](unsigned value) {
    return nextRead[value] < readsAt[value].size()
               ? readsAt[value][nextRead[value]]
               : never;
  };
  auto release = [&](unsigned value) {
    held[value] = false;
    used[fileIndex(value)] -= program.values[value].weight;
    llvm::erase(heldValues, value);
  };
  // `makeRoom` sends values of `file` to memory until `needed` more registers
  // fit, farthest next read first. A value that a step reads at `now` stays.
  auto makeRoom = [&](unsigned file, unsigned needed, unsigned now) {
    const unsigned limit = file == 0
                               ? capacity(RegisterClass::Vector, registers)
                               : capacity(RegisterClass::Mask, registers);
    while (used[file] + needed > limit) {
      unsigned victim = never;
      unsigned farthest = 0;
      for (unsigned value : heldValues) {
        const unsigned next = upcoming(value);
        if (fileIndex(value) == file && next != now && next >= farthest) {
          farthest = next;
          victim = value;
        }
      }
      if (victim == never) {
        return;
      }
      if (!stored[victim]) {
        trips += program.values[victim].weight;
        stored[victim] = true;
      }
      release(victim);
    }
  };
  for (auto [at, step] : llvm::enumerate(order)) {
    const Step &current = program.steps[step];
    const unsigned now = at;
    for (unsigned value : current.reads) {
      const unsigned weight = program.values[value].weight;
      if (weight == 0 || held[value]) {
        continue;
      }
      makeRoom(fileIndex(value), weight, now);
      trips += weight;
      held[value] = true;
      used[fileIndex(value)] += weight;
      heldValues.push_back(value);
    }
    for (unsigned value : current.reads) {
      ++nextRead[value];
    }
    for (unsigned value : current.reads) {
      if (held[value] && upcoming(value) == never) {
        release(value);
      }
    }
    for (unsigned value : current.writes) {
      const unsigned weight = program.values[value].weight;
      if (weight == 0 || upcoming(value) == never) {
        continue;
      }
      makeRoom(fileIndex(value), weight, now);
      held[value] = true;
      used[fileIndex(value)] += weight;
      heldValues.push_back(value);
    }
  }
  return trips;
}

/// `Found` is the order a search found, beside the memory trips of the order.
struct Found {
  llvm::SmallVector<unsigned> order;
  unsigned trips = 0;
};

/// `GreedySearch` finds an order of the steps of a program with few memory
/// trips. An order runs every step after the steps it waits for: the steps that
/// write the values it reads, and the steps of `Step::after`. The search builds
/// an order one step at a time. Of the steps that may
/// run, the search takes the step whose values the registers hold, which
/// frees the most registers, and whose values were read last. Of the steps
/// that tie on those trip terms, the search takes the step that can issue
/// without waiting for a result, and then the step with the longest path left
/// to the end of the block, which is the ranking of list scheduling. The
/// search puts the late and early steps where `Placement` says. The search
/// repeats the walk with small random changes of the ranking and keeps the
/// order with the fewest trips: the trips rank first in every walk, so a walk
/// that buys a shorter wait with more trips never wins. The count of walks and
/// the seed are fixed, so one program always gets one order.
class GreedySearch final {
public:
  /// `walks` is the count of walks with a changed ranking, beside the first
  /// walk that changes nothing. `weighWaits` adds the walks that read the
  /// latencies; without them the search ranks by the terms of the trips alone.
  GreedySearch(unsigned walks, bool weighWaits)
      : walks(walks), weighWaits(weighWaits) {}

  [[nodiscard]] Found order(const Program &program,
                            const Registers &registers) const {
    const Graph graph = graphOf(program);
    llvm::SmallVector<unsigned> best;
    unsigned bestTrips = never;
    bool bestReadLatencies = false;
    // The trips rank first for the whole order as well as for one step. The
    // search walks the program twice with the same seeds: once ranking by the
    // terms of the trips alone, and once with the wait for a result and the
    // height of the step below those terms. The fewest trips of every walk
    // wins, and the walk that reads the latencies wins a tie of equal trips,
    // so no walk buys a shorter wait with a memory trip.
    for (const bool readLatencies : {false, true}) {
      if (readLatencies && !weighWaits) {
        continue;
      }
      std::uint64_t seed = 0x9E3779B97F4A7C15ull;
      for (unsigned walk : llvm::seq<unsigned>(0, walks + 1)) {
        llvm::SmallVector<unsigned> candidate =
            walkOnce(program, graph, registers, walk, readLatencies, seed);
        const unsigned trips = tripsOf(program, candidate, registers);
        const bool beatsTie =
            trips == bestTrips && readLatencies && !bestReadLatencies;
        if (trips < bestTrips || beatsTie) {
          bestTrips = trips;
          bestReadLatencies = readLatencies;
          best = std::move(candidate);
        }
        // No order has fewer trips, so the walks that are left cannot win.
        if (bestTrips == 0 && bestReadLatencies == readLatencies) {
          break;
        }
      }
    }
    return Found{std::move(best), bestTrips};
  }

private:
  unsigned walks;
  bool weighWaits;

  /// `Schedule` is the latency data of one walk that the ranking reads. The
  /// table holds one entry per step.
  struct Schedule {
    /// The earliest cycle at which the step can issue, counted from the results
    /// of the steps that have run. A late step is not counted here: it runs
    /// right before the first step that reads its value, which is as early as
    /// the order allows, so no choice of the search waits for it.
    llvm::ArrayRef<unsigned> earliest;
    /// The cycles of the longest path from the step to the end of the block.
    llvm::ArrayRef<unsigned> height;
    /// The cycles that one step of the random ranking shifts the height of a
    /// step: a fraction of the longest path of the block, which is how much a
    /// step has to gain before another walk takes a different step first.
    unsigned stride = 1;
  };

  /// `next` steps the random number generator of the walks (SplitMix64).
  static std::uint64_t next(std::uint64_t &state) {
    state += 0x9E3779B97F4A7C15ull;
    std::uint64_t mixed = state;
    mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ull;
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBull;
    return mixed ^ (mixed >> 31);
  }

  /// `Graph` is what every walk of one program reads and no walk changes: the
  /// steps each step waits for, the steps that wait for each step, the height
  /// of each step, and the count of reads of each value before the first step.
  struct Graph {
    llvm::SmallVector<llvm::SmallVector<unsigned, 4>> waitsFor;
    llvm::SmallVector<llvm::SmallVector<unsigned, 4>> waitedBy;
    llvm::SmallVector<unsigned> height;
    llvm::SmallVector<unsigned> reads;
  };

  /// `graphOf` returns the `Graph` of `program`, which the search builds once
  /// for all of the walks of the program.
  static Graph graphOf(const Program &program) {
    Graph graph;
    const unsigned stepCount = program.steps.size();
    const unsigned valueCount = program.values.size();
    // The step that writes each value, or `never` for a value from outside.
    llvm::SmallVector<unsigned> writer(valueCount, never);
    for (auto [index, step] : llvm::enumerate(program.steps)) {
      for (unsigned value : step.writes) {
        writer[value] = index;
      }
    }
    // The steps each step waits for.
    llvm::SmallVector<llvm::SmallVector<unsigned, 4>> &waitsFor =
        graph.waitsFor;
    waitsFor.resize(stepCount);
    for (auto [index, step] : llvm::enumerate(program.steps)) {
      llvm::SmallVector<unsigned, 4> before(step.after.begin(),
                                            step.after.end());
      for (unsigned value : step.reads) {
        if (writer[value] != never) {
          before.push_back(writer[value]);
        }
      }
      llvm::sort(before);
      before.erase(std::unique(before.begin(), before.end()), before.end());
      waitsFor[index].append(before.begin(), before.end());
    }
    llvm::SmallVector<unsigned> &remainingReads = graph.reads;
    remainingReads.assign(valueCount, 0);
    for (const Step &step : program.steps) {
      for (unsigned value : step.reads) {
        ++remainingReads[value];
      }
    }
    for (unsigned value : program.liveOut) {
      ++remainingReads[value];
    }
    // The steps that wait for each step.
    llvm::SmallVector<llvm::SmallVector<unsigned, 4>> &waitedBy =
        graph.waitedBy;
    waitedBy.resize(stepCount);
    for (unsigned step : llvm::seq<unsigned>(0, stepCount)) {
      for (unsigned earlier : waitsFor[step]) {
        waitedBy[earlier].push_back(step);
      }
    }
    // The height of each step: the cycles of the longest path from the step to
    // the end of the block, the step itself included. Every edge of a block of
    // straight-line code joins an earlier step to a later step, because a
    // definition precedes its uses and a memory wait only points back, so one
    // walk in the reverse of the program order sees every successor first.
    llvm::SmallVector<unsigned> &height = graph.height;
    height.assign(stepCount, 0);
    for (unsigned step : llvm::reverse(llvm::seq<unsigned>(0, stepCount))) {
      unsigned longest = 0;
      for (unsigned later : waitedBy[step]) {
        longest = std::max(longest, height[later]);
      }
      height[step] = longest + program.steps[step].latency;
    }
    return graph;
  }

  /// `walkOnce` builds one order. Walk 0 ranks without noise. Walks that read
  /// the latencies rank the steps that tie on the terms of the trips by the
  /// wait for a result and by the height; the other walks leave both terms
  /// empty, which is the ranking of the trips alone.
  static llvm::SmallVector<unsigned> walkOnce(const Program &program,
                                              const Graph &graph,
                                              const Registers &registers,
                                              unsigned walk, bool readLatencies,
                                              std::uint64_t &seed) {
    const unsigned stepCount = program.steps.size();
    const llvm::SmallVector<llvm::SmallVector<unsigned, 4>> &waitsFor =
        graph.waitsFor;
    const llvm::SmallVector<llvm::SmallVector<unsigned, 4>> &waitedBy =
        graph.waitedBy;
    const llvm::SmallVector<unsigned> &height = graph.height;
    llvm::SmallVector<unsigned> remainingReads = graph.reads;
    llvm::SmallVector<bool> done(stepCount, false);
    // A step is satisfied when the steps after it need not wait for it: it has
    // run, or it is a late step that may run, which a later step brings along.
    // A step may run when every step it waits for is satisfied; `blocking`
    // counts the steps it waits for that are not.
    llvm::SmallVector<bool> satisfied(stepCount, false);
    llvm::SmallVector<bool> mayRun(stepCount, false);
    llvm::SmallVector<unsigned> blocking(stepCount, 0);
    // The chosen steps and the early steps that may run and have not run, in
    // the order of the program, which is the order the ranking visits them in.
    llvm::SmallVector<unsigned> chosenReady;
    llvm::SmallVector<unsigned> earlyReady;
    auto insertSorted = [](llvm::SmallVector<unsigned> &list, unsigned step) {
      list.insert(llvm::lower_bound(list, step), step);
    };
    auto eraseSorted = [](llvm::SmallVector<unsigned> &list, unsigned step) {
      const auto *found = llvm::lower_bound(list, step);
      if (found != list.end() && *found == step) {
        list.erase(found);
      }
    };
    // `satisfy` marks `step` satisfied, and frees the steps that waited for it
    // alone, through every late step that comes free on the way.
    llvm::SmallVector<unsigned> freed;
    auto satisfy = [&](unsigned first) {
      freed.push_back(first);
      while (!freed.empty()) {
        const unsigned step = freed.pop_back_val();
        if (satisfied[step]) {
          continue;
        }
        satisfied[step] = true;
        for (unsigned later : waitedBy[step]) {
          if (--blocking[later] != 0) {
            continue;
          }
          mayRun[later] = true;
          switch (program.steps[later].placement) {
          case Placement::Chosen:
            if (!done[later]) {
              insertSorted(chosenReady, later);
            }
            break;
          case Placement::Early:
            if (!done[later]) {
              insertSorted(earlyReady, later);
            }
            break;
          case Placement::Late:
            freed.push_back(later);
            break;
          }
        }
      }
    };
    for (unsigned step : llvm::seq<unsigned>(0, stepCount)) {
      blocking[step] = waitsFor[step].size();
    }
    for (unsigned step : llvm::seq<unsigned>(0, stepCount)) {
      if (blocking[step] != 0 || mayRun[step]) {
        continue;
      }
      mayRun[step] = true;
      switch (program.steps[step].placement) {
      case Placement::Chosen:
        insertSorted(chosenReady, step);
        break;
      case Placement::Early:
        insertSorted(earlyReady, step);
        break;
      case Placement::Late:
        satisfy(step);
        break;
      }
    }
    // The values in registers, most recently read or written last.
    llvm::SmallVector<unsigned> recent;
    llvm::SmallVector<unsigned> result;
    result.reserve(stepCount);
    // The earliest cycle at which each step can issue, counted from the results
    // of the steps that have run. `clock` is the cycle at which the step that
    // the search picks next issues: the order runs one step after another, so a
    // step never issues before the step before it in the order.
    llvm::SmallVector<unsigned> earliest(stepCount, 0);
    unsigned clock = 0;
    // The random shift of the height of one walk: a sixteenth of the longest
    // path of the block, which moves a step past a step of similar height but
    // not past a step on a much longer path.
    unsigned longest = 0;
    for (unsigned step : llvm::seq<unsigned>(0, stepCount)) {
      longest = std::max(longest, height[step]);
    }
    const Schedule schedule{earliest, height,
                            std::max<unsigned>(1, longest / 16)};

    auto run = [&](unsigned step) {
      done[step] = true;
      result.push_back(step);
      clock = std::max(clock + 1, earliest[step]);
      const unsigned ready = clock + program.steps[step].latency;
      for (unsigned later : waitedBy[step]) {
        earliest[later] = std::max(earliest[later], ready);
      }
      switch (program.steps[step].placement) {
      case Placement::Chosen:
        eraseSorted(chosenReady, step);
        break;
      case Placement::Early:
        eraseSorted(earlyReady, step);
        break;
      case Placement::Late:
        break;
      }
      satisfy(step);
      const Step &current = program.steps[step];
      for (unsigned value : current.reads) {
        --remainingReads[value];
        llvm::erase(recent, value);
        if (remainingReads[value] > 0 && program.values[value].weight > 0) {
          recent.push_back(value);
        }
      }
      for (unsigned value : current.writes) {
        if (remainingReads[value] > 0 && program.values[value].weight > 0) {
          recent.push_back(value);
        }
      }
      const unsigned keep = registers.vector + registers.mask;
      while (recent.size() > keep) {
        recent.erase(recent.begin());
      }
    };
    // `bring` runs the late steps that `step` waits for, and the late steps
    // those wait for, and reports whether every step `step` waits for has run.
    std::function<bool(unsigned)> bring = [&](unsigned step) {
      for (unsigned earlier : waitsFor[step]) {
        if (done[earlier]) {
          continue;
        }
        if (program.steps[earlier].placement != Placement::Late ||
            !bring(earlier)) {
          return false;
        }
        run(earlier);
      }
      return true;
    };
    // An early step runs together with the late steps it waits for, such as
    // the mask of a store. A sweep runs the early steps that may run in the
    // order of the program, and a step that comes free behind the place of the
    // sweep runs in the same sweep; the sweeps repeat until one runs nothing.
    auto runEarlySteps = [&]() {
      bool moved = true;
      while (moved) {
        moved = false;
        unsigned position = 0;
        for (;;) {
          const auto *next = llvm::lower_bound(earlyReady, position);
          if (next == earlyReady.end()) {
            break;
          }
          const unsigned step = *next;
          (void)bring(step);
          run(step);
          position = step + 1;
          moved = true;
        }
      }
    };

    runEarlySteps();
    while (result.size() < stepCount) {
      unsigned chosen = never;
      std::uint64_t chosenRank = std::numeric_limits<std::uint64_t>::max();
      for (unsigned step : chosenReady) {
        const std::uint64_t rank =
            rankOf(program, step, recent, remainingReads, schedule, clock,
                   readLatencies, walk, seed);
        if (rank < chosenRank) {
          chosenRank = rank;
          chosen = step;
        }
      }
      if (chosen == never) {
        // Only late and early steps are left, which nothing reads: run them in
        // the order of the program.
        for (unsigned step : llvm::seq<unsigned>(0, stepCount)) {
          if (!done[step] && mayRun[step]) {
            chosen = step;
            break;
          }
        }
      }
      if (chosen == never) {
        // A cycle of steps that wait for each other cannot come from a block
        // of straight-line code; the program order is the safe answer.
        llvm::SmallVector<unsigned> programOrder;
        for (unsigned step : llvm::seq<unsigned>(0, stepCount)) {
          programOrder.push_back(step);
        }
        return programOrder;
      }
      (void)bring(chosen);
      run(chosen);
      runEarlySteps();
    }
    return result;
  }

  /// `rankOf` ranks a step that may run: lower runs first. The two fields of
  /// the trips come first: the registers that the step would have to load, and
  /// the registers that the step takes beyond the ones it frees. Nothing
  /// outranks those, because a memory trip computes nothing. Below them, and
  /// only for a walk that reads the latencies, the rank prefers the step that
  /// issues without waiting for the result of a step that has run, and then
  /// the step with the longest path left to the end of the block, which is the
  /// ranking of list scheduling: independent work fills the wait of a dependent
  /// step. Below those, the rank counts how long ago the values of the step
  /// were read, then the place of the step in the program.
  static std::uint64_t rankOf(const Program &program, unsigned step,
                              llvm::ArrayRef<unsigned> recent,
                              llvm::ArrayRef<unsigned> remainingReads,
                              const Schedule &schedule, unsigned clock,
                              bool readLatencies, unsigned walk,
                              std::uint64_t &seed) {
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
        const unsigned distance = recent.end() - found;
        age = std::min(age, distance);
      }
      if (remainingReads[value] == 1) {
        freed += static_cast<int>(weight);
      }
    }
    for (unsigned value : current.writes) {
      freed -= static_cast<int>(program.values[value].weight);
    }
    const unsigned taken =
        static_cast<unsigned>(16 - std::clamp(freed, -15, 15));
    std::uint64_t noise = 0;
    if (walk > 0) {
      noise = next(seed) % (1 + walk % 7);
    }
    // The wait of the step: the results of the steps that have run arrive at
    // `earliest`, and a late step that has not run yet issues right before the
    // step that reads its value, which puts the reading step a further latency
    // behind. A step that cannot issue at the cycle of the next step of the
    // order would stall the order.
    unsigned stall = 0;
    std::uint64_t height = 0;
    if (readLatencies) {
      stall = schedule.earliest[step] > clock ? 1 : 0;
      height = schedule.height[step] + noise * schedule.stride;
    }
    const unsigned shiftAge = stepField;
    const unsigned shiftHeight = ageField + shiftAge;
    const unsigned shiftStall = heightField + shiftHeight;
    const unsigned shiftTaken = stallField + shiftStall;
    const unsigned shiftLoaded = takenField + shiftTaken;
    return field(missing, loadedField, shiftLoaded) |
           field(taken, takenField, shiftTaken) |
           field(stall, stallField, shiftStall) |
           (cap(heightField) -
            std::min<std::uint64_t>(height, cap(heightField)))
               << shiftHeight |
           field(age + static_cast<unsigned>(noise), ageField, shiftAge) |
           field(step, stepField, 0);
  }
};

} // namespace mlir::sortnet::registerorder

#endif // SORTNET_LIB_REGISTERORDER_H
