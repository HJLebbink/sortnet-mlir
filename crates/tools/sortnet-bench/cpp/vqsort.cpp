// Exports Google Highway's VQSort as plain C functions, one per element type,
// for the benchmark. Each sorts `size` values in place, in ascending order.
// VQSort keeps a copy of its code for every instruction set and picks one at
// run time, so one binary runs on a NEON-only CPU and on an SVE2 CPU.
//
// build.rs compiles this file together with the sources of the library, for
// AArch64 Linux only, and only when third_party/highway holds a checkout of
// the library (`bench/README.md`). The library has no sort for an 8-bit key,
// so `u8` and `i8` have no wrapper here, and its half-float sort takes the
// `float16_t` of the library itself, so the `f16` and `bf16` rows have none
// either.
//
// VQSort moves every NaN to the end of the array and writes the quiet NaN of
// the type in its place. The check of a float row draws whole numbers, which
// hold no NaN, and only the timed input holds every bit pattern.

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "hwy/contrib/sort/vqsort.h"
#include "hwy/per_target.h"  // HaveFloat64
#include "hwy/targets.h"     // SupportedTargets, TargetName

#define HWY_VQSORT_SORT(name, type)                                       \
    extern "C" void vqsort_##name(type *values, std::size_t size)         \
    {                                                                     \
        hwy::VQSort(values, size, hwy::SortAscending());                  \
    }

HWY_VQSORT_SORT(i16, int16_t)
HWY_VQSORT_SORT(u16, uint16_t)
HWY_VQSORT_SORT(i32, int32_t)
HWY_VQSORT_SORT(u32, uint32_t)
HWY_VQSORT_SORT(f32, float)
HWY_VQSORT_SORT(i64, int64_t)
HWY_VQSORT_SORT(u64, uint64_t)
HWY_VQSORT_SORT(f64, double)

// The double sort needs the floating-point unit of the processor to keep
// 64-bit values, which the Arm architecture does not promise.
extern "C" bool vqsort_have_float64(void)
{
    return hwy::HaveFloat64();
}

// The instruction sets that the library was built for and that this processor
// runs, the ones a run-time dispatch chooses from.
static int64_t Targets(void)
{
    const int64_t candidates[] = {HWY_SVE2_128, HWY_SVE_256, HWY_SVE2,  HWY_SVE,
                                  HWY_NEON,     HWY_NEON_WITHOUT_AES};
    const int64_t supported = hwy::SupportedTargets() & HWY_TARGETS;
    int64_t targets = 0;
    for (const int64_t target : candidates)
    {
        if ((supported & target) != 0)
        {
            targets |= target;
        }
    }
    return targets | ((supported & HWY_SCALAR) != 0 ? HWY_SCALAR : 0);
}

// Returns the names of `Targets()`, separated by a space, the best first. The
// benchmark prints them on standard error, so that a row says which code of the
// library it timed.
extern "C" const char *vqsort_target_names(void)
{
    static char names[96];
    const int64_t targets = Targets();
    std::size_t used = 0;
    names[0] = '\0';
    for (int64_t rest = targets; rest != 0; rest &= rest - 1)
    {
        const int64_t target = rest & -rest;  // the lowest bit: the best target
        if (used + 32 >= sizeof(names))
        {
            break;
        }
        used += std::snprintf(names + used, sizeof(names) - used, "%s%s",
                              used == 0 ? "" : " ", hwy::TargetName(target));
    }
    return names;
}

// Returns the name of the instruction set that a call to VQSort reaches on this
// processor: the one dispatch picks from `Targets()`, which `ChosenTarget`
// numbers from the table index that its mask shift gives each instruction set.
extern "C" const char *vqsort_target(void)
{
    const int64_t targets = Targets();
    // The same shift that ChosenTarget applies to its mask: the table index of
    // a call is the lowest bit of the shifted mask.
    const int64_t chosen =
        HWY_CHOSEN_TARGET_SHIFT(targets) & -HWY_CHOSEN_TARGET_SHIFT(targets);
    for (int64_t rest = targets; rest != 0; rest &= rest - 1)
    {
        const int64_t target = rest & -rest;
        if (HWY_CHOSEN_TARGET_SHIFT(target) == chosen)
        {
            return hwy::TargetName(target);
        }
    }
    return hwy::TargetName(HWY_SCALAR);
}
