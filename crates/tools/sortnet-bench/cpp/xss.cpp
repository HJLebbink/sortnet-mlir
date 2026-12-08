// Exports the AVX-512 sort of Intel's x86-simd-sort (third_party/x86-simd-sort)
// as plain C functions, one per element type, for the benchmark. Each sorts
// `size` values in place, in ascending order. For the sizes the benchmark uses,
// at most 128, x86-simd-sort sorts with its sorting networks only.
//
// build.rs compiles this file for AVX-512 F, CD, BW, DQ and VL, and defines
// __AVX512VBMI2__ by hand, because MSVC has no flag that sets it. The 16-bit
// sorts use VBMI2 instructions, so the benchmark calls them only on a CPU that
// has VBMI2.
//
// The float sorts are told that NaNs may occur, because the benchmark's random
// input holds every bit pattern.

#include <cstddef>
#include <cstdint>

#include "x86simdsort-static-incl.h"

#define XSS_SORT(name, type, has_nan)                                         \
    extern "C" void xss_qsort_##name(type *values, std::size_t size)          \
    {                                                                         \
        x86simdsortStatic::qsort(values, size, has_nan, false);               \
    }

// The split of Intel's quicksort is not exported: the only row that ever timed a
// pass of it beside a pass of the library's own split belongs to a study that has
// since moved into the library, and a wrapper with no caller is a build of the
// template behind it for nothing.

XSS_SORT(i16, int16_t, false)
XSS_SORT(u16, uint16_t, false)
XSS_SORT(i32, int32_t, false)
XSS_SORT(u32, uint32_t, false)
XSS_SORT(f32, float, true)
XSS_SORT(i64, int64_t, false)
XSS_SORT(u64, uint64_t, false)
XSS_SORT(f64, double, true)

// The two selectors the ktop experiment times, one pair per type. `qselect`
// places the value that belongs at index `k` and puts the smaller values
// before it, so the values at or after `k` are the largest of the array.
// `partial_qsort` sorts the `k` largest values into the front of the array,
// which is the other way round: it counts from the top instead of from the
// place `k` marks.

extern "C" void xss_qselect_u32(uint32_t *values, std::size_t size, std::size_t k)
{
    x86simdsortStatic::qselect(values, k, size, false, false);
}

extern "C" void xss_partial_qsort_u32(uint32_t *values, std::size_t size, std::size_t k)
{
    x86simdsortStatic::partial_qsort(values, k, size, false, true);
}

extern "C" void xss_qselect_u64(uint64_t *values, std::size_t size, std::size_t k)
{
    x86simdsortStatic::qselect(values, k, size, false, false);
}

extern "C" void xss_partial_qsort_u64(uint64_t *values, std::size_t size, std::size_t k)
{
    x86simdsortStatic::partial_qsort(values, k, size, false, true);
}

// The two argselect wrappers the ktop experiment times, one per type. They
// answer with the positions of the k largest values rather than with the
// values. `argselect` places the position that belongs at index `k`, with the
// positions of the smaller values before it, so the positions at or after `k`
// are those of the largest values, as with `qselect` above. The caller passes
// the array that receives the positions, and the wrapper writes the positions
// 0 to size-1 into it first, because argselect permutes an array of positions
// it is given. That build of the array is part of what the row is timed on.

extern "C" void xss_argselect_u32(const uint32_t *values, std::size_t *arg,
                                  std::size_t size, std::size_t k)
{
    for (std::size_t i = 0; i < size; ++i)
    {
        arg[i] = i;
    }
    x86simdsortStatic::argselect(values, arg, k, size, false, false);
}

extern "C" void xss_argselect_u64(const uint64_t *values, std::size_t *arg,
                                  std::size_t size, std::size_t k)
{
    for (std::size_t i = 0; i < size; ++i)
    {
        arg[i] = i;
    }
    x86simdsortStatic::argselect(values, arg, k, size, false, false);
}

// The key-value wrappers and the two argsort wrappers of the key-value rows of
// design decision D18 (`crates/tools/sortnet-bench/src/kv.rs`). `keyvalue_qsort` sorts the keys and
// moves the values that entered beside them, and takes a key type and a value type
// of its own, so one wrapper stands per pair of the six that the key-value drop-in
// sort of design decision D21 covers (`crates/tools/sortnet-bench/src/bin/kvlongsort.rs`). A float
// key is told that NaNs may occur, as a plain float sort above is, because the
// benchmark's random input holds every bit pattern.
//
// The value type is the key type's own width for every pair below, which is what the
// drop-in sort's pair list gives a value, and the two masks of a pass therefore
// drive a key and a value together.

#define XSS_KEYVALUE_SORT(name, key_type, value_type, has_nan)                 \
    extern "C" void xss_keyvalue_qsort_##name(key_type *keys,                  \
                                              value_type *values,              \
                                              std::size_t size)                 \
    {                                                                           \
        x86simdsortStatic::keyvalue_qsort(keys, values, size, has_nan, false);  \
    }

XSS_KEYVALUE_SORT(i32_u32, int32_t, uint32_t, false)
XSS_KEYVALUE_SORT(u32, uint32_t, uint32_t, false)
XSS_KEYVALUE_SORT(f32_u32, float, uint32_t, true)
XSS_KEYVALUE_SORT(i64_u64, int64_t, uint64_t, false)
XSS_KEYVALUE_SORT(u64, uint64_t, uint64_t, false)
XSS_KEYVALUE_SORT(f64_u64, double, uint64_t, true)

// `argsort` answers with the positions of the sorted keys and leaves the keys
// alone. Its wrapper does not write the positions into the array first, as the
// argselect wrappers above do: the caller of an argsort builds that array before it
// starts timing, exactly as the caller of a key-value function writes the indices
// into the carried array, so the two are timed on the same work.

extern "C" void xss_argsort_u32(const uint32_t *keys, std::size_t *arg,
                                std::size_t size)
{
    x86simdsortStatic::argsort(keys, arg, size, false, false, true);
}

extern "C" void xss_argsort_u64(const uint64_t *keys, std::size_t *arg,
                                std::size_t size)
{
    x86simdsortStatic::argsort(keys, arg, size, false, false, true);
}
