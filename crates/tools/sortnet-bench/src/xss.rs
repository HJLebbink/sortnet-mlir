//! Calls Intel's x86-simd-sort, which `build.rs` compiles from
//! `cpp/xss.cpp`. The module is one of the modules of the benchmark that may use unsafe
//! code (`docs/design-rules.md` rule 10).

use sortnet_mlir::Avx512;

/// `Xss` proves that the processor runs the x86-simd-sort build: the AVX-512
/// extensions of the [`Avx512`] token, which include the extensions that
/// `/arch:AVX512` enables. `vbmi2` tells whether the 16-bit sorts run too.
#[derive(Clone, Copy)]
pub struct Xss {
    vbmi2: bool,
}

impl Xss {
    /// `detect` returns the token when the processor has the AVX-512 feature set.
    pub fn detect() -> Option<Xss> {
        Avx512::detect().map(|_| Xss {
            vbmi2: std::arch::is_x86_feature_detected!("avx512vbmi2"),
        })
    }
}

/// `XssElement` is an element type, and whether x86-simd-sort sorts the type on the processor. The
/// library has no sort for a type that leaves the two functions out.
pub trait XssElement: Sized {
    /// The greatest length that the AVX-512 build of the library sorts with sorting networks
    /// alone, which is `network_sort_threshold` in the sources of the library. The library
    /// partitions a longer array first.
    const NETWORK_LIMIT: usize = if size_of::<Self>() == 8 { 256 } else { 512 };
    /// `supported` tells whether `sort` may be called with `xss`.
    fn supported(_: Xss) -> bool {
        false
    }
    /// `sort` sorts `values` in place, in ascending order. `sort` panics for a
    /// type that `supported` rejects.
    fn sort(_: Xss, _: &mut [Self]) {
        unreachable!("x86-simd-sort has no sort for the type");
    }
}

/// `xss_element!` writes the declaration of one `xss_qsort_*` of the library and
/// the [`XssElement`] impl that calls the function, so that the element type and the link
/// name of a sort are written once, beside each other. The eight calls below are
/// the whole list of what the library sorts.
macro_rules! xss_element {
    ($ty:ty, $function:ident, $needs_vbmi2:expr) => {
        unsafe extern "C" {
            fn $function(values: *mut $ty, size: usize);
        }
        impl XssElement for $ty {
            fn supported(xss: Xss) -> bool {
                xss.vbmi2 || !$needs_vbmi2
            }
            #[inline]
            fn sort(xss: Xss, values: &mut [Self]) {
                assert!(
                    Self::supported(xss),
                    "x86-simd-sort cannot sort {} here",
                    stringify!($ty)
                );
                // SAFETY: the pointer and the length describe one live slice,
                // and the token proves that the processor has the extensions
                // the code was built for, including VBMI2 where the type needs
                // the extension.
                unsafe { $function(values.as_mut_ptr(), values.len()) }
            }
        }
    };
}
xss_element!(i16, xss_qsort_i16, true);
xss_element!(u16, xss_qsort_u16, true);
xss_element!(i32, xss_qsort_i32, false);
xss_element!(u32, xss_qsort_u32, false);
xss_element!(f32, xss_qsort_f32, false);
xss_element!(i64, xss_qsort_i64, false);
xss_element!(u64, xss_qsort_u64, false);
xss_element!(f64, xss_qsort_f64, false);

// The library has no 8-bit sort. The library sorts a `u16`, not a half-precision value, so a
// row of the `f16` and `bf16` functions compares the networks against Rust's sort alone.
impl XssElement for i8 {}
impl XssElement for u8 {}
impl XssElement for sortnet_mlir::BF16 {}
impl XssElement for sortnet_mlir::N64 {}
impl XssElement for sortnet_mlir::F16 {}

/// `XssKeyValue` is a key type that x86-simd-sort sorts with a value beside each key, with the
/// type of the value. The library takes the key type and the value type of a call separately, and
/// the pair list below is that of the key-value drop-in sort of design decision D21: every value
/// has the width of the key beside the value, so one mask of a pass moves a key and the value
/// together. [`sortnet_mlir::KvElement`] names the six pairs, and the long key-value rows time the
/// three sorts of one pair beside each other (`crates/tools/sortnet-bench/src/bin/kvlongsort.rs`).
pub trait XssKeyValue: Sized {
    /// `Value` is the type of the value that stands beside a key.
    type Value: Copy;
    /// `keyvalue` sorts `keys` in place in ascending order and moves the value of `values`
    /// that entered beside each key.
    fn keyvalue(xss: Xss, keys: &mut [Self], values: &mut [Self::Value]);
}

/// `xss_keyvalue!` writes the declaration of one `xss_keyvalue_qsort_*` of the library and the
/// [`XssKeyValue`] impl that calls the function, so that the pair of element types and the link
/// name of the sort are written once, beside each other. The family of key-value functions with a
/// `u8`, a `u16` or a `u32` carried array beside a key of another width has no wrapper here,
/// because the rows of that family were timed against the unsigned keys of the library
/// (`crates/tools/sortnet-bench/src/kv.rs`).
macro_rules! xss_keyvalue {
    ($key:ty, $value:ty, $declare:ident) => {
        unsafe extern "C" {
            fn $declare(keys: *mut $key, values: *mut $value, size: usize);
        }
        impl XssKeyValue for $key {
            type Value = $value;
            fn keyvalue(_xss: Xss, keys: &mut [Self], values: &mut [Self::Value]) {
                assert_eq!(keys.len(), values.len(), "one key carries one value");
                // SAFETY: the two slices are the keys and the carried values of one call and
                // hold the same number of values each, and the token proves that the processor
                // runs the AVX-512 build of the library.
                unsafe { $declare(keys.as_mut_ptr(), values.as_mut_ptr(), keys.len()) }
            }
        }
    };
}
xss_keyvalue!(i32, u32, xss_keyvalue_qsort_i32_u32);
xss_keyvalue!(u32, u32, xss_keyvalue_qsort_u32);
xss_keyvalue!(f32, u32, xss_keyvalue_qsort_f32_u32);
xss_keyvalue!(i64, u64, xss_keyvalue_qsort_i64_u64);
xss_keyvalue!(u64, u64, xss_keyvalue_qsort_u64);
xss_keyvalue!(f64, u64, xss_keyvalue_qsort_f64_u64);

/// A key type that the argsort of x86-simd-sort takes.
pub trait XssArgsort: Sized {
    /// `argsort` permutes the positions of `arg` into the ascending order of `keys`.
    fn argsort(xss: Xss, keys: &[Self], arg: &mut [usize]);
}

/// `xss_argsort!` writes the declaration of one `xss_argsort_*` of the library and
/// the [`XssArgsort`] impl that calls the function. Intel's argsort reads the keys and
/// answers with the positions of the sorted keys: the argsort permutes the array of positions
/// of the caller and leaves the keys in place. The row writes the positions
/// `0 .. n - 1` into the array before the row times the call, and the timed call
/// permutes the array, so the build of the array stays out of the time, as in the rows of the
/// key-value functions, whose caller writes the indices too. The library has
/// the argsort for the two key widths below.
macro_rules! xss_argsort {
    ($ty:ty, $declare:ident) => {
        unsafe extern "C" {
            fn $declare(keys: *const $ty, arg: *mut usize, size: usize);
        }
        impl XssArgsort for $ty {
            fn argsort(_xss: Xss, keys: &[$ty], arg: &mut [usize]) {
                assert_eq!(keys.len(), arg.len(), "one key holds one position");
                // SAFETY: the two slices are the keys and the array of positions of
                // one call and hold the same number of values each, and the token
                // proves that the processor runs the AVX-512 build of the library.
                unsafe { $declare(keys.as_ptr(), arg.as_mut_ptr(), keys.len()) }
            }
        }
    };
}
xss_argsort!(u32, xss_argsort_u32);
xss_argsort!(u64, xss_argsort_u64);
