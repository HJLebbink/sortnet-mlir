//! Calls Google Highway's `VQSort`, which `build.rs` compiles from
//! `cpp/vqsort.cpp` and the sources of the library itself. The module is one of the
//! modules of the benchmark that may use unsafe code (`docs/design-rules.md`
//! rule 10).

use std::sync::LazyLock;

use sortnet_mlir::Neon;

unsafe extern "C" {
    fn vqsort_have_float64() -> bool;
    fn vqsort_target() -> *const std::ffi::c_char;
    fn vqsort_target_names() -> *const std::ffi::c_char;
}

/// `Vqsort` proves that the processor runs the library. The library checks the
/// instruction set of each copy of the sort at run time, so what is left for
/// the token to prove is that the processor keeps a double in one register,
/// which the Arm architecture does not promise.
#[derive(Clone, Copy)]
pub struct Vqsort {
    float64: bool,
}

impl Vqsort {
    /// `detect` returns the token when the processor runs the library. The first call prints
    /// on standard error the copy of the sort that a call reaches, because the
    /// library keeps one per instruction set and chooses one at run time, so a
    /// row says which code of the library the row timed.
    pub fn detect() -> Option<Vqsort> {
        static FOUND: LazyLock<Option<Vqsort>> = LazyLock::new(|| {
            // SAFETY: the call takes no argument and no reference and only reads the
            // processor's own registers.
            let float64 = unsafe { vqsort_have_float64() };
            let vqsort = Vqsort { float64 };
            Neon::detect().map(|_| {
                // SAFETY: the two calls take no argument and no reference, and each
                // returns a literal of the library itself.
                let (target, targets) = unsafe { (vqsort_target(), vqsort_target_names()) };
                eprintln!(
                    "highway-vqsort runs the {} code of the library, which was built for \
                 the {} it found here.",
                    name(target),
                    name(targets)
                );
                vqsort
            })
        });
        *FOUND
    }
}

/// `name` returns the text that `pointer` points at, or a question mark when the pointer
/// points at nothing.
fn name(pointer: *const std::ffi::c_char) -> String {
    if pointer.is_null() {
        return String::from("?");
    }
    // SAFETY: both strings are literals of the library, which live as long as
    // the program and end in a zero byte.
    unsafe { std::ffi::CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

/// `VqsortElement` is an element type, and whether the library sorts the type on the processor. The
/// library has no sort for a type that leaves the two functions out.
pub trait VqsortElement: Sized {
    /// The greatest length that the library sorts with sorting networks alone at registers of
    /// 128 bits, which is `BaseCaseNumLanes` in the sources of the library: 16 rows of one
    /// register, or 8 rows where a register holds fewer than 4 values. The library partitions a
    /// longer array first.
    const NETWORK_LIMIT: usize = {
        let lanes = 16 / size_of::<Self>();
        if lanes < 4 { 8 * lanes } else { 16 * lanes }
    };
    /// `supported` tells whether `sort` may be called with `vqsort`.
    fn supported(_: Vqsort) -> bool {
        false
    }
    /// `sort` sorts `values` in place, in ascending order. `sort` panics for a
    /// type that `supported` rejects.
    fn sort(_: Vqsort, _: &mut [Self]) {
        unreachable!("Highway's VQSort has no sort for the type");
    }
}

/// `vqsort_element!` writes the declaration of one `vqsort_*` of the wrapper and
/// the [`VqsortElement`] impl that calls the function, so that the element type and the
/// link name of a sort are written once, beside each other. The eight calls
/// below are the whole list of what the library sorts.
macro_rules! vqsort_element {
    ($ty:ty, $function:ident, $needs_float64:expr) => {
        unsafe extern "C" {
            fn $function(values: *mut $ty, size: usize);
        }
        impl VqsortElement for $ty {
            fn supported(vqsort: Vqsort) -> bool {
                vqsort.float64 || !$needs_float64
            }
            #[inline]
            fn sort(vqsort: Vqsort, values: &mut [Self]) {
                assert!(
                    Self::supported(vqsort),
                    "Highway's VQSort cannot sort {} here",
                    stringify!($ty)
                );
                // SAFETY: the pointer and the length describe one live slice,
                // and the token proves that the processor runs the library, a
                // 64-bit floating-point register included where the type needs
                // one. The library sorts in place and allocates nothing.
                unsafe { $function(values.as_mut_ptr(), values.len()) }
            }
        }
    };
}
vqsort_element!(i16, vqsort_i16, false);
vqsort_element!(u16, vqsort_u16, false);
vqsort_element!(i32, vqsort_i32, false);
vqsort_element!(u32, vqsort_u32, false);
vqsort_element!(f32, vqsort_f32, false);
vqsort_element!(i64, vqsort_i64, false);
vqsort_element!(u64, vqsort_u64, false);
vqsort_element!(f64, vqsort_f64, true);

// The library has no sort for a key of eight bits. The half-float sort of the library takes a
// `float16_t` of the library itself, so the `f16` and `bf16` functions have no
// row of the library and are timed against Rust's sort alone.
impl VqsortElement for i8 {}
impl VqsortElement for u8 {}
impl VqsortElement for sortnet_mlir::BF16 {}
impl VqsortElement for sortnet_mlir::N64 {}
impl VqsortElement for sortnet_mlir::F16 {}
