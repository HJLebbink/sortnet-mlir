//! The candidate listings and the list of them, which `cargo xtask gen`
//! writes into `generated/select/` (design decision D22). Both are empty unless
//! `--dynamic-select` is timing. Each candidate is an `extern "win64"`
//! function of its listing, so this module holds the crate's only unsafe
//! code (`docs/design-rules.md` rule 10).

std::arch::global_asm!(
    include_str!("../../../../generated/select/candidates.s"),
    options(raw)
);

/// `candidates!` writes `time_all`, which times the candidates of each function
/// at their feature set when the processor has that feature set, and hands every row of the
/// list to [`row!`]. A row names the function, the feature set, the capability token
/// of the feature set, the element type, the length, the order, and the link name of
/// each candidate in the order of the generator's candidates.
macro_rules! candidates {
    ($($function:ident, $feature_set:ident, $token:ident, $ty:ident, $n:literal, $order:ident, [$($link:ident),+];)*) => {
        pub(crate) fn time_all(rng: &mut ::sortnet_testkit::Rng) {
            // Without candidates the body below is empty.
            let _ = &rng;
            $(
                row!(
                    rng, $function, $feature_set, $token, $ty, $n, $order,
                    [$($link),+];
                );
            )*
        }
    };
}

/// `row!` declares the listings of one row of the list and times them with the
/// generator `rng`, or ignores the row.
#[allow(
    unused_macros,
    reason = "an empty candidate list, which every run of the generator but the timed one \
              writes, has no row for it"
)]
macro_rules! row {
    // `f16` and `bf16` name a type that the pinned Rust release holds behind a
    // nightly feature, and `sortnet_testkit::Element` has no case for either,
    // so this program cannot build a candidate of them. It prints no row for
    // them, as it prints none for a feature set the processor lacks, and the
    // generator keeps its static choice for those functions (design decision
    // D22). The two float types come only in the AVX-512 FP16 and AVX10.2
    // feature sets, which nothing else here can call either.
    (
        $rng:ident, $function:ident, $feature_set:ident, $token:ident, f16, $n:literal,
        $order:ident, [$($link:ident),+];
    ) => {};
    (
        $rng:ident, $function:ident, $feature_set:ident, $token:ident, bf16, $n:literal,
        $order:ident, [$($link:ident),+];
    ) => {};
    (
        $rng:ident, $function:ident, $feature_set:ident, $token:ident, $ty:ident, $n:literal,
        $order:ident, [$($link:ident),+];
    ) => {
        {
            unsafe extern "win64" {
                $(fn $link(values: *mut ::std::ffi::c_void);)+
            }

            if ::sortnet_mlir::$token::detect().is_some() {
                crate::time_row::<$ty, $n>(
                    $rng,
                    stringify!($function),
                    stringify!($feature_set),
                    ::sortnet_testkit::Order::$order,
                    &[$(
                        // SAFETY: the listing sorts the values at the
                        // pointer in place and touches nothing else.
                        // `Aligned` starts them at the 64-byte boundary
                        // that its aligned moves need (design decision D6),
                        // and the check above proves that the processor
                        // has the feature set.
                        |values: &mut ::sortnet_mlir::Aligned<[$ty; $n]>| unsafe {
                            $link(values.0.as_mut_ptr().cast())
                        }
                    ),+],
                );
            }
        }
    };
}

include!("../../../../generated/select/candidates.rs");
