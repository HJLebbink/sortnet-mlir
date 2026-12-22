//! The candidate listings and the list of them, which `cargo xtask search`
//! writes into `generated/select/` (design decision D22). `cargo xtask gen`
//! writes both files empty, because a run of `gen` times nothing, so the two
//! hold candidates only while a search times. Each candidate is an external
//! function of its listing, so this module holds the crate's only unsafe code
//! (`docs/design-rules.md` rule 10).
//!
//! The listings are those that `llc` of the machine that ran the generator wrote, for
//! the object format of that machine. [`listings!`] declares the listings in the
//! calling convention of the processor family: the System V convention on x86-64 on
//! every operating system (design decision D6), and the C convention of the processor
//! on Arm.

std::arch::global_asm!(
    include_str!("../../../../generated/select/candidates.s"),
    options(raw)
);

/// `candidates!` writes `time_all`, which times the candidates of each function at their
/// feature set and in their form when the processor has that feature set, and hands every
/// row of the list to [`row!`]. A row names the function, the CPU feature set, the form,
/// the capability token of the feature set, the element type, the type of a carried value
/// or `none`, the length, the order, the two parts of the form that splits an array, and the
/// link name of each timed listing of the function at each of the three asks of the
/// generator, in the order it gave them. The three names of one listing are the same code
/// asked to stand at three addresses, which is what the timing of design decision D22
/// compares.
macro_rules! candidates {
    (
        $($function:ident, $feature_set:ident, $form:ident, $token:ident, $ty:ident,
          $carried:ident, $n:literal, $order:ident, $front:literal, $last:literal,
          [$($link:ident),+];)*
    ) => {
        pub(crate) fn time_all(rng: &mut ::sortnet_testkit::Rng) {
            // Without candidates the body below is empty.
            let _ = &rng;
            $(
                row!(
                    rng, $function, $feature_set, $form, $token, $ty, $carried, $n, $order,
                    $front, $last, [$($link),+];
                );
            )*
        }
    };
}

/// `listings!` declares the functions of the listings in the calling convention of the
/// listings. Windows on x86-64 gives `extern "C"` the Microsoft convention, so the x86
/// declarations name `sysv64`, the convention the listings follow (design decision D6).
#[allow(
    unused_macros,
    reason = "an empty candidate list, which every run of the generator but the timed one \
              writes, declares no listing"
)]
macro_rules! listings {
    ($($declaration:tt)*) => {
        #[cfg(target_arch = "x86_64")]
        unsafe extern "sysv64" {
            $($declaration)*
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe extern "C" {
            $($declaration)*
        }
    };
}

/// `row!` declares the listings of one row of the list and times them with the
/// generator `rng`, or ignores the row. The arms of the value sort of design decision D6
/// name `none` where the arms of the key-value family of design decision D18 name the type
/// of a carried value, and the arms that name `none` stand first, because the arm of a
/// value sort reads the word `none` and the arm of a pair reads any type name.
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
        $rng:ident, $function:ident, $feature_set:ident, $form:ident, $token:ident, f16,
        none, $n:literal, $order:ident, $front:literal, $last:literal, [$($link:ident),+];
    ) => {};
    (
        $rng:ident, $function:ident, $feature_set:ident, $form:ident, $token:ident, bf16,
        none, $n:literal, $order:ident, $front:literal, $last:literal, [$($link:ident),+];
    ) => {};
    // The aligned form: the array of the caller, which the listing sorts in place.
    (
        $rng:ident, $function:ident, $feature_set:ident, aligned, $token:ident, $ty:ident,
        none, $n:literal, $order:ident, $front:literal, $last:literal, [$($link:ident),+];
    ) => {
        {
            listings! {
                $(fn $link(values: *mut ::std::ffi::c_void);)+
            }

            if ::sortnet_mlir::$token::detect().is_some() {
                crate::time_array::<$ty, $n>(
                    $rng,
                    stringify!($function),
                    stringify!($feature_set),
                    "aligned",
                    ::sortnet_testkit::Order::$order,
                    &[$(
                        // SAFETY: the listing sorts the values at the pointer in
                        // place and touches nothing else. `Aligned` starts them at
                        // the 64-byte boundary that its aligned moves need (design
                        // decision D6), and the check above proves that the
                        // processor has the feature set.
                        |values: &mut ::sortnet_mlir::Aligned<[$ty; $n]>| unsafe {
                            $link(values.0.as_mut_ptr().cast())
                        }
                    ),+],
                );
            }
        }
    };
    // The pointer form, the drop-in sort of design decision D21: the array and its
    // length, which the whole array of a row always fills.
    (
        $rng:ident, $function:ident, $feature_set:ident, ptr, $token:ident, $ty:ident,
        none, $n:literal, $order:ident, $front:literal, $last:literal, [$($link:ident),+];
    ) => {
        {
            listings! {
                $(fn $link(values: *mut ::std::ffi::c_void, length: usize);)+
            }

            if ::sortnet_mlir::$token::detect().is_some() {
                crate::time_array::<$ty, $n>(
                    $rng,
                    stringify!($function),
                    stringify!($feature_set),
                    "ptr",
                    ::sortnet_testkit::Order::$order,
                    &[$(
                        // SAFETY: as for the aligned form, and the length is the
                        // length of the array, which is the length the listing
                        // sorts.
                        |values: &mut ::sortnet_mlir::Aligned<[$ty; $n]>| unsafe {
                            $link(values.0.as_mut_ptr().cast(), $n)
                        }
                    ),+],
                );
            }
        }
    };
    // The multi form of design decision D17: `crate::MULTI_COUNT` arrays of the length, back to
    // back at one pointer, each sorted on its own.
    (
        $rng:ident, $function:ident, $feature_set:ident, multi, $token:ident, $ty:ident,
        none, $n:literal, $order:ident, $front:literal, $last:literal, [$($link:ident),+];
    ) => {
        {
            listings! {
                $(
                    fn $link(
                        values: *mut ::std::ffi::c_void,
                        count: usize,
                        stride: usize,
                    );
                )+
            }

            if ::sortnet_mlir::$token::detect().is_some() {
                crate::time_multi::<$ty, $n, { crate::MULTI_COUNT }>(
                    $rng,
                    stringify!($function),
                    stringify!($feature_set),
                    ::sortnet_testkit::Order::$order,
                    &[$(
                        // SAFETY: the listing sorts `crate::MULTI_COUNT` arrays of the
                        // length, which is what the buffer holds, one after the
                        // other at a stride of the length, and `Aligned` starts the
                        // first of them at the boundary its moves need.
                        |values: &mut ::sortnet_mlir::Aligned<[[$ty; $n]; crate::MULTI_COUNT]>| unsafe {
                            $link(values.0.as_mut_ptr().cast(), crate::MULTI_COUNT, $n)
                        }
                    ),+],
                );
            }
        }
    };
    // The parts form of design decision D21: the array is split into its front and its
    // last part, which the listing takes as two pointers.
    (
        $rng:ident, $function:ident, $feature_set:ident, parts, $token:ident, $ty:ident,
        none, $n:literal, $order:ident, $front:literal, $last:literal, [$($link:ident),+];
    ) => {
        {
            listings! {
                $(
                    fn $link(
                        values_front: *mut ::std::ffi::c_void,
                        values_last: *mut ::std::ffi::c_void,
                    );
                )+
            }

            if ::sortnet_mlir::$token::detect().is_some() {
                crate::time_array::<$ty, $n>(
                    $rng,
                    stringify!($function),
                    stringify!($feature_set),
                    "parts",
                    ::sortnet_testkit::Order::$order,
                    &[$(
                        // SAFETY: the two pointers name the first `front` values of
                        // the array and the `last` values behind them, which together
                        // are the array, and both parts stand at the alignment the
                        // form promises: the split of a length the generator drew
                        // from a multiple of the register.
                        |values: &mut ::sortnet_mlir::Aligned<[$ty; $n]>| unsafe {
                            let front = values.0.as_mut_ptr();
                            $link(front.cast(), front.add($front).cast())
                        }
                    ),+],
                );
            }
        }
    };
    // The aligned form of the key-value family of design decision D18: the row names the
    // type of a carried value beside the type of a key, and the listing takes the two
    // arrays of the caller, the keys and the values that stand beside them.
    (
        $rng:ident, $function:ident, $feature_set:ident, aligned, $token:ident, $ty:ident,
        $carried:ident, $n:literal, $order:ident, $front:literal, $last:literal,
        [$($link:ident),+];
    ) => {
        {
            listings! {
                $(
                    fn $link(
                        keys: *mut ::std::ffi::c_void,
                        values: *mut ::std::ffi::c_void,
                    );
                )+
            }

            if ::sortnet_mlir::$token::detect().is_some() {
                crate::time_pairs::<$ty, $carried, $n, 1>(
                    $rng,
                    stringify!($function),
                    stringify!($feature_set),
                    "aligned",
                    ::sortnet_testkit::Order::$order,
                    &[$(
                        // SAFETY: the listing sorts the keys at the first pointer and
                        // moves the values at the second, touching nothing beside the
                        // two arrays. `Aligned` starts each array at the 64-byte boundary
                        // that its moves need (design decision D6), and the check above
                        // proves that the processor has the feature set.
                        |pairs: &mut crate::Pairs<$ty, $carried, $n, 1>| unsafe {
                            $link(
                                pairs.keys.0[0].as_mut_ptr().cast(),
                                pairs.values.0[0].as_mut_ptr().cast(),
                            )
                        }
                    ),+],
                );
            }
        }
    };
    // The pointer form of the key-value family, the drop-in sort of design decision D21:
    // the two arrays of one pair and their count of pairs, which the whole array of a row
    // always fills.
    (
        $rng:ident, $function:ident, $feature_set:ident, ptr, $token:ident, $ty:ident,
        $carried:ident, $n:literal, $order:ident, $front:literal, $last:literal,
        [$($link:ident),+];
    ) => {
        {
            listings! {
                $(
                    fn $link(
                        keys: *mut ::std::ffi::c_void,
                        values: *mut ::std::ffi::c_void,
                        length: usize,
                    );
                )+
            }

            if ::sortnet_mlir::$token::detect().is_some() {
                crate::time_pairs::<$ty, $carried, $n, 1>(
                    $rng,
                    stringify!($function),
                    stringify!($feature_set),
                    "ptr",
                    ::sortnet_testkit::Order::$order,
                    &[$(
                        // SAFETY: as for the aligned form of the family, and the length
                        // is the count of pairs of the two arrays, which is the count the
                        // listing sorts.
                        |pairs: &mut crate::Pairs<$ty, $carried, $n, 1>| unsafe {
                            $link(
                                pairs.keys.0[0].as_mut_ptr().cast(),
                                pairs.values.0[0].as_mut_ptr().cast(),
                                $n,
                            )
                        }
                    ),+],
                );
            }
        }
    };
    // The multi form of the key-value family of design decisions D17 and D18:
    // `crate::MULTI_COUNT` arrays of the length of each kind, each array of keys sorted
    // with the array of values beside it and not with the pairs of another array. The two
    // strides are separate arguments, because a key and its value need not be of one
    // width, and each array of either kind stands `n` values past the last.
    (
        $rng:ident, $function:ident, $feature_set:ident, multi, $token:ident, $ty:ident,
        $carried:ident, $n:literal, $order:ident, $front:literal, $last:literal,
        [$($link:ident),+];
    ) => {
        {
            listings! {
                $(
                    fn $link(
                        keys: *mut ::std::ffi::c_void,
                        values: *mut ::std::ffi::c_void,
                        count: usize,
                        stride: usize,
                        carried_stride: usize,
                    );
                )+
            }

            if ::sortnet_mlir::$token::detect().is_some() {
                crate::time_pairs::<$ty, $carried, $n, { crate::MULTI_COUNT }>(
                    $rng,
                    stringify!($function),
                    stringify!($feature_set),
                    "multi",
                    ::sortnet_testkit::Order::$order,
                    &[$(
                        // SAFETY: the listing sorts `crate::MULTI_COUNT` arrays of the
                        // length at each of the two pointers, which is what the two
                        // buffers hold, one array of each kind after the other at a
                        // stride of the length, and `Aligned` starts the first array of
                        // either kind at the boundary its moves need.
                        |pairs: &mut crate::Pairs<
                            $ty,
                            $carried,
                            $n,
                            { crate::MULTI_COUNT },
                        >| unsafe {
                            $link(
                                pairs.keys.0.as_mut_ptr().cast(),
                                pairs.values.0.as_mut_ptr().cast(),
                                crate::MULTI_COUNT,
                                $n,
                                $n,
                            )
                        }
                    ),+],
                );
            }
        }
    };
    // The parts form of the key-value family of design decision D21: the array of keys and
    // the array of values are each split into their front and their last part, which the
    // listing takes as four pointers.
    (
        $rng:ident, $function:ident, $feature_set:ident, parts, $token:ident, $ty:ident,
        $carried:ident, $n:literal, $order:ident, $front:literal, $last:literal,
        [$($link:ident),+];
    ) => {
        {
            listings! {
                $(
                    fn $link(
                        keys_front: *mut ::std::ffi::c_void,
                        keys_last: *mut ::std::ffi::c_void,
                        values_front: *mut ::std::ffi::c_void,
                        values_last: *mut ::std::ffi::c_void,
                    );
                )+
            }

            if ::sortnet_mlir::$token::detect().is_some() {
                crate::time_pairs::<$ty, $carried, $n, 1>(
                    $rng,
                    stringify!($function),
                    stringify!($feature_set),
                    "parts",
                    ::sortnet_testkit::Order::$order,
                    &[$(
                        // SAFETY: the two pointers of a kind name the first `front`
                        // values of that array and the `last` values behind them, which
                        // together are the array, and both parts of both kinds stand at
                        // the alignment the form promises: the split of a length the
                        // generator drew from a multiple of the register.
                        |pairs: &mut crate::Pairs<$ty, $carried, $n, 1>| unsafe {
                            let keys = pairs.keys.0[0].as_mut_ptr();
                            let values = pairs.values.0[0].as_mut_ptr();
                            $link(
                                keys.cast(),
                                keys.add($front).cast(),
                                values.cast(),
                                values.add($front).cast(),
                            )
                        }
                    ),+],
                );
            }
        }
    };
}

include!("../../../../generated/select/candidates.rs");
