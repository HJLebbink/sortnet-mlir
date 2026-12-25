//! The candidate listings and the list of the listings, which `cargo xtask search`
//! writes into `generated/select/` (design decision D22). `cargo xtask gen`
//! writes both files empty, because a run of `gen` times nothing, so the two
//! hold candidates only while a search times. Each candidate is an external
//! function of the listing, so the module holds the crate's only unsafe code
//! (`docs/design-rules.md` rule 10).
//!
//! The listings are the listings that `llc` of the machine that ran the generator wrote, for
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
/// generator, in the order the generator gave the names. The three names of one listing are
/// the same code asked to stand at three addresses, which is what the timing of design decision D22
/// compares.
macro_rules! candidates {
    (
        $($function:ident, $feature_set:ident, $form:ident, $token:ident, $ty:ident,
          $carried:ident, $n:literal, $order:ident, $front:literal,
          [$($link:ident),+];)*
    ) => {
        pub(crate) fn time_all(rng: &mut ::sortnet_testkit::Rng) {
            // Without candidates the body below is empty.
            let _ = &rng;
            $(
                row!(
                    rng, $function, $feature_set, $form, $token, $ty, $carried, $n, $order,
                    $front, [$($link),+];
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

/// `row!` times the listings of one line of the candidate list. An arm per form names the
/// parameters of a listing of the form and the arguments of a call: `aligned` takes the array,
/// `ptr` the count of values behind the array, `multi` the count of arrays and the stride, and
/// `parts` the two parts of the array. A key-value listing takes the same for both arrays. The
/// two last arms declare the listings and call the timing loop.
#[allow(
    unused_macros,
    reason = "an empty candidate list, which every run of the generator but the timed one \
              writes, has no row for it"
)]
macro_rules! row {
    // The 16-bit floats have no timed row: no drop-in sort takes the two types.
    ($rng:ident, $function:ident, $set:ident, $form:ident, $token:ident, f16, $($rest:tt)*) => {};
    ($rng:ident, $function:ident, $set:ident, $form:ident, $token:ident, bf16, $($rest:tt)*) => {};
    (
        $rng:ident, $function:ident, $set:ident, aligned, $token:ident, $ty:ident, none,
        $n:literal, $order:ident, $front:literal, $links:tt;
    ) => {
        row!(@values $rng, $function, $set, "aligned", $token, $ty, $n, 1, $order, $links,
             (values: *mut ::std::ffi::c_void),
             |values| (values.cast()));
    };
    (
        $rng:ident, $function:ident, $set:ident, ptr, $token:ident, $ty:ident, none,
        $n:literal, $order:ident, $front:literal, $links:tt;
    ) => {
        row!(@values $rng, $function, $set, "ptr", $token, $ty, $n, 1, $order, $links,
             (values: *mut ::std::ffi::c_void, length: usize),
             |values| (values.cast(), $n));
    };
    (
        $rng:ident, $function:ident, $set:ident, multi, $token:ident, $ty:ident, none,
        $n:literal, $order:ident, $front:literal, $links:tt;
    ) => {
        row!(@values $rng, $function, $set, "multi", $token, $ty, $n, { crate::timed::MULTI_COUNT },
             $order, $links,
             (values: *mut ::std::ffi::c_void, count: usize, stride: usize),
             |values| (values.cast(), crate::timed::MULTI_COUNT, $n));
    };
    (
        $rng:ident, $function:ident, $set:ident, parts, $token:ident, $ty:ident, none,
        $n:literal, $order:ident, $front:literal, $links:tt;
    ) => {
        row!(@values $rng, $function, $set, "parts", $token, $ty, $n, 1, $order, $links,
             (front: *mut ::std::ffi::c_void, last: *mut ::std::ffi::c_void),
             |values| (values.cast(), values.add($front).cast()));
    };
    (
        $rng:ident, $function:ident, $set:ident, aligned, $token:ident, $ty:ident,
        $carried:ident, $n:literal, $order:ident, $front:literal, $links:tt;
    ) => {
        row!(@pairs $rng, $function, $set, "aligned", $token, $ty, $carried, $n, 1, $order, $links,
             (keys: *mut ::std::ffi::c_void, values: *mut ::std::ffi::c_void),
             |keys, values| (keys.cast(), values.cast()));
    };
    (
        $rng:ident, $function:ident, $set:ident, ptr, $token:ident, $ty:ident,
        $carried:ident, $n:literal, $order:ident, $front:literal, $links:tt;
    ) => {
        row!(@pairs $rng, $function, $set, "ptr", $token, $ty, $carried, $n, 1, $order, $links,
             (keys: *mut ::std::ffi::c_void, values: *mut ::std::ffi::c_void, length: usize),
             |keys, values| (keys.cast(), values.cast(), $n));
    };
    (
        $rng:ident, $function:ident, $set:ident, multi, $token:ident, $ty:ident,
        $carried:ident, $n:literal, $order:ident, $front:literal, $links:tt;
    ) => {
        row!(@pairs $rng, $function, $set, "multi", $token, $ty, $carried, $n,
             { crate::timed::MULTI_COUNT }, $order, $links,
             (
                 keys: *mut ::std::ffi::c_void,
                 values: *mut ::std::ffi::c_void,
                 count: usize,
                 stride: usize,
                 carried_stride: usize,
             ),
             |keys, values| (keys.cast(), values.cast(), crate::timed::MULTI_COUNT, $n, $n));
    };
    (
        $rng:ident, $function:ident, $set:ident, parts, $token:ident, $ty:ident,
        $carried:ident, $n:literal, $order:ident, $front:literal, $links:tt;
    ) => {
        row!(@pairs $rng, $function, $set, "parts", $token, $ty, $carried, $n, 1, $order, $links,
             (
                 keys_front: *mut ::std::ffi::c_void,
                 keys_last: *mut ::std::ffi::c_void,
                 values_front: *mut ::std::ffi::c_void,
                 values_last: *mut ::std::ffi::c_void,
             ),
             |keys, values| (
                 keys.cast(),
                 keys.add($front).cast(),
                 values.cast(),
                 values.add($front).cast(),
             ));
    };
    (
        @values $rng:ident, $function:ident, $set:ident, $form:literal, $token:ident, $ty:ident,
        $n:literal, $count:tt, $order:ident, [$($link:ident),+], $parameters:tt,
        |$values:ident| $arguments:tt
    ) => {{
        listings! { $(fn $link $parameters;)+ }

        if ::sortnet_mlir::$token::detect().is_some() {
            crate::timed::time_values::<$ty, $n, $count>(
                $rng,
                concat!(stringify!($function), ",", stringify!($set), ",", $form),
                ::sortnet_testkit::Order::$order,
                &[$(
                    // SAFETY: `detect` found the feature set of the listing, and the arrays hold
                    // the values that the listing of the form reads and writes.
                    |arrays: &mut ::sortnet_mlir::Aligned<[[$ty; $n]; $count]>| unsafe {
                        let $values: *mut $ty = arrays.0.as_mut_ptr().cast();
                        $link $arguments
                    }
                ),+],
            );
        }
    }};
    (
        @pairs $rng:ident, $function:ident, $set:ident, $form:literal, $token:ident, $ty:ident,
        $carried:ident, $n:literal, $count:tt, $order:ident, [$($link:ident),+], $parameters:tt,
        |$keys:ident, $values:ident| $arguments:tt
    ) => {{
        listings! { $(fn $link $parameters;)+ }

        if ::sortnet_mlir::$token::detect().is_some() {
            crate::timed::time_pairs::<$ty, $carried, $n, $count>(
                $rng,
                concat!(stringify!($function), ",", stringify!($set), ",", $form),
                ::sortnet_testkit::Order::$order,
                &[$(
                    // SAFETY: `detect` found the feature set of the listing, and the arrays hold
                    // the pairs that the listing of the form reads and writes.
                    |pairs: &mut crate::timed::Pairs<$ty, $carried, $n, $count>| unsafe {
                        let $keys: *mut $ty = pairs.keys.0.as_mut_ptr().cast();
                        let $values: *mut $carried = pairs.values.0.as_mut_ptr().cast();
                        $link $arguments
                    }
                ),+],
            );
        }
    }};
}

include!("../../../../generated/select/candidates.rs");
