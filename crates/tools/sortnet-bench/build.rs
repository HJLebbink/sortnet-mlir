//! Compiles Intel's x86-simd-sort, through `cpp/xss.cpp`, for the AVX-512 feature set of the
//! benchmark (design decision D9), and Google Highway's VQSort, through `cpp/vqsort.cpp`, for
//! the two Arm feature sets of design decision D23.

use std::path::PathBuf;

include!("../../../xtask/src/build_script/asm_cfg.rs");

/// `HIGHWAY_CHECKOUT` is the folder that holds the Google Highway checkout the vqsort rows are
/// built against: `third_party/highway`, the fixed place of an optional checkout of another
/// project (rule 13 of `docs/design-rules.md`), read from the folder of the crate. Git does not
/// track the checkout, and without the checkout `cpp/vqsort.cpp` is not compiled and the build
/// succeeds without the vqsort rows (`bench/README.md`).
const HIGHWAY_CHECKOUT: &str = "../../../third_party/highway";

/// `HIGHWAY_SOURCES` holds the sources of Google Highway that a call of `VQSort` needs beside
/// the wrapper: the run-time dispatch, the report of the dispatch, and the sort of one element
/// type in one order per file. The library has no sort of an 8-bit key.
const HIGHWAY_SOURCES: [&str; 15] = [
    "hwy/abort.cc",
    "hwy/aligned_allocator.cc",
    "hwy/per_target.cc",
    "hwy/print.cc",
    "hwy/targets.cc",
    "hwy/timer.cc",
    "hwy/contrib/sort/vqsort.cc",
    "hwy/contrib/sort/vqsort_i16a.cc",
    "hwy/contrib/sort/vqsort_u16a.cc",
    "hwy/contrib/sort/vqsort_i32a.cc",
    "hwy/contrib/sort/vqsort_u32a.cc",
    "hwy/contrib/sort/vqsort_i64a.cc",
    "hwy/contrib/sort/vqsort_u64a.cc",
    "hwy/contrib/sort/vqsort_f32a.cc",
    "hwy/contrib/sort/vqsort_f64a.cc",
];

fn main() {
    declare_asm_cfgs();
    println!("cargo:rerun-if-changed=cpp/xss.cpp");
    println!("cargo:rerun-if-changed=../../../third_party/x86-simd-sort/src");
    println!("cargo:rerun-if-changed=cpp/vqsort.cpp");
    // Cargo reruns a script, and rebuilds the crate of the script, on every build while a path
    // the script watches is missing, and a tree without the Highway checkout lacks that folder. The
    // folder that holds the checkout always exists, and the folder changes when a checkout appears.
    println!("cargo:rerun-if-changed=../../../third_party");
    println!("cargo::rustc-check-cfg=cfg(highway_vqsort)");
    xss();
    vqsort();
}

fn xss() {
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64") {
        return;
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("cpp/xss.cpp")
        .include("../../../third_party/x86-simd-sort/src");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        // C4067 and C4556 come from code paths the benchmark does not use: an `and` in an
        // `#if` line that only selects an unroll hint, and the half-float conversion.
        build.flags(["/std:c++17", "/EHsc", "/arch:AVX512", "/wd4067", "/wd4556"]);
        // MSVC has no flag that sets __AVX512VBMI2__ (cpp/xss.cpp).
        build.define("__AVX512VBMI2__", None);
    } else {
        // The 16-bit sorts of x86-simd-sort convert half floats with F16C, which every
        // CPU with AVX-512 has.
        build.flags([
            "-std=c++17",
            "-mf16c",
            "-mavx512f",
            "-mavx512cd",
            "-mavx512bw",
            "-mavx512dq",
            "-mavx512vl",
            "-mavx512vbmi2",
        ]);
    }
    build.compile("xss");
}

/// `vqsort` compiles `cpp/vqsort.cpp` and the sources of Google Highway behind the wrapper, and
/// tells the crate that the `vqsort` rows exist. The library keeps a copy of every sort for each
/// instruction set and chooses one at run time, so the build names no instruction set.
fn vqsort() {
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("aarch64")
        || std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
    {
        return;
    }
    let checkout = PathBuf::from(HIGHWAY_CHECKOUT);
    // The library keeps everything under `hwy`, so that folder answers whether a checkout
    // stands here.
    if !checkout.join("hwy").is_dir() {
        return;
    }
    let mut build = cc::Build::new();
    build.cpp(true).flags(["-std=c++17"]).include(&checkout);
    build.file("cpp/vqsort.cpp");
    for source in HIGHWAY_SOURCES {
        build.file(checkout.join(source));
    }
    build.compile("vqsort");
    // The library is C++, and the program that calls the library is Rust.
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rustc-cfg=highway_vqsort");
}
