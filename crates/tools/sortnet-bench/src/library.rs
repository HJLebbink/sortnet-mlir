//! The vector library of the architecture, which the rows of a plain sort stand beside:
//! Intel's x86-simd-sort on x86-64, and the `VQSort` of Google Highway on AArch64 Linux. A
//! build without such a library finds no token, so the run has no row of the library.

#[cfg(all(sortnet_asm_arm, highway_vqsort))]
pub use crate::vqsort::{Vqsort as Token, VqsortElement as Sorts};
#[cfg(sortnet_asm_x86)]
pub use crate::xss::{Xss as Token, XssElement as Sorts};
#[cfg(not(any(sortnet_asm_x86, all(sortnet_asm_arm, highway_vqsort))))]
pub use absent::{Sorts, Token};

/// The `implementation` column of a row of the library.
pub const WORD: &str = if cfg!(sortnet_asm_x86) {
    "x86-simd-sort"
} else {
    "highway-vqsort"
};

/// The stand-in of a build that holds no library.
#[cfg(not(any(sortnet_asm_x86, all(sortnet_asm_arm, highway_vqsort))))]
mod absent {
    /// The token of the library, which no processor has.
    #[derive(Clone, Copy)]
    pub struct Token;

    impl Token {
        /// `detect` finds no library.
        pub fn detect() -> Option<Token> {
            None
        }
    }

    /// The sorts of the library, which `supported` offers for no type.
    pub trait Sorts: Sized {
        /// The greatest length that the library sorts with sorting networks alone.
        const NETWORK_LIMIT: usize = 0;
        /// `supported` tells whether `sort` may be called.
        fn supported(_: Token) -> bool {
            false
        }
        /// `sort` stops the run.
        fn sort(_: Token, _: &mut [Self]) {
            unreachable!("the build holds no library");
        }
    }
    impl<T> Sorts for T {}
}
