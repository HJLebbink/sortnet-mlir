//! The key a listing of the key-value family or of the top-k family compares.
//!
//! The pass compares keys with an integer compare, so the vector a network sorts holds
//! integers whatever the type of the caller's array: an integer key is already one, and
//! a float key becomes one through the map of design decision D3 that the stage-1 text of
//! a listing writes around `sortnet.apply`. A check that runs a listing's own network
//! over a carried vector therefore needs the keys in the form that the listing sees.
//! [`KeyDomain`] is what hands the keys over. The two macros below write the answer for the
//! key types of the two families, which are the types named by the generated lists of the
//! families.
//! [`PaddingKey`] names the key a masked read puts into every lane behind the count.

use crate::{Element, Order};

/// `KeyDomain` is a key type of a family, and the integer type in which the listing of the family
/// compares the key. The checks run the network of the listing on the keys in the form of the
/// listing.
pub trait KeyDomain: Element {
    /// The type of one value of the vector the network sorts.
    type Key: Ord + Copy;
    /// `key` returns the key `self` is compared by. An integer key is the integer value. For a
    /// float, `key` uses the bits of the float. The bits below the sign are flipped when the
    /// sign is set, which is the map of design decision D3 that the stage-1 text writes.
    fn key(self) -> Self::Key;
}

/// `PaddingKey` is a key type of a masked listing, and the key that the masked read puts into
/// every lane behind the count. Such a lane has to end up behind every pair of the
/// caller, so the read names the key that sorts last (design decision D21). A pair of the
/// caller at that key holds every bit of such a lane, so the listing cannot tell the two
/// apart.
pub trait PaddingKey: Element {
    /// `behind` returns the key of a lane behind the count of a sort in `order`: the
    /// greatest key ascending, the least descending. For a float that is the
    /// not-a-number with every payload bit set, with the sign of the side the order ends
    /// at (design decision D3).
    fn behind(order: Order) -> Self;
}

/// `integer_key!` gives each type listed the key of the values of the type, which a listing
/// compares with an integer compare of that width.
macro_rules! integer_key {
    ($($ty:ty),* $(,)?) => {$(
        impl KeyDomain for $ty {
            type Key = $ty;
            fn key(self) -> Self::Key {
                self
            }
        }
        impl PaddingKey for $ty {
            fn behind(order: Order) -> Self {
                match order {
                    Order::Ascending => Self::MAX,
                    Order::Descending => Self::MIN,
                }
            }
        }
    )*};
}

/// `float_key!` gives each float the key of design decision D3 applied to the bits of the
/// float: the sign of the bits, the bits below the sign to flip when the sign is set, and the
/// result read as a signed integer. `xtask/src/catalog/stage1.rs` writes the three operations
/// into the stage-1 text, and the order of the result is the order of `total_cmp`. Each line
/// names the float, the unsigned type of the bits, and the signed type of the key.
macro_rules! float_key {
    ($($ty:ty => $bits:ty => $key:ty),* $(,)?) => {$(
        impl KeyDomain for $ty {
            type Key = $key;
            fn key(self) -> Self::Key {
                let bits = <$ty>::to_bits(self);
                let sign = (bits as $key) >> (<$key>::BITS - 1);
                let flip = ((sign as $bits) >> 1) as $key;
                (bits as $key) ^ flip
            }
        }
        impl PaddingKey for $ty {
            fn behind(order: Order) -> Self {
                Self::from_bits(match order {
                    Order::Ascending => <$bits>::MAX >> 1,
                    Order::Descending => <$bits>::MAX,
                })
            }
        }
    )*};
}

/// A number compares as the number stands, so a number is the key.
impl KeyDomain for sortnet_mlir_core::N64 {
    type Key = Self;
    fn key(self) -> Self::Key {
        self
    }
}

integer_key!(u8, i8, u16, i16, u32, i32, u64, i64, usize, isize);
float_key!(f32 => u32 => i32, f64 => u64 => i64);
