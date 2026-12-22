//! The key a listing of the key-value family or of the top-k family compares.
//!
//! The pass compares keys with an integer compare, so the vector a network sorts holds
//! integers whatever the type of the caller's array: an integer key is already one, and
//! a float key becomes one through the map of design decision D3 that the stage-1 text of
//! a listing writes around `sortnet.apply`. A check that runs a listing's own network
//! over a carried vector therefore needs the keys as that listing sees them, and
//! [`KeyDomain`] is what hands them over. The two macros below write the answer for the
//! key types of the two families, which are the types their generated lists name.
//! [`PaddingKey`] names the key a masked read puts into every lane behind the count.

use crate::{Element, Order};

/// `KeyDomain` is a key type of a family, and the integer type its listing compares it
/// in. The checks run a listing's own network on the keys as that listing sees them.
pub trait KeyDomain: Element {
    /// The type of one value of the vector the network sorts.
    type Key: Ord + Copy;
    /// `key` returns the key `self` is compared by: itself for an integer, and for a
    /// float the bits with those below the sign flipped when the sign is set, which is
    /// the map of design decision D3 that the stage-1 text writes.
    fn key(self) -> Self::Key;
}

/// `integer_key!` gives each type listed the key of its own values, which a listing
/// compares with an integer compare of that width.
macro_rules! integer_key {
    ($($ty:ty),* $(,)?) => {$(
        impl KeyDomain for $ty {
            type Key = $ty;
            fn key(self) -> Self::Key {
                self
            }
        }
    )*};
}

/// `float_key!` gives each float the key of design decision D3 applied to its bits: the
/// sign of the bits, the bits below the sign to flip when the sign is set, and the
/// result read as a signed integer. `xtask/src/catalog/stage1.rs` writes the three
/// operations into the stage-1 text, and the order of the result is the order of
/// `total_cmp`. Each line names the float, the unsigned type of its bits, and the signed
/// type the key has.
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
    )*};
}

integer_key!(u8, i8, u16, i16, u32, i32, u64, i64);
float_key!(f32 => u32 => i32, f64 => u64 => i64);

/// `PaddingKey` is a key type of a masked listing, and the key its masked read puts into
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

/// `integer_padding!` gives each integer key type the key of a lane behind the count:
/// its greatest key ascending, its least one descending.
macro_rules! integer_padding {
    ($($ty:ty),* $(,)?) => {$(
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
integer_padding!(u8, u16, u32, u64, i8, i16, i32, i64);

impl PaddingKey for f32 {
    fn behind(order: Order) -> Self {
        match order {
            Order::Ascending => Self::from_bits(0x7FFF_FFFF),
            Order::Descending => Self::from_bits(0xFFFF_FFFF),
        }
    }
}

impl PaddingKey for f64 {
    fn behind(order: Order) -> Self {
        match order {
            Order::Ascending => Self::from_bits(0x7FFF_FFFF_FFFF_FFFF),
            Order::Descending => Self::from_bits(0xFFFF_FFFF_FFFF_FFFF),
        }
    }
}
