//! The words of a run about a name. A name that holds a blank or a character a shell
//! would read goes between quotes, and a name that holds a control character or is no
//! text is written with escape codes.
//!
//! `os_display` holds these rules. It is the crate the `sort` of uutils writes its
//! messages with, through `uucore::display`, so the two programs put the same quotes
//! around the same name. The `unix` feature of the crate gives the shell style of the
//! reference, which a name of bytes of this crate is written in too.

use std::ffi::OsStr;

use os_display::{Quotable, Quoted};

/// `quoted` returns the bytes of a name as the words of a run write it, always between
/// quotes, as uutils quotes the name it could not read.
pub fn quoted(name: &[u8]) -> String {
    Quoted::unix_raw(name).to_string()
}

/// `shown` returns `name` as the words of a run write it: between quotes only where a
/// blank or a special character asks for them.
pub fn shown(name: &OsStr) -> String {
    name.maybe_quote().to_string()
}

/// `named` returns `name` as the words of a run write it where uutils always quotes, as
/// it does before the words that name an operand or the folder of a run.
pub fn named(name: &OsStr) -> String {
    name.quote().to_string()
}
