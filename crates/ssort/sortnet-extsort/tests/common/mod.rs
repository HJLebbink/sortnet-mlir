//! The parts two runs of the merge tests share: the equality `unique` drops a line on,
//! and the joining of lines into one text ended by its terminator.

/// `same` says whether two lines are the same bytes, which is the equality `unique` drops
/// a line on when the order is the byte order.
pub fn same(left: &[u8], right: &[u8]) -> bool {
    left == right
}

/// `joined` returns `lines` as one text, with `terminator` behind every line.
pub fn joined<T: AsRef<[u8]>>(lines: &[T], terminator: u8) -> Vec<u8> {
    let mut text = Vec::new();
    for line in lines {
        text.extend_from_slice(line.as_ref());
        text.push(terminator);
    }
    text
}
