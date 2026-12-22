//! The comments that open the stage-1 file of a function: what the function
//! promises, and how the arrays of the function reach memory. Each family writes
//! the comments of the family.

use super::*;

impl Function {
    /// `packed_banner` returns the comments that open the stage-1 file of one
    /// stable key-value function, which say what the function promises, how the pack
    /// holds that promise, how the values reach the positions the pack carries, and
    /// how the two arrays reach memory.
    pub(super) fn packed_banner(&self, variant: &Variant, movement: Move) -> String {
        let n = self.length();
        let m = variant.network.inputs();
        let name = self.element().name();
        let carried = self.carried_type().name();
        let order = self.order.word();
        let phrase = variant.phrase();
        let mut text = format!(
            "Sorts {n} keys of type {name} in place, in {order} order, with {phrase}, and \
             moves the {n} values of type {carried} that the second array holds: a value \
             leaves beside the key that entered beside it, and two equal keys leave with \
             their values in the order they entered in."
        );
        text.push('\n');
        let move_words = match movement {
            Move::Gather => "one gather moves",
            Move::Tree => "a tree of permutes of two registers each moves",
        };
        text.push_str(&format!(
            "The word the network sorts holds the key of one pair in its high half and the \
             position of that pair in its low half, so the plain network of {m} inputs ranks \
             two equal keys by their positions. One mask takes those positions out of the \
             sorted words, and {move_words} the values of the second array to them."
        ));
        if m > n {
            text.push('\n');
            text.push_str(&format!(
                "The network sorts {m} words. The {} words after the array hold the key that \
                 sorts last, each in a position the sort ranks behind every position of the \
                 array, so the padding pairs end up behind the pairs of the array and only the \
                 first {n} of each array are stored.",
                m - n,
            ));
        }
        text.push('\n');
        text.push_str("Both arrays start at a 64-byte boundary (design decisions D18 and D6).");
        comment(&text)
    }

    /// `banner` returns the comments that open the stage-1 file of one form. Each
    /// family writes a banner of the family, because the families promise different
    /// things about the memory a listing touches, so a family that answers nothing here
    /// fails the build rather than speak with the words of the sort.
    pub(super) fn banner(&self, variant: &Variant, form: Form) -> String {
        match self.kind {
            // The single network a `cargo xtask lower` run applies can be a selection
            // network, which keeps positions of the array the network reads.
            ListingKind::Sort { .. } | ListingKind::Experiment { .. }
                if variant.selection.is_some() =>
            {
                self.in_array_banner(variant, form)
            }
            ListingKind::Sort { .. } | ListingKind::Experiment { .. } => {
                self.sort_banner(variant, form)
            }
            ListingKind::TopK { .. } => self.topk_banner(variant, form),
            ListingKind::KeyValue { carried, .. } => self.key_value_banner(variant, form, carried),
            ListingKind::TopKKeyValue { carried, .. } => self.topk_kv_banner(variant, carried),
            ListingKind::Merge { part, .. } => self.merge_banner(variant, part),
            ListingKind::GpuSort { .. } => self.gpu_banner(variant),
            // The family sorts no vector of keys: [`Function::packed_stages`] writes
            // the stage 1 of the family, and [`Function::packed_banner`] opens the file.
            ListingKind::StableKeyValue { .. } => {
                unreachable!("the stable key-value family writes its own stage 1")
            }
        }
    }

    /// `merge_banner` returns the comments that open the stage-1 file of a merge
    /// function whose two input arrays hold `half` values each.
    fn merge_banner(&self, variant: &Variant, half: u16) -> String {
        // The contract of the family is the merge contract: the two input arrays are
        // sorted on arrival and stay untouched, and the answer holds the
        // values of both arrays and nothing else.
        let n = self.length();
        let name = self.element().name();
        let order = self.order.word();
        let phrase = variant.phrase();
        let all_arrays = boundary_words("All three arrays start", "design decision D6");
        comment(&format!(
            "Merges the two sorted arrays of {half} values of type {name} each that the \
             function reads into the {n} values of the array its caller hands for them, in \
             {order} order.\n\
             The network is {phrase}, which merges two sorted parts; it does not sort the \
             {n} values it is handed.\n\
             Both arrays it reads keep every value their caller left there, and the answer \
             array holds exactly the {n} merged values: a value stands in the answer as \
             often as it stands in the two inputs. The move is not stable, so two equal \
             values may leave in either order.\n\
             {all_arrays}: the two it reads and the answer it writes."
        ))
    }

    /// `topk_kv_banner` returns the comments that open the stage-1 file of a top-k
    /// function that carries a value of type `carried` beside every key.
    fn topk_kv_banner(&self, variant: &Variant, carried: Element) -> String {
        let selection = variant
            .selection
            .as_ref()
            .expect("a top-k key-value function names the positions its network keeps");
        let kept = selection.keeps.len();
        let name = self.element().name();
        let which = self.order.topk_word();
        let carried = carried.name();
        let phrase = variant.phrase();
        let both_inputs = boundary_words("Both input arrays start", "design decisions D18 and D6");
        comment(&format!(
            "Moves the {kept} {which} values of type {name} out of the array the function \
             reads and into the array its caller hands for them, in any order, beside the \
             {kept} values of type {carried} that stood beside those keys in the array \
             beside it. A value leaves with the key that entered beside it, so the two \
             answer arrays name pairs that entered at one position.\n\
             The network is {phrase}.\n\
             The function writes the answers and nothing else: both arrays it reads keep \
             every value their caller left there.\n\
             {both_inputs}. \
             Neither answer array needs one: the listing writes each of them with one \
             unaligned move."
        ))
    }

    /// `topk_banner` returns the comments that open the stage-1 file of a top-k
    /// function of `form`. The two ways a selection can be written to memory differ
    /// in what the caller may read afterwards, so the banner names the form of the
    /// function. That decision also decides the network attribute
    /// (design decision D26).
    fn topk_banner(&self, variant: &Variant, form: Form) -> String {
        let selection = variant
            .selection
            .as_ref()
            .expect("a top-k function names the positions its network keeps");
        let kept = selection.keeps.len();
        let name = self.element().name();
        let phrase = variant.phrase();
        let which = self.order.topk_word();
        let digits = kept.to_string();
        let answers = count_word(kept).unwrap_or(&digits);
        let behind = match self.order {
            Order::Ascending => "the smallest value of the type",
            Order::Descending => "the largest value of the type",
        };
        match form {
            // The pointer form of design decision D21: the mask is the whole
            // promise about where the listing reads, and the padding of the
            // lanes behind the mask keeps the padding out of the answer.
            Form::Pointer => comment(&format!(
                "Moves the {kept} {which} values of type {name} out of the first \
                 `length` values of the array the function reads and into the \
                 array its caller hands for them, in any order. The lanes behind \
                 the mask hold {behind}, so none of them enters the answer, and \
                 the mask reads no byte beside the `length` values the caller \
                 owns (design decision D4). Neither array needs a 64-byte boundary: \
                 the listing reads the values under the mask and writes its \
                 {answers} answers with one unaligned move. The network is {phrase}."
            )),
            // The multi form of design decision D17 over the selection network.
            Form::Multi => {
                let none_assumed =
                    boundary_words("no array can be assumed to start", "design decision D17");
                comment(&format!(
                    "Moves the {kept} {which} values of type {name} out of each of \
                     the `count` arrays the function reads and into the array its \
                     caller hands for their answers, in any order. The first array \
                     starts at the input pointer and each next one starts `stride` \
                     values further; the first answer starts at the output pointer \
                     and each next one starts `out_stride` values further, so {none_assumed}. \
                     An array holds a whole number of the \
                     64-byte blocks of one register of the feature set, so the \
                     listing reads no byte beside it. The network is {phrase}."
                ))
            }
            Form::Aligned => {
                let values_array = boundary_words("The values array starts", "design decision D6");
                format!(
                    "// Moves the {kept} {which} values of type {name} out of the array the \
                     function\n\
                     // reads and into the array its caller hands for them, in any order.\n\
                     // The network is {phrase}.\n\
                     // The function writes the {kept} answers and nothing else: the array it \
                     reads\n\
                     // keeps every value its caller left there.\n\
                     // {values_array}. The\n\
                     // answer array needs none: the listing writes its {answers} values with \
                     one\n\
                     // unaligned move.\n",
                )
            }
            Form::Parts => unreachable!("{}: no top-k function has parts", self.symbol),
        }
    }

    /// `in_array_banner` returns the comments that open the stage-1 file of a
    /// function that keeps the positions of a selection network in the array the
    /// function reads, the shape a `cargo xtask lower` run applies.
    fn in_array_banner(&self, variant: &Variant, form: Form) -> String {
        let n = self.length();
        let selection = variant
            .selection
            .as_ref()
            .expect("a selection function names the positions its network keeps");
        let kept = selection.keeps.len();
        let name = self.element().name();
        let order = self.order.word();
        // The network that keeps the positions inside the read array is the network
        // a `cargo xtask lower` run applies, and that run names the read file.
        let file = variant
            .path()
            .expect("the network a lower run applies names the file it came from");
        let which = self.order.topk_word();
        let promise = match variant.tail(form, n) {
            Some((_, tail)) => format!(
                "// The store holds the {tail} values it keeps. The network promises\n\
                 // nothing about the other positions, and the function leaves them\n\
                 // where its caller left them.\n"
            ),
            None => "// The store holds every position. The network promises nothing\n\
                     // about the positions it does not keep, and the function writes\n\
                     // them as the compares left them.\n"
                .to_string(),
        };
        let array_boundary = boundary_words("The array starts", "design decision D6");
        format!(
            "// Moves the {kept} {which} values of type {name} onto the last {kept}\n\
             // positions of the array, in {order} order, with the selection network\n\
             // of {file}.\n\
             // {promise}\
             // {array_boundary}.\n",
        )
    }

    /// `gpu_banner` returns the comments that open the stage-1 file of a kernel of
    /// design decision D11, which the `--sortnet-to-gpu` pass turns into one warp
    /// kernel for a whole batch of arrays.
    fn gpu_banner(&self, variant: &Variant) -> String {
        let n = self.length();
        let name = self.element().name();
        let order = self.order.word();
        let phrase = variant.phrase();
        let keys = gpu_keys_per_thread(n);
        let lanes = gpu_threads_per_array(n);
        comment(&format!(
            "Sorts `count` arrays of {n} keys of type {name} in place, in {order} order, \
             with {phrase}. The pass `--sortnet-to-gpu` turns this function into one kernel \
             that sorts the arrays of one launch: {lanes} neighbouring threads hold one \
             array, each in {keys} of its own registers, position `r * {lanes} + lane` being \
             register `r` of thread `lane`. The kernel takes the keys of the whole batch and \
             the count of the arrays in it, and reads the size of a block from the launch \
             (design decision D11, option B, and docs/gpu-lowering.md).",
        ))
    }

    /// `key_value_banner` returns the comments that open the stage-1 file of a
    /// key-value function of `form`, which moves a value of type `carried` beside
    /// every key the function sorts.
    fn key_value_banner(&self, variant: &Variant, form: Form, carried: Element) -> String {
        let n = self.length();
        let m = variant.network.inputs();
        let carried = carried.name();
        // One head per way of reaching the array, one phrase per origin, one
        // tail per way of reaching the array: the three say what the function does,
        // which network the function holds, and how the array reaches memory.
        let name = self.element().name();
        let order = self.order.word();
        let phrase = variant.phrase();
        let both_arrays = boundary_words("Both arrays start", "design decisions D18 and D6");
        let mut text = match form {
            Form::Aligned => format!(
                "Sorts {n} keys of type {name} in place, in {order} order, with {phrase}, \
                 and moves the {n} values of type {carried} that the second array holds: a \
                 value leaves beside the key that entered beside it. The sort is not stable, \
                 so the values of two equal keys may leave in either order. {both_arrays}."
            ),
            Form::Pointer => format!(
                "Sorts the first `length` of at most {n} keys of type {name} in place, in \
                 {order} order, with {phrase}, and moves the values of type {carried} that \
                 stood beside those keys in the array beside them. The mask of the first \
                 `length` lanes moves only what the caller owns of either array, so a pair \
                 of slices needs no copy into an aligned array (design decisions D4 and D21)."
            ),
            Form::Multi => {
                let none_assumed = boundary_words(
                    "No array of either kind but the first can be assumed to start",
                    "design decisions D17 and D18",
                );
                format!(
                    "Sorts `count` arrays of {n} keys of type {name} in place, one after \
                     another, in {order} order, with {phrase}, and moves the {n} values of type \
                     {carried} that stood beside the keys of each array. The first array of keys \
                     starts at the first pointer and each next one starts `stride` keys further; \
                     the carried arrays follow their own `carried_stride`, because a carried \
                     value and a key need not be the same width. {none_assumed}."
                )
            }
            Form::Parts => format!(
                "Sorts {n} keys of type {name} in place, in {order} order, with {phrase}, \
                 and moves the {n} values of type {carried} beside the keys. Each of the two \
                 arrays arrives in two parts, {}. The sort is not stable.",
                self.parts_words()
            ),
        };
        if m > n {
            text.push('\n');
            text.push_str(&match form {
                Form::Aligned | Form::Multi | Form::Parts => format!(
                    "The network sorts {m} values. The {} values after the array hold the \
                     key that sorts last, and the carried lanes beside them hold a value \
                     nothing reads, so the padding pairs end up behind the pairs of the \
                     array and only the first {n} of each array are stored.",
                    m - n
                ),
                Form::Pointer => format!(
                    "The network sorts {m} values. The masked reads move the lanes of the \
                     caller's slices, and the {} lanes behind them come from the filler, \
                     which holds the key that sorts last beside a carried value nothing \
                     reads, so the padding pairs end up behind the pairs of the caller and \
                     neither move reaches past the slices.",
                    m - n
                ),
            });
        }
        comment(&text)
    }

    /// `parts_words` returns the words of a banner about the two parts of an array.
    fn parts_words(&self) -> String {
        let (front, last) = self.front().expect("the function has the parts form");
        format!(
            "the first {front} from a slice and the last {last} from an array beside the slice, \
             both at any alignment (design decision D21)"
        )
    }

    /// `sort_banner` returns the comments that open the stage-1 file of a sort of
    /// `form`, which promises the order of the array and nothing else.
    fn sort_banner(&self, variant: &Variant, form: Form) -> String {
        let n = self.length();
        let m = variant.network.inputs();
        let name = self.element().name();
        let order = self.order.word();
        let phrase = variant.phrase();
        let aligned_array = boundary_words("The array starts", "design decision D6");
        let none_assumed = boundary_words(
            "so no array but the first can be assumed to start",
            "design decision D17",
        );
        let mut text = match form {
            Form::Aligned => format!(
                "Sorts {n} values of type {name} in place, in {order} order, with {phrase}. \
                 {aligned_array}."
            ),
            Form::Pointer => format!(
                "Sorts the values of a slice of at most {n} of type {name} in place, in {order} \
                 order, with {phrase}. The mask of the first `length` lanes moves only what the \
                 slice owns, so the values need no copy into an aligned array (design decisions D4 \
                 and D21)."
            ),
            Form::Multi => format!(
                "Sorts `count` arrays of {n} values of type {name} in place, one after another, \
                 in {order} order, with {phrase}. The first array starts at the pointer, and \
                 each next one starts `stride` values further, {none_assumed}."
            ),
            Form::Parts => format!(
                "Sorts {n} values of type {name} in place, in {order} order, with {phrase}. The \
                 values arrive in two parts, {}.",
                self.parts_words()
            ),
        };
        if m > n {
            let padding = match form {
                Form::Aligned | Form::Multi | Form::Parts => format!(
                    "The network sorts {m} values. The {} values after the array hold the key \
                     that sorts last, so they end up behind it, and only the first {n} are \
                     stored.",
                    m - n
                ),
                Form::Pointer => format!(
                    "The network sorts {m} values. The masked read moves the lanes of the \
                     slice, and the {} lanes behind them come from the filler, which holds \
                     the key that sorts last, so they end up behind the values and neither \
                     move reaches past the slice.",
                    m - n
                ),
            };
            text.push('\n');
            text.push_str(&padding);
        }
        comment(&text)
    }
}

/// The words a banner uses about where an array stands in memory. `subject` names
/// the arrays and what the arrays do in memory, and `decisions` names the design
/// decisions that ask for the boundary, which a reader can look up. A banner that
/// denies the boundary puts the denial into `subject`.
fn boundary_words(subject: &str, decisions: &str) -> String {
    format!("{subject} at a 64-byte boundary ({decisions})")
}

/// `comment` returns `text` as assembler comments, one line of at most 80
/// columns each, so that a generated file reads as the hand-written MLIR does.
/// A new line in `text` starts a new comment paragraph.
fn comment(text: &str) -> String {
    const WIDTH: usize = 80;
    let mut out = String::new();
    for paragraph in text.lines() {
        let mut line = String::from("//");
        for word in paragraph.split_whitespace() {
            if line.len() + word.len() + 1 > WIDTH {
                out.push_str(&line);
                out.push('\n');
                line = String::from("//");
            }
            line.push(' ');
            line.push_str(word);
        }
        out.push_str(&line);
        out.push('\n');
    }
    out
}
