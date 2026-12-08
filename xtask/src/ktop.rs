//! The selection networks of the research into the 8 largest of 10,000
//! values (design decision D24, `docs/research-ktop.md`). `cargo xtask gen`
//! lowers them and writes their AVX-512 listings into `generated/ktop/`,
//! where the benchmark program `crates/tools/sortnet-bench/src/bin/ktop.rs` assembles them.
//! The run writes `generated/ktop/bindings.rs` beside them: the `global_asm!`
//! calls and the declarations of their symbols, which the program includes. A
//! listing name and the version tag inside its symbol then stand in this module
//! alone, which is what names them.
//! The published crate does not carry them: `cargo xtask package` copies only
//! `generated/asm/` and the bindings.
//!
//! The top-k family of design decision D24 holds the kept-store form of the
//! smaller shapes, from two registers to 32 of them. These four listings are the
//! two the study needs that the family does not cover: the form that writes the
//! whole array, which the stream of the study refills between its rounds, and the
//! 8 largest of 512 `u64`, which stand in 64 registers. Every one of them applies
//! the network the catalog builds, so the construction stays in one place.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use sortnet_network::SelectionNetwork;
use sortnet_network::data::DataNetwork;

use crate::cache::Cache;
use crate::catalog::{self, Element, Function, Order};
use crate::generation::{self, Arch, Comment, FeatureSet, Origin, Output};
use crate::toolchain::Toolchain;

/// The folder of the listings.
const KTOP_DIR: &str = "generated/ktop";
/// The file that assembles the listings and declares their symbols, which the
/// benchmark program includes. The name of a listing and the tag inside its
/// symbol come from this module alone, so the program names neither.
const BINDINGS_RS: &str = "bindings.rs";
/// The count of largest values the listings of the study answer with. The study
/// of `docs/research-ktop.md` asks for the 8 largest of 10,000 values, and these
/// are the shapes it calls.
const TOP: u16 = 8;
/// The values that one selection network takes.
const INPUTS: u16 = 512;
/// The name of the CPU feature set the study's listings are lowered at: the AVX-512
/// row of [`generation::FEATURE_SETS`].
const FEATURE_SET: &str = "avx512";
/// The element types of the research.
const ELEMENTS: [Element; 2] = [Element::U32, Element::U64];
/// The two ways a round writes its answer.
const STORES: [Store; 2] = [Store::Whole, Store::Kept];

/// How a selection function writes its answer to memory.
#[derive(Clone, Copy)]
enum Store {
    /// The whole array. The rounds of the benchmark read all 512 values back
    /// and refill them from the input, so this is the form they assemble.
    Whole,
    /// The kept values alone, as the end of the array. Only the kept positions
    /// mean anything after a round, so this form lets the pass shorten a
    /// compare whose lower position no later compare reads (design decision
    /// D26).
    Kept,
}

impl Store {
    /// The part of the file name that tells the two listings apart. The form
    /// that writes the whole array keeps the name the benchmark uses today.
    fn suffix(self) -> &'static str {
        match self {
            Store::Whole => "",
            Store::Kept => "_tail",
        }
    }

    /// The promise the network carries. A function that writes every position
    /// needs every position of every layer, so its network names nothing more
    /// than its pairs. Only the function that writes the kept values alone can
    /// leave a position behind.
    fn network(self, selection: &SelectionNetwork) -> DataNetwork {
        match self {
            Store::Whole => DataNetwork::Plain(selection.network().clone()),
            Store::Kept => DataNetwork::Selecting(selection.clone()),
        }
    }
}

/// `outputs` lowers, for each element type of the research and each way of
/// writing the answer, the network that moves the [`TOP`] largest of 512 values
/// onto 8 fixed positions, and returns its AVX-512 listing, such as
/// `generated/ktop/sortnet_lower_select_512_k8_u32_asc_avx512.s`, beside the
/// bindings that assemble them. Only the [`FEATURE_SET`] listing of each network
/// reaches a binding, so only that one is lowered, and `cache` is the cache of the
/// run, which holds the text of a stage that an earlier run already read from the
/// tool.
pub(crate) fn outputs(
    root: &Path,
    toolchain: &Toolchain,
    sortnet_opt: &Path,
    cache: Option<&Cache>,
) -> Result<Vec<Output>, String> {
    let sorter = catalog::topk_sorter(root, TOP)?;
    let feature_set = FeatureSet::row(FEATURE_SET);
    let only = [feature_set];
    let mut built = BTreeMap::new();
    let mut outputs = Vec::new();
    let mut assembles = String::new();
    let mut declarations = String::new();
    let mut kernels = String::new();
    for &element in &ELEMENTS {
        let bits = u16::try_from(element.bits()).expect("an element has at most 64 bits");
        let lanes = feature_set.register_bits / bits;
        let registers = INPUTS / lanes;
        let selection = catalog::selection_network(&sorter, TOP, registers, lanes, &mut built)?;
        for store in STORES {
            let what = match store {
                Store::Whole => "the whole array",
                Store::Kept => "the kept values alone",
            };
            let source = format!(
                "the selection network of {} over {registers} registers of {lanes} lanes, \
                 storing {what}",
                catalog::topk_sorter_file(TOP)
            );
            let name = format!("select_512_k{TOP}{}", store.suffix());
            let function = Function::experiment(
                store.network(&selection),
                element,
                Order::Ascending,
                &name,
                source.clone(),
            );
            let file = format!(
                "{}.s",
                generation::listing_name(&function.symbol, feature_set)
            );
            let lowered = generation::lower(toolchain, sortnet_opt, &function, cache, &only)?;
            let listing = lowered
                .outputs
                .into_iter()
                .find(|output| output.path.file_name() == Some(file.as_ref()))
                .ok_or_else(|| format!("no {} listing of {}", feature_set.name, function.symbol))?;
            // The first line names the stage file in `generated/mlir/`, which
            // this run does not keep.
            let body = listing.text.split_once('\n').map_or("", |(_, body)| body);
            outputs.push(Output {
                path: Path::new(KTOP_DIR).join(&file),
                text: generation::banner(
                    Arch::X86.comment(),
                    Some(Origin::MadeFrom(source.as_str())),
                ) + body,
            });
            let link = generation::link_name(&function.symbol, feature_set);
            let ty = element.rust_type();
            // Writing to a String cannot fail.
            let _ = writeln!(
                assembles,
                "\nglobal_asm!(\n    include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \
                 \"/../../../{KTOP_DIR}/{file}\")),\n    options(raw)\n);"
            );
            // Writing to a String cannot fail.
            let _ = writeln!(declarations, "    fn {link}(values: *mut {ty});");
            let kernel = format!("{}_{}", name.to_uppercase(), element.name().to_uppercase());
            // Writing to a String cannot fail.
            let _ = writeln!(
                kernels,
                "\n/// `{kernel}` is the listing that stores {what} of the {TOP} largest of \
                 {INPUTS}\n/// `{ty}` values, which the kernel of the study calls.\npub(super) \
                 const {kernel}: unsafe extern \"win64\" fn(*mut {ty}) = {link};"
            );
        }
    }
    let text = format!(
        "{}use std::arch::global_asm;\n{assembles}\nunsafe extern \"win64\" {{\n{declarations}}}\n\
         {kernels}",
        generation::banner(Comment::Line("//"), Some(Origin::MadeFrom(KTOP_DIR))),
    );
    outputs.push(Output {
        path: Path::new(KTOP_DIR).join(BINDINGS_RS),
        text: generation::formatted(root, cache, &text)?,
    });
    Ok(outputs)
}
