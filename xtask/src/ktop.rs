//! The selection networks of the research into the 8 largest of 10,000 values (design decision D24,
//! `docs/research-ktop.md`). `cargo xtask gen` lowers the networks and writes the AVX-512 listings
//! of the networks into `generated/ktop/`, where the benchmark program
//! `crates/tools/sortnet-bench/src/bin/ktop.rs` assembles the listings. The run writes
//! `generated/ktop/bindings.rs` beside the listings: the `global_asm!` calls and the declarations
//! of the symbols of the listings, which the program includes. A listing name and the version tag
//! inside the symbol of the listing then stand in the module alone, because the module makes both
//! names. The published crate does not carry the listings: `cargo xtask package` copies only
//! `generated/asm/` and the bindings.
//!
//! The top-k family of design decision D24 holds the kept-store form of the
//! smaller shapes, from two registers to 32 registers. The four listings of the
//! module answer the two needs of the study that the family does not cover: the
//! form that writes the whole array, which the stream of the study refills between
//! the rounds of the study, and the 8 largest of 512 `u64`, which stand in 64
//! registers. Each listing applies the network the catalog builds, so the
//! construction stays in one place.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use sortnet_network::data::DataNetwork;

use crate::cache::Cache;
use crate::catalog::{self, Element, Function, Order};
use crate::generation::{self, Arch, Comment, FeatureSet, Origin, Output};
use crate::toolchain::Toolchain;

/// The folder of the listings.
const KTOP_DIR: &str = "generated/ktop";
/// The file that assembles the listings and declares the symbols of the listings,
/// which the benchmark program includes. The name of a listing and the tag inside
/// the symbol of the listing come from the module alone, so the program names
/// neither.
const BINDINGS_RS: &str = "bindings.rs";
/// The count of largest values the listings of the study answer with. The study
/// of `docs/research-ktop.md` asks for the 8 largest of 10,000 values, and
/// [`TOP`] and [`INPUTS`] are the shapes the study calls.
const TOP: u16 = 8;
/// The values that one selection network takes.
const INPUTS: u16 = 512;
/// The name of the CPU feature set the study's listings are lowered at: the AVX-512
/// row of [`generation::FEATURE_SETS`].
const FEATURE_SET: &str = "avx512";
/// The element types of the research.
const ELEMENTS: [Element; 2] = [Element::U32, Element::U64];

/// `outputs` lowers, for each element type of the research and each way of writing the answer, the
/// network that moves the [`TOP`] largest of 512 values onto 8 fixed positions, and returns the
/// AVX-512 listing of the network, such as
/// `generated/ktop/sortnet_lower_select_512_k8_u32_asc_avx512.s`, beside the bindings that assemble
/// the listings. Only the [`FEATURE_SET`] listing of each network reaches a binding, so only that
/// one is lowered, and `cache` is the cache of the run, which holds the text of a stage that an
/// earlier run already read from the tool.
pub(crate) fn outputs(
    root: &Path,
    toolchain: &Toolchain,
    sortnet_opt: &Path,
    cache: &Cache,
) -> Result<Vec<Output>, String> {
    let sorter = catalog::read_sorter(&root.join(catalog::sorter_file(TOP)))?;
    let feature_set = FeatureSet::row(FEATURE_SET);
    let only = [feature_set];
    let mut built = BTreeMap::new();
    let mut outputs = Vec::new();
    let mut assembles = String::new();
    let mut declarations = String::new();
    let mut kernels = String::new();
    for &element in &ELEMENTS {
        let bits = element.bits();
        let lanes = feature_set.register_bits / bits;
        let registers = INPUTS / lanes;
        let selection = catalog::selection_network(&sorter, TOP, registers, lanes, &mut built)?;
        // The rounds of the benchmark read all 512 values back and refill the values from the
        // input, so the benchmark assembles the form that writes the whole array. That form
        // needs every position of every layer, so the network names the pairs alone. Only the
        // form that writes the kept values can leave a position behind (design decision D26).
        let whole = DataNetwork::Plain(selection.network().clone());
        for (suffix, what, network) in [
            ("", "the whole array", whole),
            (
                "_tail",
                "the kept values alone",
                DataNetwork::Selecting(selection),
            ),
        ] {
            let source = format!(
                "the selection network of {} over {registers} registers of {lanes} lanes, \
                 storing {what}",
                catalog::sorter_file(TOP)
            );
            let name = format!("select_512_k{TOP}{suffix}");
            let function =
                Function::experiment(network, element, Order::Ascending, &name, source.clone());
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
            // the run does not keep.
            let body = listing.text.split_once('\n').map_or("", |(_, body)| body);
            outputs.push(Output::made_from(
                format!("{KTOP_DIR}/{file}"),
                Arch::X86.comment(),
                &source,
                body,
            ));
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
                 const {kernel}: unsafe extern \"sysv64\" fn(*mut {ty}) = {link};"
            );
        }
    }
    let text = format!(
        "{}use std::arch::global_asm;\n{assembles}\nunsafe extern \"sysv64\" {{\n{declarations}}}\n\
         {kernels}",
        generation::banner(Comment::Line("//"), Some(Origin::MadeFrom(KTOP_DIR))),
    );
    outputs.push(Output {
        path: Path::new(KTOP_DIR).join(BINDINGS_RS),
        text: generation::formatted(root, cache, &text)?,
    });
    Ok(outputs)
}
