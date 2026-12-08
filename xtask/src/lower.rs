//! `cargo xtask lower [FILE] -e TYPE [-d asc|desc] [-o DIR] [--llvm-root FOLDER]`
//! lowers the network in `FILE`, of any kind, through the same stages as
//! `gen`, and prints the instruction counts at every CPU feature set. Without a file,
//! or with the name `-`, it reads the network from standard input. It is for
//! experiments, such as comparing two layouts of a network from
//! `cargo xtask network parallel`. The stages and the listings go to `DIR`, by
//! default `target/lower/`, never to `generated/`.

use std::path::{Path, PathBuf};

use sortnet_network::data;

use crate::catalog::{Element, Function, Order};

/// The arguments of `cargo xtask lower`: the network file, its element type and
/// direction, the folder for the stages, and the toolchain to run them with.
#[derive(clap::Args)]
pub(crate) struct Args {
    /// The network file to lower. Without it, or with -, the network comes from
    /// standard input.
    file: Option<PathBuf>,
    /// The element type, such as u32 or f64.
    #[arg(short = 'e', long, value_name = "TYPE", value_parser = parse_element)]
    element: Element,
    /// The sort direction: asc or desc.
    #[arg(
        short = 'd',
        long,
        value_name = "DIRECTION",
        value_parser = parse_direction,
        default_value = "asc"
    )]
    direction: Order,
    /// Where to write the stages and the listings. The default is
    /// `target/lower/`.
    #[arg(short = 'o', long, value_name = "DIR")]
    out: Option<PathBuf>,
    /// The folder of the LLVM and MLIR toolchain, shared with every command that
    /// runs a tool of it.
    #[command(flatten)]
    llvm: crate::cli::LlvmRoot,
}

/// `parse_element` reads an element type by the name it carries, such as u32.
pub(crate) fn parse_element(text: &str) -> Result<Element, String> {
    Element::ALL
        .into_iter()
        .find(|element| element.name() == text)
        .ok_or_else(|| format!("a type such as u32 or f64, not {text}"))
}

/// `parse_direction` reads the sort direction from `asc` or `desc`.
fn parse_direction(text: &str) -> Result<Order, String> {
    match text {
        "asc" => Ok(Order::Ascending),
        "desc" => Ok(Order::Descending),
        other => Err(format!("asc or desc, not {other}")),
    }
}

pub(crate) fn run(root: &Path, args: &Args) -> Result<(), String> {
    let input = crate::input_path(args.file.clone());
    let element = args.element;
    let order = args.direction;
    let out = args
        .out
        .clone()
        .unwrap_or_else(|| root.join("target").join("lower"));

    let piped = input.as_os_str() == crate::STDIN_NAME;
    let text = crate::read_input(&input)?;
    let file = data::parse(&text).map_err(|e| format!("{}: {e}", input.display()))?;
    let stem = if piped {
        "stdin".to_string()
    } else {
        input.file_stem().map_or_else(
            || "network".to_string(),
            |stem| stem.to_string_lossy().into_owned(),
        )
    };
    let source = if piped {
        "standard input".to_string()
    } else {
        crate::shown(&input)
    };
    let function = Function::experiment(file.network, element, order, &stem, source);

    let (toolchain, sortnet_opt) = crate::generation::tools(root, args.llvm.llvm_root.as_deref())?;
    // The command prints what it lowers and keeps no cache entry that a later run
    // would look for, and it lowers every feature set of the function: no
    // `--feature-set`.
    let lowered = crate::generation::lower(&toolchain, &sortnet_opt, &function, None, &[])?;
    for output in &lowered.outputs {
        let name = output
            .path
            .file_name()
            .ok_or("an output without a file name")?;
        crate::write_file(&output.text, &out.join(name))?;
    }
    print!("{}", crate::counts::plain_table(&lowered.counts));
    println!(
        "wrote the stages and the listings of {} to {}",
        function.symbol,
        out.display()
    );
    Ok(())
}
