//! `cargo xtask package` writes the one package of the sort-function family,
//! `sortnet-mlir`, for crates.io (design decision D20).
//!
//! The package holds the drop-in sorts of five CPU feature sets. A program that depends on the
//! package runs the routes that a build of the repository runs (design decisions D21 and D25).
//!
//! The repository keeps one crate per CPU feature set, because a merged crate would assemble
//! every listing again after each edit. [`stage`] joins the crates: the command copies the
//! sources of each crate into the folder of the package, and the crate root compiles the copies
//! as modules. [`release`] holds the rule that names the listings of a package. The command
//! applies the rule to the copied listings and to the written bindings, so every method of a
//! package has a listing. `cargo xtask gen` writes the listings that the rule leaves out, and a
//! program reaches the left out listings through the crates of a checkout.
//!
//! The copies of the listings carry no assembler comment (design decision D20). `llc` writes
//! the assembler comments for the reader of a listing in `generated/`, and the comments are a
//! third of the listing text and a sixth of the compressed package. An assembler comment
//! cannot change an instruction, so the package loses nothing a compiler needs.
//!
//! Cargo puts a file of a crate folder into the `.crate` file only when the `include` list of
//! that crate reaches the file. The list therefore has to name every file [`stage`] writes:
//! the copied sources, the listings, the generated Rust files, the stamp of the run that wrote
//! them, and the license file, beside the build script that reads the copies. A file the list
//! leaves out stays in the repository, and the build of a program that depends on the released
//! crate stops on the missing file.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::bindings::{self, DropInPlan};
use crate::catalog::Function;
use crate::generation::{self, FeatureSet, delegate_row, listing_name};
use crate::release::{self, Listings, Scope};
use crate::toolchain::{self, run_command};

/// The folder of the generated files, both at the repository root and inside the package.
const GENERATED: &str = "generated";
/// The generated listings the package needs, relative to `generated/`.
const ASM: &str = "asm";
/// The generated Rust files the package needs, relative to `generated/`.
const RUST: &str = "rust";
/// The folder of the copied crate sources, relative to `generated/`. The crate root names one
/// module of it per crate of the family.
const CRATES: &str = "crates";
/// The line that names the version the run wrote the generated files at. The build script of
/// the package compares the stamp version with the version of the package. The stamp goes with
/// the generated files a package copies, because a package whose stamp says another version
/// does not build (design decision D25).
const VERSION_TXT: &str = "version.txt";
/// The manifest of the package.
const MANIFEST: &str = "Cargo.toml";
/// The license file at the repository root that the package carries.
const LICENSES: [&str; 1] = ["LICENSE-MIT"];
/// The version the package carries, taken from the workspace. Cargo names the `.crate` file
/// after the package name and the version.
const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The folder of the one package.
const PACKAGE_DIR: &str = "crates/sort-functions/sortnet-mlir";
/// The name of the one package.
const PACKAGE: &str = "sortnet-mlir";
/// The folder of the crates whose sources the package carries.
const SORT_CRATES: &str = "crates/sort-functions";
/// The largest compressed size the package may have. crates.io refuses a package above 10 MiB,
/// so the command stops below the limit of crates.io.
const MAX_PACKAGE_BYTES: u64 = 9 * 1024 * 1024;
/// The start of the name of every crate of the repository. A packaged manifest may name no
/// crate that crates.io does not hold, and every crate of the repository carries this start.
const REPOSITORY_CRATE: &str = "sortnet-";

/// The dispatchers of the drop-in sort, which `crates/sort-functions/sortnet-mlir/src/dropin.rs`
/// includes (design decision D21).
const DISPATCH_RS: &str = "rust/dispatch.rs";
/// The element list of the drop-in sort, which the package carries beside the dispatchers that
/// name the elements (design decision D21).
const DISPATCH_STUB_RS: &str = "rust/dispatch_stub.rs";
/// The dispatchers of the key-value drop-in sort, which
/// `crates/sort-functions/sortnet-mlir/src/kvdropin.rs` includes (design decision D21).
const KV_DISPATCH_RS: &str = "rust/kv_dispatch.rs";
/// The pair list of the key-value drop-in sort, which the package carries beside the
/// dispatchers that name the pairs (design decision D21).
const KV_DISPATCH_STUB_RS: &str = "rust/kv_dispatch_stub.rs";
/// The sizes of the drop-in sort of the four CPU feature sets without a masked move, which the
/// two modules of the padded drop-in sort include (design decision D21).
const PADDED_SORTS_RS: &str = "rust/padded_sorts.rs";

/// `carried_crates` returns the crates whose sources the package carries, each as the part of
/// the folder name after `sortnet-mlir-`: the core crate, whose types the bindings name, and the
/// crate of every packaged CPU feature set.
fn carried_crates() -> impl Iterator<Item = &'static str> {
    std::iter::once("core")
        .chain(release::packaged_feature_sets().map(|feature_set| feature_set.name))
}

/// `packaged_rust_files` returns every generated Rust file the package carries: the bindings of
/// each CPU feature set of the package beside the two dispatchers, their two lists, and the
/// sizes of the padded drop-in sorts.
fn packaged_rust_files() -> Vec<String> {
    let mut files: Vec<String> = release::packaged_feature_sets()
        .map(|row| format!("{RUST}/{}.rs", row.name))
        .collect();
    files.extend(
        [
            DISPATCH_RS,
            DISPATCH_STUB_RS,
            KV_DISPATCH_RS,
            KV_DISPATCH_STUB_RS,
            PADDED_SORTS_RS,
        ]
        .map(String::from),
    );
    files
}

/// `packaged_manifest` returns the `Cargo.toml` text that cargo writes the package from: the
/// manifest of the crate folder without the dependency lines of the crates that no package
/// carries. A manifest may not name a crate that crates.io does not hold, because a program
/// that depends on the released crate resolves every dependency of the dependencies of that
/// program, and an unpublished name stops the resolution. The `include` list cannot drop a
/// dependency: the `include` list decides which files reach the package, not what the manifest
/// of the package may name.
fn packaged_manifest(text: &str) -> String {
    text.split_inclusive('\n')
        .filter(|line| !unpublished(line))
        .collect()
}

/// `unpublished` tells whether `line` is a dependency on a crate of the repository, which no
/// package carries: the package holds copies of the sources of the sort crates, and no test.
fn unpublished(line: &str) -> bool {
    crate_of(line).is_some_and(|name| name.starts_with(REPOSITORY_CRATE))
}

/// `crate_of` returns the name of the crate that `line` names as a dependency, when `line`
/// names one. A dependency line names the crate of the dependency as the first word of the
/// line; a table header, a comment and a blank line name no crate.
fn crate_of(line: &str) -> Option<&str> {
    let name = line
        .trim()
        .split([' ', '=', '{'])
        .next()
        .filter(|name| !name.is_empty() && !name.starts_with(['#', '[']))?;
    let ident = name.starts_with(|first: char| first.is_ascii_alphabetic() || first == '_')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'));
    ident.then_some(name)
}

/// The options of `cargo xtask package`. `--publish` publishes instead of only building;
/// `--allow-dirty` skips the clean check; every flag after `--` goes to `cargo package` or
/// `cargo publish` unchanged, such as `--dry-run`.
#[derive(clap::Args)]
pub(crate) struct Args {
    /// Publish to crates.io instead of only building the package.
    #[arg(short, long)]
    publish: bool,
    /// Package even when the repository has uncommitted changes.
    #[arg(short, long)]
    allow_dirty: bool,
    /// Extra flags for cargo, after `--`.
    #[arg(last = true, allow_hyphen_values = true)]
    cargo: Vec<String>,
    /// The folder of the LLVM and MLIR toolchain, shared with every command that runs a tool
    /// of the toolchain. The `gen` run of a package build reads the listings with the tools of
    /// the toolchain.
    #[command(flatten)]
    llvm: crate::cli::LlvmRoot,
    /// The folder of the CUDA toolkit, shared with every command that locates the toolkit. The
    /// `gen` run of a package build asks the CUDA tools what each kernel costs.
    #[command(flatten)]
    cuda: crate::cli::CudaHome,
}

/// `run` regenerates the files, stages the one package, runs `cargo package` over it, or
/// `cargo publish` with `--publish`, and reports the compressed size of the package.
///
/// Cargo counts the copies as uncommitted changes, so cargo always gets `--allow-dirty`.
/// Instead, `run` refuses a repository with uncommitted changes after `gen`, unless the caller
/// passes `--allow-dirty`. A package therefore holds committed code and up-to-date listings.
///
/// Cargo also always gets `--no-verify`, which skips the build of the staged copy that cargo
/// would otherwise check: the command reports the size of a file, and the ignored test of the
/// module builds the staged copies beside the file list cargo would write for them.
///
/// Cargo re-resolves the workspace `Cargo.lock` while the staged manifest names fewer crates
/// than the checked-in manifest, and the lock file that cargo writes holds no line of a crate
/// that the staged manifest leaves out. `run` therefore reads the lock before the stage and
/// writes the saved text back, on every path out, so the command leaves the lock file
/// unchanged.
pub(crate) fn run(root: &Path, args: &Args) -> Result<(), String> {
    let subcommand = if args.publish { "publish" } else { "package" };
    generation::write(
        root,
        &generation::Args::full(args.llvm.llvm_root.clone(), args.cuda.cuda_home.clone()),
    )?;
    if !args.allow_dirty {
        clean(root)?;
    }
    let mut cargo_args = vec!["--allow-dirty".to_string(), "--no-verify".to_string()];
    cargo_args.extend(
        args.cargo
            .iter()
            .filter(|arg| **arg != "--allow-dirty" && **arg != "--no-verify")
            .cloned(),
    );
    // The catalog of the run and the listings that the run wrote at each feature set decide
    // what the bindings of the package declare, the two facts that a run of `cargo xtask gen`
    // also reads.
    let catalog = generation::catalog_functions(root)?;
    // The picker of design decision D21 compares the modelled cycles of the run that wrote the
    // listings, so the package picks a size as that run picked the size. The answer of that
    // picker is also what the release rule reads for the sizes a dispatcher calls, so the
    // package carries a masked listing exactly where a dispatcher of the package calls the
    // listing (design decision D25).
    let cycles = generation::modelled_cycles_of_last_run()?;
    let plan = DropInPlan::of(&catalog, &cycles)?;
    let (functions, listings) = package_catalog(root, catalog, &plan)?;
    let lock = save_lock(root)?;
    let target = crate::target_dir(root);
    let crate_dir = root.join(PACKAGE_DIR);
    // `run` reads the manifest that `stage` replaces before the stage too, so every path out
    // holds the text to write back.
    let manifest = crate::files::read_file(&crate_dir.join(MANIFEST))?;
    let built = stage(root, &crate_dir, &manifest, &functions, &listings, &plan)
        .and_then(|()| remove_crate_file(&target))
        .and_then(|()| cargo(root, subcommand, &cargo_args))
        .and_then(|()| report(&target));
    // The copies, the manifest and the lock go back on every path out, including the one that
    // staged or built badly.
    let removed = unstage(&crate_dir, Some(&manifest)).and(restore_lock(root, &lock));
    built.and(removed)
}

/// `package_catalog` returns the two catalog facts that a package reads: the functions with a
/// listing the release keeps, whose bindings the run writes, and the name of every listing that
/// the family builds, which lets the walk of a folder account for every file the walk finds and
/// for every listing the walk must find. A single build answers both, because a build reads
/// every network of `data/` and proves every merge of the family again. `plan`, the answer of
/// the drop-in picker, is the third fact that the release rule reads, so the kept functions are
/// the functions of the kept listings (design decision D25).
///
/// The kept functions carry the forms whose listing the calling CPU feature set wrote for itself,
/// which is what decides the name a binding gives a listing that stands in for another (design
/// decision D23). `cargo xtask gen` records the files of that folder as it writes them, and the
/// package reads the folder the run left behind, because the package copies its listings from
/// the same folder.
fn package_catalog(
    root: &Path,
    catalog: Vec<Function>,
    plan: &DropInPlan,
) -> Result<(Vec<Function>, Listings), String> {
    let listings = Listings::built(&catalog);
    let kept = catalog
        .into_iter()
        .filter(|function| release::holds_any(function, plan))
        .collect::<Vec<Function>>();
    let functions = match generation::calling_row() {
        Some(caller) => {
            let folder = root.join(GENERATED).join(ASM).join(caller.name);
            generation::with_own_listings(&kept, &files(&folder)?)
        }
        None => kept,
    };
    Ok((functions, listings))
}

/// `clean` fails when git reports a change that is not committed, which includes a checked-in
/// listing that `gen` has just changed.
fn clean(root: &Path) -> Result<(), String> {
    let changes = run_command(
        Path::new("git"),
        &["status", "--porcelain"],
        b"",
        Some(root),
    )?;
    if changes.trim().is_empty() {
        Ok(())
    } else {
        Err(format!(
            "the repository has uncommitted changes. Commit them, or pass \
             --allow-dirty to package them anyway:\n{changes}"
        ))
    }
}

/// `stage` copies into the folder of the package the sources of the crates of the family whose
/// modules the crate root compiles, the listings that the release keeps at each CPU feature set
/// of the package, and the generated Rust files that the build script of the package copies into
/// `OUT_DIR`, beside the license file. The copied listings carry no assembler comment, and only
/// the listings that the release holds get copied at all (design decision D25). The bindings
/// name the listings that the folder holds and no others, which is why the packaged crate needs
/// no `cfg` to leave out a method. `stage` stops on a file whose name no listing of the catalog
/// has, and on a listing the release keeps whose file a folder does not hold.
///
/// `manifest` is the text of the `Cargo.toml` of the package. `stage` writes the packaged
/// manifest from that text, and [`unstage`] writes the text back.
fn stage(
    root: &Path,
    crate_dir: &Path,
    manifest: &str,
    functions: &[Function],
    listings: &Listings,
    plan: &DropInPlan,
) -> Result<(), String> {
    let from = root.join(GENERATED);
    let to = crate_dir.join(GENERATED);
    unstage(crate_dir, None)?;
    copy_sources(root, &to)?;
    let mut folders: Vec<Folder> = Vec::new();
    for feature_set in release::packaged_feature_sets() {
        let dir = from.join(ASM).join(feature_set.name);
        let stems = copy_listings(&dir, &to.join(ASM).join(feature_set.name), listings, plan)?;
        folders.push(Folder {
            path: dir,
            feature_set,
            stems,
        });
    }
    check_held(listings, &folders, plan)?;
    // The formatter of the generated Rust reads every one of the files, so the files go through
    // the cached route a run of `cargo xtask gen` takes, on the formatter threads of the
    // generator.
    let files = packaged_rust_files()
        .into_iter()
        .map(|file| Ok((to.join(&file), release_rust_file(&file, functions, plan)?)))
        .collect::<Result<Vec<(PathBuf, String)>, String>>()?;
    generation::format_package_files(root, &files)?;
    // The stamp of the run that wrote the files above, which the build script of the package
    // reads beside the generated Rust files.
    crate::files::copy_file(
        &from.join(RUST).join(VERSION_TXT),
        &to.join(RUST).join(VERSION_TXT),
    )?;
    for license in LICENSES {
        crate::files::copy_file(&root.join(license), &crate_dir.join(license))?;
    }
    crate::files::write_file(packaged_manifest(manifest), &crate_dir.join(MANIFEST))
}

/// `copy_sources` copies the sources of every carried crate into `crates/<name>/` below `to`,
/// the folder `generated/` of the package. The crate root of the package compiles each copy as a
/// module.
fn copy_sources(root: &Path, to: &Path) -> Result<(), String> {
    for name in carried_crates() {
        let src = source_folder(root, name);
        for path in files(&src)? {
            let file = path
                .strip_prefix(&src)
                .expect("files lists paths below src");
            crate::files::copy_file(&path, &to.join(CRATES).join(name).join(file))?;
        }
    }
    Ok(())
}

/// `source_folder` returns the folder of the sources of the carried crate `name`.
fn source_folder(root: &Path, name: &str) -> PathBuf {
    root.join(SORT_CRATES)
        .join(format!("sortnet-mlir-{name}"))
        .join("src")
}

/// `release_rust_file` returns the generated Rust text that the package holds under `file`: the
/// bindings of the feature set that the file name names, the two dispatchers of the drop-in sort
/// with their two lists, or the sizes of the padded drop-in sorts. Every one of them comes from
/// the generators of `crate::bindings` read at the release scope, so the package declares exactly
/// the listings that the package carries (design decision D25), and no method exists whose
/// listing is absent. `plan` is the answer of the picker of design decision D21, read from the
/// modelled cycles of the run that wrote the listings that the package stages. The release rule
/// reads that answer too, for the sizes a dispatcher calls.
fn release_rust_file(
    file: &str,
    functions: &[Function],
    plan: &DropInPlan,
) -> Result<String, String> {
    let scope = Scope::Release(plan);
    Ok(match file {
        DISPATCH_RS => bindings::dispatch_rs(functions, scope),
        DISPATCH_STUB_RS => bindings::dispatch_stub_rs(functions, scope),
        KV_DISPATCH_RS => bindings::kv_dispatch_rs(functions, scope),
        KV_DISPATCH_STUB_RS => bindings::kv_dispatch_stub_rs(),
        PADDED_SORTS_RS => bindings::padded_sorts_rs(functions),
        _ => {
            let name = Path::new(file).file_stem().and_then(|stem| stem.to_str());
            let feature_set = feature_set_named(name.unwrap_or_default())?;
            bindings::feature_set_rs(functions, feature_set, scope)
        }
    })
}

/// The workspace lock file, which cargo re-writes during a package build. While the staged
/// manifest names fewer crates than the checked-in manifest, the build that cargo resolves
/// reaches no crate that the staged manifest leaves out, and the lock file that cargo writes
/// holds no line for such a crate.
const CARGO_LOCK: &str = "Cargo.lock";

/// `save_lock` reads the workspace `Cargo.lock` as the file stands, before a stage or a cargo
/// call can change the file, and gives [`restore_lock`] the text to put back. A lock that cannot
/// be read stops the command before the command stages anything, so every later path holds a
/// copy of the file to write back.
fn save_lock(root: &Path) -> Result<String, String> {
    crate::files::read_file(&root.join(CARGO_LOCK))
}

/// `restore_lock` writes `text`, as [`save_lock`] read the text, back over the workspace
/// `Cargo.lock`. The write puts back the lines of the crates that the staged manifest left out
/// of the resolve.
fn restore_lock(root: &Path, text: &str) -> Result<(), String> {
    crate::files::write_file(text, &root.join(CARGO_LOCK))
}

/// `unstage` removes what `stage` copied, and does nothing when the copies are already gone.
/// `unstage` writes `manifest` back over the `Cargo.toml` that `stage` replaced, when the
/// caller passes the text of a manifest.
fn unstage(crate_dir: &Path, manifest: Option<&str>) -> Result<(), String> {
    let generated = crate_dir.join(GENERATED);
    if generated.exists() {
        crate::files::remove_dir(&generated)?;
    }
    for license in LICENSES {
        let path = crate_dir.join(license);
        if path.exists() {
            crate::files::remove_file(&path)?;
        }
    }
    if let Some(text) = manifest {
        crate::files::write_file(text, &crate_dir.join(MANIFEST))?;
    }
    Ok(())
}

/// `cargo` runs `cargo <subcommand> -p sortnet-mlir <args>` in `root`, with the output of cargo
/// on the terminal.
fn cargo(root: &Path, subcommand: &str, args: &[String]) -> Result<(), String> {
    let status = Command::new(toolchain::cargo())
        .current_dir(root)
        .args([subcommand, "-p", PACKAGE])
        .args(args)
        .status()
        .map_err(|e| format!("cargo does not start: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("cargo {subcommand} failed: {status}"))
    }
}

/// `report` prints the compressed size of the package file cargo wrote, which is what a download
/// from crates.io costs, and refuses a package above [`MAX_PACKAGE_BYTES`].
fn report(target: &Path) -> Result<(), String> {
    let path = crate_file(target);
    let bytes = crate::files::file_size(&path)?;
    within_limit(bytes)?;
    println!("{PACKAGE} package: {}", size_text(bytes));
    Ok(())
}

/// `within_limit` refuses a package of more than [`MAX_PACKAGE_BYTES`] compressed bytes, which
/// crates.io would reject anyway above 10 MiB, and names the size that a reader has to bring
/// down.
fn within_limit(bytes: u64) -> Result<(), String> {
    if bytes <= MAX_PACKAGE_BYTES {
        return Ok(());
    }
    Err(format!(
        "the package takes {}, above the {} MiB this command allows. crates.io refuses a \
         package above 10 MiB, so the package has to hold fewer listings or a smaller copy of \
         a crate.",
        size_text(bytes),
        MAX_PACKAGE_BYTES / (1024 * 1024)
    ))
}

/// `crate_file` returns the path of the file of the package, which cargo writes into the
/// `package` folder of the target directory and names after the package name and the version.
fn crate_file(target: &Path) -> PathBuf {
    target
        .join("package")
        .join(format!("{PACKAGE}-{VERSION}.crate"))
}

/// `remove_crate_file` removes the file of the package that an earlier run left behind, so that
/// `report` cannot count a package cargo never built.
fn remove_crate_file(target: &Path) -> Result<(), String> {
    let path = crate_file(target);
    if path.exists() {
        crate::files::remove_file(&path)?;
    }
    Ok(())
}

/// `size_text` renders a compressed byte count the way a reader compares packages: in the unit
/// that fits the count, with the exact byte count beside the rounded value.
fn size_text(bytes: u64) -> String {
    const MIB: u64 = 1024 * 1024;
    if bytes < MIB {
        format!("{:.1} KiB ({bytes} bytes)", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} MiB ({bytes} bytes)", bytes as f64 / MIB as f64)
    }
}

/// `copy_listings` writes every listing below `from` that the release holds to the matching
/// place below `to`, without the assembler comments that `llc` writes, and returns the stem of
/// every listing file that the folder holds. The release rule answers for the listing that the
/// name of a file states, read at `plan`, the answer of the drop-in picker (design decision
/// D25). A file whose name the catalog does not hold is a file that no function of the build
/// wrote, and the run reports the path of such a file.
fn copy_listings(
    from: &Path,
    to: &Path,
    listings: &Listings,
    plan: &DropInPlan,
) -> Result<BTreeSet<String>, String> {
    let mut stems = BTreeSet::new();
    for path in files(from)? {
        let relative = path
            .strip_prefix(from)
            .expect("files lists paths below from");
        let feature_set = feature_set_of(&path)?;
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(|| format!("{}: it has no file stem", path.display()))?;
        stems.insert(stem.to_string());
        let listing = listings.named(stem, feature_set).ok_or_else(|| {
            format!(
                "{}: its name states no listing of the {} feature set. Run cargo xtask \
                 gen first, or remove the file.",
                path.display(),
                feature_set.name
            )
        })?;
        if !release::holds(listing, plan) {
            continue;
        }
        let text = crate::files::read_file(&path)?;
        crate::files::write_file(
            crate::listing::strip_comments(&text, feature_set.arch),
            &to.join(relative),
        )?;
    }
    Ok(stems)
}

/// The listing files of one folder of `generated/asm/`, as the walk of the folder found the
/// files.
#[derive(Clone)]
struct Folder {
    /// The folder the walk read.
    path: PathBuf,
    /// The CPU feature set the folder names.
    feature_set: &'static FeatureSet,
    /// The stem of every listing file that the folder holds.
    stems: BTreeSet<String>,
}

/// `check_held` fails when the release keeps a listing of a feature set of the package and no
/// staged folder holds the file. The bindings name one method per kept listing and the build
/// script assembles the files that the folders hold, so a kept listing without a file is a method
/// that calls a symbol that nothing defines (design decisions D23 and D25).
fn check_held(listings: &Listings, folders: &[Folder], plan: &DropInPlan) -> Result<(), String> {
    for folder in folders {
        let stand_in = delegate_row(folder.feature_set);
        for listing in listings.held(folder.feature_set, plan) {
            let stem = listing.stem();
            if folder.stems.contains(&stem) {
                continue;
            }
            let other = stand_in.filter(|other| {
                folders.iter().any(|folder| {
                    std::ptr::eq(folder.feature_set, *other)
                        && folder
                            .stems
                            .contains(&listing_name(&listing.symbol(), other))
                })
            });
            if other.is_some() {
                continue;
            }
            return Err(format!(
                "{}: the release keeps this listing of the {} feature set, and the \
                 package of {PACKAGE} holds no file for it. Run cargo xtask gen first.",
                folder.path.join(format!("{stem}.s")).display(),
                folder.feature_set.name
            ));
        }
    }
    Ok(())
}

/// `feature_set_of` returns the CPU feature set of the folder that holds a listing. The folder
/// names the feature set, and the feature set decides the comment marker of the listings,
/// together with the forms and the sizes the release holds.
fn feature_set_of(listing: &Path) -> Result<&'static FeatureSet, String> {
    let folder = listing
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    feature_set_named(folder).map_err(|_| {
        format!(
            "{}: its folder names no CPU feature set of this build. Run cargo xtask \
             gen first, or remove the file.",
            listing.display()
        )
    })
}

/// `feature_set_named` returns the CPU feature set of the build that `name` names.
fn feature_set_named(name: &str) -> Result<&'static FeatureSet, String> {
    FeatureSet::named(name)
        .ok_or_else(|| format!("{name}: no CPU feature set of this build carries that name"))
}

/// `files` returns every file below `dir`.
fn files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    crate::files::files_below(dir, &[]).map_err(|e| format!("{e}. Run cargo xtask gen first."))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::ListingId;

    /// The target beside the host of the test, whose listings the assembler of the host never
    /// assembles.
    const OTHER_TARGET: &str = "x86_64-unknown-linux-gnu";

    /// The packaged manifest names no crate of the repository, because crates.io holds only the
    /// package.
    #[test]
    fn the_packaged_manifest_names_no_crate_of_the_repository() {
        let manifest = "\
[package]
name = \"sortnet-mlir\"

[dependencies]
sortnet-mlir-core = { workspace = true }
sortnet-mlir-avx512 = { workspace = true }
serde = { version = \"1\", features = [\"std\"] }

[target.'cfg(target_arch = \"x86_64\")'.dependencies]
sortnet-mlir-avx2 = { workspace = true }

[dev-dependencies]
sortnet-testkit = { path = \"../../tools/sortnet-testkit\" }
";
        let packaged = packaged_manifest(manifest);
        assert!(
            !packaged.contains("sortnet-mlir-core"),
            "the packaged manifest still names the core"
        );
        assert!(
            !packaged.contains("sortnet-mlir-avx512"),
            "the packaged manifest still names a feature set crate"
        );
        assert!(
            !packaged.contains("sortnet-testkit"),
            "the packaged manifest still names a test-only crate of the repository"
        );
        assert!(
            packaged.contains("serde") && packaged.contains("[dependencies]"),
            "the packaged manifest keeps what no crate of the repository names: {packaged}"
        );
        assert!(
            packaged.ends_with('\n'),
            "the packaged manifest ends the file as the checked-in manifest does"
        );
    }

    /// `unpublished` answers for a dependency line alone: a table header, a comment, a blank
    /// line and the keys of a table name no crate, and a dependency of the repository names one.
    #[test]
    fn only_a_dependency_line_names_a_crate_of_the_repository() {
        for line in [
            "",
            "   ",
            "# sortnet-notes = \"1\"",
            "[dependencies]",
            "[[package]]",
            "version = \"0.1.0\"",
            "serde = { workspace = true }",
        ] {
            assert!(
                !unpublished(line),
                "{line}: it names no crate of the repository"
            );
        }
        for line in [
            "sortnet-mlir-core = { workspace = true }",
            "  sortnet-network = { path = \"../../tools/sortnet-network\" }",
        ] {
            assert!(unpublished(line), "{line}: it is a dependency line");
        }
    }

    /// The command refuses a package above the size limit and accepts a package of the limit, because
    /// crates.io refuses a package above 10 MiB.
    #[test]
    fn a_package_above_the_size_limit_stops_the_command() {
        within_limit(MAX_PACKAGE_BYTES).expect("a package of the limit is a package of the size");
        let error = within_limit(MAX_PACKAGE_BYTES + 1)
            .expect_err("a package above the limit is no package of the size");
        assert!(
            error.contains("10 MiB"),
            "{error} names the limit of crates.io"
        );
        assert!(error.contains("MiB"), "{error} names the size it measured");
    }

    /// `unstage` of a folder that `stage` never wrote leaves the folder alone, which is the state
    /// a command that failed before staging finds.
    #[test]
    fn unstaging_a_folder_without_copies_leaves_it_alone() {
        let root = crate::fixtures::temp_folder("sortnet-package-test", "unstage");
        unstage(&root, None).expect("copies that were never written are already gone");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// `folder_of` answers for the folder of `feature_set` below `generated/asm/`, with the stems
    /// that the test hands it standing for the files a run of `cargo xtask gen` wrote.
    fn folder_of(
        feature_set: &'static FeatureSet,
        stems: impl IntoIterator<Item = String>,
    ) -> Folder {
        Folder {
            path: Path::new(GENERATED).join(ASM).join(feature_set.name),
            feature_set,
            stems: stems.into_iter().collect(),
        }
    }

    /// The answer of the drop-in picker of the run that wrote `generated/`, which is what the
    /// release rule reads for the sizes a dispatcher calls. `cargo xtask package` reads that plan
    /// too, and the arms of the packaged dispatchers state the answer of the plan.
    fn plan() -> &'static DropInPlan {
        crate::fixtures::drop_in_plan()
    }

    /// Every listing that the release keeps at a feature set of the package has a file in the
    /// copies of the package: the bindings name one method per kept listing and the build script
    /// of the package assembles the files that the folder holds, so a kept listing without a
    /// file is a method that calls a symbol that nothing defines.
    #[test]
    fn a_package_holds_a_file_for_every_listing_the_release_keeps() {
        let listings = Listings::built(crate::fixtures::sorts());
        let feature_set = FeatureSet::row("avx512");
        let gone = "sortnet_sort_u32_16_asc_ptr_avx512";
        let complete = folder_of(
            feature_set,
            held_files(crate::fixtures::sorts(), feature_set),
        );
        assert!(
            complete.stems.contains(gone),
            "{gone} is no listing the release keeps at the {} feature set",
            feature_set.name
        );
        check_held(&listings, std::slice::from_ref(&complete), plan())
            .expect("a folder that holds every kept listing is complete");
        let mut missing = complete.clone();
        missing.stems.remove(gone);
        assert_eq!(missing.stems.len(), complete.stems.len() - 1);
        let error = check_held(&listings, std::slice::from_ref(&missing), plan())
            .expect_err("a folder that lost the file of a kept listing is incomplete");
        assert!(error.contains(gone), "{error} names the listing");
        assert!(
            error.contains("cargo xtask gen"),
            "{error} says what to run"
        );
    }

    /// A form of a CPU feature set whose cheaper listing belongs to a second feature set has no
    /// file of its own. The method of the form calls the listing of the second feature set, and
    /// the package holds that file in the folder of the second feature set, where the unit of the
    /// first feature set finds the symbol (design decision D23).
    #[test]
    fn a_listing_that_stands_in_for_a_second_feature_set_needs_no_file_of_its_own() {
        let listings = Listings::built(crate::fixtures::sorts());
        let listed = listed_sorts();
        let sve2 = FeatureSet::row("sve2");
        let neon = delegate_row(sve2).expect("sve2 runs a neon listing");
        let delegated = standing_in_files(&listed, sve2);
        assert!(
            !delegated.is_empty(),
            "no form of the SVE2 feature set stands in for a NEON listing, so the case of \
             design decision D23 is no longer in the catalog"
        );
        let own = folder_of(sve2, held_files(&listed, sve2));
        let stand_in = folder_of(neon, held_files(&listed, neon));
        for stem in &delegated {
            assert!(
                stand_in.stems.contains(stem),
                "the {} folder holds no {stem} that the {} folder stands in with",
                neon.name,
                sve2.name
            );
        }
        check_held(&listings, &[own.clone(), stand_in.clone()], plan())
            .expect("the two folders that hold every kept listing are complete");
        let mut gone = stand_in.clone();
        let lost = delegated.first().expect("a standing-in listing").clone();
        gone.stems.remove(&lost);
        let error = check_held(&listings, &[own, gone], plan())
            .expect_err("a package that lost the standing-in file is incomplete");
        // The error names the listing as the folder of the calling feature set would name it,
        // which is the file the package misses, and not as the standing-in folder names it.
        let name = lost
            .strip_suffix(neon.name)
            .unwrap_or(&lost)
            .trim_end_matches('_');
        assert!(error.contains(name), "{error} names no listing of {name}");
    }

    /// `listed_sorts` returns the value sorts of the fixtures with the listing files of the
    /// standing-in feature set recorded, which is the state a run of `cargo xtask gen` leaves the
    /// catalog in, and what decides which forms of a feature set have a file of their own.
    fn listed_sorts() -> Vec<Function> {
        let caller = generation::calling_row().expect("a feature set runs a listing of another");
        let folder = crate::repository_root()
            .join(GENERATED)
            .join(ASM)
            .join(caller.name);
        let files = files(&folder).expect("cargo xtask gen wrote the listings of the feature set");
        generation::with_own_listings(crate::fixtures::sorts(), &files)
    }

    /// `held_files` returns the stem of every listing file that a run of `cargo xtask gen` writes
    /// into the folder of `feature_set`: one file per kept listing whose form the feature set runs
    /// with a listing of its own.
    fn held_files(functions: &[Function], feature_set: &'static FeatureSet) -> Vec<String> {
        files_of(functions, feature_set, true)
    }

    /// `standing_in_files` returns the stem of the file of every kept listing of `feature_set`
    /// that a second feature set provides, whose listing the method runs in place of a listing of
    /// the first (design decision D23).
    fn standing_in_files(functions: &[Function], feature_set: &'static FeatureSet) -> Vec<String> {
        files_of(functions, feature_set, false)
    }

    /// `files_of` returns the stem of every kept listing of `feature_set` whose listing the row of
    /// the feature set itself runs, for `want`, or the row of the second feature set runs, for
    /// `!want`.
    fn files_of(
        functions: &[Function],
        feature_set: &'static FeatureSet,
        want: bool,
    ) -> Vec<String> {
        let mut stems = Vec::new();
        for function in functions {
            for form in function.forms(feature_set) {
                let Some(listing) = ListingId::of_function(function, form, feature_set) else {
                    continue;
                };
                if !release::holds(&listing, plan()) {
                    continue;
                }
                let row = generation::listing_row(function, form, feature_set);
                if std::ptr::eq(row, feature_set) == want {
                    stems.push(listing_name(&listing.symbol(), row));
                }
            }
        }
        stems
    }

    /// The stamp that goes beside the generated files of a package and names the crate version of
    /// the run that wrote the files. The build script of the package reads the stamp before the
    /// build script copies a listing (design decision D25).
    const STAMP: &str = "generated/rust/version.txt";

    /// `packaged_files` returns the files that have to lie inside the `.crate` file, as paths
    /// from the crate folder: the README that the `Cargo.toml` of the package names, the license
    /// file, the build script, and what [`stage`] writes under `generated/`: the copies of the
    /// sources of the crates of the family, the bindings, the stamp of the run that wrote the
    /// bindings, and one listing of every folder that [`stage`] copies. The listings come from
    /// the rule that [`stage`] reads, so the check answers for a file that the package really
    /// holds.
    fn packaged_files(root: &Path) -> Vec<String> {
        let mut carried = vec![
            "README.md".to_string(),
            "LICENSE-MIT".to_string(),
            "build.rs".to_string(),
        ];
        for file in packaged_rust_files() {
            carried.push(format!("{GENERATED}/{file}"));
        }
        carried.push(STAMP.to_string());
        for name in carried_crates() {
            let src = source_folder(root, name);
            for path in files(&src).expect("every carried crate holds a source folder") {
                let file = path
                    .strip_prefix(&src)
                    .expect("files lists paths below src");
                let file = crate::shown(file);
                carried.push(format!("{GENERATED}/{CRATES}/{name}/{file}"));
            }
        }
        let listed = listed_sorts();
        for feature_set in release::packaged_feature_sets() {
            for stem in held_files(&listed, feature_set) {
                carried.push(format!("{GENERATED}/{ASM}/{}/{stem}.s", feature_set.name));
            }
        }
        carried
    }

    /// `include_list` returns the `include` list of the package's `Cargo.toml`, which is the list
    /// that decides which files of the crate folder reach the `.crate` file.
    fn include_list(root: &Path) -> Vec<String> {
        let path = root.join(PACKAGE_DIR).join("Cargo.toml");
        let text = crate::files::read_file(&path).expect("the package has a Cargo.toml");
        let header = text
            .lines()
            .position(|line| line.trim_end() == "include = [")
            .unwrap_or_else(|| panic!("{}: it names no include list", path.display()));
        text.lines()
            .skip(header + 1)
            .take_while(|line| line.trim_end() != "]")
            .filter_map(|line| line.split('"').nth(1).map(str::to_string))
            .collect()
    }

    /// `reaches` tells whether one `include` pattern carries `path`. Pattern and path name parts
    /// with `/` between the parts. `**` stands for any number of folders, none included, and `*`
    /// for any run of characters inside one name, which is all that the patterns of the package
    /// use.
    fn reaches(pattern: &str, path: &str) -> bool {
        reaches_parts(
            &pattern.split('/').collect::<Vec<_>>(),
            &path.split('/').collect::<Vec<_>>(),
        )
    }

    /// `reaches_parts` matches the pattern parts against the path parts, one part each, except a
    /// `**`, which takes any number of path parts.
    fn reaches_parts(pattern: &[&str], path: &[&str]) -> bool {
        match pattern.split_first() {
            None => path.is_empty(),
            Some((first, rest)) if *first == "**" => {
                reaches_parts(rest, path)
                    || (!path.is_empty() && reaches_parts(pattern, &path[1..]))
            }
            Some((first, rest)) => {
                !path.is_empty() && one_name(first, path[0]) && reaches_parts(rest, &path[1..])
            }
        }
    }

    /// `one_name` tells whether one pattern part names `name`, where a single `*` stands for any
    /// run of characters inside the name.
    fn one_name(pattern: &str, name: &str) -> bool {
        match pattern.split_once('*') {
            None => pattern == name,
            Some((head, tail)) => {
                name.starts_with(head)
                    && name.ends_with(tail)
                    && name.len() >= head.len() + tail.len()
            }
        }
    }

    /// The package carries every file that the build script of the package reads, and every file
    /// that a module of the package compiles. Cargo writes a file of a crate into the `.crate`
    /// file only when the `include` list of that crate reaches the file, so a file that
    /// [`stage`] writes and the list leaves out never reaches a user, and the build of a program
    /// that depends on the released crate stops on the missing file.
    #[test]
    fn a_package_carries_every_file_its_build_script_reads() {
        let root = crate::repository_root();
        let includes = include_list(&root);
        assert!(
            !includes.is_empty(),
            "the Cargo.toml of the package names no include list, so cargo would write a \
             package of every file its crate folder holds"
        );
        let mut missing = Vec::new();
        for file in packaged_files(&root) {
            if !includes.iter().any(|pattern| reaches(pattern, &file)) {
                missing.push(format!(
                    "its include list holds no pattern that reaches {file}, so the .crate file \
                     carries no {file} for the build of a program that depends on the package to \
                     read"
                ));
            }
        }
        assert!(
            missing.is_empty(),
            "the package leaves out a file its build reads:\n{}",
            missing.join("\n")
        );
    }

    /// A pattern of an `include` list reaches the files that the pattern covers and no others:
    /// `**` takes the folders between, `*` stays inside one name, and the feature set that a
    /// pattern names is the only feature set the pattern reaches.
    #[test]
    fn an_include_pattern_reaches_the_files_it_names() {
        let avx2 = "generated/asm/avx2/**/*.s";
        assert!(
            reaches(avx2, "generated/asm/avx2/sortnet_sort_u32_16_asc_avx2.s"),
            "** takes no folder at all, as the listings of a feature set lie in one"
        );
        assert!(
            !reaches(avx2, "generated/asm/sve2/sortnet_sort_u32_16_asc_sve2.s"),
            "a pattern reaches the feature set it names alone"
        );
        assert!(
            !reaches(avx2, "generated/asm/avx2/sortnet_sort_u32_16_asc_avx2.rs"),
            "a listing pattern leaves a Rust file out"
        );
        assert!(
            !reaches(
                "generated/crates/**/*.rs",
                "generated/crates/avx2/sortnet_sort_u32_16_asc_avx2.s"
            ),
            "a source pattern leaves a listing out"
        );
        assert!(reaches(
            "generated/crates/avx2/lib.rs",
            "generated/crates/avx2/lib.rs"
        ));
        assert!(reaches(
            "generated/rust/dispatch.rs",
            "generated/rust/dispatch.rs"
        ));
        assert!(
            !reaches(
                "generated/rust/dispatch.rs",
                "generated/rust/dispatch_stub.rs"
            ),
            "an exact pattern reaches its one file"
        );
        assert!(reaches("generated/rust/*.rs", "generated/rust/avx2.rs"));
        assert!(
            !reaches("generated/rust/*.rs", "generated/rust/asm/avx2.rs"),
            "* stays inside one name"
        );
    }

    /// `lock_of` renders the text of a `Cargo.lock` that holds one `[[package]]` row per name,
    /// each at the version the workspace gives every crate of the family.
    fn lock_of(names: &[&str]) -> String {
        let mut text = String::from(
            "# This file is automatically @generated by Cargo.\n\
             # It is not intended for manual editing.\n\
             version = 6\n",
        );
        for name in names {
            text.push_str(&format!(
                "\n[[package]]\nname = \"{name}\"\nversion = \"0.1.0\"\n"
            ));
        }
        text
    }

    /// `rows` counts the `[[package]]` rows of the lock file below `root`.
    fn rows(root: &Path) -> usize {
        crate::files::read_file(&root.join(CARGO_LOCK))
            .expect("the folder holds the lock file")
            .matches("[[package]]")
            .count()
    }

    /// The lock that a package build writes back is the lock that the build read: every row of
    /// every crate, the bytes of each line, and the line feed that ends the file. The staged
    /// manifest names fewer crates than the checked-in manifest, and the lock that cargo writes
    /// for that resolve leaves rows out, so the restore has to be exact for `git status` to stay
    /// quiet about the file.
    #[test]
    fn a_saved_lock_comes_back_as_the_file_stood() {
        let root = crate::fixtures::temp_folder("sortnet-package-test", "lock");
        let full = lock_of(&["sortnet-mlir", "sortnet-mlir-core", "sortnet-mlir-sve2"]);
        let narrow = lock_of(&["sortnet-mlir"]);
        crate::files::write_file(&full, &root.join(CARGO_LOCK)).expect("the folder is writable");
        let saved = save_lock(&root).expect("the folder holds the lock file");
        crate::files::write_file(&narrow, &root.join(CARGO_LOCK)).expect("a narrower lock goes in");
        assert_eq!(rows(&root), 1, "the narrower lock holds no row of a crate");
        restore_lock(&root, &saved).expect("the lock file is writable");
        let text =
            crate::files::read_file(&root.join(CARGO_LOCK)).expect("the restore wrote the file");
        assert_eq!(text, full, "the lock comes back byte for byte");
        assert_eq!(
            rows(&root),
            3,
            "the two crates the resolve left out stand in the lock again"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The packaged copies of the listings assemble and run. `stage` writes the copies into the
    /// folder of the package, the build script of the package prefers the crate folder over the
    /// root folder, and the compiler then reads the stripped text. The test cleans the package
    /// first: a build that is up to date would not read the copies at all. The test builds the
    /// package once per target, so `cargo test` leaves the test out. Run the test after
    /// `cargo xtask gen`, which makes the listings that the test copies:
    /// `cargo test -p xtask -- --ignored --nocapture`.
    ///
    /// Before anything builds, the test asks cargo for the file list of the package, so a copy
    /// that lies in the crate folder and stays out of the package is a failure that the test
    /// reports, rather than a build that never saw the file.
    ///
    /// Both targets only build. The packaged manifest names no crate of the repository, so the
    /// package holds no dev-dependency and no test target of its own; the tests of the repository
    /// cover the whole catalogue, which holds the top-k, merge and multi sorts and the listings of
    /// the two feature sets of the 16-bit float compare, none of which a package carries (design
    /// decision D25). What the test checks is what a package really carries: the listings of the
    /// package assemble, the bindings of the package compile, and the library of the package links
    /// against the assembled code of both instruction sets.
    #[test]
    #[ignore = "builds the package once per target, so cargo test leaves it out"]
    fn the_packaged_copies_of_the_listings_assemble_and_run() {
        let root = crate::repository_root();
        let catalog =
            generation::catalog_functions(&root).expect("cargo xtask gen made the catalog");
        let cycles = generation::modelled_cycles_of_last_run()
            .expect("cargo xtask gen wrote the instruction counts of the listings");
        let plan = DropInPlan::of(&catalog, &cycles)
            .expect("every masked listing of the catalog holds a modelled row");
        let (functions, listings) = package_catalog(&root, catalog, &plan)
            .expect("the folder of the standing-in feature set holds its listings");
        // The builds run in a target folder of the test's own, because the test runs
        // under `cargo test`, and `cargo test` holds the lock of the folder that the
        // environment names.
        let target = crate::target_dir(&root).join("package-test");
        let target_dir = format!("--target-dir={}", crate::shown(&target));
        // The builds rewrite the workspace lock while the staged manifest is in place, so the
        // copy that goes back is the copy read here.
        let lock = save_lock(&root).expect("the workspace holds its Cargo.lock");
        let crate_dir = root.join(PACKAGE_DIR);
        let manifest =
            crate::files::read_file(&crate_dir.join(MANIFEST)).expect("the package has one");
        let built = stage(&root, &crate_dir, &manifest, &functions, &listings, &plan)
            .and_then(|()| staged_reaches_the_package(&root))
            .and_then(|()| build(&root, &target_dir, &host_target()))
            .and_then(|()| {
                let other = OTHER_TARGET;
                if other == host_target() || !installed(other) {
                    return Ok(());
                }
                build(&root, &target_dir, other)
            });
        let removed = unstage(&crate_dir, Some(&manifest)).and(restore_lock(&root, &lock));
        built
            .and(removed)
            .expect("the packaged listings assemble and run");
    }

    /// `build` cleans the package and builds its library for `target`, which is what makes the
    /// build read the copies that `stage` wrote again.
    fn build(root: &Path, target_dir: &str, target: &str) -> Result<(), String> {
        let target = format!("--target={target}");
        cargo(root, "clean", &[target_dir.to_string(), target.clone()])?;
        cargo(
            root,
            "build",
            &[
                target_dir.to_string(),
                target,
                "--lib".to_string(),
                "--release".to_string(),
            ],
        )
    }

    /// `host_target` returns the target triple of the machine that runs the test, which is the
    /// target whose listings the assembler of the machine assembles.
    fn host_target() -> String {
        let text = run_command(Path::new("rustc"), &["-vV"], b"", None).expect("rustc runs here");
        text.lines()
            .find_map(|line| line.strip_prefix("host: "))
            .map(str::to_string)
            .expect("rustc names the host target")
    }

    /// `installed` tells whether the machine holds the standard library of `target`, which is the
    /// folder that rustc's own sysroot names for the target.
    fn installed(target: &str) -> bool {
        let sysroot = run_command(Path::new("rustc"), &["--print", "sysroot"], b"", None)
            .expect("rustc runs here");
        Path::new(sysroot.trim())
            .join("lib")
            .join("rustlib")
            .join(target)
            .join("lib")
            .is_dir()
    }

    /// `staged_reaches_the_package` fails when a file that `stage` wrote into the crate folder is
    /// no part of the package that cargo would write from the folder, which the `include` list of
    /// the crate decides (design decision D20). The build script and the modules of the package
    /// read the staged files, so a file that stays behind here is missing from every build of
    /// every program that depends on the released crate.
    fn staged_reaches_the_package(root: &Path) -> Result<(), String> {
        let crate_dir = root.join(PACKAGE_DIR);
        let staged = staged_files(&crate_dir)?;
        if staged.is_empty() {
            return Err(format!(
                "{PACKAGE}: staging wrote no copy into its crate folder. Run cargo xtask gen \
                 first"
            ));
        }
        let listed = package_list(root)?;
        for file in staged {
            if !listed.contains(&file) {
                return Err(format!(
                    "{PACKAGE}: {file} lies in the crate folder and is no part of the package, \
                     so the build of a program that depends on the released package cannot read \
                     it"
                ));
            }
        }
        Ok(())
    }

    /// `staged_files` returns the files `stage` writes into a crate folder, as paths from the
    /// folder with `/` between the parts of a path: the copies under `generated/` and the license
    /// file beside `Cargo.toml`.
    fn staged_files(crate_dir: &Path) -> Result<Vec<String>, String> {
        let generated = crate_dir.join(GENERATED);
        let mut files: Vec<String> = if generated.is_dir() {
            files(&generated)?
                .into_iter()
                .map(|path| {
                    crate::shown(
                        path.strip_prefix(crate_dir)
                            .expect("files lists the paths below the crate folder"),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        files.extend(
            LICENSES
                .iter()
                .filter(|license| crate_dir.join(license).is_file())
                .map(|license| (*license).to_string()),
        );
        files.sort();
        Ok(files)
    }

    /// `package_list` asks cargo for the file list that cargo writes into the `.crate` file of the
    /// package. The copies that `stage` left in the crate folder are files that git does not
    /// track, so the call gets `--allow-dirty`, the flag that `run` also passes. Cargo names the
    /// parts of a path with `\` on Windows and with `/` elsewhere, and the list comes back with
    /// `/` either way.
    fn package_list(root: &Path) -> Result<Vec<String>, String> {
        let target = crate::target_dir(root).join("package-test");
        let text = run_command(
            &toolchain::cargo(),
            &[
                "package",
                "-p",
                PACKAGE,
                "--list",
                "--allow-dirty",
                &format!("--target-dir={}", crate::shown(&target)),
            ],
            b"",
            Some(root),
        )?;
        Ok(text.lines().map(|line| line.replace('\\', "/")).collect())
    }
}
