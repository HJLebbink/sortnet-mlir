//! `cargo xtask package` builds the packages of the sort-function crates for
//! crates.io. The `--publish` option publishes the packages (design decision
//! D20).
//!
//! The crates read listings from `generated/` at the repository root, and a
//! package holds only the files inside the folder of that crate. So the command
//! regenerates every file, copies into each crate folder the listings and the
//! bindings of that crate alone and the license files, runs `cargo package` or
//! `cargo publish` over the crates in publish order, and removes the copies
//! again. Publish order means the core first, then the single CPU feature set,
//! then `sortnet-mlir`, because a package can only go up once the packages that
//! the package depends on are up. The copies never stay behind, because a build
//! script prefers a copy in the crate folder over the root folder, and a stale
//! copy would hide a newer `cargo xtask gen` run.
//!
//! A package holds the drop-in sorts of the first release and nothing else: the
//! masked listings of the single CPU feature set that runs the drop-in sorts, of
//! every element type that feature set builds, in both orders, and the masked
//! key-value listings of the six pairs the drop-in key-value sort covers
//! (design decision D25). No other feature set runs a listing the release keeps,
//! so the command packages no crate of the other six feature sets, and the
//! manifest of the drop-in crate names none of the other six either. A program
//! that depends on a released crate resolves every dependency that crate names,
//! whether or not crates.io holds the dependency. A test holds the command to
//! the three packages, so a package that gains a listing or a crate outside the
//! scope fails.
//!
//! A package holds no listing that the crate of the package does not assemble.
//! The bindings of a crate name the listings that the folder of that crate holds
//! and no others, which is what lets a package carry no `cfg` switch to hide a
//! method whose listing is absent.
//!
//! A package holds the selection design decision D25 names, and [`release`]
//! answers whether a listing belongs to the selection. The command applies that
//! answer twice, to the copied listings and to the written bindings, so a package
//! holds no method whose listing is absent and needs no `cfg` switch to hide an
//! absent listing. What the command leaves out stays reachable: `cargo xtask gen`
//! writes every listing into `generated/` at the root of the repository, and a
//! program that needs a left out listing depends by path on the crates of a
//! checkout that ran the generator, whose build scripts read that folder. The
//! README of the crate gives the steps.
//!
//! The copies of the listings carry no assembler comment (design decision D20).
//! `llc` writes the assembler comments for the reader of a listing in
//! `generated/`, and the comments are a third of the listing text and a sixth of
//! the compressed package. An assembler comment cannot change an instruction, so
//! the package loses nothing a compiler needs.
//!
//! Cargo puts a file of a crate folder into the `.crate` file only when the
//! `include` list of that crate reaches the file. The list therefore has to name
//! every file [`stage`] writes: the listings, the bindings, the stamp of the run
//! that wrote the listings, and the license files, beside the build script that
//! reads the copies. A file the list leaves out stays in the repository, and the
//! build script of the first crate cargo compiles in a program that depends on
//! the released crate stops on the missing file.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::bindings::{self, DropInPlan};
use crate::catalog::Function;
use crate::generation::{self, FeatureSet};
use crate::make_parents;
use crate::release::{self, Listings};
use crate::toolchain::run_command;

/// The generated files the packages need, relative to `generated/`.
const ASM: &str = "asm";
/// The generated Rust files the packages need, relative to `generated/`.
const RUST: &str = "rust";
/// The line that names the version the run wrote the generated files at. The
/// build script of a crate compares the stamp version with the version of that
/// crate. The stamp goes with the generated files a package copies, because a
/// package whose stamp says another version does not build (design decision D25).
const VERSION_TXT: &str = "version.txt";
/// The folder of the generated files, relative to the repository root.
const GENERATED: &str = "generated";
/// The license files at the repository root that every package carries.
const LICENSES: [&str; 1] = ["LICENSE-MIT"];
/// The version every package of the family carries, taken from the workspace.
/// Cargo names the `.crate` file after the package name and the version.
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// One crate that goes to crates.io: the package name, the crate folder, and the
/// generated files that the build script of the crate needs. The generated files
/// go into the crate folder while cargo packages the crate.
struct Crate {
    package: &'static str,
    dir: &'static str,
    /// The [`FeatureSet::name`] of each CPU feature set whose every listing the
    /// crate assembles into the compilation unit of that crate.
    feature_sets: &'static [&'static str],
    /// The generated Rust files that the build script of the crate copies into
    /// `OUT_DIR`.
    rust: &'static [&'static str],
    /// Whether the packaged manifest drops the dependency lines of the crates of
    /// the family that no package of the run carries. A feature set crate depends
    /// on the core alone and keeps the manifest as written; the drop-in crate
    /// re-exports the tokens of every feature set of the instruction set of the
    /// drop-in crate, so the manifest of the drop-in crate may only name the
    /// crates the run publishes.
    published_only: bool,
}

/// Every package of the release, in publish order: the core first, because every
/// other crate depends on the core; then the single CPU feature set whose
/// listings the drop-in sorts call; and `sortnet-mlir` last, because
/// `sortnet-mlir` depends on both (design decisions D20 and D25). The release
/// holds the drop-in sorts alone, so the release publishes no crate of a feature
/// set that the drop-in sorts never call. The repository still builds, tests and
/// generates every other feature set, and a program that wants a crate of an
/// unpublished feature set works in the repository, where every crate of the
/// family is a path dependency.
const CRATES: [Crate; 3] = [
    Crate {
        package: "sortnet-mlir-core",
        dir: "crates/sort-functions/sortnet-mlir-core",
        feature_sets: &[],
        rust: &[],
        published_only: false,
    },
    Crate {
        package: "sortnet-mlir-avx512",
        dir: "crates/sort-functions/sortnet-mlir-avx512",
        feature_sets: &["avx512"],
        rust: &["rust/avx512.rs"],
        published_only: false,
    },
    Crate {
        package: "sortnet-mlir",
        dir: "crates/sort-functions/sortnet-mlir",
        feature_sets: &[],
        rust: &[
            "rust/dispatch.rs",
            "rust/dispatch_stub.rs",
            "rust/kv_dispatch.rs",
            "rust/kv_dispatch_stub.rs",
        ],
        published_only: true,
    },
];

/// `packaged_manifest` returns the `Cargo.toml` text that cargo writes a package
/// from: the manifest of a crate folder without the dependency lines of the
/// crates that no package of the run carries. A manifest may not name a crate
/// that crates.io does not hold, because a program that depends on the released
/// crate resolves every dependency of the dependencies of that program, and an
/// unpublished name stops the resolution. The `include` list cannot drop a
/// dependency: the `include` list decides which files reach the package, not what
/// the manifest of the package may name.
///
/// `unpublished` answers for a single line of the manifest, which lets a test
/// check the filtering without a file system.
fn packaged_manifest(text: &str, unpublished: impl Fn(&str) -> bool) -> String {
    let lines: Vec<&str> = text.lines().filter(|line| !unpublished(line)).collect();
    let mut kept = lines.join("\n");
    if text.ends_with('\n') {
        kept.push('\n');
    }
    kept
}

/// `unpublished` tells whether `line` is a dependency on a crate of the family that
/// no package of the run carries.
fn unpublished(line: &str) -> bool {
    family_crate(line).is_some_and(|name| !CRATES.iter().any(|package| package.package == name))
}

/// `family_crate` returns the name of the crate of the family that `line` names,
/// when `line` names a crate of the family. A dependency line names the crate of
/// the dependency as the first word of the line; a table header, a comment and a
/// blank line name no crate.
fn family_crate(line: &str) -> Option<&str> {
    let name = line
        .trim()
        .split([' ', '=', '{'])
        .next()
        .filter(|name| !name.is_empty() && !name.starts_with(['#', '[']))?;
    let family = name == "sortnet-mlir"
        || name == "sortnet-mlir-core"
        || generation::FEATURE_SETS
            .iter()
            .any(|feature_set| name == format!("sortnet-mlir-{}", feature_set.name));
    family.then_some(name)
}

/// The options of `cargo xtask package`. `--publish` publishes instead of only
/// building; `--allow-dirty` skips the clean check; every flag after `--` goes
/// to `cargo package` or `cargo publish` unchanged, such as `--dry-run`.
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
    /// The folder of the LLVM and MLIR toolchain, shared with every command that
    /// runs a tool of the toolchain. The `gen` run of a package build reads the
    /// listings with the tools of the toolchain.
    #[command(flatten)]
    llvm: crate::cli::LlvmRoot,
    /// The folder of the CUDA toolkit, shared with every command that locates the
    /// toolkit. The `gen` run of a package build asks the CUDA tools what each
    /// kernel costs.
    #[command(flatten)]
    cuda: crate::cli::CudaHome,
}

/// `run` regenerates the files and runs `cargo package` over every crate of the
/// family, or `cargo publish` with `--publish`, and reports the compressed size
/// of every package.
///
/// Cargo counts the copies as uncommitted changes, so cargo always gets
/// `--allow-dirty`. Instead, `run` refuses a repository with uncommitted changes
/// after `gen`, unless the caller passes `--allow-dirty`. A package therefore
/// holds committed code and up-to-date listings.
///
/// Cargo also always gets `--no-verify`, which skips the build of the packaged
/// copy that cargo would otherwise check: the copy holds no copy of the crate
/// that the copy depends on, so that build would have to fetch the dependency
/// from crates.io, where nothing is until the first release. The ignored test of
/// the module builds the staged copies instead.
///
/// Cargo re-resolves the workspace `Cargo.lock` while a staged manifest names
/// fewer crates than the checked-in manifest, and the lock file that cargo writes
/// holds no line of a crate that the staged manifest leaves out. `run` therefore
/// reads the lock before the first stage and writes the saved text back with the
/// manifests, on every path out of the loop, so the command leaves the lock file
/// unchanged.
///
/// A `cargo package` also gets the registry name of every crate of the family
/// pointed at the folder of that crate, which is what lets a crate of the family
/// depend on a second crate of the family before either is published.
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
    if !args.publish {
        cargo_args.extend(family_patches());
    }
    cargo_args.extend(
        args.cargo
            .iter()
            .filter(|arg| **arg != "--allow-dirty" && **arg != "--no-verify")
            .cloned(),
    );
    let target = crate::target_dir(root);
    // The catalog of the run and the listings that the run wrote at the feature
    // set of the package decide what the bindings of each package declare, the two
    // facts that a run of `cargo xtask gen` also reads.
    let catalog = generation::catalog_functions(root)?;
    // The picker of design decision D21 compares the modelled cycles of the run
    // that wrote the listings, so the package picks a size as that run picked the
    // size. The answer of that picker is also what the release rule reads for the
    // sizes a dispatcher calls, so the package carries a masked listing exactly
    // where a dispatcher of the package calls the listing (design decision D25).
    let cycles = generation::modelled_cycles_of_last_run()?;
    let plan = DropInPlan::of(&catalog, &cycles)?;
    let (functions, listings) = package_catalog(catalog, &plan);
    let lock = save_lock(root)?;
    // `run` reads the manifests that `stage` replaces before the first stage too, so
    // every path out of the loop holds the text to write back.
    let manifests = CRATES
        .iter()
        .map(|package| save_manifest(&root.join(package.dir), package))
        .collect::<Result<Vec<Option<String>>, String>>()?;
    for (package, manifest) in CRATES.iter().zip(&manifests) {
        let crate_dir = root.join(package.dir);
        let result = stage(
            root,
            &crate_dir,
            package,
            manifest.as_deref(),
            &functions,
            &listings,
            &plan,
        )
        .and_then(|()| cargo(root, subcommand, package, &cargo_args));
        // The copies, the manifest and the lock go back even when staging or cargo failed.
        let removed = unstage(&crate_dir, manifest.as_deref()).and(restore_lock(root, &lock));
        result.and(removed)?;
        report(&target, package)?;
    }
    Ok(())
}

/// `package_catalog` returns the two catalog facts that a package reads: the
/// functions with a listing the release keeps, whose bindings the run writes, and
/// the name of every listing that the family builds, which lets the walk of a
/// folder account for every file the walk finds and for every listing the walk
/// must find. A single build answers both, because a build reads every network of
/// `data/` and proves every merge of the family again. `plan`, the answer of the
/// drop-in picker, is the third fact that the release rule reads, so the kept
/// functions are the functions of the kept listings (design decision D25).
fn package_catalog(catalog: Vec<Function>, plan: &DropInPlan) -> (Vec<Function>, Listings) {
    let listings = Listings::built(&catalog);
    let functions = catalog
        .into_iter()
        .filter(|function| release::holds_any(function, plan))
        .collect();
    (functions, listings)
}

/// `family_patches` returns the cargo arguments that point the registry name of
/// every crate of the family at the folder of that crate. The package of a crate
/// has to resolve the crate that the package depends on by name and version,
/// which cargo would otherwise ask crates.io for, where nothing is before the
/// first release. The argument changes no package: cargo writes a path dependency
/// into a package as a dependency on a name and a version anyway.
///
/// `cargo publish` does not get the patch arguments, because a package may only go
/// up once the packages that the package depends on are up, and then cargo has to
/// find the dependencies in the registry or the release is wrong.
fn family_patches() -> Vec<String> {
    let mut args = Vec::new();
    for package in CRATES.iter() {
        args.push("--config".to_string());
        args.push(format!(
            "patch.crates-io.{}.path=\"{}\"",
            package.package, package.dir
        ));
    }
    args
}

/// `clean` fails when git reports a change that is not committed, which
/// includes a checked-in listing that `gen` has just changed.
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

/// The dispatchers of the drop-in sort, which `crates/sort-functions/sortnet-mlir/src/dropin.rs`
/// includes (design decision D21).
const DISPATCH_RS: &str = "rust/dispatch.rs";
/// The element list of the drop-in sort, which the package carries beside the
/// dispatchers that name the elements (design decision D21).
const DISPATCH_STUB_RS: &str = "rust/dispatch_stub.rs";
/// The dispatchers of the key-value drop-in sort, which
/// `crates/sort-functions/sortnet-mlir/src/kvdropin.rs` includes (design decision
/// D21).
const KV_DISPATCH_RS: &str = "rust/kv_dispatch.rs";
/// The pair list of the key-value drop-in sort, which the package carries beside
/// the dispatchers that name the pairs (design decision D21).
const KV_DISPATCH_STUB_RS: &str = "rust/kv_dispatch_stub.rs";

/// `stage` copies the generated listings a crate assembles and the license files
/// into the crate folder, and writes the generated Rust files of the package. The
/// copied listings carry no assembler comment, and only the listings that the
/// release holds get copied at all (design decision D25). The bindings name the
/// listings that the folder holds and no others, which is why the packaged crate
/// needs no `cfg` to leave out a method. `stage` stops on a file whose name no
/// listing of the catalog has, and on a listing the release keeps whose file a
/// folder does not hold.
///
/// `manifest` is the text of the `Cargo.toml` of a crate whose manifest may only
/// name the packages of the run, as [`save_manifest`] read the text, and `None`
/// for every other crate. `stage` writes the packaged manifest from that text,
/// and `unstage` writes the saved text back, which puts the crate folder back as
/// `stage` found the folder.
fn stage(
    root: &Path,
    crate_dir: &Path,
    package: &Crate,
    manifest: Option<&str>,
    functions: &[Function],
    listings: &Listings,
    plan: &DropInPlan,
) -> Result<(), String> {
    let from = root.join(GENERATED);
    let to = crate_dir.join(GENERATED);
    unstage(crate_dir, None)?;
    let mut folders: Vec<Folder> = Vec::new();
    for &name in package.feature_sets {
        let feature_set = FeatureSet::row(name);
        let feature_set_dir = from.join(ASM).join(feature_set.name);
        let stems = copy_listings(
            &feature_set_dir,
            &to.join(ASM).join(feature_set.name),
            listings,
            plan,
        )?;
        folders.push(Folder {
            path: feature_set_dir,
            feature_set,
            stems,
        });
    }
    check_held(listings, package, &folders, plan)?;
    // The formatter of the generated Rust reads every one of the files, so the
    // files go through the cached route a run of `cargo xtask gen` takes, on the
    // formatter threads of the generator.
    let files = package
        .rust
        .iter()
        .map(|file| Ok((to.join(file), release_rust_file(file, functions, plan)?)))
        .collect::<Result<Vec<(PathBuf, String)>, String>>()?;
    generation::format_package_files(root, &files)?;
    if !package.rust.is_empty() {
        // The stamp of the run that wrote the files above, which the build script
        // of the crate reads beside the generated Rust files.
        copy(
            &from.join(RUST).join(VERSION_TXT),
            &to.join(RUST).join(VERSION_TXT),
        )?;
    }
    for license in LICENSES {
        copy(&root.join(license), &crate_dir.join(license))?;
    }
    if let Some(text) = manifest {
        let packaged = packaged_manifest(text, unpublished);
        if packaged != text {
            crate::write_file(packaged, &crate_dir.join("Cargo.toml"))?;
        }
    }
    Ok(())
}

/// `save_manifest` reads the `Cargo.toml` of a crate whose manifest may only name
/// the packages of the run, before [`stage`] replaces the file, and gives
/// [`unstage`] the text to put back. `save_manifest` reads nothing for every other
/// crate, whose manifest a package build leaves unchanged.
fn save_manifest(crate_dir: &Path, package: &Crate) -> Result<Option<String>, String> {
    if !package.published_only {
        return Ok(None);
    }
    crate::read_file(&crate_dir.join("Cargo.toml")).map(Some)
}

/// `release_rust_file` returns the generated Rust text that the package holds
/// under `file`: the bindings of the feature set that the file name names, or the
/// dispatchers of the drop-in sort. Both come from the generators of
/// `crate::bindings` read at the release scope. A package therefore declares
/// exactly the listings that the package carries (design decision D25), and no
/// method exists whose listing is absent. `plan` is the answer of the picker of
/// design decision D21, read from the modelled cycles of the run that wrote the
/// listings that the package stages. The release rule reads that answer too, for
/// the sizes a dispatcher calls. The pair list of the key-value drop-in sort is
/// the single file a package carries whole: the two key-value sort functions
/// belong to the public API of the crate there too.
fn release_rust_file(
    file: &str,
    functions: &[Function],
    plan: &DropInPlan,
) -> Result<String, String> {
    if file == DISPATCH_RS {
        return Ok(bindings::release_dispatch_rs(functions, plan));
    }
    if file == DISPATCH_STUB_RS {
        return Ok(bindings::release_dispatch_stub_rs(functions, plan));
    }
    if file == KV_DISPATCH_RS {
        return Ok(bindings::release_kv_dispatch_rs(functions, plan));
    }
    if file == KV_DISPATCH_STUB_RS {
        return Ok(bindings::kv_dispatch_stub_rs());
    }
    let name = file
        .strip_prefix(&format!("{RUST}/"))
        .and_then(|name| name.strip_suffix(".rs"))
        .ok_or_else(|| format!("{file}: no generated Rust file of a crate of the family"))?;
    Ok(bindings::release_feature_set_rs(
        functions,
        feature_set_named(name)?,
        plan,
    ))
}

/// `unstage` removes what `stage` copied, and does nothing when the copies are
/// already gone. `unstage` writes `manifest`, the text that [`save_manifest`] read,
/// back over the `Cargo.toml` that `stage` replaced, when the caller passes the
/// text of a manifest.
fn unstage(crate_dir: &Path, manifest: Option<&str>) -> Result<(), String> {
    let generated = crate_dir.join("generated");
    if generated.exists() {
        std::fs::remove_dir_all(&generated).map_err(|e| format!("{}: {e}", generated.display()))?;
    }
    for license in LICENSES {
        let path = crate_dir.join(license);
        if path.exists() {
            std::fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        }
    }
    if let Some(text) = manifest {
        crate::write_file(text, &crate_dir.join("Cargo.toml"))?;
    }
    Ok(())
}

/// The workspace lock file, which cargo re-writes during a package build. While a
/// staged manifest names only the crates of the release, the build that cargo
/// resolves reaches no crate that the staged manifest leaves out, and the lock
/// file that cargo writes holds no line for such a crate.
const CARGO_LOCK: &str = "Cargo.lock";

/// `save_lock` reads the workspace `Cargo.lock` as the file stands, before a stage
/// or a cargo call can change the file, and gives [`restore_lock`] the text to put
/// back. A lock that cannot be read stops the command before the command stages
/// anything, so every later path holds a copy of the file to write back.
fn save_lock(root: &Path) -> Result<String, String> {
    crate::read_file(&root.join(CARGO_LOCK))
}

/// `restore_lock` writes `text`, as [`save_lock`] read the text, back over the
/// workspace `Cargo.lock`. The write puts back the lines of the crates that the
/// staged manifest left out of the resolve.
fn restore_lock(root: &Path, text: &str) -> Result<(), String> {
    crate::write_file(text, &root.join(CARGO_LOCK))
}

/// `cargo` runs `cargo <subcommand> -p <package> <args>` in `root`, with the
/// output of cargo on the terminal.
fn cargo(root: &Path, subcommand: &str, package: &Crate, args: &[String]) -> Result<(), String> {
    let program = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    remove_crate_file(&crate::target_dir(root), package)?;
    let status = Command::new(program)
        .current_dir(root)
        .args([subcommand, "-p", package.package])
        .args(args)
        .status()
        .map_err(|e| format!("cargo does not start: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("cargo {subcommand} failed: {status}"))
    }
}

/// `report` prints the compressed size of the package file cargo wrote, which is
/// what a download from crates.io costs.
fn report(target: &Path, package: &Crate) -> Result<(), String> {
    let path = crate_file(target, package)?;
    let bytes = std::fs::metadata(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    println!("{} package: {}", package.package, size_text(bytes));
    Ok(())
}

/// `crate_file` returns the path of the file of `package`, which cargo writes
/// into the `package` folder of the target directory and names after the package
/// name and the version.
fn crate_file(target: &Path, package: &Crate) -> Result<PathBuf, String> {
    Ok(target
        .join("package")
        .join(format!("{}-{VERSION}.crate", package.package)))
}

/// `remove_crate_file` removes the file of a package that an earlier run left
/// behind, so that `report` cannot count a package cargo never built.
fn remove_crate_file(target: &Path, package: &Crate) -> Result<(), String> {
    let path = crate_file(target, package)?;
    if path.exists() {
        std::fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

/// `size_text` renders a compressed byte count the way a reader compares packages:
/// in the unit that fits the count, with the exact byte count beside the rounded
/// value.
fn size_text(bytes: u64) -> String {
    const MIB: u64 = 1024 * 1024;
    if bytes < MIB {
        format!("{:.1} KiB ({bytes} bytes)", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} MiB ({bytes} bytes)", bytes as f64 / MIB as f64)
    }
}

/// `copy_listings` writes every listing below `from` that the release holds to the
/// matching place below `to`, without the assembler comments that `llc` writes, and
/// returns the stem of every listing file that the folder holds. The release rule
/// answers for the listing that the name of a file states, read at `plan`, the
/// answer of the drop-in picker (design decision D25). A file whose name the
/// catalog does not hold is a file that no function of the build wrote, and the run
/// reports the path of such a file.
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
        let text = crate::read_file(&path)?;
        crate::write_file(
            crate::listing::strip_comments(&text, feature_set.arch),
            &to.join(relative),
        )?;
    }
    Ok(stems)
}

/// The listing files of one folder of `generated/asm/`, as the walk of the folder
/// found the files.
#[derive(Clone)]
struct Folder {
    /// The folder the walk read.
    path: PathBuf,
    /// The CPU feature set the folder names.
    feature_set: &'static FeatureSet,
    /// The stem of every listing file that the folder holds.
    stems: BTreeSet<String>,
}

/// `check_held` fails when the release keeps a listing of a feature set of
/// `package` and the folders that the package stages hold no file for the listing.
/// `stage` reads one folder per feature set of the package into `folders`. The
/// bindings of a crate name one method per listing that the release keeps at the
/// feature set of the method, and the build script of the crate assembles the files
/// that the folder holds, so a kept listing without a file is a method that calls a
/// symbol that nothing defines. Where a feature set runs the listing of a second
/// feature set in place of a listing of the first feature set, the run writes no
/// file of that form at all, and the crate assembles the listing of the second
/// feature set instead (design decision D23). `plan` is the answer of the drop-in
/// picker that the release rule and the dispatchers of the package both rest on.
fn check_held(
    listings: &Listings,
    package: &Crate,
    folders: &[Folder],
    plan: &DropInPlan,
) -> Result<(), String> {
    for folder in folders {
        let feature_set = folder.feature_set;
        for listing in listings.held(feature_set, plan) {
            let stem = listing.stem();
            if !folder.stems.contains(&stem) {
                return Err(format!(
                    "{}: the release keeps this listing of the {} feature set, and the \
                     package of {} holds no file for it. Run cargo xtask gen first.",
                    folder.path.join(format!("{stem}.s")).display(),
                    feature_set.name,
                    package.package
                ));
            }
        }
    }
    Ok(())
}

/// `feature_set_of` returns the CPU feature set of the folder that holds a listing.
/// The folder names the feature set, and the feature set decides the comment marker
/// of the listings, together with the forms and the sizes the release holds.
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
    crate::files_below(dir, &[]).map_err(|e| format!("{e}. Run cargo xtask gen first."))
}

/// `copy` copies one file and makes the folder of the target file first.
fn copy(from: &Path, to: &Path) -> Result<(), String> {
    make_parents(to)?;
    std::fs::copy(from, to)
        .map(|_| ())
        .map_err(|e| format!("{} to {}: {e}", from.display(), to.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::ListingId;

    /// The packages of the release are the three of the drop-in scope, in publish
    /// order: the core first, because every other crate depends on the core; the
    /// single feature set that the drop-in sorts run, beside the core; and the
    /// drop-in crate last, because the drop-in crate calls the listings of the
    /// feature set. A package that gains a crate, or a feature set other than the
    /// feature set that the drop-in sorts run, fails here (design decision D25).
    #[test]
    fn the_packages_of_the_release_are_the_three_of_the_drop_in_scope() {
        let names: Vec<&str> = CRATES.iter().map(|package| package.package).collect();
        assert_eq!(
            names,
            ["sortnet-mlir-core", "sortnet-mlir-avx512", "sortnet-mlir"],
            "the release holds the drop-in sorts and nothing else, so it packages three \
             crates, and it packages them in the order that publishes them"
        );
        for package in CRATES {
            for name in package.feature_sets {
                let feature_set = FeatureSet::row(name);
                assert!(
                    feature_set.masked_move,
                    "{}: it holds the listings of {}, which runs no masked listing that \
                     the drop-in sort calls",
                    package.package, feature_set.title
                );
            }
        }
    }

    /// A package build resolves the crates of the family from the crate folders,
    /// because nothing of the family is on crates.io before the first release. One
    /// flag carries a value, and one flag names every crate of the family.
    #[test]
    fn a_package_build_resolves_the_family_from_the_folders() {
        let patches = family_patches();
        assert_eq!(patches.len(), CRATES.len() * 2);
        assert!(
            patches.iter().step_by(2).all(|flag| flag == "--config"),
            "every flag carries a value"
        );
        for package in CRATES {
            let wanted = format!(
                "patch.crates-io.{}.path=\"{}\"",
                package.package, package.dir
            );
            assert!(
                patches.contains(&wanted),
                "{}: cargo is told which folder holds the crate",
                package.package
            );
        }
    }

    /// Cargo names the folder of a package after the package, and a package holds
    /// the listings and the bindings of a single feature set: the crate of a feature
    /// set holds the listings of that feature set and the single bindings file that
    /// `cargo xtask gen` writes for the feature set; the drop-in crate holds no
    /// listing and only the dispatcher and the stub that name the types the drop-in
    /// sort sorts; and the core holds neither.
    #[test]
    fn a_package_holds_the_files_of_its_own_crate() {
        for package in CRATES {
            assert_eq!(
                package.dir,
                format!("crates/sort-functions/{}", package.package),
                "{}: its folder is named after it",
                package.package
            );
            let bindings: Vec<String> = package
                .feature_sets
                .iter()
                .map(|name| {
                    assert!(
                        package.package.ends_with(name),
                        "{}: only the crate of feature set {name} assembles its listings",
                        package.package
                    );
                    format!("rust/{name}.rs")
                })
                .collect();
            let expected: Vec<&str> = match package.package {
                "sortnet-mlir" => vec![
                    "rust/dispatch.rs",
                    "rust/dispatch_stub.rs",
                    "rust/kv_dispatch.rs",
                    "rust/kv_dispatch_stub.rs",
                ],
                "sortnet-mlir-core" => vec![],
                _ => bindings.iter().map(String::as_str).collect(),
            };
            assert_eq!(
                package.rust, expected,
                "{}: it holds the bindings of its own feature set",
                package.package
            );
        }
    }

    /// `package_of` returns the package of the family that `name` names.
    fn package_of(name: &str) -> &'static Crate {
        CRATES
            .iter()
            .find(|package| package.package == name)
            .unwrap_or_else(|| panic!("{name}: no package of the family carries that name"))
    }

    /// The answer of the drop-in picker of the run that wrote `generated/`, which is
    /// what the release rule reads for the sizes a dispatcher calls. `cargo xtask
    /// package` reads that plan too, and the arms of the packaged dispatchers state
    /// the answer of the plan.
    fn plan() -> &'static DropInPlan {
        crate::fixtures::drop_in_plan()
    }

    /// The folder of `feature_set` below `generated/asm/`, with every listing that
    /// the release keeps at the folder among the stems of the folder.
    fn folder(listings: &Listings, feature_set: &'static FeatureSet) -> Folder {
        Folder {
            path: Path::new(GENERATED).join(ASM).join(feature_set.name),
            feature_set,
            stems: listings
                .held(feature_set, plan())
                .map(ListingId::stem)
                .collect(),
        }
    }

    /// Every listing that the release keeps at the feature set of a package has a
    /// file in the copies of that package: the bindings name one method per kept
    /// listing and the build script of the crate assembles the files that the folder
    /// holds, so a kept listing without a file is a method that calls a symbol that
    /// nothing defines.
    #[test]
    fn a_package_holds_a_file_for_every_listing_the_release_keeps() {
        let listings = Listings::built(crate::fixtures::sorts());
        let package = package_of("sortnet-mlir-avx512");
        let feature_set = FeatureSet::row(package.feature_sets[0]);
        let gone = "sortnet_sort_u32_16_asc_ptr_avx512";
        let complete = folder(&listings, feature_set);
        assert!(
            complete.stems.contains(gone),
            "{gone} is no listing the release keeps at the {} feature set",
            feature_set.name
        );
        check_held(&listings, package, std::slice::from_ref(&complete), plan())
            .expect("a folder that holds every kept listing is complete");
        let mut missing = complete.clone();
        missing.stems.remove(gone);
        assert_eq!(missing.stems.len(), complete.stems.len() - 1);
        let error = check_held(&listings, package, std::slice::from_ref(&missing), plan())
            .expect_err("a folder that lost the file of a kept listing is incomplete");
        assert!(error.contains(gone), "{error} names the listing");
        assert!(
            error.contains("cargo xtask gen"),
            "{error} says what to run"
        );
    }

    /// The stamp that goes beside the generated files of a package and names the
    /// crate version of the run that wrote the files. Every build script of the
    /// family reads the stamp before the build script copies a listing (design
    /// decision D25).
    const STAMP: &str = "generated/rust/version.txt";

    /// `packaged_files` returns the files that have to lie inside the `.crate` file
    /// of `package`, as paths from the crate folder: the README that the
    /// `Cargo.toml` of the crate names, the license files, the build script, and
    /// what [`stage`] writes under `generated/`: the bindings of the crate, the
    /// stamp of the run that wrote the bindings, and one listing of every folder
    /// that [`stage`] copies. The listings come from the rule that [`stage`] reads,
    /// so the check answers for a file that the package really holds.
    fn packaged_files(package: &Crate, root: &Path) -> Vec<String> {
        let mut files = vec!["README.md".to_string()];
        files.extend(LICENSES.iter().map(|license| (*license).to_string()));
        if root.join(package.dir).join("build.rs").is_file() {
            files.push("build.rs".to_string());
        }
        for file in package.rust {
            files.push(format!("{GENERATED}/{file}"));
        }
        if !package.rust.is_empty() {
            files.push(STAMP.to_string());
        }
        let listings = Listings::built(crate::fixtures::sorts());
        for feature_set in copied_feature_sets(package) {
            let name = feature_set.name;
            let stem = listings
                .held(feature_set, plan())
                .map(ListingId::stem)
                .next()
                .unwrap_or_else(|| panic!("the release keeps no listing of {name}"));
            files.push(format!("{GENERATED}/{ASM}/{name}/{stem}.s"));
        }
        files
    }

    /// `copied_feature_sets` returns every CPU feature set whose folder of listings
    /// [`stage`] copies into the crate, which are the feature sets that the crate
    /// assembles.
    fn copied_feature_sets(package: &Crate) -> Vec<&'static FeatureSet> {
        package
            .feature_sets
            .iter()
            .copied()
            .map(FeatureSet::row)
            .collect()
    }

    /// `include_list` returns the `include` list of the crate's `Cargo.toml`, which is
    /// the list that decides which files of the crate folder reach the `.crate` file.
    fn include_list(root: &Path, package: &Crate) -> Vec<String> {
        let path = root.join(package.dir).join("Cargo.toml");
        let text = crate::read_file(&path).expect("every crate of the family has a Cargo.toml");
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

    /// `reaches` tells whether one `include` pattern carries `path`. Pattern and
    /// path name parts with `/` between the parts. `**` stands for any number of
    /// folders, none included, and `*` for any run of characters inside one name,
    /// which is all that the patterns of the crates use.
    fn reaches(pattern: &str, path: &str) -> bool {
        reaches_parts(
            &pattern.split('/').collect::<Vec<_>>(),
            &path.split('/').collect::<Vec<_>>(),
        )
    }

    /// `reaches_parts` matches the pattern parts against the path parts, one part
    /// each, except a `**`, which takes any number of path parts.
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

    /// `one_name` tells whether one pattern part names `name`, where a single `*`
    /// stands for any run of characters inside the name.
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

    /// Every package carries every file that the build script of the package reads.
    /// Cargo writes a file of a crate into the `.crate` file only when the `include`
    /// list of that crate reaches the file, so a file that [`stage`] writes and the
    /// list leaves out never reaches a user, and the build script of the first crate
    /// cargo compiles stops on the missing file.
    #[test]
    fn a_package_carries_every_file_its_build_script_reads() {
        let root = crate::repository_root();
        let mut missing = Vec::new();
        for package in CRATES {
            let includes = include_list(&root, &package);
            if includes.is_empty() {
                missing.push(format!(
                    "{}: its Cargo.toml names no include list, so cargo would write a \
                     package of every file its crate folder holds",
                    package.package
                ));
                continue;
            }
            for file in packaged_files(&package, &root) {
                if !includes.iter().any(|pattern| reaches(pattern, &file)) {
                    missing.push(format!(
                        "{}: its include list holds no pattern that reaches {file}, so \
                         the .crate file carries no {file} for its build script to read",
                        package.package
                    ));
                }
            }
        }
        assert!(
            missing.is_empty(),
            "a package leaves out a file its build script reads:\n{}",
            missing.join("\n")
        );
    }

    /// A pattern of an `include` list reaches the files that the pattern covers and
    /// no others: `**` takes the folders between, `*` stays inside one name, and the
    /// feature set that a pattern names is the only feature set the pattern reaches.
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
                avx2,
                "generated/asm/avx2/nested/sortnet_sort_u32_16_asc_avx2.txt"
            ),
            "the extension has to match too"
        );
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

    /// `lock_of` renders the text of a `Cargo.lock` that holds one `[[package]]` row
    /// per name, each at the version the workspace gives every crate of the family.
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
        crate::read_file(&root.join(CARGO_LOCK))
            .expect("the folder holds the lock file")
            .matches("[[package]]")
            .count()
    }

    /// The lock that a package build writes back is the lock that the build read:
    /// every row of every crate, the bytes of each line, and the line feed that ends
    /// the file. A staged manifest names fewer crates than the checked-in manifest,
    /// and the lock that cargo writes for that resolve leaves rows out, so the
    /// restore has to be exact for `git status` to stay quiet about the file.
    #[test]
    fn a_saved_lock_comes_back_as_the_file_stood() {
        let root = crate::fixtures::temp_folder("sortnet-package-test", "lock");
        let full = lock_of(&["sortnet-mlir", "sortnet-mlir-core", "sortnet-mlir-sve2"]);
        let narrow = lock_of(&["sortnet-mlir", "sortnet-mlir-core"]);
        crate::write_file(&full, &root.join(CARGO_LOCK)).expect("the folder is writable");
        let saved = save_lock(&root).expect("the folder holds the lock file");
        crate::write_file(&narrow, &root.join(CARGO_LOCK)).expect("a narrower lock goes in");
        assert_eq!(rows(&root), 2, "the narrower lock holds no row of a crate");
        restore_lock(&root, &saved).expect("the lock file is writable");
        let text = crate::read_file(&root.join(CARGO_LOCK)).expect("the restore wrote the file");
        assert_eq!(text, full, "the lock comes back byte for byte");
        assert_eq!(
            rows(&root),
            3,
            "the crate the resolve left out stands in the lock again"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The packaged copies of the listings assemble and run. `stage` writes the
    /// copies into the folder of the owning crate, every build script prefers the
    /// crate folder over the root folder, and the compiler then reads the stripped
    /// text. The test cleans the crates first: a build that is up to date would not
    /// read the copies at all. The test builds the crates once per target, so
    /// `cargo test` leaves the test out. Run the test after `cargo xtask gen`,
    /// which makes the listings that the test copies:
    /// `cargo test -p xtask -- --ignored --nocapture`.
    ///
    /// Before anything builds, the test asks cargo for the file list of every
    /// package, so a copy that lies in the crate folder and stays out of the package
    /// is a failure that the test reports, rather than a build that never saw the
    /// file.
    ///
    /// The host runs the library targets of the packages only. A package carries no
    /// integration test, and the tests of the repository cover the whole catalogue,
    /// so the repository tests name the descending, multi and large sorts that no
    /// package holds (design decision D25). `cargo test --workspace` covers the
    /// descending, multi and large sorts, and nothing else does. What the test
    /// checks is what a package really carries: the listings of the package assemble,
    /// the bindings of the package compile, and the library of the package links
    /// against the assembled code.
    #[test]
    #[ignore = "builds the crates once per target, so cargo test leaves it out"]
    fn the_packaged_copies_of_the_listings_assemble_and_run() {
        let root = crate::repository_root();
        let catalog =
            generation::catalog_functions(&root).expect("cargo xtask gen made the catalog");
        let cycles = generation::modelled_cycles_of_last_run()
            .expect("cargo xtask gen wrote the instruction counts of the listings");
        let plan = DropInPlan::of(&catalog, &cycles)
            .expect("every masked listing of the catalog holds a modelled row");
        let (functions, listings) = package_catalog(catalog, &plan);
        // The builds run in a target folder of the test's own, because the test runs
        // under `cargo test`, and `cargo test` holds the lock of the folder that the
        // environment names.
        let target = crate::target_dir(&root).join("package-test");
        let target = format!("--target-dir={}", crate::shown(&target));
        let arm = [
            target.clone(),
            "--target=aarch64-unknown-linux-gnu".to_string(),
        ];
        let host = [target.clone()];
        let lib = [target.clone(), "--lib".to_string()];
        // The builds rewrite the workspace lock while every staged manifest is in
        // place, so the copy that goes back is the copy read here.
        let lock = save_lock(&root).expect("the workspace holds its Cargo.lock");
        let staged: Result<Vec<(PathBuf, Option<String>)>, String> = CRATES
            .iter()
            .map(|package| {
                let crate_dir = root.join(package.dir);
                let manifest = save_manifest(&crate_dir, package)?;
                stage(
                    &root,
                    &crate_dir,
                    package,
                    manifest.as_deref(),
                    &functions,
                    &listings,
                    &plan,
                )
                .map(|()| (crate_dir, manifest))
            })
            .collect();
        let staged = staged.expect("cargo xtask gen made the listings");
        let listed = CRATES
            .iter()
            .map(|package| staged_reaches_the_package(&root, package))
            .collect::<Vec<Result<(), String>>>();
        let built = listed
            .into_iter()
            .collect::<Result<(), String>>()
            .and_then(|()| {
                CRATES
                    .iter()
                    .try_for_each(|package| cargo(&root, "clean", package, &host))
            })
            .and_then(|()| cargo(&root, "test", CRATES.last().expect("a package"), &lib))
            .and_then(|()| {
                CRATES
                    .iter()
                    .try_for_each(|package| cargo(&root, "clean", package, &arm))
            })
            .and_then(|()| cargo(&root, "build", CRATES.last().expect("a package"), &arm));
        let removed = staged
            .iter()
            .try_for_each(|(crate_dir, manifest)| unstage(crate_dir, manifest.as_deref()))
            .and(restore_lock(&root, &lock));
        built
            .and(removed)
            .expect("the packaged listings assemble and run");
    }

    /// `staged_reaches_the_package` fails when a file that `stage` wrote into the
    /// crate folder is no part of the package that cargo would write from the folder,
    /// which the `include` list of the crate decides (design decision D20). The build
    /// scripts read the staged files, so a file that stays behind here is missing
    /// from every build of every program that depends on the released crate.
    fn staged_reaches_the_package(root: &Path, package: &Crate) -> Result<(), String> {
        let crate_dir = root.join(package.dir);
        let staged = staged_files(&crate_dir)?;
        if staged.is_empty() {
            return Err(format!(
                "{}: staging wrote no copy into its crate folder. Run cargo xtask gen \
                 first",
                package.package
            ));
        }
        let listed = package_list(root, package)?;
        for file in staged {
            if !listed.contains(&file) {
                return Err(format!(
                    "{}: {file} lies in the crate folder and is no part of the package, \
                     so the build script of a program that depends on the released crate \
                     cannot read it",
                    package.package
                ));
            }
        }
        Ok(())
    }

    /// `staged_files` returns the files `stage` writes into a crate folder, as paths
    /// from the folder with `/` between the parts of a path: the copies under
    /// `generated/` and the license files beside `Cargo.toml`.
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

    /// `package_list` asks cargo for the file list that cargo writes into the
    /// `.crate` file of `package`. The copies that `stage` left in the crate folder
    /// are files that git does not track, so the call gets `--allow-dirty`, the flag
    /// that `run` also passes. Cargo names the parts of a path with `\` on Windows
    /// and with `/` elsewhere, and the list comes back with `/` either way.
    fn package_list(root: &Path, package: &Crate) -> Result<Vec<String>, String> {
        let cargo = std::env::var_os("CARGO")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("cargo"));
        let target = crate::target_dir(root).join("package-test");
        let text = run_command(
            &cargo,
            &[
                "package",
                "-p",
                package.package,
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
