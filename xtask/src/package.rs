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
//! the files, and the license file, beside the build script that reads the copies. A file the
//! list leaves out stays in the repository, and the build of a program that depends on the
//! released crate stops on the missing file.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::bindings::DropInPlan;
use crate::catalog::Function;
use crate::generation::{
    self, ASM_DIR, GENERATED, VERSION, VERSION_TXT, delegate_row, listing_name,
};
use crate::release::{self, Listings, Scope};
use crate::toolchain::{run_cargo, run_command};

/// The folder of the copied crate sources, relative to `generated/`. The crate root names one
/// module of the folder per crate of the family.
const CRATES: &str = "crates";
/// The manifest of the package.
const MANIFEST: &str = "Cargo.toml";
/// The license file at the repository root that the package carries.
const LICENSES: [&str; 1] = ["LICENSE-MIT"];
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
/// crate that crates.io does not hold, and every crate of the repository carries the
/// start.
const REPOSITORY_CRATE: &str = "sortnet-";

/// `carried_crates` returns the crates whose sources the package carries, each as the part of
/// the folder name after `sortnet-mlir-`: the core crate, whose types the bindings name, and the
/// crate of every packaged CPU feature set.
fn carried_crates() -> impl Iterator<Item = &'static str> {
    std::iter::once("core")
        .chain(release::packaged_feature_sets().map(|feature_set| feature_set.name))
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
        .filter(|line| !line.trim_start().starts_with(REPOSITORY_CRATE))
        .collect()
}

/// The options of `cargo xtask package`. `--publish` publishes the package after the build;
/// `--allow-dirty` skips the clean check; every flag after `--` goes to `cargo package`, or to
/// `cargo publish` with `--publish`, unchanged, such as `--dry-run`.
#[derive(clap::Args)]
pub(crate) struct Args {
    /// Publish to crates.io after the build and the size check of the package.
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

/// `run` regenerates the files, stages the one package, runs the cargo commands of
/// [`cargo_commands`] over the package, and reports the compressed size of the package. The
/// size check stands before the upload, because crates.io keeps a published version for good.
///
/// Cargo counts the copies as uncommitted changes, so cargo always gets `--allow-dirty`.
/// Instead, `run` refuses a repository with uncommitted changes after `gen`, unless the caller
/// passes `--allow-dirty`. A package therefore holds committed code and up-to-date listings.
///
/// Cargo also always gets `--no-verify`, which skips the build of the staged copy that cargo
/// would otherwise check: the command reports the size of a file, and the ignored test of the
/// module builds the staged copies beside the file list cargo would write for the copies.
pub(crate) fn run(root: &Path, args: &Args) -> Result<(), String> {
    let (package, publish) = cargo_commands(args.publish, &args.cargo);
    generation::write(
        root,
        &generation::Args::full(args.llvm.llvm_root.clone(), args.cuda.cuda_home.clone()),
    )?;
    if !args.allow_dirty {
        clean(root)?;
    }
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
    let file = crate_file(&crate::target_dir(root));
    let mut size = 0;
    with_staged(root, &functions, &listings, &plan, || {
        // No file of an earlier run stays, so the size is the size of a package of the run.
        crate::files::remove_if_there(&file)?;
        let run_step = |subcommand: &str, flags: &[String]| cargo(root, subcommand, flags);
        build_and_publish(&package, publish.as_deref(), run_step, || {
            size = crate::files::file_size(&file)?;
            within_limit(size)
        })
    })?;
    // A write to a closed standard output ends the program, so the line stands behind the
    // restore of the crate folder.
    println!("{PACKAGE} package: {}", size_text(size));
    Ok(())
}

/// `build_and_publish` runs `cargo package` with the flags `package`, then `check`, which reads
/// the size of the package, and then `cargo publish` when `publish` holds the flags of an upload.
/// A step that fails is the last step, because crates.io keeps a published version for good.
fn build_and_publish(
    package: &[String],
    publish: Option<&[String]>,
    cargo: impl Fn(&str, &[String]) -> Result<(), String>,
    check: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    cargo("package", package)?;
    check()?;
    publish.map_or(Ok(()), |flags| cargo("publish", flags))
}

/// `with_staged` runs `work` while the folder of the package holds the copies of [`stage`], and
/// puts the crate folder and the workspace `Cargo.lock` back when `work` ends, with or without an
/// error. The crate does not build in the repository while the copies stand in the crate folder.
/// A panic skips the restore, so `work` returns every failure as an error.
///
/// Cargo re-resolves the workspace `Cargo.lock` while the staged manifest names fewer crates
/// than the checked-in manifest, and the lock file that cargo writes holds no line of a crate
/// that the staged manifest leaves out. [`with_restored`] therefore covers the lock beside the
/// manifest.
///
/// The copies stand in the crate folder and not in the target folder, because cargo records the
/// commit of a package only for a manifest that git does not ignore. Ctrl+C has to reach the
/// restore too, so `with_staged` calls [`outlive_ctrl_c`] first, and a process calls
/// `with_staged` once.
fn with_staged(
    root: &Path,
    functions: &[Function],
    listings: &Listings,
    plan: &DropInPlan,
    work: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    outlive_ctrl_c()?;
    let crate_dir = root.join(PACKAGE_DIR);
    with_restored(&[root.join(CARGO_LOCK), crate_dir.join(MANIFEST)], || {
        let built = stage(root, &crate_dir, functions, listings, plan).and_then(|()| work());
        both(built, unstage(&crate_dir))
    })
}

/// `both` joins the results of two steps that both ran, so a failed clean-up shows beside the
/// failure of the work in front of the clean-up.
fn both(work: Result<(), String>, clean_up: Result<(), String>) -> Result<(), String> {
    match (work, clean_up) {
        (Err(work), Err(clean_up)) => Err(format!("{work}\n{clean_up}")),
        (work, clean_up) => work.and(clean_up),
    }
}

/// `with_restored` runs `work` and writes the texts that `files` held before back when `work`
/// ends, with or without an error. A file that cannot be read stops the call before `work`
/// starts, so `work` changes no file without a copy.
fn with_restored(
    files: &[PathBuf],
    work: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let texts = files
        .iter()
        .map(|file| crate::files::read_file(file))
        .collect::<Result<Vec<String>, String>>()?;
    let done = work();
    let restored = files
        .iter()
        .zip(&texts)
        .map(|(file, text)| crate::files::write_file(text, file));
    // The fold writes every file back, also behind a file that takes no text.
    restored.fold(done, both)
}

/// Whether the user has pressed Ctrl+C since the call of [`outlive_ctrl_c`].
static STOPPED: AtomicBool = AtomicBool::new(false);

/// `outlive_ctrl_c` keeps the process alive when the user presses Ctrl+C, and records the key
/// press in [`STOPPED`]. The terminal sends Ctrl+C to a running cargo too, so cargo ends, and
/// [`cargo`] then reports the key press as an error.
fn outlive_ctrl_c() -> Result<(), String> {
    ctrlc::set_handler(|| STOPPED.store(true, Ordering::SeqCst))
        .map_err(|e| format!("Ctrl+C gets no handler: {e}"))
}

/// `go_on` fails when `stopped` records a press of Ctrl+C.
fn go_on(stopped: &AtomicBool) -> Result<(), String> {
    if stopped.load(Ordering::SeqCst) {
        Err("Ctrl+C stopped the command".to_string())
    } else {
        Ok(())
    }
}

/// `cargo_commands` returns the flags of `cargo package`, and with `publish` also the flags of
/// `cargo publish`, for the flags `extra` of the caller. A run that publishes calls `cargo
/// package` first, because `cargo publish` leaves no file of the package where [`crate_file`]
/// looks. The flags of the caller then go to `cargo publish` alone: `cargo package` refuses
/// `--dry-run`.
fn cargo_commands(publish: bool, extra: &[String]) -> (Vec<String>, Option<Vec<String>>) {
    let own = vec!["--allow-dirty".to_string(), "--no-verify".to_string()];
    let extra = extra.iter().filter(|flag| !own.contains(flag)).cloned();
    let all = own.iter().cloned().chain(extra).collect();
    if publish {
        (own, Some(all))
    } else {
        (all, None)
    }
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
/// decision D23). `cargo xtask gen` records the files of that folder as the run writes the
/// files, and the package reads the folder the run left behind, because the package copies
/// the listings of the package from the same folder.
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
    let folder = root.join(ASM_DIR).join(generation::calling_row().name);
    let functions = generation::with_own_listings(&kept, &files(&folder)?);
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
/// has, and on a listing the release keeps that has no file.
fn stage(
    root: &Path,
    crate_dir: &Path,
    functions: &[Function],
    listings: &Listings,
    plan: &DropInPlan,
) -> Result<(), String> {
    unstage(crate_dir)?;
    copy_sources(root, &crate_dir.join(GENERATED).join(CRATES))?;
    let stems = copy_listings(root, crate_dir, listings, plan)?;
    check_held(listings, &stems, plan)?;
    // The formatter of the generated Rust reads every one of the files, so the files go through
    // the cached route a run of `cargo xtask gen` takes, on the formatter threads of the
    // generator.
    let files: Vec<(PathBuf, String)> = package_files(functions, plan)
        .into_iter()
        .map(|(file, text)| (crate_dir.join(file), text))
        .collect();
    generation::format_package_files(root, &files)?;
    // The build script of the package compares the version of the stamp with the version of the
    // package, so the stamp of the run that wrote the files goes with the files (design decision
    // D25).
    crate::files::copy_file(&root.join(VERSION_TXT), &crate_dir.join(VERSION_TXT))?;
    for license in LICENSES {
        crate::files::copy_file(&root.join(license), &crate_dir.join(license))?;
    }
    let manifest = crate_dir.join(MANIFEST);
    let text = crate::files::read_file(&manifest)?;
    crate::files::write_file(packaged_manifest(&text), &manifest)
}

/// `copy_sources` copies the sources of every carried crate into the folder `<name>/` below `to`,
/// the folder [`CRATES`] of the package. The crate root of the package compiles each copy as a
/// module.
fn copy_sources(root: &Path, to: &Path) -> Result<(), String> {
    for name in carried_crates() {
        let from = source_folder(root, name);
        for file in crate::files::names_below(&from)? {
            crate::files::copy_file(&from.join(&file), &to.join(name).join(&file))?;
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

/// `package_files` returns every generated Rust file the package carries, below the root of
/// the repository or of the package, with the text of the file. `plan` is the answer of the
/// picker of design decision D21, read from the modelled cycles of the run that wrote the
/// listings that the package stages.
fn package_files(functions: &[Function], plan: &DropInPlan) -> Vec<(PathBuf, String)> {
    generation::crate_files(
        functions,
        release::packaged_feature_sets(),
        Scope::Release(plan),
    )
}

/// The workspace lock file, which cargo re-writes during a package build. While the staged
/// manifest names fewer crates than the checked-in manifest, the build that cargo resolves
/// reaches no crate that the staged manifest leaves out, and the lock file that cargo writes
/// holds no line for such a crate.
const CARGO_LOCK: &str = "Cargo.lock";

/// `unstage` removes what `stage` copied, and does nothing when the copies are already gone.
fn unstage(crate_dir: &Path) -> Result<(), String> {
    std::iter::once(GENERATED)
        .chain(LICENSES)
        .try_for_each(|copy| crate::files::remove_if_there(&crate_dir.join(copy)))
}

/// `cargo` runs `cargo <subcommand> -p sortnet-mlir <args>` in `root` ([`run_cargo`]).
///
/// After a press of Ctrl+C the call starts no cargo, so a run that the user stops during the
/// build uploads nothing.
fn cargo(root: &Path, subcommand: &str, args: &[String]) -> Result<(), String> {
    go_on(&STOPPED)?;
    let args = args.iter().map(String::as_str);
    let args: Vec<&str> = ["-p", PACKAGE].into_iter().chain(args).collect();
    let ran = run_cargo(root, subcommand, &args);
    // Behind an upload, cargo waits for crates.io and offers Ctrl+C to end the wait.
    let stopped = go_on(&STOPPED).map_err(|stopped| match subcommand {
        "publish" => format!("{stopped}. crates.io may hold the version already."),
        _ => stopped,
    });
    stopped.and(ran)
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

/// `copy_listings` copies every listing that the release holds from `generated/asm/` of the
/// repository into `crate_dir`, without the assembler comments that `llc` writes, and returns
/// the stem of every listing file of the feature sets of the package. The release rule answers
/// for the listing that the name of a file states, read at `plan`, the answer of the drop-in
/// picker (design decision D25). A file whose name the catalog does not hold is a file that no
/// function of the build wrote, and the run reports the path of such a file.
fn copy_listings(
    root: &Path,
    crate_dir: &Path,
    listings: &Listings,
    plan: &DropInPlan,
) -> Result<BTreeSet<String>, String> {
    let mut stems = BTreeSet::new();
    for feature_set in release::packaged_feature_sets() {
        for path in files(&root.join(ASM_DIR).join(feature_set.name))? {
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            let listing = listings.named(&stem, feature_set).ok_or_else(|| {
                format!(
                    "{}: its name states no listing of the {} feature set. Run cargo xtask \
                     gen first, or remove the file.",
                    path.display(),
                    feature_set.name
                )
            })?;
            if release::holds(listing, plan) {
                let text = crate::files::read_file(&path)?;
                let below = path
                    .strip_prefix(root)
                    .expect("files lists paths below root");
                crate::files::write_file(
                    crate::listing::strip_comments(&text, feature_set.arch),
                    &crate_dir.join(below),
                )?;
            }
            stems.insert(stem.into_owned());
        }
    }
    Ok(stems)
}

/// `check_held` fails when the release keeps a listing of a feature set of the package and
/// `stems` holds no file for the listing, neither of the feature set nor of the feature set
/// that stands in. The bindings name one method per kept listing and the build script assembles
/// the files of the package, so a kept listing without a file is a method that calls a symbol
/// that nothing defines (design decisions D23 and D25).
fn check_held(
    listings: &Listings,
    stems: &BTreeSet<String>,
    plan: &DropInPlan,
) -> Result<(), String> {
    for feature_set in release::packaged_feature_sets() {
        let rows = [Some(feature_set), delegate_row(feature_set)];
        let gone = listings.held(feature_set, plan).find(|listing| {
            let mut names = rows
                .iter()
                .flatten()
                .map(|row| listing_name(&listing.symbol(), row));
            !names.any(|name| stems.contains(&name))
        });
        if let Some(listing) = gone {
            return Err(format!(
                "{ASM_DIR}/{}/{}.s: the release keeps this listing, and the package of {PACKAGE} \
                 holds no file for the listing. Run cargo xtask gen first.",
                feature_set.name,
                listing.stem()
            ));
        }
    }
    Ok(())
}

/// `files` returns every file below `dir`.
fn files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    crate::files::files_below(dir, &[]).map_err(|e| format!("{e}. Run cargo xtask gen first."))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::catalog::ListingId;
    use crate::generation::FeatureSet;

    /// The target beside the host of the test, whose listings the assembler of the host never
    /// assembles.
    const OTHER_TARGET: &str = "x86_64-unknown-linux-gnu";

    /// A run that publishes builds the package before the upload, and the flags of the caller
    /// reach the last command of the run alone.
    #[test]
    fn a_run_that_publishes_builds_the_package_first() {
        let texts = |flags: &[&str]| -> Vec<String> {
            flags.iter().map(|flag| (*flag).to_string()).collect()
        };
        let own = texts(&["--allow-dirty", "--no-verify"]);
        let all = texts(&["--allow-dirty", "--no-verify", "--dry-run"]);
        let extra = texts(&["--no-verify", "--dry-run"]);
        assert_eq!(cargo_commands(true, &extra), (own, Some(all.clone())));
        assert_eq!(cargo_commands(false, &extra), (all, None));
    }

    /// The size check stands between the build and the upload, and a failed step is the last
    /// step, so a package above the limit never reaches crates.io.
    #[test]
    fn a_failed_step_stops_the_upload() {
        let steps = |publish: bool, failing: &str| {
            let ran = RefCell::new(Vec::new());
            let step = |name: &str| {
                ran.borrow_mut().push(name.to_string());
                (name != failing).then_some(()).ok_or("failed".to_string())
            };
            let flags = publish.then_some(&[][..]);
            let done = build_and_publish(&[], flags, |name, _| step(name), || step("check"));
            assert_eq!(done.is_ok(), failing.is_empty());
            ran.into_inner()
        };
        assert_eq!(steps(true, ""), ["package", "check", "publish"]);
        assert_eq!(steps(false, ""), ["package", "check"]);
        assert_eq!(steps(true, "check"), ["package", "check"]);
        assert_eq!(steps(true, "package"), ["package"]);
    }

    /// A clean-up that fails leaves copies in the crate folder, so the message shows also behind
    /// a failed build.
    #[test]
    fn a_failed_clean_up_shows_beside_the_failure_of_the_work() {
        let failed = |text: &str| Err(text.to_string());
        assert_eq!(
            both(failed("work"), failed("copies")),
            failed("work\ncopies")
        );
        assert_eq!(both(Ok(()), failed("copies")), failed("copies"));
        assert_eq!(both(failed("work"), Ok(())), failed("work"));
    }

    /// The packaged manifest names no crate of the repository, because crates.io holds only the
    /// package.
    #[test]
    fn the_packaged_manifest_names_no_crate_of_the_repository() {
        let manifest = "\
[package]
name = \"sortnet-mlir\"

[dependencies]
sortnet-mlir-core = { workspace = true }
# sortnet-notes = \"1\"
  sortnet-network = { path = \"../../tools/sortnet-network\" }
sortnet-mlir-avx512 = { workspace = true }
serde = { version = \"1\", features = [\"std\"] }

[target.'cfg(target_arch = \"x86_64\")'.dependencies]
sortnet-mlir-avx2 = { workspace = true }

[dev-dependencies]
sortnet-testkit = { path = \"../../tools/sortnet-testkit\" }
";
        let published = "\
[package]
name = \"sortnet-mlir\"

[dependencies]
# sortnet-notes = \"1\"
serde = { version = \"1\", features = [\"std\"] }

[target.'cfg(target_arch = \"x86_64\")'.dependencies]

[dev-dependencies]
";
        assert_eq!(packaged_manifest(manifest), published);
    }

    /// The command refuses a package above the size limit and accepts a package of the
    /// limit, because crates.io refuses a package above 10 MiB.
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

    /// A recorded press of Ctrl+C stops the next step of the command, so a stopped run reaches
    /// the restore of the crate folder and never the upload.
    #[test]
    fn a_press_of_ctrl_c_stops_the_next_step() {
        let stopped = AtomicBool::new(false);
        go_on(&stopped).expect("no press of Ctrl+C lets the command go on");
        stopped.store(true, Ordering::SeqCst);
        let error = go_on(&stopped).expect_err("a press of Ctrl+C stops the command");
        assert!(error.contains("Ctrl+C"), "{error} names the key press");
    }

    /// `unstage` of a folder that `stage` never wrote leaves the folder alone, which is the state
    /// a command that failed before staging finds.
    #[test]
    fn unstaging_a_folder_without_copies_leaves_it_alone() {
        let root = crate::fixtures::temp_folder("sortnet-package-test", "unstage");
        unstage(&root).expect("copies that were never written are already gone");
        let _ = std::fs::remove_dir_all(&root);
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
    ///
    /// A form of a CPU feature set whose cheaper listing belongs to a second feature set has no
    /// separate file: the method of the form calls the listing of the second feature set, and
    /// the package holds that file (design decision D23).
    #[test]
    fn a_package_holds_a_file_for_every_listing_the_release_keeps() {
        let listings = Listings::built(crate::fixtures::sorts());
        let listed = listed_sorts();
        let complete: BTreeSet<String> = release::packaged_feature_sets()
            .flat_map(|feature_set| held_files(&listed, feature_set))
            .collect();
        check_held(&listings, &complete, plan()).expect("every kept listing has a file");
        let sve2 = FeatureSet::row("sve2");
        let neon = delegate_row(sve2).expect("sve2 runs a neon listing");
        let delegated = listings
            .held(sve2, plan())
            .find(|listing| !complete.contains(&listing.stem()))
            .expect("the catalog holds the case of design decision D23");
        for (symbol, feature_set) in [
            ("sortnet_sort_u32_16_asc_ptr", FeatureSet::row("avx512")),
            (&delegated.symbol(), neon),
        ] {
            let mut missing = complete.clone();
            assert!(
                missing.remove(&listing_name(symbol, feature_set)),
                "{symbol}"
            );
            let error = check_held(&listings, &missing, plan())
                .expect_err("a package that lost the file of a kept listing is incomplete");
            assert!(
                error.contains(symbol) && error.contains("cargo xtask gen"),
                "{error}"
            );
        }
    }

    /// `listed_sorts` returns the value sorts of the fixtures with the listing files of the
    /// standing-in feature set recorded, which is the state a run of `cargo xtask gen` leaves the
    /// catalog in, and what decides which forms of a feature set have a file of their own.
    fn listed_sorts() -> Vec<Function> {
        let caller = generation::calling_row().name;
        let folder = crate::repository_root().join(ASM_DIR).join(caller);
        let files = files(&folder).expect("cargo xtask gen wrote the listings of the feature set");
        generation::with_own_listings(crate::fixtures::sorts(), &files)
    }

    /// `held_files` returns the stem of every listing file that a run of `cargo xtask gen` writes
    /// into the folder of `feature_set`: one file per kept listing whose form the feature set
    /// runs with a listing built at the feature set.
    fn held_files(functions: &[Function], feature_set: &'static FeatureSet) -> Vec<String> {
        let mut stems = Vec::new();
        for function in functions {
            for form in function.forms(feature_set) {
                let listing = ListingId::of_form(function, form, feature_set);
                let row = generation::listing_row(function, form, feature_set);
                if std::ptr::eq(row, feature_set) && release::holds(&listing, plan()) {
                    stems.push(listing.stem());
                }
            }
        }
        stems
    }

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
        let listed = listed_sorts();
        for (file, _) in package_files(&listed, plan()) {
            carried.push(crate::shown(&file));
        }
        carried.push(VERSION_TXT.to_string());
        for name in carried_crates() {
            let sources = crate::files::names_below(&source_folder(root, name))
                .expect("every carried crate holds a source folder");
            for file in sources {
                carried.push(format!("{GENERATED}/{CRATES}/{name}/{file}"));
            }
        }
        for feature_set in release::packaged_feature_sets() {
            for stem in held_files(&listed, feature_set) {
                carried.push(format!("{ASM_DIR}/{}/{stem}.s", feature_set.name));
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

    /// The files that a package build writes back hold the bytes that the build read, the end of
    /// each line included, so `git status` stays quiet about the files. A build that fails
    /// writes the files back too, and the call reports the failure of the build.
    #[test]
    fn the_files_of_a_build_come_back_byte_for_byte() {
        let root = crate::fixtures::temp_folder("sortnet-package-test", "restore");
        let files = [root.join(CARGO_LOCK), root.join(MANIFEST)];
        let texts = [
            "version = 6\r\n\r\n[[package]]\r\nname = \"sortnet-mlir\"\r\n",
            "[package]\nname = \"sortnet-mlir\"\n\n",
        ];
        for (file, text) in files.iter().zip(texts) {
            crate::files::write_file(text, file).expect("the folder is writable");
        }
        for build in [Ok(()), Err("the build fails".to_string())] {
            let answer = with_restored(&files, || {
                for file in &files {
                    crate::files::write_file("version = 6\n", file)?;
                }
                build.clone()
            });
            assert_eq!(answer, build);
            for (file, text) in files.iter().zip(texts) {
                assert_eq!(crate::files::read_file(file).as_deref(), Ok(text));
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The packaged copies of the listings assemble and run. `stage` writes the copies into the
    /// folder of the package, the build script of the package prefers the crate folder over the
    /// root folder, and the compiler then reads the stripped text. The test cleans the package
    /// first: a build that is up to date would not read the copies at all. The test builds the
    /// package once per target, so `cargo test` leaves the test out. Run the test after
    /// `cargo xtask gen`, which makes the listings that the test copies:
    /// `cargo test -p xtask -- --ignored --nocapture the_packaged_copies`.
    ///
    /// Before anything builds, the test asks cargo for the file list of the package, so a copy
    /// that lies in the crate folder and stays out of the package is a failure that the test
    /// reports, rather than a build that never saw the file.
    ///
    /// Both targets only build. The packaged manifest names no crate of the repository, so the
    /// package holds no dev-dependency and no test target; the tests of the repository cover the
    /// whole catalogue, which holds the top-k, merge and multi sorts and the listings of the two
    /// feature sets of the 16-bit float compare, none of which a package carries (design decision
    /// D25). What the test checks is what a package really carries: the listings of the package
    /// assemble, the bindings of the package compile, and the library of the package links against
    /// the assembled code of both instruction sets.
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
        // The questions to rustc panic on a failure, and a panic skips the restore of the crate
        // folder, so the questions come before the stage.
        let mut targets = vec![host_target()];
        if targets[0] != OTHER_TARGET && installed(OTHER_TARGET) {
            targets.push(OTHER_TARGET.to_string());
        }
        with_staged(&root, &functions, &listings, &plan, || {
            staged_reaches_the_package(&root)?;
            targets
                .iter()
                .try_for_each(|target| build(&root, &target_dir, target))
        })
        .expect("the packaged listings assemble and run");
    }

    /// `build` cleans the package and builds the library of the package for `target`, which
    /// is what makes the build read the copies that `stage` wrote again.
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
            crate::files::names_below(&generated)?
                .into_iter()
                .map(|name| format!("{GENERATED}/{name}"))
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
            &crate::toolchain::cargo(),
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
