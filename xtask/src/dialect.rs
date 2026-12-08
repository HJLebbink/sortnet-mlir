//! Builds the C++ dialect in `dialect/` with CMake and Ninja (design decision
//! D16), on the route of the system the run is on: `tools/mlir/env.ps1` loads the
//! MSVC environment on Windows, and the `clang` of the toolchain compiles directly
//! elsewhere.

use std::path::{Path, PathBuf};

use crate::toolchain::run_command;

/// The folder that holds this project's rebuildable folders, one below the other, on
/// the system that has a `C:` drive.
const REBUILDABLE_WINDOWS: &str = r"C:\Temp\sort-network-mlir";

/// The folder below the home folder that holds the rebuildable folders on every
/// other system. The home folder is a folder of the system, which no variable of
/// this project names (rule 13).
const REBUILDABLE_HOME: &str = ".cache/sort-network-mlir";

/// `rebuildable_root` returns the folder that holds this project's rebuildable
/// folders: [`REBUILDABLE_WINDOWS`] on Windows, [`REBUILDABLE_HOME`] below the home
/// folder elsewhere. A build never goes inside the repository: a system that names no
/// home folder names no folder to rebuild in, and the run says so instead of choosing
/// a folder of its own.
pub(crate) fn rebuildable_root() -> Result<PathBuf, String> {
    if cfg!(windows) {
        return Ok(PathBuf::from(REBUILDABLE_WINDOWS));
    }
    crate::toolchain::home_folder()
        .map(|home| rebuildable_in(&home))
        .ok_or_else(|| {
            "the system names no home folder, so nothing names the folder to build the \
             dialect in. The build does not go inside the repository. See \
             docs/development.md."
                .to_string()
        })
}

/// `rebuildable_in` returns the folder of the rebuildable folders of a system that
/// keeps them below the home folder `home`.
fn rebuildable_in(home: &Path) -> PathBuf {
    home.join(REBUILDABLE_HOME)
}

/// `build_dir` returns the folder the dialect's CMake project builds in: the folder
/// of [`rebuildable_root`] with `dialect-<name>` below it, where `<name>` is the
/// name of `root`, the folder that holds the workspace `Cargo.toml`. Every worktree
/// of the repository therefore builds in a folder of its own, and no run names a
/// build folder on its command line or in its environment.
pub(crate) fn build_dir(root: &Path) -> PathBuf {
    // The cache asks for this folder to know where to keep its entries. A run that
    // has to build the dialect asks the same question in [`build`], where an unnamed
    // home folder is an error.
    dialect_dir(&rebuildable_root().unwrap_or_default(), root)
}

/// `dialect_dir` returns the build folder of the worktree `root` below the folder of
/// rebuildable folders `rebuildable`. Taking both folders as arguments leaves the
/// pair testable without a home folder.
fn dialect_dir(rebuildable: &Path, root: &Path) -> PathBuf {
    let workspace = root.file_name().unwrap_or_default();
    rebuildable.join(format!("dialect-{}", workspace.to_string_lossy()))
}

/// `build` configures the dialect when its build folder has no build files yet,
/// builds it, and returns the folder that holds `sortnet-opt`. The build folder is
/// [`build_dir`], and `llvm_root` is the folder of the toolchain that the build
/// runs against, which the run hands to the compiler of its own system.
pub(crate) fn build(root: &Path, llvm_root: &Path) -> Result<PathBuf, String> {
    let build_dir = dialect_dir(&rebuildable_root()?, root);
    // Asking Ninja what it would rebuild costs less than starting the build, so the
    // run asks Ninja first and reaches the compiler only when Ninja has work.
    if !ninja_has_work(&build_dir) {
        return Ok(build_dir.join("bin"));
    }
    let built = if cfg!(windows) {
        build_with_powershell(root, llvm_root, &build_dir)
    } else {
        build_with_cmake(root, llvm_root, &build_dir)
    };
    built.map_err(|e| format!("the dialect does not build:\n{e}"))?;
    Ok(build_dir.join("bin"))
}

/// `build_with_powershell` configures and builds the dialect through
/// `tools/mlir/env.ps1`, which loads the MSVC environment, puts the LLVM tools on
/// `PATH` and names the CMake toolchain file, and leaves the build to CMake and
/// Ninja. `llvm_root` is the folder of the toolchain the build runs against, which
/// the script takes as `-LlvmRoot`.
fn build_with_powershell(root: &Path, llvm_root: &Path, build_dir: &Path) -> Result<(), String> {
    let env = root.join("tools").join("mlir").join("env.ps1");
    let source = root.join("dialect");
    let script = format!(
        ". '{env}' -LlvmRoot '{llvm}'\n\
         if (-not (Test-Path '{build}\\build.ninja')) {{\n\
             cmake -G Ninja -S '{source}' -B '{build}' -DCMAKE_BUILD_TYPE=Release\n\
             if ($LASTEXITCODE -ne 0) {{ exit 1 }}\n\
         }}\n\
         cmake --build '{build}'\n\
         exit $LASTEXITCODE",
        env = env.display(),
        llvm = llvm_root.display(),
        source = source.display(),
        build = build_dir.display(),
    );
    run_command(
        Path::new("powershell"),
        &[
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            &script,
        ],
        &[],
        None,
    )
    .map(|_| ())
}

/// `build_with_cmake` configures and builds the dialect with no PowerShell between
/// the run and the compiler. The C++ compiler is the `clang` of the toolchain
/// `llvm_root`, and CMake finds MLIR and LLVM in the `lib/cmake` folders of the same
/// toolchain, which is what `tools/mlir/env.ps1` hands over as `CMAKE_PREFIX_PATH`
/// on Windows. Ninja does the build, and `ninja_has_work` has already said it has
/// work to do.
fn build_with_cmake(root: &Path, llvm_root: &Path, build_dir: &Path) -> Result<(), String> {
    let source = root.join("dialect").display().to_string();
    let build = build_dir.display().to_string();
    let bin = llvm_root.join("bin");
    let clang = bin.join("clang").display().to_string();
    let clangxx = bin.join("clang++").display().to_string();
    let cmake_folder = llvm_root.join("lib").join("cmake");
    let mlir_dir = cmake_folder.join("mlir").display().to_string();
    let llvm_dir = cmake_folder.join("llvm").display().to_string();
    if !build_dir.join("build.ninja").is_file() {
        run_command(
            Path::new("cmake"),
            &[
                "-G",
                "Ninja",
                "-S",
                &source,
                "-B",
                &build,
                "-DCMAKE_BUILD_TYPE=Release",
                &format!("-DCMAKE_C_COMPILER={clang}"),
                &format!("-DCMAKE_CXX_COMPILER={clangxx}"),
                &format!("-DMLIR_DIR={mlir_dir}"),
                &format!("-DLLVM_DIR={llvm_dir}"),
            ],
            &[],
            None,
        )?;
    }
    run_command(Path::new("cmake"), &["--build", &build], &[], None).map(|_| ())
}

/// The line Ninja prints when every output of the build folder is newer than
/// everything it was made from.
const NO_WORK: &str = "ninja: no work to do.";

/// `ninja_has_work` tells whether the build folder of `build_dir` holds work.
/// `ninja -n` names the commands it would run, and says [`NO_WORK`] when it would
/// run none, so the answer needs no compiler and no environment. A folder without
/// build files, a machine without Ninja, and any failure to ask are answered as
/// work, which leaves the decision to CMake and Ninja themselves.
fn ninja_has_work(build_dir: &Path) -> bool {
    if !build_dir.join("build.ninja").is_file() {
        return true;
    }
    let folder = build_dir.display().to_string();
    match run_command(Path::new("ninja"), &["-n", "-C", &folder], &[], None) {
        Ok(text) => !text.lines().any(|line| line == NO_WORK),
        Err(_) => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    /// A worktree builds in a folder of its own below the folder of rebuildable
    /// folders, so two worktrees of one repository never share a CMake cache.
    #[test]
    fn every_worktree_builds_below_the_rebuildable_folder_in_a_folder_of_its_own() {
        let rebuildable = Path::new("/rebuildable/sort-network-mlir");
        assert_eq!(
            dialect_dir(rebuildable, Path::new("/work/sortnet-mlir")),
            rebuildable.join("dialect-sortnet-mlir")
        );
        assert_eq!(
            dialect_dir(rebuildable, Path::new("/work/wt-gpu1")),
            rebuildable.join("dialect-wt-gpu1")
        );
    }

    /// The folder of the rebuildable folders of a system that keeps them below the
    /// home folder is an absolute folder, which is what lets the entries of the gen
    /// cache sit beside the build folder.
    #[test]
    fn the_rebuildable_folder_of_a_home_folder_is_an_absolute_folder() {
        let home = if cfg!(windows) {
            Path::new("C:/Users/you")
        } else {
            Path::new("/home/you")
        };
        let rebuildable = rebuildable_in(home);
        assert!(
            rebuildable.is_absolute(),
            "{} is not an absolute folder",
            rebuildable.display()
        );
        assert_eq!(rebuildable, home.join(".cache").join("sort-network-mlir"));
        assert_eq!(rebuildable.parent().and_then(Path::parent), Some(home));
    }

    /// The build folder of this worktree sits below the folder of the rebuildable
    /// folders and carries the name of the worktree, so no run writes a build folder
    /// into the repository.
    #[test]
    fn the_build_folder_of_a_worktree_never_lies_inside_the_repository() {
        let root = crate::repository_root();
        let workspace = root
            .file_name()
            .expect("the repository root is a named folder");
        let build_dir = build_dir(&root);
        assert!(
            build_dir.is_absolute(),
            "{} is not an absolute folder",
            build_dir.display()
        );
        let rebuildable =
            rebuildable_root().expect("the system names the folder of the rebuildable folders");
        assert_eq!(
            build_dir.parent(),
            Some(rebuildable.as_path()),
            "{} does not sit below the folder of the rebuildable folders",
            build_dir.display()
        );
        assert_eq!(
            build_dir.file_name(),
            Some(OsStr::new(&format!(
                "dialect-{}",
                workspace.to_string_lossy()
            )))
        );
    }
}
