//! Builds the C++ dialect in `dialect/` with CMake and Ninja (design decision
//! D16), on the route of the system the run is on: `tools/mlir/env.ps1` loads the
//! MSVC environment on Windows, and the `clang` of the toolchain compiles directly
//! elsewhere.

use std::path::{Path, PathBuf};

use crate::toolchain::run_command;

/// `build_dir` returns the folder the dialect's CMake project builds in: the cargo
/// target folder of the workspace `root` with `dialect-<name>` below it, where
/// `<name>` is the name of `root`. The target folder is the place cargo already
/// keeps rebuildable output, `cargo clean` empties it, and git ignores it. The name
/// of the workspace keeps two worktrees apart when both share one target folder.
pub(crate) fn build_dir(root: &Path) -> PathBuf {
    dialect_dir(&crate::target_dir(root), root)
}

/// `dialect_dir` returns the build folder of the worktree `root` below the target
/// folder `target`. Taking both folders as arguments leaves the pair testable.
fn dialect_dir(target: &Path, root: &Path) -> PathBuf {
    let workspace = root.file_name().unwrap_or_default();
    target.join(format!("dialect-{}", workspace.to_string_lossy()))
}

/// `build` configures the dialect when its build folder has no build files yet,
/// builds it, and returns the folder that holds `sortnet-opt`. The build folder is
/// [`build_dir`], and `llvm_root` is the folder of the toolchain that the build
/// runs against, which the run hands to the compiler of its own system.
pub(crate) fn build(root: &Path, llvm_root: &Path) -> Result<PathBuf, String> {
    let build_dir = build_dir(root);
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

    /// A worktree builds in a folder of its own below the target folder, so two
    /// worktrees that share one target folder never share a CMake cache.
    #[test]
    fn every_worktree_builds_below_the_target_folder_in_a_folder_of_its_own() {
        let target = Path::new("/shared/target");
        assert_eq!(
            dialect_dir(target, Path::new("/work/sortnet-mlir")),
            target.join("dialect-sortnet-mlir")
        );
        assert_eq!(
            dialect_dir(target, Path::new("/work/wt-gpu1")),
            target.join("dialect-wt-gpu1")
        );
    }

    /// The build folder of this worktree is an absolute folder in the cargo target
    /// folder and carries the name of the worktree, so the entries of the gen cache
    /// sit beside the build folder and git never sees either one.
    #[test]
    fn the_build_folder_of_a_worktree_lies_in_the_target_folder() {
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
        assert_eq!(
            build_dir.parent(),
            Some(crate::target_dir(&root).as_path()),
            "{} does not sit in the target folder",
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
