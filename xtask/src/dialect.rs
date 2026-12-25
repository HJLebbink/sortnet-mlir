//! Builds the C++ dialect in `dialect/` with CMake and Ninja (design decision
//! D16), on the route of the system the run is on: `tools/mlir/env.ps1` loads the
//! MSVC environment on Windows, and the `clang` of the toolchain compiles directly
//! elsewhere.

use std::path::{Path, PathBuf};

use crate::toolchain::run_command;

/// `build_dir` returns the folder the CMake project of the dialect builds in: the
/// cargo target folder of the workspace `root`, with `dialect-<name>` below the
/// target folder, where `<name>` is the name of `root`. The target folder is the
/// place cargo already keeps rebuildable output, `cargo clean` empties the folder,
/// and git ignores the folder. The name of the workspace keeps two worktrees apart
/// when both share one target folder.
pub(crate) fn build_dir(root: &Path) -> PathBuf {
    let workspace = root.file_name().unwrap_or_default();
    crate::target_dir(root).join(format!("dialect-{}", workspace.display()))
}

/// `build` configures the dialect when the build folder of the dialect has no build files yet,
/// builds the dialect, and returns the folder that holds `sortnet-opt`. The build folder is
/// [`build_dir`], and `llvm_root` is the folder of the toolchain that the build runs against, which
/// the run hands to the compiler of the system of the run.
pub(crate) fn build(root: &Path, llvm_root: &Path) -> Result<PathBuf, String> {
    let build_dir = build_dir(root);
    // Asking Ninja what Ninja would rebuild costs less than starting the build, so
    // the run asks Ninja first and reaches the compiler only when Ninja has work.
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
    let options = [
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        &script,
    ];
    run_command(Path::new("powershell"), &options, &[], None).map(|_| ())
}

/// `build_with_cmake` configures and builds the dialect with no PowerShell between
/// the run and the compiler. The C++ compiler is the `clang` of the toolchain
/// `llvm_root`, and CMake finds MLIR and LLVM in the `lib/cmake` folders of the same
/// toolchain, which is what `tools/mlir/env.ps1` hands over as `CMAKE_PREFIX_PATH`
/// on Windows. Ninja does the build, and `ninja_has_work` has already said that Ninja
/// has work to do.
fn build_with_cmake(root: &Path, llvm_root: &Path, build_dir: &Path) -> Result<(), String> {
    let cmake = |options: &[&str]| run_command(Path::new("cmake"), options, &[], None);
    let build = build_dir.display().to_string();
    if !build_dir.join("build.ninja").is_file() {
        let source = root.join("dialect").display().to_string();
        let set = |name: &str, place: &str| format!("-D{name}={}", llvm_root.join(place).display());
        cmake(&[
            "-G",
            "Ninja",
            "-S",
            &source,
            "-B",
            &build,
            "-DCMAKE_BUILD_TYPE=Release",
            &set("CMAKE_C_COMPILER", "bin/clang"),
            &set("CMAKE_CXX_COMPILER", "bin/clang++"),
            &set("MLIR_DIR", "lib/cmake/mlir"),
            &set("LLVM_DIR", "lib/cmake/llvm"),
        ])?;
    }
    cmake(&["--build", &build]).map(|_| ())
}

/// The line Ninja prints when every output of the build folder is newer than the
/// inputs the output was made from.
const NO_WORK: &str = "ninja: no work to do.";

/// `ninja_has_work` tells whether the build folder of `build_dir` holds work.
/// `ninja -n` names the commands Ninja would run, and says [`NO_WORK`] when Ninja
/// would run none, so the answer needs no compiler and no environment. A folder
/// without build files, a machine without Ninja, and any failure to ask are
/// answered as work, which leaves the decision to CMake and Ninja themselves.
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

    /// A worktree builds below the cargo target folder in a folder with the name of the
    /// worktree, so two worktrees that share one target folder never share a CMake cache,
    /// and git never sees the build.
    #[test]
    fn every_worktree_builds_below_the_target_folder_in_a_folder_of_its_own() {
        let folder = build_dir(&crate::repository_root());
        assert!(folder.is_absolute(), "{}", folder.display());
        for name in ["sortnet-mlir", "wt-gpu1"] {
            let root = Path::new("/work").join(name);
            let expected = crate::target_dir(&root).join(format!("dialect-{name}"));
            assert_eq!(build_dir(&root), expected);
        }
    }
}
