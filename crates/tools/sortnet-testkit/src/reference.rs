//! The `sort` of uutils that the comparison tests of the project stand on: the names a
//! search tries, the reading of `--version`, and the finder that hands back the path of the
//! program. One finder serves every crate that compares a program against the reference, so
//! a machine without the right release says so before a single case ran.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// The release of the sort of uutils that every comparison of the project stands on. A
/// reference of another release answers with other bytes, so a check against that reference
/// would measure the release of the reference and not the program under test.
pub const RELEASE: &str = "0.10.0";

/// The command names a search for the sort of uutils tries, in order.
pub const NAMES: [&str; 3] = ["sort", "uu-sort", "uusort"];

/// The words of `--version` that name the sort of uutils. The word `sort` alone is also the
/// name of the program of the system, which is a program of somebody else.
const MARK: &str = "uutils coreutils";

/// `version_line` returns the first line that the program at `path` wrote for `--version`,
/// or `None` when the program cannot run or refuses the option.
pub fn version_line(path: &Path) -> Option<String> {
    let output = Command::new(path)
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    output
        .status
        .success()
        .then(|| text.lines().next().unwrap_or_default().to_string())
}

/// `release_of` returns the release that the version line `line` names, or `None` for a line
/// that names no sort of uutils at all. The release stands behind the bracket that closes the
/// name of the program.
pub fn release_of(line: &str) -> Option<&str> {
    let (_, after) = line.split_once(MARK)?;
    after.split([')', ' ']).find(|word| !word.is_empty())
}

/// `uutils` returns the path of the sort of uutils of the machine: the first of [`NAMES`]
/// that is a file in a folder of the `PATH` and whose `--version` names [`RELEASE`]. The
/// search runs once for the process, so a run of many cases pays for `--version` once.
///
/// A program that names another release of uutils is refused where it stands, because a
/// comparison against it answers for the wrong release.
pub fn uutils() -> PathBuf {
    static FOUND: OnceLock<PathBuf> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            for candidate in NAMES.into_iter().filter_map(in_path) {
                let Some(line) = version_line(&candidate) else {
                    continue;
                };
                match release_of(&line) {
                    None => {}
                    Some(RELEASE) => return candidate,
                    Some(other) => panic!(
                        "{candidate:?} is the sort of uutils of release {other}, but these \
                         comparisons stand on release {RELEASE}"
                    ),
                }
            }
            panic!(
                "these comparisons need the sort of uutils {RELEASE}: none of {NAMES:?} of the \
                 PATH is that program"
            );
        })
        .clone()
}

/// `in_path` returns the file `name` of a folder of the `PATH` of this process, which is the
/// file a shell would start for that name.
fn in_path(name: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|folder| folder.join(name))
        .find(|path| path.is_file())
}

#[cfg(test)]
mod tests {
    use super::{MARK, NAMES, RELEASE, release_of};

    /// The release is read out of the line the program writes, and a line that names another
    /// program names no release of uutils.
    #[test]
    fn a_version_line_of_uutils_names_its_release() {
        let line = format!("sort ({MARK}) {RELEASE}");
        assert_eq!(release_of(&line), Some(RELEASE));
        assert_eq!(release_of(&format!("sort ({MARK}) 0.9.9")), Some("0.9.9"));
        assert_eq!(
            release_of("sort (GNU coreutils) 9.4"),
            None,
            "the program of the system is no release of uutils"
        );
        assert_eq!(release_of(""), None);
    }

    /// The search tries the three names the reference is installed under, and the release it
    /// insists on is the release of the comparisons.
    #[test]
    fn the_search_names_the_programs_and_the_release_of_the_comparisons() {
        assert_eq!(NAMES, ["sort", "uu-sort", "uusort"]);
        assert_eq!(RELEASE, "0.10.0");
    }
}
