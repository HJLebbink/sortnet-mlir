//! `files` holds every file operation of `cargo xtask` whose failure stops a run.
//! Each failure names the path in the form the documentation writes paths, then
//! says what failed: `<path>: not found`, or `<path>: <text of the system>` for any
//! other failure. A caller adds what the run was doing, never the path again.
//!
//! An operation whose failure the caller answers itself, such as a cache entry that
//! may be missing, stays a direct call of `std::fs` at the caller.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// `failure` returns the message of a failed operation on `path`. A missing file or
/// folder reads as "not found" instead of the raw text of the operating system, and
/// any other failure keeps that text for the detail.
fn failure(path: &Path, error: &std::io::Error) -> String {
    format!("{}: {}", crate::shown(path), reason(error))
}

/// `reason` returns what failed, in the words of [`failure`].
fn reason(error: &std::io::Error) -> String {
    if error.kind() == ErrorKind::NotFound {
        "not found".to_string()
    } else {
        error.to_string()
    }
}

/// `read_file` returns the text of the file at `path`.
pub(crate) fn read_file(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| failure(path, &e))
}

/// `read_file_if_there` returns the text of the file at `path`, or `None` when no
/// file stands at `path`. Any other failure is an error, so a caller that writes the
/// file back never replaces a file the run could not read.
pub(crate) fn read_file_if_there(path: &Path) -> Result<Option<String>, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(failure(path, &e)),
    }
}

/// `write_file` writes `bytes` to `path` and makes the folder that holds the file
/// first. The bytes go out as the bytes stand, so a file that ends in a line feed
/// keeps that ending.
pub(crate) fn write_file(bytes: impl AsRef<[u8]>, path: &Path) -> Result<(), String> {
    make_parents(path)?;
    std::fs::write(path, bytes).map_err(|e| failure(path, &e))
}

/// `make_parents` makes the folder that holds `path`, so that a write or a copy to
/// `path` finds the folder there. A path with no folder in front of the file name
/// names the current folder, which is already there.
pub(crate) fn make_parents(path: &Path) -> Result<(), String> {
    match path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        Some(dir) => make_dir(dir),
        None => Ok(()),
    }
}

/// `make_dir` makes the folder `dir` and every folder above `dir` that is missing.
pub(crate) fn make_dir(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| failure(dir, &e))
}

/// `copy_file` copies the file `from` to `to` and makes the folder of `to` first. A
/// failure names both paths, because either one can be the cause.
pub(crate) fn copy_file(from: &Path, to: &Path) -> Result<(), String> {
    make_parents(to)?;
    std::fs::copy(from, to).map(|_| ()).map_err(|e| {
        format!(
            "copy of {} to {}: {}",
            crate::shown(from),
            crate::shown(to),
            reason(&e)
        )
    })
}

/// `rename` moves the file or the folder `from` to `to`, on one volume. A failure names
/// both paths, because either one can be the cause.
pub(crate) fn rename(from: &Path, to: &Path) -> Result<(), String> {
    std::fs::rename(from, to).map_err(|e| {
        format!(
            "move of {} to {}: {}",
            crate::shown(from),
            crate::shown(to),
            reason(&e)
        )
    })
}

/// `remove_file` removes the file at `path`.
pub(crate) fn remove_file(path: &Path) -> Result<(), String> {
    std::fs::remove_file(path).map_err(|e| failure(path, &e))
}

/// `remove_dir` removes the folder `dir` with everything below the folder.
pub(crate) fn remove_dir(dir: &Path) -> Result<(), String> {
    std::fs::remove_dir_all(dir).map_err(|e| failure(dir, &e))
}

/// `remove_if_there` removes the file or the folder at `path`, and does nothing without one.
pub(crate) fn remove_if_there(path: &Path) -> Result<(), String> {
    if path.is_dir() {
        remove_dir(path)
    } else if path.exists() {
        remove_file(path)
    } else {
        Ok(())
    }
}

/// `file_size` returns the length of the file at `path` in bytes.
pub(crate) fn file_size(path: &Path) -> Result<u64, String> {
    std::fs::metadata(path)
        .map(|metadata| metadata.len())
        .map_err(|e| failure(path, &e))
}

/// `entries` returns the paths of the files and folders directly in `dir`, in the
/// order the file system gives the paths.
pub(crate) fn entries(dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::read_dir(dir)
        .map_err(|e| failure(dir, &e))?
        .map(|entry| {
            entry
                .map(|entry| entry.path())
                .map_err(|e| failure(dir, &e))
        })
        .collect()
}

/// `files_below` returns every file below `dir`, in the order the file system gives
/// the files. A file counts when the extension of the file is one of `extensions`,
/// or when `extensions` is empty and every file counts.
pub(crate) fn files_below(dir: &Path, extensions: &[&str]) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    collect_below(dir, extensions, &mut found)?;
    Ok(found)
}

/// `names_below` returns the path of every file below `dir`, relative to `dir`, with `/`
/// between the parts of a path, in the order of the paths.
pub(crate) fn names_below(dir: &Path) -> Result<Vec<String>, String> {
    let mut names: Vec<String> = files_below(dir, &[])?
        .iter()
        .map(|path| {
            crate::shown(
                path.strip_prefix(dir)
                    .expect("the file lies below the folder"),
            )
        })
        .collect();
    names.sort();
    Ok(names)
}

/// `collect_below` adds every file of `dir`, and of every folder below the folder,
/// whose extension `extensions` allows, as [`files_below`] reads the files.
fn collect_below(dir: &Path, extensions: &[&str], found: &mut Vec<PathBuf>) -> Result<(), String> {
    for path in entries(dir)? {
        if path.is_dir() {
            collect_below(&path, extensions, found)?;
        } else if extensions.is_empty()
            || path
                .extension()
                .is_some_and(|ext| extensions.iter().any(|wanted| *wanted == ext))
        {
            found.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A missing file reads as "not found" behind the name of the file, rather than
    /// as the raw message of the operating system.
    #[test]
    fn a_missing_file_reads_as_not_found_behind_its_name() {
        let name = "no-such-file-for-xtask-tests.txt";
        let error = read_file(Path::new(name)).expect_err("the file does not exist");
        assert_eq!(error, format!("{name}: not found"));
        assert_eq!(read_file_if_there(Path::new(name)), Ok(None));
    }

    /// Every operation of the module names the path of the failure, so a caller never
    /// adds the path a second time.
    #[test]
    fn every_failed_operation_names_its_path() {
        let missing = Path::new("no-such-folder-for-xtask-tests").join("entry.txt");
        let shown = crate::shown(&missing);
        let errors = [
            read_file(&missing).map(drop),
            remove_file(&missing),
            remove_dir(&missing),
            file_size(&missing).map(drop),
            entries(&missing).map(drop),
            files_below(&missing, &[]).map(drop),
        ];
        for error in errors {
            let error = error.expect_err("the path does not exist");
            assert_eq!(error, format!("{shown}: not found"));
        }
        let copied =
            copy_file(&missing, Path::new("elsewhere.txt")).expect_err("the source does not exist");
        assert_eq!(
            copied,
            format!("copy of {shown} to elsewhere.txt: not found")
        );
    }
}
