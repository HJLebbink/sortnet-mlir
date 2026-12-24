//! `archive` moves the generated files between machines, so that a clone builds and
//! tests the Rust code without the LLVM toolchain (design decision D7).
//!
//! A run of `cargo xtask gen` writes tens of thousands of files, too many for the history
//! of the repository. The repository therefore checks in one line, the digest of the
//! published files of `generated/`, and the files travel in an archive named after the
//! digest. The published files are all files but the files of [`UNPUBLISHED`].
//!
//! - `cargo xtask archive` packs the published files and writes the digest file. The
//!   maintainer uploads the archive to the release [`RELEASE`] of the repository.
//! - `cargo xtask fetch` downloads the archive that the digest file names, and puts the
//!   files in `generated/` only when the files have the checked-in digest.
//!
//! The commands run `git`, `curl` and `tar`, which Windows and Linux offer without a
//! toolchain.

use std::path::{Path, PathBuf};

use crate::files;
use crate::generation::{GENERATED, MLIR_DIR};
use crate::gpu::GPU_COUNTS_MD;
use crate::threads;
use crate::toolchain::run_command;

/// The folder and the file of `generated/` that no digest covers and no archive holds. No
/// build and no test reads either of the two. [`MLIR_DIR`] holds most of the bytes of
/// `generated/`. A run writes [`GPU_COUNTS_MD`] only on a machine with a CUDA toolkit, so
/// a digest that covered the table would depend on the machine of the run.
const UNPUBLISHED: [&str; 2] = [MLIR_DIR, GPU_COUNTS_MD];

/// The checked-in file that holds the [`Digest`] of the published files.
const DIGEST_TXT: &str = "tools/generated-files.txt";

/// The first lines of [`DIGEST_TXT`], which tell a reader what the digest names.
const DIGEST_HEADER: &str = "\
# The digest of the published files of generated/, which names the archive that
# `cargo xtask fetch` downloads. `cargo xtask archive` writes the digest.
# See docs/development.md, section \"First build and tests\".
";

/// The tag of the GitHub release that holds the archives, and the name of the folder in
/// the cargo target folder that holds the archives of this machine.
const RELEASE: &str = "generated-files";

/// The folder that receives the files of an archive before the check of the digest. The
/// folder lies in the repository, on the volume of `generated/`, so one rename puts the
/// checked files in place.
const UNPACKED: &str = "build/fetched";

/// The count of hexadecimal digits of a hash that `git hash-object` prints.
const HASH_DIGITS: usize = 40;

/// The files that one run of `git` hashes, and the runs at one time.
const HASHED_AT_ONCE: usize = 1_000;
const HASHERS: usize = 8;

/// `Digest` names the published files of a folder: the hash of the list of the files,
/// where each line holds the hash and the path of one file. Two folders share a digest
/// only when the folders hold the same published files with the same bytes.
#[derive(Debug, PartialEq, Eq)]
struct Digest(String);

impl Digest {
    /// `of_folder` returns the digest of the published files of `dir`, a folder with the
    /// content of `generated/`. `git` hashes the bytes as the bytes stand, so a
    /// line-ending setting of the machine changes no digest.
    fn of_folder(dir: &Path) -> Result<Digest, String> {
        let mut names = files::names_below(dir)?;
        names.retain(|name| {
            let path = Path::new(GENERATED).join(name);
            !UNPUBLISHED.iter().any(|entry| path.starts_with(entry))
        });
        // `git` reads a relative path from the top folder of the repository, whatever the
        // current folder is, so `git` gets full paths.
        let paths: Vec<String> = names
            .iter()
            .map(|name| crate::shown(&dir.join(name)))
            .collect();
        // The files hold 700 MB, so several runs of `git` share the paths.
        let chunks: Vec<&[String]> = paths.chunks(HASHED_AT_ONCE).collect();
        let hashes = threads::in_order(threads::at_most(HASHERS), chunks.len(), |at| {
            git_hash(&["--no-filters", "--stdin-paths"], &lines(chunks[at]))
        });
        let hashes: String = hashes.into_iter().collect::<Result<_, String>>()?;
        let hashes: Vec<&str> = hashes.lines().collect();
        if hashes.len() != names.len() {
            return Err(format!(
                "git hashed {} of the {} files of {}",
                hashes.len(),
                names.len(),
                crate::shown(dir)
            ));
        }
        let list: Vec<String> = hashes
            .iter()
            .zip(&names)
            .map(|(hash, name)| format!("{hash} {name}"))
            .collect();
        Digest::parse(git_hash(&["--stdin"], &lines(&list))?.trim())
    }

    /// `parse` reads a digest, and refuses a text that is no hash of `git`. The digest
    /// becomes a part of a file name and of a URL, so no other text may pass.
    fn parse(text: &str) -> Result<Digest, String> {
        let is_hash = text.len() == HASH_DIGITS
            && text
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'));
        if is_hash {
            Ok(Digest(text.to_string()))
        } else {
            Err(format!("`{text}` is no digest of generated files"))
        }
    }

    /// `published` returns the digest that [`DIGEST_TXT`] of the repository `root` holds,
    /// or `None` when the repository holds no such file.
    fn published(root: &Path) -> Result<Option<Digest>, String> {
        let path = root.join(DIGEST_TXT);
        let Some(text) = files::read_file_if_there(&path)? else {
            return Ok(None);
        };
        let line = text
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty() && !line.starts_with('#'))
            .unwrap_or_default();
        Digest::parse(line)
            .map(Some)
            .map_err(|e| format!("{DIGEST_TXT}: {e}"))
    }

    /// `archive_name` returns the file name of the archive of the files.
    fn archive_name(&self) -> String {
        format!("{}.tar.gz", self.0)
    }

    /// `url` returns the address of the archive in the release [`RELEASE`].
    fn url(&self) -> String {
        format!(
            "{}/releases/download/{RELEASE}/{}",
            env!("CARGO_PKG_REPOSITORY"),
            self.archive_name()
        )
    }
}

/// `git_hash` runs `git hash-object` with `args` and returns the printed hashes.
fn git_hash(args: &[&str], stdin: &str) -> Result<String, String> {
    let args: Vec<&str> = ["hash-object"].iter().chain(args).copied().collect();
    run_command(Path::new("git"), &args, stdin.as_bytes(), None)
}

/// `lines` returns the text that holds each entry of `entries` on a line.
fn lines(entries: &[String]) -> String {
    entries.iter().map(|entry| format!("{entry}\n")).collect()
}

/// `archives` returns the folder that holds the archives of this machine.
fn archives(root: &Path) -> PathBuf {
    crate::target_dir(root).join(RELEASE)
}

/// `pack` writes the archive and the digest file, and prints the command
/// that uploads the archive.
pub(crate) fn pack(root: &Path) -> Result<(), String> {
    let archive = pack_into(root, &archives(root))?;
    println!(
        "wrote {} and {DIGEST_TXT}\n\
         Upload the archive before you push the digest file:\n  \
         gh release upload {RELEASE} \"{}\"",
        crate::shown(&archive),
        crate::shown(&archive)
    );
    Ok(())
}

/// `pack_into` writes the archive of the published files into the folder `archives`, and
/// the digest into [`DIGEST_TXT`]. The result is the path of the archive.
fn pack_into(root: &Path, archives: &Path) -> Result<PathBuf, String> {
    let digest = Digest::of_folder(&root.join(GENERATED))
        .map_err(|e| format!("{e}\nRun cargo xtask gen first."))?;
    files::make_dir(archives)?;
    let name = digest.archive_name();
    let excluded = UNPUBLISHED.map(|entry| format!("--exclude={entry}"));
    let root_name = crate::shown(root);
    // Without `--numeric-owner`, the archive names the user account of the machine.
    let mut args = vec!["--numeric-owner"];
    args.extend(excluded.iter().map(String::as_str));
    args.extend(["-czf", &name, "-C", &root_name, GENERATED]);
    tar(&args, archives)?;
    files::write_file(
        format!("{DIGEST_HEADER}{}\n", digest.0),
        &root.join(DIGEST_TXT),
    )?;
    Ok(archives.join(name))
}

/// `fetch` puts the published files in `generated/`, and says whether the folder changed.
pub(crate) fn fetch(root: &Path) -> Result<(), String> {
    match fetch_through(root, &archives(root), download)? {
        Fetched::AlreadyThere => println!("generated/ already holds the published files"),
        Fetched::Replaced => println!("generated/ holds the published files"),
    }
    Ok(())
}

/// What a run of [`fetch`] did to `generated/`.
#[derive(Debug, PartialEq, Eq)]
enum Fetched {
    /// The folder held the published files before the run.
    AlreadyThere,
    /// The run put the published files in place of the folder.
    Replaced,
}

/// `fetch_through` puts the published files in `generated/` of `root`. An archive that
/// stands in the folder `archives` spares the download, and `download` writes a missing
/// archive to a path. The files replace `generated/` only after the check of the digest,
/// so a damaged archive leaves `generated/` as the folder stands.
fn fetch_through(
    root: &Path,
    archives: &Path,
    download: impl Fn(&str, &Path) -> Result<(), String>,
) -> Result<Fetched, String> {
    let digest = Digest::published(root)?.ok_or_else(|| {
        format!(
            "{DIGEST_TXT} does not exist, so no archive of the generated files is published \
             for this checkout. Run cargo xtask gen, which needs the LLVM toolchain that \
             docs/development.md describes."
        )
    })?;
    let generated = root.join(GENERATED);
    if generated.is_dir() && Digest::of_folder(&generated)? == digest {
        return Ok(Fetched::AlreadyThere);
    }
    let name = digest.archive_name();
    let archive = archives.join(&name);
    if !archive.is_file() {
        files::make_dir(archives)?;
        download(&digest.url(), &archive)?;
    }
    let unpacked = root.join(UNPACKED);
    files::remove_if_there(&unpacked)?;
    files::make_dir(&unpacked)?;
    // `-m` gives every file the time of the fetch. Cargo reruns a build script only for a file
    // that is newer than the last run of the script, and the archive holds older times.
    let checked = tar(&["-xzmf", &name, "-C", &crate::shown(&unpacked)], archives)
        .and_then(|()| Digest::of_folder(&unpacked.join(GENERATED)))
        .and_then(|found| {
            if found == digest {
                Ok(())
            } else {
                Err(format!("the files have the digest {}", found.0))
            }
        });
    if let Err(problem) = checked {
        // The next run downloads the archive again instead of reading the damaged copy.
        files::remove_file(&archive)?;
        files::remove_dir(&unpacked)?;
        return Err(format!(
            "{name} does not hold the files that {DIGEST_TXT} names: {problem}\n\
             generated/ is unchanged. Run cargo xtask fetch again."
        ));
    }
    files::remove_if_there(&generated)?;
    files::rename(&unpacked.join(GENERATED), &generated)?;
    files::remove_dir(&unpacked)?;
    Ok(Fetched::Replaced)
}

/// `download` writes the file at `url` to `path`. The bytes go to a second name first, so
/// a download that stops halfway leaves no file at `path`.
fn download(url: &str, path: &Path) -> Result<(), String> {
    let part = path.with_extension("part");
    println!("downloading {url}");
    run_command(
        Path::new("curl"),
        &[
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--output",
            &crate::shown(&part),
            url,
        ],
        b"",
        None,
    )?;
    files::rename(&part, path)
}

/// `tar` runs `tar` with `args` in the folder `archives`. The caller names the archive
/// without a folder, because GNU `tar` reads the text before a colon, such as the drive
/// letter of a Windows path, as the name of a remote machine.
fn tar(args: &[&str], archives: &Path) -> Result<(), String> {
    run_command(Path::new("tar"), args, b"", Some(archives)).map(drop)
}

/// `warn_when_unpublished` prints a warning when `generated/` differs from the published
/// files, because a clone that runs `cargo xtask fetch` then builds other code than the
/// checkout of the run. A repository without a digest file publishes no files and gets no warning.
pub(crate) fn warn_when_unpublished(root: &Path) -> Result<(), String> {
    let Some(published) = Digest::published(root)? else {
        return Ok(());
    };
    if Digest::of_folder(&root.join(GENERATED))? != published {
        anstream::eprintln!(
            "warning: generated/ differs from the published files that {DIGEST_TXT} names. \
             Run cargo xtask archive before the commit of the change."
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::time::{Duration, SystemTime};

    use super::*;
    use crate::fixtures::temp_folder;

    /// The start of the name of the temporary folder of each test below.
    const TEST_FOLDER: &str = "sortnet-archive-test";

    /// The generated files of the small repository of a test, by path below `generated/`.
    const FILES: [(&str, &str); 3] = [
        ("asm/avx512/sort.s", "sort:\n\tretq\n"),
        ("rust/avx512.rs", "// bindings\n"),
        ("rust/version.txt", "0.1.0\n"),
    ];

    /// `repository` returns a `git` repository whose `generated/` holds [`FILES`]. Outside
    /// a repository, `git` reads a relative path from the current folder, so a test in a
    /// plain folder would pass with paths that fail in a clone.
    fn repository(name: &str) -> PathBuf {
        let root = temp_folder(TEST_FOLDER, name);
        run_command(
            Path::new("git"),
            &["init", "--quiet", &crate::shown(&root)],
            b"",
            None,
        )
        .unwrap();
        for (path, text) in FILES {
            files::write_file(text, &root.join(GENERATED).join(path)).unwrap();
        }
        root
    }

    /// `digest` returns the digest of `generated/` of the repository `root`.
    fn digest(root: &Path) -> Digest {
        Digest::of_folder(&root.join(GENERATED)).unwrap()
    }

    /// The download of a test whose archive stands in the folder of the archives.
    fn no_download(url: &str, _: &Path) -> Result<(), String> {
        Err(format!("the test downloads {url}"))
    }

    /// The bytes and the path of every file decide the digest.
    #[test]
    fn a_changed_byte_and_a_changed_name_change_the_digest() {
        let root = repository("digest");
        let before = digest(&root);
        assert_eq!(digest(&root), before, "the digest repeats");
        let listing = root.join(GENERATED).join(FILES[0].0);
        files::write_file("sort:\n\tret\n", &listing).unwrap();
        assert_ne!(digest(&root), before, "a listing changed");
        files::write_file(FILES[0].1, &listing).unwrap();
        assert_eq!(digest(&root), before, "the listing is back");
        files::rename(&listing, &listing.with_file_name("sort2.s")).unwrap();
        assert_ne!(digest(&root), before, "a listing has a new name");
        files::remove_dir(&root).unwrap();
    }

    /// The entries of [`UNPUBLISHED`] change no digest and travel in no archive.
    #[test]
    fn an_unpublished_entry_changes_no_digest_and_travels_in_no_archive() {
        let root = repository("unpublished");
        let archives = root.join("archives");
        let published = digest(&root);
        let stage_file = root.join(MLIR_DIR).join("sort.sortnet.mlir");
        files::write_file("module {}\n", &stage_file).unwrap();
        files::write_file("| kernel |\n", &root.join(GPU_COUNTS_MD)).unwrap();
        assert_eq!(digest(&root), published);
        pack_into(&root, &archives).unwrap();
        files::remove_dir(&root.join(GENERATED)).unwrap();
        assert_eq!(
            fetch_through(&root, &archives, no_download),
            Ok(Fetched::Replaced)
        );
        for entry in UNPUBLISHED {
            assert!(!root.join(entry).exists(), "the archive holds {entry}");
        }
        files::remove_dir(&root).unwrap();
    }

    /// `pack_into` writes the digest file that [`Digest::published`] reads, and a fetch
    /// from the archive replaces every file of `generated/`, whatever the folder held.
    #[test]
    fn a_fetch_restores_exactly_the_packed_files() {
        let root = repository("round-trip");
        let archives = root.join("archives");
        let packed = digest(&root);
        let archive = pack_into(&root, &archives).unwrap();
        assert_eq!(archive, archives.join(packed.archive_name()));
        assert_eq!(Digest::published(&root).unwrap().as_ref(), Some(&packed));
        assert_eq!(
            fetch_through(&root, &archives, no_download),
            Ok(Fetched::AlreadyThere)
        );

        files::write_file("stale", &root.join(GENERATED).join("asm/avx2/stale.s")).unwrap();
        files::remove_file(&root.join(GENERATED).join(FILES[1].0)).unwrap();
        assert_eq!(
            fetch_through(&root, &archives, no_download),
            Ok(Fetched::Replaced)
        );
        assert_eq!(digest(&root), packed);

        files::remove_dir(&root.join(GENERATED)).unwrap();
        assert_eq!(
            fetch_through(&root, &archives, no_download),
            Ok(Fetched::Replaced),
            "a fresh clone holds no generated files"
        );
        assert_eq!(digest(&root), packed);
        assert!(!root.join(UNPACKED).exists());
        files::remove_dir(&root).unwrap();
    }

    /// A fetched file carries the time of the fetch and not the time of the packed file, so cargo
    /// reruns the build scripts that ran before the fetch.
    #[test]
    fn a_fetched_file_is_newer_than_the_packed_file() {
        let root = repository("times");
        let archives = root.join("archives");
        let listing = root.join(GENERATED).join(FILES[0].0);
        let packed = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
        let file = File::options().write(true).open(&listing).unwrap();
        file.set_modified(packed).unwrap();
        drop(file);
        pack_into(&root, &archives).unwrap();
        files::remove_dir(&root.join(GENERATED)).unwrap();
        fetch_through(&root, &archives, no_download).unwrap();
        let fetched = std::fs::metadata(&listing).unwrap().modified().unwrap();
        assert!(fetched > packed, "{fetched:?}");
        files::remove_dir(&root).unwrap();
    }

    /// A missing archive comes from the address that holds the digest.
    #[test]
    fn a_missing_archive_is_downloaded_once() {
        let root = repository("download");
        let packed = pack_into(&root, &root.join("uploaded")).unwrap();
        let name = digest(&root).archive_name();
        files::remove_dir(&root.join(GENERATED)).unwrap();
        let archives = root.join("archives");
        let copy = |url: &str, path: &Path| {
            assert!(url.ends_with(&format!("/releases/download/{RELEASE}/{name}")));
            files::copy_file(&packed, path)
        };
        assert_eq!(fetch_through(&root, &archives, copy), Ok(Fetched::Replaced));
        files::remove_dir(&root.join(GENERATED)).unwrap();
        assert_eq!(
            fetch_through(&root, &archives, no_download),
            Ok(Fetched::Replaced),
            "the second run reads the archive of the first run"
        );
        files::remove_dir(&root).unwrap();
    }

    /// An archive with other files than the digest names, and a file that is no archive,
    /// leave `generated/` unchanged and leave no archive that a later run would read.
    #[test]
    fn a_wrong_archive_changes_no_generated_file() {
        let root = repository("wrong");
        let archives = root.join("archives");
        let archive = pack_into(&root, &archives).unwrap();
        let listing = root.join(GENERATED).join(FILES[0].0);
        files::write_file("changed\n", &listing).unwrap();
        let changed = digest(&root);

        let other = root.join("other");
        files::write_file("other\n", &other.join(GENERATED).join(FILES[0].0)).unwrap();
        let wrong = pack_into(&other, &other.join("archives")).unwrap();
        files::copy_file(&wrong, &archive).unwrap();
        let error = fetch_through(&root, &archives, no_download).unwrap_err();
        assert!(error.contains("generated/ is unchanged"), "{error}");
        assert_eq!(digest(&root), changed);
        assert!(!archive.exists());

        files::write_file("no archive", &archive).unwrap();
        fetch_through(&root, &archives, no_download).unwrap_err();
        assert_eq!(digest(&root), changed);
        assert!(!archive.exists());
        files::remove_dir(&root).unwrap();
    }

    /// A checkout without a digest file sends the reader to `cargo xtask gen`, and a
    /// digest file with another text than a digest is an error that names the file.
    #[test]
    fn a_digest_file_is_absent_or_holds_a_digest() {
        let root = repository("digest-file");
        let archives = root.join("archives");
        let absent = fetch_through(&root, &archives, no_download).unwrap_err();
        assert!(absent.contains("cargo xtask gen"), "{absent}");
        for text in ["", "# only a comment\n", "../../etc\n", "ABCDEF\n"] {
            files::write_file(text, &root.join(DIGEST_TXT)).unwrap();
            let error = fetch_through(&root, &archives, no_download).unwrap_err();
            assert!(error.starts_with(DIGEST_TXT), "{error}");
        }
        files::remove_dir(&root).unwrap();
    }
}
