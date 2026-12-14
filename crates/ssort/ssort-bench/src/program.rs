//! The programs a run times: finding them, proving which program a file is, and
//! timing one call.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use sortnet_testkit::reference;

/// The part a program plays in a comparison.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// The `sort` of uutils, whose output and time `ssort` is compared with.
    Uutils,
    /// The program of this project.
    Ssort,
}

impl Role {
    /// `name` returns the name a table and a CSV file give the program.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Role::Uutils => "uutils",
            Role::Ssort => "ssort",
        }
    }

    /// `proof` says whether the words of `--version` prove that the program at `shown` plays
    /// this part. The sort of uutils has to name the release every comparison of the project
    /// stands on; the name `sort` alone says nothing about the program behind it.
    fn proof(self, shown: &str, version: &str) -> Result<(), String> {
        match self {
            Role::Uutils => match reference::release_of(version) {
                Some(reference::RELEASE) => Ok(()),
                Some(other) => Err(format!(
                    "{shown} is the sort of uutils of release {other}, but a comparison stands on \
                     release {}",
                    reference::RELEASE
                )),
                None => Err(format!(
                    "{shown} is not the sort of uutils of release {}: it says \"{version}\"",
                    reference::RELEASE
                )),
            },
            Role::Ssort => Ok(()),
        }
    }

    /// `commands` returns the command names a search for this part tries.
    fn commands(self) -> &'static [&'static str] {
        match self {
            Role::Uutils => &reference::NAMES,
            Role::Ssort => &[],
        }
    }
}

/// A program that a run times.
#[derive(Debug)]
pub(crate) struct Program {
    pub(crate) role: Role,
    path: PathBuf,
    /// The first line of `--version`.
    pub(crate) version: String,
}

/// What one call of a program did.
#[derive(Debug)]
pub(crate) struct Call {
    pub(crate) elapsed: Duration,
    /// The exit status, or `None` when a signal ended the program.
    pub(crate) status: Option<i32>,
    /// The first line the program wrote to standard error.
    pub(crate) message: String,
}

impl Program {
    /// `at` returns the program at `path`, after it has proved that it plays `role`.
    pub(crate) fn at(role: Role, path: &Path) -> Result<Program, String> {
        let shown = path.display().to_string();
        let version = reference::version_line(path)
            .ok_or_else(|| format!("{shown} does not run with --version"))?;
        role.proof(&shown, &version)?;
        Ok(Program {
            role,
            path: path.to_path_buf(),
            version,
        })
    }

    /// `find` returns the first command of the system that proves it plays `role`.
    pub(crate) fn find(role: Role) -> Option<Program> {
        role.commands()
            .iter()
            .find_map(|command| Program::at(role, Path::new(command)).ok())
    }

    /// `call` runs the program with `arguments` and the locale `locale`, writes its
    /// standard output to the file `stdout`, and times the whole process.
    pub(crate) fn call(
        &self,
        arguments: &[String],
        locale: &str,
        stdout: &Path,
    ) -> Result<Call, String> {
        let file = File::create(stdout)
            .map_err(|problem| format!("cannot create {}: {problem}", stdout.display()))?;
        let mut command = Command::new(&self.path);
        command
            .args(arguments)
            .env("LC_ALL", locale)
            .stdin(Stdio::null())
            .stdout(file)
            .stderr(Stdio::piped());
        let start = Instant::now();
        let output = command
            .output()
            .map_err(|problem| format!("cannot run {}: {problem}", self.path.display()))?;
        let elapsed = start.elapsed();
        let message = String::from_utf8_lossy(&output.stderr);
        Ok(Call {
            elapsed,
            status: output.status.code(),
            message: message.lines().next().unwrap_or_default().to_string(),
        })
    }
}
