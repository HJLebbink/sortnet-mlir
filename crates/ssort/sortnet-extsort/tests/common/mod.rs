//! The parts two runs of the merge tests share: the equality `unique` drops a line on, the
//! joining of lines into one text ended by its terminator, the reading of one text back into
//! lines, and the folder a run writes its inputs, its output and its temporary files to.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use sortnet_extsort::{Input, Scratch};

/// `same` says whether two lines are the same bytes, which is the equality `unique` drops
/// a line on when the order is the byte order.
pub fn same(left: &[u8], right: &[u8]) -> bool {
    left == right
}

/// `joined` returns `lines` as one text, with `terminator` behind every line.
pub fn joined<T: AsRef<[u8]>>(lines: &[T], terminator: u8) -> Vec<u8> {
    let mut text = Vec::new();
    for line in lines {
        text.extend_from_slice(line.as_ref());
        text.push(terminator);
    }
    text
}

/// `split` returns the lines of `text`: one per run of `terminator`, and the bytes behind the
/// last terminator as a line of their own.
pub fn split(text: &[u8], terminator: u8) -> Vec<Vec<u8>> {
    let mut start = 0;
    let mut found = Vec::new();
    for (at, &byte) in text.iter().enumerate() {
        if byte == terminator {
            found.push(text[start..at].to_vec());
            start = at + 1;
        }
    }
    if start < text.len() {
        found.push(text[start..].to_vec());
    }
    found
}

/// The count of folders made so far this run, so that two tests never share one.
static FOLDERS: AtomicUsize = AtomicUsize::new(0);

/// The folders one test uses: the inputs, the output, and the folder named for the temporary
/// files. The folder is removed at the end of the run.
pub struct Folder {
    /// The folder of the inputs and of the output.
    pub path: PathBuf,
    /// The folder the library is told to write its temporary files to.
    pub temporary: PathBuf,
}

impl Folder {
    /// `new` makes the two folders of one run, named for `name`. A folder of an earlier run
    /// of the same name is cleared first.
    pub fn new(name: &str) -> Folder {
        let number = FOLDERS.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sortnet-extsort-{name}-{}-{number}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        let temporary = path.join("t");
        fs::create_dir_all(&temporary).unwrap();
        Folder { path, temporary }
    }

    /// `write` puts `content` in the file `name` and returns its path.
    pub fn write(&self, name: &str, content: &[u8]) -> PathBuf {
        let path = self.path.join(name);
        fs::write(&path, content).unwrap();
        path
    }

    /// `text` writes `content` to `name` and returns the input that names it.
    pub fn text(&self, name: &str, content: &[u8]) -> Input {
        Input::Path(self.write(name, content))
    }

    /// `texts` writes each item of `groups` as one file whose lines end in `terminator`.
    pub fn texts(&self, groups: &[Vec<Vec<u8>>], terminator: u8) -> Vec<Input> {
        groups
            .iter()
            .enumerate()
            .map(|(number, lines)| self.text(&format!("f{number}"), &joined(lines, terminator)))
            .collect()
    }

    /// `inputs` writes `texts` as `f0`, `f1`, ... and returns them as inputs.
    pub fn inputs(&self, texts: &[Vec<u8>]) -> Vec<Input> {
        texts
            .iter()
            .enumerate()
            .map(|(number, text)| Input::Path(self.write(&format!("f{number}"), text)))
            .collect()
    }

    /// `read` returns the bytes of `name`.
    pub fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.path.join(name)).unwrap_or_else(|source| {
            panic!("cannot read {}: {source}", self.path.join(name).display())
        })
    }

    /// `scratch` names the one folder the library may use for its temporary files.
    pub fn scratch(&self) -> Scratch {
        Scratch::new(vec![self.temporary.clone()]).expect("one folder is named")
    }

    /// `left_behind` lists what stands in the folder of the temporary files.
    pub fn left_behind(&self) -> Vec<PathBuf> {
        fs::read_dir(&self.temporary)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .map(|entry| entry.path())
                    .collect()
            })
            .unwrap_or_default()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
