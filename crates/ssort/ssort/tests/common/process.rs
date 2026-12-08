//! The reads of `/proc` that say which processes a run left behind. A comparison that
//! starts a program looks at the process table before and after the run and names the
//! processes of the run's own group that are still standing when it ended.

use std::collections::BTreeSet;
use std::fs;

/// `processes` returns the process identifiers the system holds right now.
pub fn processes() -> BTreeSet<u32> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return BTreeSet::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse::<u32>().ok())
        })
        .collect()
}

/// `strays` returns the processes born during one run that still stand in the process group
/// of the program that ended. A compress program nobody waited for is one of them.
pub fn strays(pid: u32, born_before: &BTreeSet<u32>) -> Vec<String> {
    processes()
        .difference(born_before)
        .filter(|process| process_group(**process) == Some(pid))
        .map(|process| format!("{process} {}", command_line_of(*process)))
        .collect()
}

/// `process_group` returns the process group of `process`, read from its own status line. The
/// third word behind the name is the group.
fn process_group(process: u32) -> Option<u32> {
    let text = fs::read_to_string(format!("/proc/{process}/stat")).ok()?;
    let (_, after) = text.rsplit_once(')')?;
    after
        .split_whitespace()
        .nth(2)
        .and_then(|field| field.parse().ok())
}

/// `command_line_of` returns the words a process was started with, for the report.
fn command_line_of(process: u32) -> String {
    fs::read(format!("/proc/{process}/cmdline"))
        .map(|bytes| {
            String::from_utf8_lossy(&bytes)
                .replace('\0', " ")
                .trim_end()
                .to_string()
        })
        .unwrap_or_default()
}
