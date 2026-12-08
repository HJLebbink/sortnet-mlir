//! The system calls of the built program. The sandbox reads them off the binary and kills the program on
//! any other, so every `svc` of the listing must follow a constant that names one of the calls the
//! `sort` it replaces makes.

mod common;

use std::process::Command;

/// The calls the sandbox lets the `sort` of the box make.
const ALLOWED: [(&str, u64); 6] = [
    ("close", 57),
    ("exit_group", 94),
    ("fstat", 80),
    ("openat2", 437),
    ("read", 63),
    ("write", 64),
];

/// Every `svc` of the program follows a constant that names one of the calls of the box tool it
/// replaces.
#[test]
fn every_system_call_of_the_program_is_one_of_the_six_the_box_sort_makes() {
    let program = common::binary();
    let output = Command::new("objdump")
        .args(["-d", "--no-show-raw-insn"])
        .arg(&program)
        .output()
        .expect("objdump could not be run");
    assert!(
        output.status.success(),
        "objdump failed on {}: {}",
        program,
        String::from_utf8_lossy(&output.stderr)
    );
    let listing = String::from_utf8_lossy(&output.stdout);
    // The number a `svc` asks for is the constant behind the last write to `x8`. Anything else that
    // names the register takes the answer away again, because from there on the listing no longer
    // says what the register holds.
    let mut held: Option<u64> = None;
    let mut calls = Vec::new();
    for line in listing.lines() {
        let Some(body) = line.split(':').nth(1) else {
            continue;
        };
        let body = body.trim_start();
        if body.starts_with("svc") {
            calls.push((held, line.to_string()));
            held = None;
            continue;
        }
        held = match set_x8(body) {
            Some(number) => Some(number),
            None if mentions_x8(body) => None,
            None => held,
        };
    }
    assert!(!calls.is_empty(), "the listing holds no system call");
    for (held, svc) in &calls {
        let number = held.unwrap_or_else(|| {
            panic!("a `svc` follows no constant that names a system call: {svc}")
        });
        assert!(
            ALLOWED.iter().any(|&(_, call)| call == number),
            "the program asks system call {number} at {svc}, which is outside the list of the box \
             sort: {:?}",
            ALLOWED
        );
    }
}

/// `set_x8` answers the constant a line puts in `x8`, and `None` for every other line. Only a
/// constant is an answer: a call number that came from a register names nothing the sandbox can
/// check.
fn set_x8(body: &str) -> Option<u64> {
    let (mnemonic, operands) = body.split_once([' ', '\t'])?;
    if mnemonic != "mov" {
        return None;
    }
    let (target, value) = operands.split_once(',')?;
    if !matches!(target.trim(), "x8" | "w8") {
        return None;
    }
    let hex = value.trim().strip_prefix("#0x")?;
    // The listing writes the value once more after the constant, as its own comment:
    // `mov x8, #0x40  // #64`, which is no part of the constant.
    let digits: String = hex.chars().take_while(char::is_ascii_hexdigit).collect();
    if digits.is_empty() {
        return None;
    }
    u64::from_str_radix(&digits, 16).ok()
}

/// Whether the line names `x8` at all, which is to say whether it can leave the register holding
/// something other than the constant the last `mov` gave it.
fn mentions_x8(body: &str) -> bool {
    body.split(|letter: char| !letter.is_ascii_alphanumeric())
        .any(|word| word == "x8" || word == "w8")
}
