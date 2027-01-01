#![forbid(unsafe_code)]
#![deny(clippy::wildcard_enum_match_arm)]

//! `phase-table-host`: Phase stdio NDJSON Host engine for `magic-table/v1`.
//! Runs on a 32 MiB stack thread to accommodate Phase's deeply nested recursive types.

use std::process::ExitCode;

use phase_table::PhaseHost;

fn main() -> ExitCode {
    let handle = std::thread::Builder::new()
        .name("phase-table-host".to_owned())
        .stack_size(32 * 1024 * 1024)
        .spawn(|| {
            let mut host = match PhaseHost::new() {
                Ok(h) => h,
                Err(err) => {
                    eprintln!("phase-table-host init error: {err}");
                    return ExitCode::FAILURE;
                }
            };
            match host.serve_stdio() {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("phase-table-host runtime error: {err}");
                    ExitCode::FAILURE
                }
            }
        });
    match handle {
        Ok(h) => h.join().unwrap_or(ExitCode::FAILURE),
        Err(err) => {
            eprintln!("phase-table-host thread spawn error: {err}");
            ExitCode::FAILURE
        }
    }
}
