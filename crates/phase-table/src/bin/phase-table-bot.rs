#![forbid(unsafe_code)]
#![deny(clippy::wildcard_enum_match_arm)]

//! `phase-table-bot`: Phase dual-transport (`--stdio` or `--connect ws://...`)
//! Guest Bot binary for `magic-table/v1`, running `phase-ai` (`VeryHard` for
//! 1v1, `CEDH` for 3+P, `ThreatAwareness::Full`) over hydrated redacted shadow
//! states by default with `--mode heuristic` fallback.

use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use magic_table_botkit::{BotClient, RemoteJoinConfig};
use magic_table_proto::{ObservationMode, SeatRole};
use phase_ai::config::AiDifficulty;
use phase_table::{PhaseBot, PhaseBotConfig, PhaseBotMode};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ModeArg {
    Ai,
    Heuristic,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DifficultyArg {
    VeryEasy,
    Easy,
    Medium,
    Hard,
    VeryHard,
    Cedh,
}

#[derive(Parser)]
#[command(
    name = "phase-table-bot",
    about = "Phase Guest Bot for magic-table/v1 (stdio NDJSON or remote WebSocket)"
)]
struct Cli {
    /// Display name announced during `hello`.
    #[arg(long, default_value = "phase-bot")]
    name: String,
    /// Bot policy mode (`ai` default using `phase-ai`, or `heuristic` fallback).
    #[arg(long, value_enum, default_value_t = ModeArg::Ai)]
    mode: ModeArg,
    /// Explicit `phase-ai` difficulty (defaults to `very-hard` in 2P and `cedh` in 3+P).
    #[arg(long, value_enum)]
    difficulty: Option<DifficultyArg>,
    /// Per-decision `phase-ai` search time budget in milliseconds.
    #[arg(long, default_value_t = 1500)]
    time_budget_ms: u32,
    /// Run over local stdio NDJSON pipes (default when `--connect` is omitted).
    #[arg(long, default_value_t = false)]
    stdio: bool,
    /// Connect to a remote `table-server` WebSocket endpoint.
    #[arg(long)]
    connect: Option<String>,
    /// Remote table ID (required with `--connect`).
    #[arg(long)]
    table: Option<String>,
    /// Remote seat authentication token (required with `--connect`).
    #[arg(long)]
    token: Option<String>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let cfg = PhaseBotConfig {
        name: cli.name,
        mode: match cli.mode {
            ModeArg::Ai => PhaseBotMode::Ai,
            ModeArg::Heuristic => PhaseBotMode::Heuristic,
        },
        difficulty: cli.difficulty.map(|d| match d {
            DifficultyArg::VeryEasy => AiDifficulty::VeryEasy,
            DifficultyArg::Easy => AiDifficulty::Easy,
            DifficultyArg::Medium => AiDifficulty::Medium,
            DifficultyArg::Hard => AiDifficulty::Hard,
            DifficultyArg::VeryHard => AiDifficulty::VeryHard,
            DifficultyArg::Cedh => AiDifficulty::CEDH,
        }),
        time_budget_ms: cli.time_budget_ms,
    };
    let bot = match PhaseBot::with_config(cfg) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("phase-table-bot init error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut client = BotClient::new(bot);

    if let Some(url) = cli.connect {
        let Some(table_id) = cli.table else {
            eprintln!("phase-table-bot error: --table is required with --connect");
            return ExitCode::FAILURE;
        };
        let Some(seat_token) = cli.token else {
            eprintln!("phase-table-bot error: --token is required with --connect");
            return ExitCode::FAILURE;
        };
        let rt = match tokio::runtime::Runtime::new() {
            Ok(rt) => rt,
            Err(err) => {
                eprintln!("phase-table-bot runtime error: {err}");
                return ExitCode::FAILURE;
            }
        };
        let cfg = RemoteJoinConfig {
            table_id,
            seat_token,
            role: SeatRole::Player,
            preferred_observation_mode: ObservationMode::FullEveryDecision,
        };
        match rt.block_on(client.connect_and_run(&url, cfg)) {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("phase-table-bot ws error: {err}");
                ExitCode::FAILURE
            }
        }
    } else {
        match client.run_stdio() {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("phase-table-bot stdio error: {err}");
                ExitCode::FAILURE
            }
        }
    }
}
