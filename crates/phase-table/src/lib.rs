#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]
#![recursion_limit = "512"]

//! Pure MIT OR Apache-2.0 `magic-table/v1` Host and Guest Bot adapters for Phase.

pub mod bot;
pub mod db;
pub mod events;
pub mod handles;
pub mod host;
pub mod project;
pub mod prompt;
pub mod shadow;

pub use bot::{PhaseBot, PhaseBotConfig, PhaseBotMode};
pub use db::PhaseCardDb;
pub use host::PhaseHost;
