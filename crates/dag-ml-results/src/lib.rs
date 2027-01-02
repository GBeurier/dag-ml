//! The results of a run as typed columns: its samples, its models, the predictions of each fit, its
//! scores and its searches. A [`store::RunStore`] holds one run. The other modules read it, score
//! it, write its files and give tables to a language.
//!
//! The crate executes nothing and knows no host. It reads a fitted model no more than its name.
mod columns;
pub mod common;
pub mod files;
pub mod frame;
pub mod names;
pub mod read;
pub mod scores;
pub mod store;
pub mod table;
mod table_files;
