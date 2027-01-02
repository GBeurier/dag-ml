//! Tables, and the answer to a question on results.
use serde_json::Value;

use crate::store::Column;

/// Named columns with the same number of rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table {
    pub name: String,
    pub columns: Vec<(String, Column)>,
    pub rows: usize,
    /// What a reader of these numbers must know.
    pub notes: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Answer {
    pub record: Value,
    pub tables: Vec<Table>,
    /// Name and bytes.
    pub files: Vec<(String, Vec<u8>)>,
    pub text: Option<String>,
}
