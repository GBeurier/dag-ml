//! A table as a file that other programs read.
use std::io::Write;

use crate::columns::{cells, Sheet};
use crate::files::Result;
use crate::store::{Column, Labels};
use crate::table::Table;

impl Table {
    /// RFC 4180, in UTF-8. A cell without a value is empty. The notes are not written: a program
    /// would read them as rows.
    pub fn to_csv(&self) -> Vec<u8> {
        let mut file = Vec::new();
        // A program skips a line that is empty, so the only cell of a line gets quotes.
        let alone = self.columns.len() == 1;
        for (at, (name, _)) in self.columns.iter().enumerate() {
            separate(&mut file, at);
            csv_text(&mut file, name);
        }
        file.extend_from_slice(b"\r\n");
        for row in 0..self.rows {
            for (at, (_, column)) in self.columns.iter().enumerate() {
                separate(&mut file, at);
                match cell(column, row) {
                    Cell::None if alone => file.extend_from_slice(b"\"\""),
                    Cell::None => {}
                    Cell::Number(value) => number(&mut file, value),
                    Cell::Integer(value) => print(&mut file, value),
                    Cell::Bool(value) => print(&mut file, value),
                    Cell::Text(text) => csv_text(&mut file, text),
                }
            }
            file.extend_from_slice(b"\r\n");
        }
        file
    }

    /// With the notes in the description of the file, under `notes`.
    pub fn to_parquet(&self) -> Result<Vec<u8>> {
        let mut sheet = Sheet::default();
        for (name, column) in &self.columns {
            sheet.push(name, cells(column));
        }
        sheet.bytes(&self.name, &self.notes)
    }

    /// `{"name": …, "notes": […], "rows": [{…}]}`, a record for each row.
    pub fn to_json(&self) -> Vec<u8> {
        let names: Vec<_> = self
            .columns
            .iter()
            .map(|(name, _)| json_text(name))
            .collect();
        let mut file = Vec::new();
        file.extend_from_slice(b"{\"name\":");
        file.extend_from_slice(&json_text(&self.name));
        file.extend_from_slice(b",\"notes\":[");
        for (at, note) in self.notes.iter().enumerate() {
            separate(&mut file, at);
            file.extend_from_slice(&json_text(note));
        }
        file.extend_from_slice(b"],\"rows\":[");
        for row in 0..self.rows {
            separate(&mut file, row);
            file.extend_from_slice(b"\n{");
            for (at, (name, (_, column))) in names.iter().zip(&self.columns).enumerate() {
                separate(&mut file, at);
                file.extend_from_slice(name);
                file.push(b':');
                match cell(column, row) {
                    // JSON has no infinite number.
                    Cell::Number(value) if value.is_finite() => number(&mut file, value),
                    Cell::None | Cell::Number(_) => file.extend_from_slice(b"null"),
                    Cell::Integer(value) => print(&mut file, value),
                    Cell::Bool(value) => print(&mut file, value),
                    Cell::Text(text) => file.extend_from_slice(&json_text(text)),
                }
            }
            file.push(b'}');
        }
        file.extend_from_slice(b"\n]}\n");
        file
    }
}

enum Cell<'a> {
    None,
    Number(f64),
    Integer(i64),
    Bool(bool),
    Text(&'a str),
}

fn cell(column: &Column, row: usize) -> Cell<'_> {
    match column {
        Column::Number(values) if values[row].is_nan() => Cell::None,
        Column::Number(values) => Cell::Number(values[row]),
        Column::Integer(values) => values[row].map_or(Cell::None, Cell::Integer),
        Column::Bool(values) => values[row].map_or(Cell::None, Cell::Bool),
        Column::Text(Labels { values, codes }) => match codes[row] {
            Labels::NONE => Cell::None,
            code => Cell::Text(&values[code as usize]),
        },
    }
}

fn separate(file: &mut Vec<u8>, at: usize) {
    if at > 0 {
        file.push(b',');
    }
}

fn print(file: &mut Vec<u8>, value: impl std::fmt::Display) {
    write!(file, "{value}").expect("memory can be written");
}

/// The shortest text that gives the same number again: `0.1`, `3`, `1e-9`.
fn number(file: &mut Vec<u8>, value: f64) {
    write!(file, "{value:?}").expect("memory can be written");
    if file.ends_with(b".0") {
        file.truncate(file.len() - 2);
    }
}

fn json_text(text: &str) -> Vec<u8> {
    serde_json::to_vec(text).expect("a text has a JSON form")
}

fn csv_text(file: &mut Vec<u8>, text: &str) {
    // Quotes tell an empty text from a cell without a value.
    if !text.is_empty() && !text.contains(['"', ',', '\r', '\n']) {
        return file.extend_from_slice(text.as_bytes());
    }
    file.push(b'"');
    file.extend_from_slice(text.replace('"', "\"\"").as_bytes());
    file.push(b'"');
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::columns::Lines;

    fn table() -> Table {
        let text = Labels {
            values: ["a \"b\", c".to_string(), "blé".into(), "".into()].into(),
            codes: [0, 1, Labels::NONE, 2].into(),
        };
        Table {
            name: "scores".into(),
            columns: vec![
                ("name".into(), Column::Text(text)),
                (
                    "cv,rmse".into(),
                    Column::Number([0.1, 3.0, f64::NAN, -1e-9].into()),
                ),
                (
                    "n".into(),
                    Column::Integer([Some(-2), None, Some(0), Some(9_007_199_254_740_993)].into()),
                ),
                (
                    "ok".into(),
                    Column::Bool([Some(true), Some(false), None, None].into()),
                ),
            ],
            rows: 4,
            notes: vec!["by scan".into()],
        }
    }

    #[test]
    fn csv_quotes_what_needs_it_and_leaves_empty_cells() {
        let text = String::from_utf8(table().to_csv()).unwrap();
        let expected = [
            "name,\"cv,rmse\",n,ok",
            "\"a \"\"b\"\", c\",0.1,-2,true",
            "blé,3,,false",
            ",,0,",
            "\"\",-1e-9,9007199254740993,",
            "",
        ];
        assert_eq!(text, expected.join("\r\n"));
    }

    #[test]
    fn csv_of_one_column_has_no_empty_line() {
        let table = Table {
            columns: vec![("x".into(), Column::Number([f64::NAN, 1e300].into()))],
            rows: 2,
            ..Table::default()
        };
        assert_eq!(table.to_csv(), b"x\r\n\"\"\r\n1e300\r\n");
    }

    #[test]
    fn json_has_a_record_for_each_row() {
        let read: serde_json::Value = serde_json::from_slice(&table().to_json()).unwrap();
        assert_eq!(read["name"], "scores");
        assert_eq!(read["notes"], json!(["by scan"]));
        let first = json!({"name": "a \"b\", c", "cv,rmse": 0.1, "n": -2, "ok": true});
        assert_eq!(read["rows"][0], first);
        let third = json!({"name": null, "cv,rmse": null, "n": 0, "ok": null});
        assert_eq!(read["rows"][2], third);
        assert_eq!(read["rows"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn parquet_keeps_the_types() {
        let table = table();
        let lines = Lines::read("scores", table.to_parquet().unwrap()).unwrap();
        for (name, column) in &table.columns {
            // Not a number is not equal to itself.
            if name != "cv,rmse" {
                assert_eq!(lines.column(name).unwrap(), *column);
            }
        }
        let numbers = lines.maybe_numbers("cv,rmse").unwrap();
        assert_eq!(numbers, [Some(0.1), Some(3.0), None, Some(-1e-9)]);
    }
}
