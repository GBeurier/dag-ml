//! The one binary form of an answer that every language reads and writes: a JSON header that
//! describes the columns, then their numbers, little-endian, each column at a multiple of 8.
use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::files::{FileError, Result};
use crate::store::{Column, Labels};
use crate::table::{Answer, Table};

const START: &[u8; 4] = b"N4F1";
/// A `bool` without a value.
const NO_BOOL: u8 = 255;

#[derive(Serialize, Deserialize)]
struct Header<'a> {
    #[serde(default)]
    record: Cow<'a, Value>,
    #[serde(default)]
    text: Option<Cow<'a, str>>,
    #[serde(default)]
    tables: Vec<TableHead<'a>>,
    #[serde(default)]
    files: Vec<FileHead<'a>>,
}

#[derive(Serialize, Deserialize)]
struct TableHead<'a> {
    name: Cow<'a, str>,
    rows: usize,
    #[serde(default)]
    notes: Cow<'a, [String]>,
    columns: Vec<ColumnHead<'a>>,
}

#[derive(Serialize, Deserialize)]
struct ColumnHead<'a> {
    name: Cow<'a, str>,
    #[serde(rename = "type")]
    kind: Kind,
    at: usize,
    size: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    values: Option<Cow<'a, [String]>>,
}

#[derive(Serialize, Deserialize)]
struct FileHead<'a> {
    name: Cow<'a, str>,
    at: usize,
    size: usize,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    F64,
    Int,
    Bool,
    Text,
}

impl Kind {
    /// The bytes of a cell.
    fn size(self) -> usize {
        match self {
            Self::F64 | Self::Int => 8,
            Self::Bool => 1,
            Self::Text => 4,
        }
    }
}

/// Where the next block starts, after one that ends at `end`.
fn aligned(end: usize) -> usize {
    end.next_multiple_of(8)
}

pub fn write_frame(answer: &Answer) -> Vec<u8> {
    // The end of the blocks so far, from the start of the data.
    let mut end = 0;
    let mut place = |size: usize| {
        let at = aligned(end);
        end = at + size;
        at
    };
    let tables = answer.tables.iter().map(|table| TableHead {
        name: Cow::Borrowed(&table.name),
        rows: table.rows,
        notes: Cow::Borrowed(&table.notes),
        columns: table
            .columns
            .iter()
            .map(|(name, column)| {
                let (kind, values) = match column {
                    Column::Number(_) => (Kind::F64, None),
                    Column::Integer(_) => (Kind::Int, None),
                    Column::Bool(_) => (Kind::Bool, None),
                    Column::Text(labels) => (Kind::Text, Some(Cow::Borrowed(&labels.values[..]))),
                };
                let size = table.rows * kind.size();
                ColumnHead {
                    name: Cow::Borrowed(name),
                    kind,
                    at: place(size),
                    size,
                    values,
                }
            })
            .collect(),
    });
    let tables = tables.collect();
    let files = answer.files.iter().map(|(name, bytes)| FileHead {
        name: Cow::Borrowed(name),
        at: place(bytes.len()),
        size: bytes.len(),
    });
    let header = Header {
        record: Cow::Borrowed(&answer.record),
        text: answer.text.as_deref().map(Cow::Borrowed),
        tables,
        files: files.collect(),
    };
    let header = serde_json::to_vec(&header).expect("names and values have a JSON form");

    let length = aligned(header.len());
    let start = START.len() + 4 + length;
    let mut frame = Vec::with_capacity(start + end);
    frame.extend_from_slice(START);
    let announced = u32::try_from(length).expect("the header of a frame is below 4 GB");
    frame.extend_from_slice(&announced.to_le_bytes());
    frame.extend_from_slice(&header);
    frame.resize(start, b' ');
    for (_, column) in answer.tables.iter().flat_map(|table| &table.columns) {
        // `start` is a multiple of 8, so the places in the frame and in the data agree.
        frame.resize(aligned(frame.len()), 0);
        match column {
            Column::Number(values) => {
                for value in values.iter() {
                    frame.extend_from_slice(&value.to_le_bytes());
                }
            }
            Column::Integer(values) => {
                for value in values.iter() {
                    let value = value.map_or(f64::NAN, |value| value as f64);
                    frame.extend_from_slice(&value.to_le_bytes());
                }
            }
            Column::Bool(values) => {
                frame.extend(values.iter().map(|value| value.map_or(NO_BOOL, u8::from)));
            }
            Column::Text(labels) => {
                for code in labels.codes.iter() {
                    frame.extend_from_slice(&code.to_le_bytes());
                }
            }
        }
    }
    for (_, bytes) in &answer.files {
        frame.resize(aligned(frame.len()), 0);
        frame.extend_from_slice(bytes);
    }
    frame
}

/// Read a frame. It can come from a file of the user: a wrong one gives an error.
pub fn read_frame(bytes: &[u8]) -> Result<Answer> {
    let (start, rest) = bytes
        .split_first_chunk::<4>()
        .ok_or_else(|| wrong("it is too short"))?;
    if start != START {
        return Err(wrong("it does not start with `N4F1`"));
    }
    let (length, rest) = rest
        .split_first_chunk::<4>()
        .ok_or_else(|| wrong("it is too short"))?;
    let length = u32::from_le_bytes(*length) as usize;
    let (header, data) = rest
        .split_at_checked(length)
        .ok_or_else(|| wrong("it ends inside its header"))?;
    let header: Header =
        serde_json::from_slice(header).map_err(|error| wrong(format!("its header: {error}")))?;

    let tables = header.tables.into_iter().map(|table| {
        let columns = table.columns.into_iter().map(|head| {
            let name = head.name.into_owned();
            let column = read_column(data, table.rows, head.kind, head.at, head.size, head.values);
            match column {
                Ok(column) => Ok((name, column)),
                Err(text) => Err(wrong(format!(
                    "the column `{name}` of the table `{}` {text}",
                    table.name
                ))),
            }
        });
        Ok(Table {
            columns: columns.collect::<Result<_>>()?,
            name: table.name.into_owned(),
            rows: table.rows,
            notes: table.notes.into_owned(),
        })
    });
    let tables = tables.collect::<Result<_>>()?;
    let files = header.files.into_iter().map(|file| {
        let bytes = block(data, file.at, file.size);
        let bytes = bytes.ok_or_else(|| wrong(format!("the file `{}` is cut", file.name)))?;
        Ok((file.name.into_owned(), bytes.to_vec()))
    });
    Ok(Answer {
        record: header.record.into_owned(),
        tables,
        files: files.collect::<Result<_>>()?,
        text: header.text.map(Cow::into_owned),
    })
}

fn wrong(text: impl std::fmt::Display) -> FileError {
    FileError(format!("this is not a frame of results: {text}"))
}

fn block(data: &[u8], at: usize, size: usize) -> Option<&[u8]> {
    data.get(at..at.checked_add(size)?)
}

/// The error continues a sentence that names the column.
fn read_column(
    data: &[u8],
    rows: usize,
    kind: Kind,
    at: usize,
    size: usize,
    values: Option<Cow<[String]>>,
) -> std::result::Result<Column, String> {
    if rows.checked_mul(kind.size()) != Some(size) {
        return Err(format!("has {size} bytes for {rows} rows"));
    }
    let bytes = block(data, at, size).ok_or("is cut")?;
    let numbers = bytes
        .chunks_exact(8)
        .map(|cell| f64::from_le_bytes(cell.try_into().expect("a cell has 8 bytes")));
    Ok(match kind {
        Kind::F64 => Column::Number(numbers.collect()),
        Kind::Int => {
            let whole = numbers.map(|value| match value {
                value if value.is_nan() => Ok(None),
                value if value.fract() == 0.0 => Ok(Some(value as i64)),
                value => Err(format!("holds {value}, which is not a whole number")),
            });
            Column::Integer(whole.collect::<std::result::Result<_, _>>()?)
        }
        Kind::Bool => {
            let bools = bytes.iter().map(|cell| match *cell {
                0 => Ok(Some(false)),
                1 => Ok(Some(true)),
                NO_BOOL => Ok(None),
                other => Err(format!("holds {other}, and a `bool` is 0, 1 or 255")),
            });
            Column::Bool(bools.collect::<std::result::Result<_, _>>()?)
        }
        Kind::Text => {
            let values = values.ok_or("has no `values`")?.into_owned();
            let codes = bytes.chunks_exact(4).map(|cell| {
                let code = u32::from_le_bytes(cell.try_into().expect("a cell has 4 bytes"));
                match code == Labels::NONE || (code as usize) < values.len() {
                    true => Ok(code),
                    false => Err(format!("has no text number {code}")),
                }
            });
            let codes = codes.collect::<std::result::Result<_, _>>()?;
            Column::Text(Labels {
                values: values.into(),
                codes,
            })
        }
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn answer() -> Answer {
        let columns = vec![
            ("cv.rmse".into(), Column::Number([0.25, -1e-300].into())),
            ("rank".into(), Column::Integer([Some(1), None].into())),
            ("refitted".into(), Column::Bool([Some(true), None].into())),
            (
                "name".into(),
                Column::Text(Labels {
                    values: ["PLS".to_string(), "Crête".into()].into(),
                    codes: [1, Labels::NONE].into(),
                }),
            ),
        ];
        Answer {
            record: json!({"value": 0.1, "classes": ["a"]}),
            tables: vec![
                Table {
                    name: "models".into(),
                    columns,
                    rows: 2,
                    notes: vec!["ordered by the test score".into()],
                },
                Table::default(),
            ],
            files: vec![("a.csv".into(), b"x,y".to_vec()), ("b".into(), vec![])],
            text: Some("two models".into()),
        }
    }

    /// The header and the data of a frame, as another language reads them.
    fn parts(frame: &[u8]) -> (Value, &[u8]) {
        let length = u32::from_le_bytes(frame[4..8].try_into().unwrap()) as usize;
        let header = serde_json::from_slice(&frame[8..8 + length]).unwrap();
        (header, &frame[8 + length..])
    }

    /// A frame with this header and this data.
    fn frame(header: &Value, data: &[u8]) -> Vec<u8> {
        let header = serde_json::to_vec(header).unwrap();
        let length = (header.len() as u32).to_le_bytes();
        [&START[..], &length, &header, data].concat()
    }

    #[test]
    fn an_answer_comes_back_from_its_frame() {
        let frame = write_frame(&answer());
        assert_eq!(read_frame(&frame).unwrap(), answer());
        assert_eq!(frame.capacity(), frame.len());
        let empty = Answer::default();
        assert_eq!(read_frame(&write_frame(&empty)).unwrap(), empty);
    }

    #[test]
    fn the_bytes_are_those_of_the_interface() {
        let frame = write_frame(&answer());
        assert_eq!(&frame[..4], b"N4F1");
        let (header, data) = parts(&frame);
        assert_eq!((frame.len() - data.len()) % 8, 0);
        let places: Vec<_> = header["tables"][0]["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|column| {
                (
                    column["type"].as_str().unwrap(),
                    &column["at"],
                    &column["size"],
                )
            })
            .collect();
        let expected = [
            ("f64", 0, 16),
            ("int", 16, 16),
            ("bool", 32, 2),
            ("text", 40, 8),
        ];
        for (place, (kind, at, size)) in places.iter().zip(expected) {
            assert_eq!(*place, (kind, &json!(at), &json!(size)));
        }
        assert_eq!(
            header["files"][0],
            json!({"name": "a.csv", "at": 48, "size": 3})
        );
        assert_eq!(data[..8], 0.25_f64.to_le_bytes());
        assert_eq!(data[16..24], 1.0_f64.to_le_bytes());
        assert!(f64::from_le_bytes(data[24..32].try_into().unwrap()).is_nan());
        assert_eq!(data[32..34], [1, 255]);
        assert_eq!(data[40..48], [1, 0, 0, 0, 255, 255, 255, 255]);
        assert_eq!(&data[48..51], b"x,y");
    }

    #[test]
    fn an_empty_number_stays_empty() {
        let table = Table {
            columns: vec![("x".into(), Column::Number([f64::NAN].into()))],
            rows: 1,
            ..Table::default()
        };
        let frame = write_frame(&Answer {
            tables: vec![table],
            ..Answer::default()
        });
        let read = read_frame(&frame).unwrap();
        let Column::Number(values) = &read.tables[0].columns[0].1 else {
            panic!("a column of numbers")
        };
        assert!(values[0].is_nan());
    }

    #[test]
    fn a_wrong_frame_says_what_is_wrong() {
        let whole = write_frame(&answer());
        for end in 0..whole.len() {
            assert!(read_frame(&whole[..end]).is_err());
        }
        let error = |bytes: &[u8]| read_frame(bytes).unwrap_err().0;
        assert!(error(b"PAR1....").contains("N4F1"));
        assert!(error(b"N4F1\xff\xff\xff\xff{}").contains("inside its header"));
        let one = |kind: &str, rows: u64, at: u64, size: u64| {
            json!({"tables": [{"name": "t", "rows": rows, "columns": [
                {"name": "x", "type": kind, "at": at, "size": size, "values": ["a"]}]}]})
        };
        let cases = [
            (one("f64", 1, 0, 4), "has 4 bytes for 1 rows"),
            (one("f64", u64::MAX, 0, 8), "bytes for"),
            (one("f64", 2, 0, 16), "is cut"),
            (one("f64", 1, u64::MAX, 8), "is cut"),
            (one("int", 1, 0, 8), "not a whole number"),
            (one("bool", 1, 0, 1), "0, 1 or 255"),
            (one("text", 1, 0, 4), "no text number"),
            (one("date", 1, 0, 8), "its header"),
        ];
        // As a number 0.3, as a `bool` 51, as a text number 858993459.
        let data = 0.3_f64.to_le_bytes();
        for (header, text) in cases {
            let found = error(&frame(&header, &data));
            assert!(found.contains(text), "{found}");
        }
        assert!(read_frame(&frame(&one("f64", 1, 0, 8), &data)).is_ok());
    }
}
