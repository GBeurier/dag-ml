//! The columns of a Parquet file: how they are written, and how they are read again.
use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::builder::StringDictionaryBuilder;
use arrow_array::types::{Int32Type, UInt32Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, Float64Array, Int32Array, Int64Array,
    ListArray, RecordBatch, RecordBatchReader, StringArray, UInt32Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use bytes::Bytes;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ParquetRecordBatchReaderBuilder, RowSelection, RowSelector,
};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::file::properties::WriterProperties;
use parquet::file::reader::ChunkReader;
use parquet::schema::types::ColumnPath;
use serde::de::DeserializeOwned;

use crate::files::{FileError, Result};
use crate::store::{Column, Labels};

/// The lines that are written or read at once.
pub(crate) const BATCH: usize = 65_536;

/// A text column whose values are written once. pandas shows a category, R a factor.
type Coded = DictionaryArray<Int32Type>;

/// An error of a library, with the name of the file.
pub(crate) fn in_file(file: &str, error: impl std::fmt::Display) -> FileError {
    FileError(format!("{file}: {error}"))
}

/// Texts that several columns or several batches share.
pub(crate) fn texts<S: AsRef<str>>(values: &[S]) -> ArrayRef {
    Arc::new(StringArray::from_iter_values(values.iter().map(S::as_ref)))
}

pub(crate) fn coded(values: &ArrayRef, codes: impl IntoIterator<Item = Option<u32>>) -> ArrayRef {
    let codes = codes.into_iter().map(|code| code.map(|code| code as i32));
    Arc::new(Coded::new(
        codes.collect::<Int32Array>(),
        Arc::clone(values),
    ))
}

/// Not a number is an empty cell, for every reader of the file.
pub(crate) fn numbers(values: impl IntoIterator<Item = f64>) -> ArrayRef {
    let cells = values.into_iter().map(|v| (!v.is_nan()).then_some(v));
    Arc::new(cells.collect::<Float64Array>())
}

pub(crate) fn labels(labels: &Labels) -> ArrayRef {
    let codes = labels.codes.iter();
    coded(
        &texts(&labels.values),
        codes.map(|&code| (code != Labels::NONE).then_some(code)),
    )
}

pub(crate) fn cells(column: &Column) -> ArrayRef {
    match column {
        Column::Number(values) => numbers(values.iter().copied()),
        Column::Integer(values) => Arc::new(values.iter().copied().collect::<Int64Array>()),
        Column::Bool(values) => Arc::new(values.iter().copied().collect::<BooleanArray>()),
        Column::Text(values) => labels(values),
    }
}

/// The columns of a file, in their order.
#[derive(Default)]
pub(crate) struct Sheet {
    fields: Vec<Field>,
    columns: Vec<ArrayRef>,
}

impl Sheet {
    pub fn push(&mut self, name: impl Into<String>, column: ArrayRef) {
        let kind = column.data_type().clone();
        self.fields.push(Field::new(name, kind, true));
        self.columns.push(column);
    }

    /// Add a column, unless all its cells are empty.
    pub fn add(&mut self, name: impl Into<String>, column: ArrayRef) {
        if column.is_empty() || column.null_count() < column.len() {
            self.push(name, column);
        }
    }

    pub fn text<S: AsRef<str>>(
        &mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = Option<S>>,
    ) {
        let mut column = StringDictionaryBuilder::<Int32Type>::new();
        for value in values {
            column.append_option(value);
        }
        self.add(name, Arc::new(column.finish()));
    }

    pub fn integers(&mut self, name: &str, values: impl IntoIterator<Item = Option<i64>>) {
        let cells = values.into_iter().collect::<Int64Array>();
        self.add(name, Arc::new(cells));
    }

    pub fn numbers(&mut self, name: &str, values: impl IntoIterator<Item = Option<f64>>) {
        let cells = values.into_iter().map(|value| value.unwrap_or(f64::NAN));
        self.add(name, numbers(cells));
    }

    pub fn words<T: PartialEq>(
        &mut self,
        name: &str,
        words: &[(&str, T)],
        values: impl IntoIterator<Item = T>,
    ) {
        let names: Vec<_> = words.iter().map(|(name, _)| *name).collect();
        let codes = values.into_iter().map(|value| word(words, &value));
        self.add(name, coded(&texts(&names), codes));
    }

    /// The file, with what a reader must know in its description.
    pub fn bytes(self, file: &str, notes: &[String]) -> Result<Vec<u8>> {
        let mut schema = Schema::new(self.fields);
        if !notes.is_empty() {
            schema = schema.with_metadata([("notes", notes.join("\n"))]);
        }
        let schema = Arc::new(schema);
        let batch = RecordBatch::try_new(Arc::clone(&schema), self.columns)
            .map_err(|error| in_file(file, error))?;
        let mut writer = writer(file, schema)?;
        let written = writer.write(&batch).and_then(|()| writer.into_inner());
        written.map_err(|error| in_file(file, error))
    }
}

/// The place of a value in a list of words.
pub(crate) fn word<T: PartialEq>(words: &[(&str, T)], value: &T) -> Option<u32> {
    let place = words.iter().position(|(_, one)| one == value)?;
    Some(place as u32)
}

/// A file without compression: the codecs are not all there in browsers.
pub(crate) fn writer(file: &str, schema: SchemaRef) -> Result<ArrowWriter<Vec<u8>>> {
    let mut properties = WriterProperties::builder();
    for field in schema.fields() {
        // Measured and predicted numbers are almost all different: a dictionary only costs time.
        if *field.data_type() == DataType::Float64 {
            let column = ColumnPath::from(field.name().as_str());
            properties = properties.set_column_dictionary_enabled(column, false);
        }
    }
    ArrowWriter::try_new(Vec::new(), schema, Some(properties.build()))
        .map_err(|error| in_file(file, error))
}

/// A column that grows line after line.
pub(crate) enum Growing {
    /// Positions in a list of texts.
    Coded(ArrayRef, Vec<Option<u32>>),
    Integers(Vec<Option<i64>>),
    Numbers(Vec<f64>),
}

impl Growing {
    pub fn coded<S: AsRef<str>>(values: &[S]) -> Self {
        Self::Coded(texts(values), Vec::new())
    }

    pub fn field(&self, name: &str) -> Field {
        let kind = match self {
            Self::Coded(..) => {
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
            }
            Self::Integers(_) => DataType::Int64,
            Self::Numbers(_) => DataType::Float64,
        };
        Field::new(name, kind, true)
    }

    /// The same value up to this number of lines. None leaves the cells empty.
    pub fn fill(&mut self, value: Option<u32>, lines: usize) {
        match self {
            Self::Coded(_, codes) => codes.resize(lines, value),
            Self::Integers(values) => values.resize(lines, value.map(i64::from)),
            Self::Numbers(values) => values.resize(lines, value.map_or(f64::NAN, f64::from)),
        }
    }

    /// Values of a target. In a column of texts, a value is the number of a class. The error is
    /// the first value that is not one.
    pub fn values(&mut self, added: impl IntoIterator<Item = f64>) -> std::result::Result<(), f64> {
        match self {
            Self::Numbers(values) => values.extend(added),
            Self::Integers(values) => values.extend(added.into_iter().map(|v| Some(v as i64))),
            Self::Coded(names, codes) => {
                for value in added {
                    let code = value as u32;
                    if value.is_nan() {
                        codes.push(None);
                    } else if f64::from(code) == value && (code as usize) < names.len() {
                        codes.push(Some(code));
                    } else {
                        return Err(value);
                    }
                }
            }
        }
        Ok(())
    }

    /// The lines so far. The column starts again without a line.
    pub fn take(&mut self) -> ArrayRef {
        match self {
            Self::Coded(names, codes) => coded(names, std::mem::take(codes)),
            Self::Integers(values) => {
                Arc::new(std::mem::take(values).into_iter().collect::<Int64Array>())
            }
            Self::Numbers(values) => numbers(std::mem::take(values)),
        }
    }
}

/// The lines of a file, or a part of them. A column that is not there has only empty cells.
pub(crate) struct Lines {
    file: String,
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    pub rows: usize,
}

impl Lines {
    pub fn read(file: &str, bytes: Vec<u8>) -> Result<Self> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(bytes))
            .map_err(|error| in_file(file, error))?;
        Self::collect(file, builder)
    }

    /// Some lines and some columns. Only their pages are read.
    pub fn part<R: ChunkReader + 'static>(
        file: &str,
        reader: R,
        metadata: ArrowReaderMetadata,
        lines: std::ops::Range<usize>,
        columns: &[String],
    ) -> Result<Self> {
        let (mut groups, mut before, mut start) = (Vec::new(), 0, 0_usize);
        for (number, group) in metadata.metadata().row_groups().iter().enumerate() {
            let end = start.saturating_add(group.num_rows() as usize);
            if end <= lines.start {
                before = end;
            } else if start < lines.end {
                groups.push(number);
            }
            start = end;
        }
        if start < lines.end {
            let text = format!("it has {start} lines, and {} are announced", lines.end);
            return Err(in_file(file, text));
        }
        let places = columns.iter().map(|name| metadata.schema().index_of(name));
        let places = places
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|error| in_file(file, error))?;
        let mask = ProjectionMask::roots(metadata.parquet_schema(), places);
        let selection = RowSelection::from(vec![
            RowSelector::skip(lines.start - before),
            RowSelector::select(lines.len()),
        ]);
        let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(reader, metadata)
            .with_row_groups(groups)
            .with_projection(mask)
            .with_row_selection(selection);
        Self::collect(file, builder)
    }

    fn collect<R: ChunkReader + 'static>(
        file: &str,
        builder: ParquetRecordBatchReaderBuilder<R>,
    ) -> Result<Self> {
        let reader = builder.with_batch_size(BATCH).build();
        let reader = reader.map_err(|error| in_file(file, error))?;
        let schema = reader.schema();
        let batches = reader
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|error| in_file(file, error))?;
        Ok(Self {
            file: file.into(),
            schema,
            rows: batches.iter().map(RecordBatch::num_rows).sum(),
            batches,
        })
    }

    pub fn error(&self, text: impl std::fmt::Display) -> FileError {
        in_file(&self.file, text)
    }

    pub fn has(&self, name: &str) -> bool {
        self.schema.index_of(name).is_ok()
    }

    /// The names of the columns that start with these letters, without them.
    pub fn names_after<'a>(&'a self, start: &'a str) -> impl Iterator<Item = &'a str> {
        let names = self.schema.fields().iter().map(|field| field.name());
        names.filter_map(move |name| name.strip_prefix(start))
    }

    fn cells<A: Array + 'static, T: Clone>(
        &self,
        name: &str,
        empty: T,
        mut add: impl FnMut(&A, &mut Vec<T>) -> Result<()>,
    ) -> Result<Vec<T>> {
        let Ok(place) = self.schema.index_of(name) else {
            return Ok(vec![empty; self.rows]);
        };
        let mut cells = Vec::with_capacity(self.rows);
        for batch in &self.batches {
            let column = batch.column(place).as_any().downcast_ref::<A>();
            let column = column.ok_or_else(|| self.another_type(name))?;
            add(column, &mut cells)?;
        }
        Ok(cells)
    }

    fn another_type(&self, name: &str) -> FileError {
        self.error(format!(
            "the column `{name}` has another type than expected"
        ))
    }

    /// An empty cell is not a number.
    pub fn numbers(&self, name: &str) -> Result<Vec<f64>> {
        self.cells(name, f64::NAN, |column: &Float64Array, cells| {
            cells.extend(column.iter().map(|cell| cell.unwrap_or(f64::NAN)));
            Ok(())
        })
    }

    pub fn maybe_numbers(&self, name: &str) -> Result<Vec<Option<f64>>> {
        self.cells(name, None, |column: &Float64Array, cells| {
            cells.extend(column.iter());
            Ok(())
        })
    }

    pub fn integers(&self, name: &str) -> Result<Vec<Option<i64>>> {
        self.cells(name, None, |column: &Int64Array, cells| {
            cells.extend(column.iter());
            Ok(())
        })
    }

    /// Whole numbers that are positions or counts.
    pub fn counts(&self, name: &str) -> Result<Vec<Option<u32>>> {
        self.cells(name, None, |column: &Int64Array, cells| {
            for cell in column.iter() {
                let count = cell.map(u32::try_from).transpose();
                cells.push(count.map_err(|_| self.error(format!("`{name}` is out of range")))?);
            }
            Ok(())
        })
    }

    pub fn bools(&self, name: &str) -> Result<Vec<Option<bool>>> {
        self.cells(name, None, |column: &BooleanArray, cells| {
            cells.extend(column.iter());
            Ok(())
        })
    }

    pub fn lists(&self, name: &str) -> Result<Vec<Option<Arc<[u32]>>>> {
        self.cells(name, None, |column: &ListArray, cells| {
            for list in column.iter() {
                let Some(list) = list else {
                    cells.push(None);
                    continue;
                };
                let list = list.as_any().downcast_ref::<UInt32Array>();
                let list = list.ok_or_else(|| self.another_type(name))?;
                cells.push(Some(list.values().iter().copied().collect()));
            }
            Ok(())
        })
    }

    /// The texts of a column. Each value is there once, in the order of the file.
    pub fn labels(&self, name: &str) -> Result<Labels> {
        let mut known = HashMap::<String, u32>::new();
        let mut values = Vec::<String>::new();
        let codes = self.cells(name, Labels::NONE, |column: &Coded, cells| {
            let names = column.values().as_any().downcast_ref::<StringArray>();
            let names = names.ok_or_else(|| self.another_type(name))?;
            // Parquet can list a text that no row has, as in a column without any value.
            let mut used = vec![false; names.len()];
            column
                .keys()
                .iter()
                .flatten()
                .for_each(|key| used[key as usize] = true);
            let codes = (0..names.len()).map(|place| {
                if !used[place] {
                    return Labels::NONE;
                }
                let text = names.value(place);
                if let Some(&code) = known.get(text) {
                    return code;
                }
                let code = values.len() as u32;
                known.insert(text.to_string(), code);
                values.push(text.to_string());
                code
            });
            let codes: Vec<u32> = codes.collect();
            let keys = column.keys().iter();
            cells.extend(keys.map(|key| key.map_or(Labels::NONE, |key| codes[key as usize])));
            Ok(())
        })?;
        Ok(Labels {
            values: values.into(),
            codes: codes.into(),
        })
    }

    /// What the texts of a column stand for. Each value is looked up once.
    pub fn mapped<T: Clone>(
        &self,
        name: &str,
        mut find: impl FnMut(&str) -> Option<T>,
    ) -> Result<Vec<Option<T>>> {
        let labels = self.labels(name)?;
        let found = labels.values.iter().map(|text| {
            let wrong = || self.error(format!("the column `{name}` cannot hold `{text}`"));
            find(text).ok_or_else(wrong)
        });
        let found = found.collect::<Result<Vec<T>>>()?;
        let codes = labels.codes.iter();
        // `NONE` is after the end of every list.
        Ok(codes
            .map(|&code| found.get(code as usize).cloned())
            .collect())
    }

    pub fn words<T: Copy>(&self, name: &str, words: &[(&str, T)]) -> Result<Vec<T>> {
        let find = |text: &str| words.iter().find(|(word, _)| *word == text);
        let values = self.mapped(name, |text| find(text).map(|(_, value)| *value))?;
        self.all(name, values)
    }

    pub fn texts(&self, name: &str) -> Result<Vec<Option<String>>> {
        self.mapped(name, |text| Some(text.to_string()))
    }

    /// The texts of a column that was written without a list of its values.
    pub fn plain_texts(&self, name: &str) -> Result<Vec<Option<String>>> {
        self.cells(name, None, |column: &StringArray, cells| {
            cells.extend(column.iter().map(|cell| cell.map(str::to_string)));
            Ok(())
        })
    }

    /// Values written as JSON. An empty cell is the default value.
    pub fn json<T: DeserializeOwned + Default + Clone>(&self, name: &str) -> Result<Vec<T>> {
        let values = self.mapped(name, |text| serde_json::from_str::<T>(text).ok())?;
        Ok(values.into_iter().map(Option::unwrap_or_default).collect())
    }

    /// The cells of a column that has no empty one.
    pub fn all<T>(&self, name: &str, cells: Vec<Option<T>>) -> Result<Vec<T>> {
        let cells = cells.into_iter().collect::<Option<Vec<T>>>();
        cells.ok_or_else(|| self.error(format!("a line has no `{name}`")))
    }

    /// The metadata column with this name, with the type that it had.
    pub fn column(&self, name: &str) -> Result<Column> {
        let field = self.schema.field_with_name(name);
        let kind = field.map_err(|error| self.error(error))?.data_type();
        Ok(match kind {
            DataType::Float64 => Column::Number(self.numbers(name)?.into()),
            DataType::Int64 => Column::Integer(self.integers(name)?.into()),
            DataType::Boolean => Column::Bool(self.bools(name)?.into()),
            _ => Column::Text(self.labels(name)?),
        })
    }
}

/// Positions as a column of lists.
pub(crate) fn lists<'a>(lists: impl IntoIterator<Item = Option<&'a [u32]>>) -> ArrayRef {
    let lists = lists.into_iter();
    let lists = lists.map(|list| list.map(|list| list.iter().copied().map(Some)));
    Arc::new(ListArray::from_iter_primitive::<UInt32Type, _, _>(lists))
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::arrow::arrow_reader::ArrowReaderOptions;
    use parquet::file::metadata::PageIndexPolicy;

    #[test]
    fn a_part_of_a_file_crosses_its_groups_of_lines() {
        // Groups of 50,000 lines, with several pages in each one.
        let mut file = None;
        for group in 0..3_u32 {
            let first = group * 50_000;
            let mut sheet = Sheet::default();
            let values = (first..first + 50_000).map(f64::from);
            sheet.push("x", numbers(values));
            let names = texts(&["a", "b"]);
            let codes = (0..50_000).map(|_| Some(group % 2));
            sheet.push("name", coded(&names, codes));
            let schema = Arc::new(Schema::new(sheet.fields));
            let batch = RecordBatch::try_new(Arc::clone(&schema), sheet.columns).unwrap();
            let file = file.get_or_insert_with(|| writer("t", schema).unwrap());
            file.write(&batch).unwrap();
            file.flush().unwrap();
        }
        let bytes = Bytes::from(file.unwrap().into_inner().unwrap());
        let options = ArrowReaderOptions::new().with_offset_index_policy(PageIndexPolicy::Required);
        let metadata = ArrowReaderMetadata::load(&bytes, options).unwrap();
        assert_eq!(metadata.metadata().num_row_groups(), 3);
        let part = |lines: std::ops::Range<usize>, columns: &[&str]| {
            let columns: Vec<String> = columns.iter().map(|name| name.to_string()).collect();
            Lines::part("t", bytes.clone(), metadata.clone(), lines, &columns)
        };
        for lines in [0..3, 49_999..50_001, 70_000..149_999, 149_999..150_000] {
            let expected: Vec<f64> = lines.clone().map(|line| line as f64).collect();
            let found = part(lines, &["x"]).unwrap();
            assert!(!found.has("name"));
            assert_eq!(found.numbers("x").unwrap(), expected);
        }
        let names = part(49_999..50_001, &["name"])
            .unwrap()
            .labels("name")
            .unwrap();
        assert_eq!(names.values[..], ["a".to_string(), "b".to_string()]);
        assert_eq!(names.codes[..], [0, 1]);
        let error = part(149_999..150_001, &["x"]).err().unwrap();
        assert!(error.0.contains("150000 lines"), "{error}");
        assert!(part(0..1, &["y"]).is_err());
    }

    #[test]
    fn a_column_that_is_not_there_has_empty_cells() {
        let mut sheet = Sheet::default();
        sheet.integers("n", [Some(1), Some(-1)]);
        sheet.integers("nothing", [None, None]);
        let lines = Lines::read("t", sheet.bytes("t", &[]).unwrap()).unwrap();
        assert!(!lines.has("nothing"));
        assert_eq!(lines.integers("nothing").unwrap(), [None, None]);
        assert_eq!(
            lines.labels("nothing").unwrap().codes[..],
            [Labels::NONE; 2]
        );
        assert!(lines
            .all("nothing", lines.integers("nothing").unwrap())
            .is_err());
        assert!(lines.counts("n").unwrap_err().0.contains("out of range"));
        assert!(lines.numbers("n").unwrap_err().0.contains("another type"));
    }
}
