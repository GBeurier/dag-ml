//! Write the TCV1 bytes of a value straight from its fields, without a JSON text in between.
//!
//! The bytes are those of the JSON text of the same value, read by [`super::parse_typed_json`].
use std::cell::Cell;

use dag_ml_data_core::Shared;
use serde::ser::{self, Serialize};

use super::{bytes_to_hex, encode_string, normalize, Tcv1Error, MAX_NESTING_DEPTH, TCV1_PREFIX};
use crate::error::{DagMlError, Result as DagMlResult};
use crate::fold::FoldSet;
use crate::state_bytes::without_states;
use sha2::{Digest, Sha256};

type Written = Result<(), Tcv1Error>;

/// The signature of a record: the SHA-256 of its TCV1 bytes, without the bytes of its fitted
/// states and without the fields `left_out`, such as the signature itself.
pub(crate) fn signature<T: Serialize + ?Sized>(
    value: &T,
    left_out: &[&str],
    label: &str,
) -> DagMlResult<String> {
    fingerprint(value, left_out)
        .map_err(|error| DagMlError::RuntimeValidation(format!("{label} is outside TCV1: {error}")))
}

/// [`signature`] of a record that leaves this process: it has no handle of this process.
pub(crate) fn portable_signature<T: Serialize + ?Sized>(
    value: &T,
    left_out: &[&str],
    label: &str,
) -> DagMlResult<String> {
    written(value, left_out, true).map_err(|error| {
        DagMlError::RuntimeValidation(match error {
            Tcv1Error::RuntimeHandle(key) => {
                format!("{label} must not contain runtime handles such as `{key}`")
            }
            error => format!("{label} is outside TCV1: {error}"),
        })
    })
}

/// [`signature`] with the reason of a refusal alone.
pub(crate) fn fingerprint<T: Serialize + ?Sized>(
    value: &T,
    left_out: &[&str],
) -> Result<String, Tcv1Error> {
    written(value, left_out, false)
}

fn written<T: Serialize + ?Sized>(
    value: &T,
    left_out: &[&str],
    portable: bool,
) -> Result<String, Tcv1Error> {
    let mut output = Vec::from(TCV1_PREFIX);
    write(value, left_out, portable, &mut output)?;
    Ok(bytes_to_hex(&Sha256::digest(&output)))
}

fn write<T: Serialize + ?Sized>(
    value: &T,
    left_out: &[&str],
    portable: bool,
    output: &mut Vec<u8>,
) -> Written {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            WRITING.set(self.0);
        }
    }
    let _before = Restore(WRITING.replace(true));
    let writer = Writer {
        output,
        portable,
        left_out,
        depth: 0,
        ready: false,
    };
    without_states(|| value.serialize(writer))
}

thread_local! {
    /// Whether this thread writes TCV1 bytes.
    static WRITING: Cell<bool> = const { Cell::new(false) };
}

/// The name of a value that is TCV1 bytes already.
const READY: &str = "dag_ml::Tcv1Bytes";

struct Ready<'a>(&'a [u8]);

impl Serialize for Ready<'_> {
    fn serialize<S: ser::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.0)
    }
}

/// The folds of a plan. They name each sample several times, so a signature writes them once and
/// the next ones take the same bytes.
pub(crate) fn serialize_folds<S: ser::Serializer>(
    folds: &Option<Shared<FoldSet>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let shared = folds.as_ref().filter(|_| WRITING.get());
    let ready = shared.and_then(|folds| {
        let bytes = folds.written(|folds| {
            let mut output = Vec::new();
            write(folds, &[], true, &mut output).map(|()| output)
        });
        bytes.ok()
    });
    match ready {
        Some(bytes) => serializer.serialize_newtype_struct(READY, &Ready(bytes)),
        None => folds.serialize(serializer),
    }
}

impl ser::Error for Tcv1Error {
    fn custom<T: std::fmt::Display>(message: T) -> Self {
        Self::Unwritable(message.to_string())
    }
}

struct Writer<'a> {
    output: &'a mut Vec<u8>,
    /// Refuse a key that names a handle of this process.
    portable: bool,
    left_out: &'a [&'a str],
    depth: usize,
    /// The value is the bytes of its own form.
    ready: bool,
}

/// A list whose length is known at its end.
struct List<'a> {
    output: &'a mut Vec<u8>,
    /// Refuse a key that names a handle of this process.
    portable: bool,
    length_at: usize,
    count: usize,
    depth: usize,
}

/// An object whose entries are sorted at its end.
struct Object<'a> {
    output: &'a mut Vec<u8>,
    /// Refuse a key that names a handle of this process.
    portable: bool,
    left_out: &'a [&'a str],
    length_at: usize,
    entries: Vec<Entry>,
    depth: usize,
}

/// The places of one entry and of its key in the bytes.
struct Entry {
    start: usize,
    key: std::ops::Range<usize>,
    end: usize,
}

/// A tag, a length of eight bytes and the decimal digits.
fn write_digits(output: &mut Vec<u8>, negative: bool, mut value: u64) {
    let mut digits = [0; 20];
    let mut first = digits.len();
    loop {
        first -= 1;
        digits[first] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    let length = (digits.len() - first + usize::from(negative)) as u64;
    output.push(b'I');
    output.extend_from_slice(&length.to_be_bytes());
    if negative {
        output.push(b'-');
    }
    output.extend_from_slice(&digits[first..]);
}

fn open(output: &mut Vec<u8>, tag: u8) -> usize {
    output.push(tag);
    output.extend_from_slice(&[0; 8]);
    output.len() - 8
}

fn close(output: &mut [u8], length_at: usize, count: usize) {
    let length = (count as u64).to_be_bytes();
    output[length_at..length_at + 8].copy_from_slice(&length);
}

impl<'a> Writer<'a> {
    /// A variant with content is an object of one entry, its name.
    fn variant(&mut self, name: &str) -> Written {
        let length_at = open(self.output, b'O');
        close(self.output, length_at, 1);
        encode_string(name, self.output)?;
        self.depth += 1;
        self.left_out = &[];
        within(self.depth)
    }

    fn list(self) -> List<'a> {
        List {
            length_at: open(self.output, b'A'),
            output: self.output,
            portable: self.portable,
            count: 0,
            depth: self.depth + 1,
        }
    }

    fn object(self, entries: usize) -> Object<'a> {
        Object {
            length_at: open(self.output, b'O'),
            output: self.output,
            portable: self.portable,
            left_out: self.left_out,
            entries: Vec::with_capacity(entries),
            depth: self.depth + 1,
        }
    }
}

fn names_handle(key: &[u8]) -> bool {
    let ends_with = |end: &[u8]| {
        let start = key.len().checked_sub(end.len());
        start.is_some_and(|start| key[start..].eq_ignore_ascii_case(end))
    };
    key.eq_ignore_ascii_case(b"handle") || ends_with(b"_handle") || ends_with(b"_handles")
}

fn within(depth: usize) -> Written {
    if depth > MAX_NESTING_DEPTH {
        return Err(Tcv1Error::NestingTooDeep);
    }
    Ok(())
}

macro_rules! integers {
    ($($method:ident($from:ty)),*) => {$(
        fn $method(self, value: $from) -> Written {
            let out_of_range = |_| Tcv1Error::IntegerOutOfRange { offset: 0, domain: "64-bit" };
            let magnitude = u64::try_from(value.unsigned_abs()).map_err(out_of_range)?;
            if value < 0 && magnitude > i64::MIN.unsigned_abs() {
                return Err(Tcv1Error::IntegerOutOfRange { offset: 0, domain: "64-bit" });
            }
            write_digits(self.output, value < 0, magnitude);
            Ok(())
        }
    )*};
}

macro_rules! naturals {
    ($($method:ident($from:ty)),*) => {$(
        fn $method(self, value: $from) -> Written {
            let out_of_range = |_| Tcv1Error::IntegerOutOfRange { offset: 0, domain: "64-bit" };
            write_digits(self.output, false, u64::try_from(value).map_err(out_of_range)?);
            Ok(())
        }
    )*};
}

impl<'a> ser::Serializer for Writer<'a> {
    type Ok = ();
    type Error = Tcv1Error;
    type SerializeSeq = List<'a>;
    type SerializeTuple = List<'a>;
    type SerializeTupleStruct = List<'a>;
    type SerializeTupleVariant = List<'a>;
    type SerializeMap = Object<'a>;
    type SerializeStruct = Object<'a>;
    type SerializeStructVariant = Object<'a>;

    integers!(
        serialize_i8(i8),
        serialize_i16(i16),
        serialize_i32(i32),
        serialize_i64(i64),
        serialize_i128(i128)
    );
    naturals!(
        serialize_u8(u8),
        serialize_u16(u16),
        serialize_u32(u32),
        serialize_u64(u64),
        serialize_u128(u128)
    );

    fn serialize_bool(self, value: bool) -> Written {
        self.output.push(if value { b'T' } else { b'F' });
        Ok(())
    }

    /// The value that the shortest text of the number reads as.
    fn serialize_f32(self, value: f32) -> Written {
        let read = value.to_string().parse();
        self.serialize_f64(read.map_err(|_| Tcv1Error::NonFiniteBinary64)?)
    }

    fn serialize_f64(self, value: f64) -> Written {
        if !value.is_finite() {
            return Err(Tcv1Error::NonFiniteBinary64);
        }
        let value = if value == 0.0 { 0.0 } else { value };
        self.output.push(b'D');
        self.output
            .extend_from_slice(&value.to_bits().to_be_bytes());
        Ok(())
    }

    fn serialize_char(self, value: char) -> Written {
        self.serialize_str(value.encode_utf8(&mut [0; 4]))
    }

    fn serialize_str(self, value: &str) -> Written {
        encode_string(value, self.output)
    }

    fn serialize_bytes(self, value: &[u8]) -> Written {
        if self.ready {
            self.output.extend_from_slice(value);
            return Ok(());
        }
        self.collect_seq(value)
    }

    fn serialize_none(self) -> Written {
        self.serialize_unit()
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Written {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Written {
        self.output.push(b'N');
        Ok(())
    }

    fn serialize_unit_struct(self, _: &'static str) -> Written {
        self.serialize_unit()
    }

    fn serialize_unit_variant(self, _: &'static str, _: u32, name: &'static str) -> Written {
        self.serialize_str(name)
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        mut self,
        name: &'static str,
        value: &T,
    ) -> Written {
        self.ready = name == READY;
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        mut self,
        _: &'static str,
        _: u32,
        name: &'static str,
        value: &T,
    ) -> Written {
        self.variant(name)?;
        value.serialize(self)
    }

    fn serialize_seq(self, _: Option<usize>) -> Result<List<'a>, Tcv1Error> {
        Ok(self.list())
    }

    fn serialize_tuple(self, _: usize) -> Result<List<'a>, Tcv1Error> {
        Ok(self.list())
    }

    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<List<'a>, Tcv1Error> {
        Ok(self.list())
    }

    fn serialize_tuple_variant(
        mut self,
        _: &'static str,
        _: u32,
        name: &'static str,
        _: usize,
    ) -> Result<List<'a>, Tcv1Error> {
        self.variant(name)?;
        Ok(self.list())
    }

    fn serialize_map(self, length: Option<usize>) -> Result<Object<'a>, Tcv1Error> {
        Ok(self.object(length.unwrap_or_default()))
    }

    fn serialize_struct(self, _: &'static str, length: usize) -> Result<Object<'a>, Tcv1Error> {
        Ok(self.object(length))
    }

    fn serialize_struct_variant(
        mut self,
        _: &'static str,
        _: u32,
        name: &'static str,
        length: usize,
    ) -> Result<Object<'a>, Tcv1Error> {
        self.variant(name)?;
        Ok(self.object(length))
    }
}

impl List<'_> {
    fn element<T: Serialize + ?Sized>(&mut self, value: &T) -> Written {
        within(self.depth)?;
        self.count += 1;
        value.serialize(Writer {
            output: self.output,
            portable: self.portable,
            left_out: &[],
            depth: self.depth,
            ready: false,
        })
    }

    fn finish(self) -> Written {
        close(self.output, self.length_at, self.count);
        Ok(())
    }
}

macro_rules! lists {
    ($($trait:ident::$method:ident),*) => {$(
        impl ser::$trait for List<'_> {
            type Ok = ();
            type Error = Tcv1Error;
            fn $method<T: Serialize + ?Sized>(&mut self, value: &T) -> Written {
                self.element(value)
            }
            fn end(self) -> Written {
                self.finish()
            }
        }
    )*};
}
lists!(
    SerializeSeq::serialize_element,
    SerializeTuple::serialize_element,
    SerializeTupleStruct::serialize_field,
    SerializeTupleVariant::serialize_field
);

impl Object<'_> {
    fn key_written(&mut self, start: usize) -> Written {
        let key = start + 9..self.output.len();
        let end = key.end;
        if self.portable && names_handle(&self.output[key.clone()]) {
            let key = String::from_utf8_lossy(&self.output[key]).into_owned();
            return Err(Tcv1Error::RuntimeHandle(key));
        }
        self.entries.push(Entry { start, key, end });
        Ok(())
    }

    fn value<T: Serialize + ?Sized>(&mut self, value: &T) -> Written {
        within(self.depth)?;
        value.serialize(Writer {
            output: self.output,
            portable: self.portable,
            left_out: &[],
            depth: self.depth,
            ready: false,
        })?;
        let entry = self.entries.last_mut().expect("the key comes first");
        entry.end = self.output.len();
        Ok(())
    }

    fn field<T: Serialize + ?Sized>(&mut self, name: &'static str, value: &T) -> Written {
        if self.left_out.contains(&name) {
            return Ok(());
        }
        let start = self.output.len();
        encode_string(name, self.output)?;
        self.key_written(start)?;
        self.value(value)
    }

    fn finish(mut self) -> Written {
        let output = &mut *self.output;
        let key = |entry: &Entry| &output[entry.key.clone()];
        if !self.left_out.is_empty() {
            let left_out = self.left_out.iter().map(|name| normalize(name));
            let left_out = left_out.collect::<Vec<_>>();
            self.entries
                .retain(|entry| !left_out.iter().any(|name| name.as_bytes() == key(entry)));
        }
        let complete = self
            .entries
            .iter()
            .map(|entry| entry.end - entry.start)
            .sum::<usize>()
            == output.len() - self.length_at - 8;
        if !complete || !self.entries.is_sorted_by(|a, b| key(a) < key(b)) {
            self.entries.sort_by(|a, b| key(a).cmp(key(b)));
            if let Some(two) = self
                .entries
                .windows(2)
                .find(|two| key(&two[0]) == key(&two[1]))
            {
                let key = String::from_utf8_lossy(key(&two[0])).into_owned();
                return Err(Tcv1Error::NfcKeyCollision {
                    first: key.clone(),
                    second: key,
                    offset: 0,
                });
            }
            let written = output.split_off(self.length_at + 8);
            let first = self.length_at + 8;
            for entry in &self.entries {
                output.extend_from_slice(&written[entry.start - first..entry.end - first]);
            }
        }
        close(output, self.length_at, self.entries.len());
        Ok(())
    }
}

impl ser::SerializeMap for Object<'_> {
    type Ok = ();
    type Error = Tcv1Error;

    /// Whole numbers and truth values are keys by their text, as in JSON.
    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Written {
        let start = self.output.len();
        key.serialize(Writer {
            output: self.output,
            portable: self.portable,
            left_out: &[],
            depth: self.depth,
            ready: false,
        })?;
        match self.output[start] {
            b'S' => {}
            b'I' => self.output[start] = b'S',
            tag @ (b'T' | b'F') => {
                self.output.truncate(start);
                let text = if tag == b'T' { "true" } else { "false" };
                encode_string(text, self.output)?;
            }
            _ => return Err(ser::Error::custom("key must be a string")),
        }
        self.key_written(start)
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Written {
        self.value(value)
    }

    fn end(self) -> Written {
        self.finish()
    }
}

impl ser::SerializeStruct for Object<'_> {
    type Ok = ();
    type Error = Tcv1Error;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, name: &'static str, value: &T) -> Written {
        self.field(name, value)
    }
    fn end(self) -> Written {
        self.finish()
    }
}

impl ser::SerializeStructVariant for Object<'_> {
    type Ok = ();
    type Error = Tcv1Error;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, name: &'static str, value: &T) -> Written {
        self.field(name, value)
    }
    fn end(self) -> Written {
        self.finish()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde::Serialize;
    use serde_json::json;

    use super::super::parse_typed_json;
    use super::*;

    #[derive(Serialize)]
    enum Kind {
        Empty,
        One(f32),
        Two(i8, char),
        Named { z: u64, a: Option<bool> },
    }

    #[derive(Serialize)]
    struct Record {
        zone: &'static str,
        signature: String,
        kinds: Vec<Kind>,
        by_number: BTreeMap<i32, f64>,
        by_truth: BTreeMap<bool, ()>,
        #[serde(flatten)]
        more: serde_json::Map<String, serde_json::Value>,
        nothing: Option<u8>,
    }

    fn record() -> Record {
        let more = json!({
            "é": [1e300, -0.0, 0.1, 1.0, 1, -1, u64::MAX, i64::MIN],
            "b": {"z": {}, "a": [], "e\u{301}": null}, "A": "e\u{301}\n\"",
        });
        Record {
            zone: "nir",
            signature: "0".repeat(64),
            kinds: vec![
                Kind::Empty,
                Kind::One(0.1),
                Kind::Two(-7, 'é'),
                Kind::Named { z: 0, a: None },
                Kind::Named {
                    z: 1,
                    a: Some(true),
                },
            ],
            by_number: [(-2, 1.5), (10, 2.0), (9, 3.0)].into(),
            by_truth: [(true, ()), (false, ())].into(),
            more: more.as_object().unwrap().clone(),
            nothing: None,
        }
    }

    #[test]
    fn the_signature_is_that_of_the_json_text() {
        let record = record();
        let typed = parse_typed_json(&serde_json::to_string(&record).unwrap()).unwrap();
        assert_eq!(fingerprint(&record, &[]), typed.fingerprint());
        let without = typed.fingerprint_without("signature");
        assert_eq!(fingerprint(&record, &["signature"]), without);
        for value in [json!(null), json!([]), json!("x"), json!([[1], {"a": 1}])] {
            let typed = parse_typed_json(&value.to_string()).unwrap();
            assert_eq!(fingerprint(&value, &[]), typed.fingerprint());
        }
    }

    #[test]
    fn a_portable_record_names_no_handle() {
        for key in ["handle", "Model_Handle", "raw_handles"] {
            let refused = portable_signature(&json!({"a": [{key: 1}]}), &[], "record");
            let refused = refused.unwrap_err().to_string();
            assert!(refused.contains("runtime handles"), "{refused}");
        }
        assert!(portable_signature(&json!({"handler": 1, "handles": 2}), &[], "record").is_ok());
    }

    #[test]
    fn what_has_no_form_in_json_is_refused() {
        let refused = fingerprint(&[1.0, f64::NAN], &[]);
        assert_eq!(refused, Err(Tcv1Error::NonFiniteBinary64));
        let wide = fingerprint(&(u128::from(u64::MAX) + 1), &[]);
        assert!(matches!(wide, Err(Tcv1Error::IntegerOutOfRange { .. })));
        let twice = json!({"\u{e9}": 1, "e\u{301}": 2});
        let twice = fingerprint(&twice, &[]);
        assert!(matches!(twice, Err(Tcv1Error::NfcKeyCollision { .. })));
        let mut deep = json!(1);
        for _ in 0..MAX_NESTING_DEPTH {
            deep = json!([deep]);
        }
        assert!(fingerprint(&deep, &[]).is_ok());
        assert_eq!(
            fingerprint(&json!([deep]), &[]),
            Err(Tcv1Error::NestingTooDeep)
        );
    }
}
