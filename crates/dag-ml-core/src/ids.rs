use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize, Serializer};

use crate::error::{DagMlError, Result};

pub use dag_ml_data_core::{GroupId, ObservationId, SampleId, SourceId, TargetId};

fn validate_identifier(value: &str) -> Result<()> {
    if value.is_empty() {
        return Err(DagMlError::InvalidIdentifier {
            value: value.to_string(),
            reason: "identifier is empty",
        });
    }
    if value.len() > 128 {
        return Err(DagMlError::InvalidIdentifier {
            value: value.to_string(),
            reason: "identifier is longer than 128 bytes",
        });
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
    {
        return Err(DagMlError::InvalidIdentifier {
            value: value.to_string(),
            reason: "identifier contains unsupported characters: use ASCII letters, digits, `_`, `-`, `.` or `:`",
        });
    }
    Ok(())
}

macro_rules! define_id {
    ($name:ident) => {
        #[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Deserialize)]
        #[serde(try_from = "String")]
        pub struct $name(Arc<str>);

        impl $name {
            pub fn new(value: impl Into<String>) -> Result<Self> {
                let value = value.into();
                validate_identifier(&value)?;
                Ok(Self(value.into()))
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, out: S) -> std::result::Result<S::Ok, S::Error> {
                out.serialize_str(&self.0)
            }
        }

        impl TryFrom<String> for $name {
            type Error = DagMlError;

            fn try_from(value: String) -> Result<Self> {
                Self::new(value)
            }
        }

        impl From<$name> for String {
            fn from(value: $name) -> Self {
                value.0.as_ref().into()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}

define_id!(NodeId);
define_id!(FoldId);
define_id!(ControllerId);
define_id!(VariantId);
define_id!(RunId);
define_id!(BundleId);
define_id!(ArtifactId);
define_id!(LineageId);
define_id!(BranchId);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_pipeline_style_node_ids() {
        assert!(NodeId::new("model:rf.v1").is_ok());
    }

    #[test]
    fn rejects_ambiguous_ids() {
        assert!(NodeId::new("model/rf").is_err());
        assert!(SampleId::new("").is_err());
    }

    #[test]
    fn data_names_are_any_text_and_keep_their_bytes() {
        let long = "é".repeat(128);
        for name in [
            "sample:1",
            "Blé dur 12",
            "Lot 1 é/1",
            r#"C:\labo"a" `b`"#,
            " S1 ",
            "ble\u{301}",
            "12",
            "小麦 🌾",
            &long,
        ] {
            let id = SampleId::new(name).unwrap();
            assert_eq!(id.as_str().as_bytes(), name.as_bytes());
            let json = serde_json::to_string(&id).unwrap();
            assert_eq!(json, serde_json::to_string(name).unwrap());
            assert_eq!(serde_json::from_str::<SampleId>(&json).unwrap(), id);
            assert!(ObservationId::new(name).is_ok() && GroupId::new(name).is_ok());
            assert!(TargetId::new(name).is_ok());
        }
        assert_ne!(
            SampleId::new("blé").unwrap(),
            SampleId::new("ble\u{301}").unwrap()
        );
        for (name, reason) in [
            ("", "empty"),
            (" \u{a0}", "empty"),
            ("a\tb", "control"),
            ("a\n", "control"),
            ("a\0b", "control"),
            ("a\u{85}b", "control"),
            (&format!("{long}x"), "longer than 128 characters"),
        ] {
            let error = SampleId::new(name).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        }
        assert!(NodeId::new("Blé dur 12").is_err());
        assert!(FoldId::new("a b").is_err());
    }
}
