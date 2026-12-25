use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{DagMlError, Result};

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

/// Check the name of a data item: any text of 1 to 128 characters without a
/// control character. Names are compared byte for byte and never changed.
pub(crate) fn validate_data_name(value: &str) -> Result<()> {
    let reason = if value.trim().is_empty() {
        "name is empty"
    } else if value.chars().count() > 128 {
        "name is longer than 128 characters"
    } else if value.chars().any(char::is_control) {
        "name contains a control character, such as a tab or a line break"
    } else {
        return Ok(());
    };
    Err(DagMlError::InvalidIdentifier {
        value: value.to_string(),
        reason,
    })
}

macro_rules! define_id {
    ($name:ident, $validate:ident) => {
        #[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
        #[serde(try_from = "String", into = "String")]
        pub struct $name(String);

        impl $name {
            pub fn new(value: impl Into<String>) -> Result<Self> {
                let value = value.into();
                $validate(&value)?;
                Ok(Self(value))
            }

            pub fn as_str(&self) -> &str {
                &self.0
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
                value.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}

define_id!(NodeId, validate_identifier);
define_id!(ObservationId, validate_data_name);
define_id!(SampleId, validate_data_name);
define_id!(FoldId, validate_identifier);
define_id!(TargetId, validate_data_name);
define_id!(GroupId, validate_data_name);
define_id!(ControllerId, validate_identifier);
define_id!(VariantId, validate_identifier);
define_id!(RunId, validate_identifier);
define_id!(BundleId, validate_identifier);
define_id!(ArtifactId, validate_identifier);
define_id!(LineageId, validate_identifier);
define_id!(BranchId, validate_identifier);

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
