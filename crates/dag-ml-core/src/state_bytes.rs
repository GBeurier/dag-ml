//! The bytes of a fitted state. Clones share them, and a JSON text holds them as base64.
//!
//! The signed form of a contract leaves these texts out: the signed record of each state has
//! its SHA-256 and its size. A file can then keep the bytes beside the JSON, as binary members.
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use serde::de::{self, Deserialize, Deserializer, SeqAccess, Visitor};
use serde::ser::{Serialize, Serializer};
use sha2::{Digest, Sha256};

use crate::canonical::TypedCanonicalValue;
use crate::runtime::ArtifactRef;
use crate::{ArtifactId, DagMlError};

struct Held {
    bytes: Box<dyn AsRef<[u8]> + Send + Sync>,
    sha256: OnceLock<String>,
}

/// The bytes of one fitted state, in memory once whatever the number of its clones.
///
/// Execution bundles up to version 2 wrote a state as a list of numbers, inside the content
/// that their fingerprints sign. A state that was read so is written so.
#[derive(Clone)]
pub struct StateBytes {
    held: Arc<Held>,
    numbers: bool,
}

/// The states that stand beside a JSON text, by the SHA-256 of their bytes.
pub type StatesBeside = BTreeMap<String, StateBytes>;

/// The states of a contract, by their artifact.
pub type FittedStates = BTreeMap<ArtifactId, StateBytes>;

thread_local! {
    static WITHOUT_STATES: Cell<bool> = const { Cell::new(false) };
}

/// Serialize contracts in `write` without the bytes of their states, which stand beside.
pub fn without_states<T>(write: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            WITHOUT_STATES.set(self.0);
        }
    }
    let _before = Restore(WITHOUT_STATES.replace(true));
    write()
}

/// Whether the states stand beside the JSON text. Lists of numbers are in the signed content.
pub(crate) fn stand_beside(states: &FittedStates) -> bool {
    WITHOUT_STATES.get() && !states.is_empty() && !states.values().any(|state| state.numbers)
}

/// Whether a bundle has no states to write.
pub(crate) fn leaves_out(states: &FittedStates) -> bool {
    states.is_empty() || stand_beside(states)
}

/// The signed form of a JSON text that was read: without its states in base64. `path` leads to
/// the object that has them.
pub(crate) fn signed_form(mut typed: TypedCanonicalValue, path: &[&str]) -> TypedCanonicalValue {
    let mut holder = Some(&mut typed);
    for step in path {
        holder = holder.and_then(|value| match value {
            TypedCanonicalValue::Object(entries) => {
                let mut entries = entries.iter_mut();
                entries.find(|(key, _)| key == step).map(|(_, value)| value)
            }
            _ => None,
        });
    }
    if let Some(TypedCanonicalValue::Object(entries)) = holder {
        entries.retain(|(key, value)| {
            let states = match value {
                TypedCanonicalValue::Object(states) if key == "raw_artifact_payloads" => states,
                _ => return true,
            };
            let number = |(_, state): &(_, _)| matches!(state, TypedCanonicalValue::Array(_));
            states.is_empty() || states.iter().any(number)
        });
    }
    typed
}

/// Give a contract the states of these artifacts that its JSON text does not hold.
pub(crate) fn attach<'a>(
    states: &mut FittedStates,
    artifacts: impl Iterator<Item = &'a ArtifactRef>,
    beside: &StatesBeside,
) {
    for artifact in artifacts {
        let digest = artifact.content_fingerprint.as_ref();
        let state = digest.and_then(|digest| beside.get(digest));
        if let (Some(state), false) = (state, states.contains_key(&artifact.id)) {
            states.insert(artifact.id.clone(), state.clone());
        }
    }
}

/// The bytes of one state must be those that its signed record names.
pub(crate) fn check_state(artifact: &ArtifactRef, state: &StateBytes) -> crate::Result<()> {
    if artifact.content_fingerprint.as_deref() != Some(state.sha256())
        || artifact.size_bytes != Some(state.len() as u64)
    {
        return Err(DagMlError::RuntimeValidation(format!(
            "raw artifact payload `{}` does not match its reference: its bytes are not those that the training wrote",
            artifact.id
        )));
    }
    Ok(())
}

/// A bundle writes its states as base64 from this version on, and as numbers before it.
pub(crate) fn check_form(states: &FittedStates, numbers: bool, owner: &str) -> crate::Result<()> {
    if states.values().any(|state| state.numbers != numbers) {
        let form = if numbers {
            "a list of numbers"
        } else {
            "base64"
        };
        return Err(DagMlError::RuntimeValidation(format!(
            "{owner} holds its raw artifact payloads as {form} in this schema_version"
        )));
    }
    Ok(())
}

impl StateBytes {
    /// Keep the memory of `owner`, such as a buffer of a host, without a copy.
    pub fn from_owner(owner: impl AsRef<[u8]> + Send + Sync + 'static) -> Self {
        Self {
            held: Arc::new(Held {
                bytes: Box::new(owner),
                sha256: OnceLock::new(),
            }),
            numbers: false,
        }
    }

    /// The SHA-256 in hexadecimal, computed once.
    pub fn sha256(&self) -> &str {
        let digest = || format!("{:x}", Sha256::digest(&**self));
        self.held.sha256.get_or_init(digest)
    }

    /// Whether the state was read as a list of numbers, inside a signed content.
    pub(crate) fn is_numbers(&self) -> bool {
        self.numbers
    }

    /// The same bytes for a contract that writes base64.
    pub(crate) fn in_base64(&self) -> Self {
        Self {
            held: Arc::clone(&self.held),
            numbers: false,
        }
    }

    pub fn to_base64(&self) -> String {
        STANDARD.encode(&**self)
    }

    pub fn from_base64(text: &str) -> Result<Self, base64::DecodeError> {
        STANDARD.decode(text).map(Self::from)
    }
}

impl Deref for StateBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        (*self.held.bytes).as_ref()
    }
}

impl AsRef<[u8]> for StateBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl From<Vec<u8>> for StateBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self::from_owner(bytes)
    }
}

impl<T: AsRef<[u8]> + ?Sized> PartialEq<T> for StateBytes {
    fn eq(&self, other: &T) -> bool {
        let (one, other) = (&**self, other.as_ref());
        std::ptr::eq(one, other) || one == other
    }
}

impl Eq for StateBytes {}

impl PartialEq<StateBytes> for [u8] {
    fn eq(&self, other: &StateBytes) -> bool {
        *self == **other
    }
}

impl PartialEq<StateBytes> for Vec<u8> {
    fn eq(&self, other: &StateBytes) -> bool {
        **self == **other
    }
}

impl fmt::Debug for StateBytes {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "StateBytes({} bytes, {})", self.len(), self.sha256())
    }
}

impl Serialize for StateBytes {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.numbers {
            true => serializer.collect_seq(self.iter()),
            false => serializer.serialize_str(&self.to_base64()),
        }
    }
}

impl<'de> Deserialize<'de> for StateBytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Bytes;

        impl<'de> Visitor<'de> for Bytes {
            type Value = StateBytes;

            fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
                out.write_str("the bytes of a fitted state in base64")
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<StateBytes, E> {
                StateBytes::from_base64(text).map_err(E::custom)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<StateBytes, A::Error> {
                let mut bytes = Vec::with_capacity(items.size_hint().unwrap_or_default());
                while let Some(byte) = items.next_element::<u8>()? {
                    bytes.push(byte);
                }
                Ok(StateBytes {
                    numbers: true,
                    ..StateBytes::from(bytes)
                })
            }
        }

        deserializer.deserialize_any(Bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_state_is_base64_in_json_and_a_list_of_numbers_stays_one() {
        let state = StateBytes::from(vec![0, 1, 254, 255]);
        let text = serde_json::to_value(&state).unwrap();
        assert_eq!(text, json!("AAH+/w=="));
        let read: StateBytes = serde_json::from_value(text).unwrap();
        assert_eq!(read, state);
        let former: StateBytes = serde_json::from_value(json!([0, 1, 254, 255])).unwrap();
        assert_eq!(former, state);
        assert_eq!(
            serde_json::to_value(&former).unwrap(),
            json!([0, 1, 254, 255])
        );
        assert_eq!(former.sha256(), state.sha256());
        for refused in [json!("not base64!"), json!([256]), json!(7)] {
            assert!(serde_json::from_value::<StateBytes>(refused).is_err());
        }
    }

    #[test]
    fn a_clone_shares_the_memory_of_the_state() {
        let state = StateBytes::from(vec![7; 64]);
        assert_eq!(state.clone().as_ptr(), state.as_ptr());
    }
}
