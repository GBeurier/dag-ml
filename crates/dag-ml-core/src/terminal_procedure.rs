//! Terminal generic procedures (V1).
//!
//! A node may declare named, stateless generic procedures, such as a Methods
//! diagnostic, that run once on one Data port:
//! - a `model` node runs them on one of its terminal Data output ports;
//! - a `chart` node, which fits nothing, runs them on its declared Data input.
//!   That input must be directly bound by a data binding and fed by no edge,
//!   so a chart procedure observes the raw named input only.
//!
//! A chart procedure may also bind named Methods input roles (`role_inputs`).
//! Two role classes are routed:
//! - a reference role ([`PROCEDURE_REFERENCE_ROLES`]: `target_domain`, the
//!   Methods `X_target` reference population) names another Data input port
//!   of the chart. That port obeys the same raw-input rule, holds its own
//!   explicitly bound population (its own envelope, identity and ordered
//!   sample IDs) and is disjoint from the procedure rows: it is never a
//!   predict cohort and is never pooled with the rows the procedure describes;
//! - a target role ([`PROCEDURE_TARGET_ROLES`]: `y`, the Methods supervised
//!   target) names the procedure's own input port: the targets of exactly the
//!   procedure rows, in the same order. Its proof is the target content
//!   fingerprint attested by that port's data envelope (REFIT) or by an
//!   `external_test` predict cohort (PREDICT); an input without a target proof
//!   is refused;
//! - a row-paired role ([`PROCEDURE_PAIRED_ROLES`]: `labels`, `groups`, or
//!   `fold_ids`, or `paired_target_domain`) names another Data input port
//!   of the chart. The paired domain is binary64 tabular data. The other
//!   roles use [`PROCEDURE_PAIRED_REPRESENTATION`].
//!   That port obeys the same raw-input rule and holds its own explicitly
//!   bound input (its own envelope, content identity and ordered sample IDs),
//!   but its rows are exactly the procedure rows, in the same order: one
//!   signed int64 value or binary64 feature row per procedure row, read
//!   by the host by sample identity. It is recorded like a reference input.
//!   An exact reproduction with other values is refused even when the outputs coincide. A PREDICT
//!   replay on another cohort is refused: the recorded values belong to the
//!   REFIT rows.
//! - the feature-axis role ([`PROCEDURE_AXIS_ROLE`]: `axis`) names the
//!   procedure's own input port. The host reads one binary64 coordinate per
//!   feature in column order from the bound input's metadata. The input's
//!   content identity covers the coordinates. This role has no sample IDs.
//!
//! Each procedure is a `metric` output port of the node with the
//! [`TERMINAL_PROCEDURE_REPRESENTATION`] representation. Its declaration is
//! stored under the reserved node metadata key
//! [`TERMINAL_PROCEDURES_METADATA_KEY`], so the graph and plan fingerprints
//! close it.
//!
//! The core never runs the procedure and never reads the feature buffer. Only
//! an initial full-refit capture or replay selects procedures, in REFIT and
//! PREDICT. The controller that owns the input buffer runs the procedure and
//! returns its outputs, in their native order, as typed values. The core checks
//! their identity, order and types and records them. No fitted state, artifact
//! or model is produced or retained for a procedure.
//!
//! Admission happens before dispatch: the operator must follow the portable
//! [`is_portable_method_id`] grammar, and the node's controller manifest must
//! list it in `terminal_procedures`. [`n4m_terminal_procedure_refs`] derives
//! that list from the native Methods manifest.
//!
//! [`hash_procedure_outputs`] digests the ordered typed outputs losslessly:
//! raw binary64 bits (signed zero kept, one canonical NaN), exact integers and
//! raw UTF-8 bytes. A digest proves integrity relative to a trusted receipt,
//! such as a package fingerprint; it is not a signature.

use std::collections::{BTreeMap, BTreeSet};

use serde::de::{self, Deserializer, Visitor};
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::data::DataBinding;
use crate::error::{DagMlError, Result};
use crate::graph::{GraphSpec, NodeKind, NodeSpec, PortKind};
use crate::ids::SampleId;
use crate::n4m_roles::{N4mManifest, N4mRole, N4M_OPERATOR_REF_PREFIX};

/// Reserved node metadata key holding the procedure declarations of a node,
/// keyed by their output port name.
pub const TERMINAL_PROCEDURES_METADATA_KEY: &str = "terminal_procedures";
/// Representation of the `metric` output port of a terminal procedure.
pub const TERMINAL_PROCEDURE_REPRESENTATION: &str = "n4m_procedure_result";
/// Largest magnitude of an integer that a binary64 (JSON in JavaScript and R)
/// represents exactly: 2^53 - 1.
pub const PROCEDURE_SAFE_INTEGER: i64 = (1 << 53) - 1;
const PORTABLE_ID_MAX_LEN: usize = 128;

/// Portable Methods method ID: ASCII dot-separated lowercase segments, each
/// `[a-z][a-z0-9_]*`, at least two, at most 128 bytes (`utilities.hotelling_t2`).
/// The grammar excludes paths, whitespace, separators and any non-ASCII alias.
pub fn is_portable_method_id(method_id: &str) -> bool {
    method_id.len() <= PORTABLE_ID_MAX_LEN
        && method_id.split('.').count() >= 2
        && method_id.split('.').all(|segment| {
            let mut chars = segment.chars();
            chars.next().is_some_and(|c| c.is_ascii_lowercase())
                && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        })
}

/// Portable procedure output name: ASCII `[A-Za-z_][A-Za-z0-9_.]*`, at most
/// 128 bytes. ASCII names compare identically before and after Unicode
/// normalization, so uniqueness cannot be defeated by an alias.
pub fn is_portable_output_name(name: &str) -> bool {
    let mut chars = name.chars();
    name.len() <= PORTABLE_ID_MAX_LEN
        && chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
}

/// Methods input roles a chart procedure can bind to another raw Data input
/// port of its chart. `target_domain` is the Methods `X_target` reference
/// population: a matrix in the feature space of the procedure input whose rows
/// are a separate, explicitly bound population.
pub const PROCEDURE_REFERENCE_ROLES: &[&str] = &["target_domain"];

/// Methods input roles a chart procedure binds to its own input port: `y`,
/// the supervised target of the procedure rows, read by sample identity in
/// the row order of the procedure input and proven by the attested target
/// content of that input.
pub const PROCEDURE_TARGET_ROLES: &[&str] = &["y"];

/// Feature coordinates carried by the procedure's own input in column order.
pub const PROCEDURE_AXIS_ROLE: &str = "axis";

/// Methods input roles a chart procedure binds to another raw Data input port
/// whose rows are exactly the procedure rows, in order: `labels` (the first
/// categorical operand: a class, factor, term or partition) and `groups` (the
/// second: a group, stratum, condition or partition), or `fold_ids` (the
/// recorded calibration fold assignment) hold one signed int64 value per
/// procedure row. The paired domain holds one binary64 matrix row per
/// procedure row. The host reads both by sample identity.
pub const PROCEDURE_PAIRED_ROLES: &[&str] = &["labels", "groups", "fold_ids", PAIRED_DOMAIN_ROLE];

/// The Methods `X_target` matrix when the algorithm requires samples paired
/// by identity instead of a separate reference population.
pub const PAIRED_DOMAIN_ROLE: &str = "paired_target_domain";

/// Representation of a signed int64 row-paired role port. The
/// `dag-ml-data` per-sample metadata has one integer field per sample.
pub const PROCEDURE_PAIRED_REPRESENTATION: &str = "sample_metadata";

/// The representation of an identity-paired procedure input port.
pub(crate) fn procedure_paired_representation(role: &str) -> Option<&'static str> {
    match role {
        PAIRED_DOMAIN_ROLE => Some("tabular_numeric"),
        _ if is_procedure_paired_role(role) => Some(PROCEDURE_PAIRED_REPRESENTATION),
        _ => None,
    }
}

/// Whether `role` is a reference role ([`PROCEDURE_REFERENCE_ROLES`]).
pub fn is_procedure_reference_role(role: &str) -> bool {
    PROCEDURE_REFERENCE_ROLES.contains(&role)
}

/// Whether `role` is a target role ([`PROCEDURE_TARGET_ROLES`]).
pub fn is_procedure_target_role(role: &str) -> bool {
    PROCEDURE_TARGET_ROLES.contains(&role)
}

/// Whether `role` is a row-paired role ([`PROCEDURE_PAIRED_ROLES`]).
pub fn is_procedure_paired_role(role: &str) -> bool {
    PROCEDURE_PAIRED_ROLES.contains(&role)
}

/// Roles carried by the procedure input itself, without a separate data port.
pub(crate) fn is_procedure_input_role(role: &str) -> bool {
    is_procedure_target_role(role) || role == PROCEDURE_AXIS_ROLE
}

/// Whether `role` is a Methods input role that a chart procedure can bind:
/// a reference, target, row-paired or feature-axis role.
pub fn is_procedure_routable_role(role: &str) -> bool {
    is_procedure_reference_role(role)
        || is_procedure_input_role(role)
        || is_procedure_paired_role(role)
}

/// Usage of a procedure input role, copied from the native Methods manifest.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcedureRoleUsage {
    Required,
    Optional,
}

/// Role admission of the generic Methods procedures that need, or accept, a
/// routable role ([`PROCEDURE_REFERENCE_ROLES`], [`PROCEDURE_TARGET_ROLES`],
/// [`PROCEDURE_PAIRED_ROLES`]): `n4m:<method_id>` -> role -> usage. A
/// procedure is listed when its kind is `procedure`, its role `generic`, at
/// least one routable role is `required` or `optional`, and every other input
/// is `none`. A procedure that also accepts an unroutable operand such as
/// weights, even optionally, is excluded so a
/// host never silently drops an input. [`n4m_terminal_procedure_refs`] keeps listing the X-only procedures,
/// which run without any role.
pub fn n4m_terminal_procedure_role_refs(
    manifest_json: &str,
) -> Result<BTreeMap<String, BTreeMap<String, ProcedureRoleUsage>>> {
    let manifest = N4mManifest::from_json(manifest_json)?;
    let mut refs = BTreeMap::new();
    for method in &manifest.methods {
        if method.kind.as_deref() != Some("procedure") || !method.roles.contains(&N4mRole::Generic)
        {
            continue;
        }
        let mut roles = BTreeMap::new();
        let mut routable = true;
        for (role, usage) in &method.inputs {
            let usage = match usage.as_str() {
                "none" => continue,
                "required" => ProcedureRoleUsage::Required,
                "optional" => ProcedureRoleUsage::Optional,
                _ => {
                    routable = false;
                    break;
                }
            };
            if !is_procedure_routable_role(role) {
                routable = false;
                break;
            }
            // These Methods operands have the same row identities as X.
            let role = if role == "target_domain"
                && matches!(
                    method.method_id.as_str(),
                    "utilities.transfer_metrics" | "model_selection.ranking"
                ) {
                PAIRED_DOMAIN_ROLE
            } else {
                role
            };
            roles.insert(role.to_owned(), usage);
        }
        if !routable || roles.is_empty() {
            continue;
        }
        if !is_portable_method_id(&method.method_id) {
            return Err(DagMlError::ControllerValidation(format!(
                "n4m generic procedure `{}` violates the portable method ID grammar",
                method.method_id
            )));
        }
        refs.insert(
            format!("{N4M_OPERATOR_REF_PREFIX}{}", method.method_id),
            roles,
        );
    }
    Ok(refs)
}

/// Operator references of the generic Methods procedures that run on the
/// input matrix alone, derived from the native manifest: `kind` `procedure`,
/// role `generic`, and no input other than X `required`. Optional inputs are
/// not sent. A manifest without `kind` or `inputs` admits nothing.
pub fn n4m_terminal_procedure_refs(manifest_json: &str) -> Result<Vec<String>> {
    let manifest = N4mManifest::from_json(manifest_json)?;
    let mut refs = Vec::new();
    for method in &manifest.methods {
        let x_only = !method.inputs.is_empty()
            && method
                .inputs
                .values()
                .all(|usage| matches!(usage.as_str(), "none" | "optional"));
        if method.kind.as_deref() != Some("procedure")
            || !method.roles.contains(&N4mRole::Generic)
            || !x_only
        {
            continue;
        }
        if !is_portable_method_id(&method.method_id) {
            return Err(DagMlError::ControllerValidation(format!(
                "n4m generic procedure `{}` violates the portable method ID grammar",
                method.method_id
            )));
        }
        refs.push(format!("{N4M_OPERATOR_REF_PREFIX}{}", method.method_id));
    }
    Ok(refs)
}

/// Declaration of one terminal procedure, stored in node metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalProcedureSpec {
    /// `n4m:<method_id>` of a generic Methods procedure.
    pub operator: String,
    /// Data port of the same node whose rows the procedure receives: a Data
    /// output port of a `model` node, or the Data input port of a `chart` node.
    pub input_port: String,
    /// Procedure parameters, forwarded unchanged; Methods types and checks them.
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
    /// Methods input role -> Data input port of the same chart that holds it:
    /// another raw input for a reference role ([`PROCEDURE_REFERENCE_ROLES`])
    /// or a row-paired role ([`PROCEDURE_PAIRED_ROLES`]), `input_port` itself
    /// for a target role ([`PROCEDURE_TARGET_ROLES`]) or the feature axis
    /// ([`PROCEDURE_AXIS_ROLE`]). Absent when empty, so X-only declarations
    /// keep their bytes and fingerprints.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub role_inputs: BTreeMap<String, String>,
}

impl TerminalProcedureSpec {
    /// The method ID after the `n4m:` prefix; it must be portable.
    pub fn method_id(&self) -> Result<&str> {
        terminal_procedure_method_id(&self.operator)
    }
}

/// The portable method ID of an `n4m:<method_id>` operator reference.
pub fn terminal_procedure_method_id(operator: &str) -> Result<&str> {
    operator
        .strip_prefix(N4M_OPERATOR_REF_PREFIX)
        .filter(|method| is_portable_method_id(method))
        .ok_or_else(|| {
            DagMlError::GraphValidation(format!(
                "terminal procedure operator `{}` must be `{N4M_OPERATOR_REF_PREFIX}<method_id>` with a portable method ID",
                operator.escape_debug()
            ))
        })
}

/// One selected procedure, sent in `NodeTask.terminal_procedures`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalProcedureRequest {
    /// Procedure output port; the result must name it.
    pub port_name: String,
    pub operator: String,
    pub input_port: String,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
    /// Methods input role -> Data input port. Targets and feature coordinates
    /// come from `input_port`. Row-paired roles use a separate port with the
    /// same rows. Absent when empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub role_inputs: BTreeMap<String, String>,
}

impl TerminalProcedureRequest {
    pub fn new(port_name: &str, spec: &TerminalProcedureSpec) -> Self {
        Self {
            port_name: port_name.to_string(),
            operator: spec.operator.clone(),
            input_port: spec.input_port.clone(),
            params: spec.params.clone(),
            role_inputs: spec.role_inputs.clone(),
        }
    }
}

/// Binary64 value of a procedure output. Finite values are JSON numbers;
/// non-finite values are the explicit tokens `"NaN"`, `"Infinity"` and
/// `"-Infinity"`. A NaN payload is not preserved. Equality is bitwise.
#[derive(Clone, Copy, Debug)]
pub struct ProcedureF64(pub f64);

impl PartialEq for ProcedureF64 {
    fn eq(&self, other: &Self) -> bool {
        (self.0.is_nan() && other.0.is_nan()) || self.0.to_bits() == other.0.to_bits()
    }
}

impl Serialize for ProcedureF64 {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        if self.0.is_finite() {
            serializer.serialize_f64(self.0)
        } else if self.0.is_nan() {
            serializer.serialize_str("NaN")
        } else if self.0 > 0.0 {
            serializer.serialize_str("Infinity")
        } else {
            serializer.serialize_str("-Infinity")
        }
    }
}

/// An integer token is accepted for a binary64 only when it is exact, so a
/// JavaScript or R writer that prints `15.0` as `15` keeps the same value.
fn exact_f64_from_integer<E: de::Error>(value: i128) -> std::result::Result<f64, E> {
    if value.unsigned_abs() > PROCEDURE_SAFE_INTEGER as u128 {
        return Err(E::custom(format!(
            "procedure float integer token {value} is not exactly representable"
        )));
    }
    Ok(value as f64)
}

impl<'de> Deserialize<'de> for ProcedureF64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct F64Visitor;
        impl Visitor<'_> for F64Visitor {
            type Value = ProcedureF64;
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a finite number or NaN, Infinity, -Infinity")
            }
            fn visit_f64<E: de::Error>(self, value: f64) -> std::result::Result<Self::Value, E> {
                if value.is_finite() {
                    Ok(ProcedureF64(value))
                } else {
                    Err(E::custom("non-finite JSON number"))
                }
            }
            fn visit_i64<E: de::Error>(self, value: i64) -> std::result::Result<Self::Value, E> {
                exact_f64_from_integer(value.into()).map(ProcedureF64)
            }
            fn visit_u64<E: de::Error>(self, value: u64) -> std::result::Result<Self::Value, E> {
                exact_f64_from_integer(value.into()).map(ProcedureF64)
            }
            fn visit_str<E: de::Error>(self, text: &str) -> std::result::Result<Self::Value, E> {
                match text {
                    "NaN" => Ok(ProcedureF64(f64::NAN)),
                    "Infinity" => Ok(ProcedureF64(f64::INFINITY)),
                    "-Infinity" => Ok(ProcedureF64(f64::NEG_INFINITY)),
                    other => Err(E::custom(format!(
                        "procedure float token `{other}` is not NaN, Infinity or -Infinity"
                    ))),
                }
            }
        }
        deserializer.deserialize_any(F64Visitor)
    }
}

/// Signed 64-bit value of an `int64_vector`. A value within
/// ±[`PROCEDURE_SAFE_INTEGER`] is a JSON integer; a wider value is its decimal
/// string, so JavaScript and R readers never round it. Each value has exactly
/// one encoding: a wide bare integer or a narrow string is refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProcedureI64(pub i64);

impl Serialize for ProcedureI64 {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        if self.0.unsigned_abs() <= PROCEDURE_SAFE_INTEGER as u64 {
            serializer.serialize_i64(self.0)
        } else {
            serializer.serialize_str(&self.0.to_string())
        }
    }
}

impl<'de> Deserialize<'de> for ProcedureI64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct I64Visitor;
        impl I64Visitor {
            fn narrow<E: de::Error>(value: i128) -> std::result::Result<ProcedureI64, E> {
                if value.unsigned_abs() > PROCEDURE_SAFE_INTEGER as u128 {
                    return Err(E::custom(format!(
                        "procedure int64 {value} exceeds 2^53 - 1 and must be a decimal string"
                    )));
                }
                Ok(ProcedureI64(value as i64))
            }
        }
        impl Visitor<'_> for I64Visitor {
            type Value = ProcedureI64;
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a safe JSON integer or a wide decimal string")
            }
            fn visit_i64<E: de::Error>(self, value: i64) -> std::result::Result<Self::Value, E> {
                Self::narrow(value.into())
            }
            fn visit_u64<E: de::Error>(self, value: u64) -> std::result::Result<Self::Value, E> {
                Self::narrow(value.into())
            }
            fn visit_str<E: de::Error>(self, text: &str) -> std::result::Result<Self::Value, E> {
                let value = text
                    .parse::<i64>()
                    .ok()
                    .filter(|value| value.to_string() == text)
                    .ok_or_else(|| {
                        E::custom(format!("procedure int64 token `{text}` is not canonical"))
                    })?;
                if value.unsigned_abs() <= PROCEDURE_SAFE_INTEGER as u64 {
                    return Err(E::custom(format!(
                        "procedure int64 {value} is within 2^53 - 1 and must be a JSON integer"
                    )));
                }
                Ok(ProcedureI64(value))
            }
        }
        deserializer.deserialize_any(I64Visitor)
    }
}

/// One named output of a procedure. The kinds are the Methods result entry
/// kinds; matrices keep their shape and row-major rows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProcedureOutput {
    Scalar {
        name: String,
        value: ProcedureF64,
    },
    DoubleMatrix {
        name: String,
        rows: u64,
        cols: u64,
        values: Vec<Vec<ProcedureF64>>,
    },
    IntVector {
        name: String,
        values: Vec<i32>,
    },
    Int64Vector {
        name: String,
        values: Vec<ProcedureI64>,
    },
    StringVector {
        name: String,
        values: Vec<String>,
    },
}

impl ProcedureOutput {
    pub fn name(&self) -> &str {
        match self {
            Self::Scalar { name, .. }
            | Self::DoubleMatrix { name, .. }
            | Self::IntVector { name, .. }
            | Self::Int64Vector { name, .. }
            | Self::StringVector { name, .. } => name,
        }
    }

    fn validate(&self) -> Result<()> {
        let name = self.name();
        if !is_portable_output_name(name) {
            return Err(procedure_error(format!(
                "procedure output name `{}` is not a portable ASCII name",
                name.escape_debug()
            )));
        }
        match self {
            Self::DoubleMatrix {
                rows, cols, values, ..
            } => {
                if values.len() as u64 != *rows
                    || values.iter().any(|row| row.len() as u64 != *cols)
                {
                    return Err(procedure_error(format!(
                        "procedure matrix output `{name}` does not have shape [{rows}, {cols}]"
                    )));
                }
            }
            Self::StringVector { values, .. } => {
                if values.iter().any(|value| value.contains('\0')) {
                    return Err(procedure_error(format!(
                        "procedure string output `{name}` contains NUL"
                    )));
                }
            }
            Self::Scalar { .. } | Self::IntVector { .. } | Self::Int64Vector { .. } => {}
        }
        Ok(())
    }
}

fn hash_len(hasher: &mut Sha256, len: usize) {
    hasher.update((len as u64).to_be_bytes());
}

fn hash_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hash_len(hasher, bytes.len());
    hasher.update(bytes);
}

fn hash_f64(hasher: &mut Sha256, value: ProcedureF64) {
    let bits = if value.0.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.0.to_bits()
    };
    hasher.update(bits.to_be_bytes());
}

/// Feed the ordered typed outputs into `hasher` losslessly: output count,
/// then per output its kind tag, raw name bytes, shape and values (binary64
/// bits with a signed zero and one canonical NaN, big-endian integers, raw
/// UTF-8 string bytes without normalization).
pub fn hash_procedure_outputs(hasher: &mut Sha256, outputs: &[ProcedureOutput]) {
    hash_len(hasher, outputs.len());
    for output in outputs {
        let tag: u8 = match output {
            ProcedureOutput::Scalar { .. } => 3,
            ProcedureOutput::DoubleMatrix { .. } => 0,
            ProcedureOutput::IntVector { .. } => 1,
            ProcedureOutput::Int64Vector { .. } => 2,
            ProcedureOutput::StringVector { .. } => 4,
        };
        hasher.update([tag]);
        hash_bytes(hasher, output.name().as_bytes());
        match output {
            ProcedureOutput::Scalar { value, .. } => hash_f64(hasher, *value),
            ProcedureOutput::DoubleMatrix {
                rows, cols, values, ..
            } => {
                hasher.update(rows.to_be_bytes());
                hasher.update(cols.to_be_bytes());
                values
                    .iter()
                    .flatten()
                    .for_each(|value| hash_f64(hasher, *value));
            }
            ProcedureOutput::IntVector { values, .. } => {
                hash_len(hasher, values.len());
                values
                    .iter()
                    .for_each(|value| hasher.update(value.to_be_bytes()));
            }
            ProcedureOutput::Int64Vector { values, .. } => {
                hash_len(hasher, values.len());
                values
                    .iter()
                    .for_each(|value| hasher.update(value.0.to_be_bytes()));
            }
            ProcedureOutput::StringVector { values, .. } => {
                hash_len(hasher, values.len());
                values
                    .iter()
                    .for_each(|value| hash_bytes(hasher, value.as_bytes()));
            }
        }
    }
}

/// Typed result of one procedure, returned in `NodeResult.procedure_results`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalProcedureResult {
    pub port_name: String,
    /// Identities of the input rows, in the order the procedure received them.
    pub sample_ids: Vec<SampleId>,
    /// Outputs in the order the procedure returned them.
    pub outputs: Vec<ProcedureOutput>,
    /// For each requested row-bearing role, the identities of the role
    /// rows the procedure received, in order: the reference rows of a
    /// reference role, disjoint from `sample_ids`; the rows of a target or
    /// row-paired role, equal to `sample_ids`. Absent when there are no
    /// row-bearing roles. The feature axis is identified by the input data.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub role_sample_ids: BTreeMap<String, Vec<SampleId>>,
}

impl TerminalProcedureResult {
    pub fn validate(&self) -> Result<()> {
        if self.outputs.is_empty() {
            return Err(procedure_error(format!(
                "terminal procedure `{}` returned no output",
                self.port_name
            )));
        }
        if self.sample_ids.is_empty()
            || self.sample_ids.iter().collect::<BTreeSet<_>>().len() != self.sample_ids.len()
        {
            return Err(procedure_error(format!(
                "terminal procedure `{}` input sample_ids must be non-empty and unique",
                self.port_name
            )));
        }
        for (role, ids) in &self.role_sample_ids {
            if role == PROCEDURE_AXIS_ROLE {
                return Err(procedure_error(format!(
                    "terminal procedure `{}` feature axis has no sample_ids",
                    self.port_name
                )));
            }
            if is_procedure_target_role(role) || is_procedure_paired_role(role) {
                // Values of exactly the procedure rows, in their order.
                if *ids != self.sample_ids {
                    return Err(procedure_error(format!(
                        "terminal procedure `{}` role `{role}` sample_ids must equal its input rows in order",
                        self.port_name
                    )));
                }
                continue;
            }
            let unique = ids.iter().collect::<BTreeSet<_>>();
            if ids.is_empty()
                || unique.len() != ids.len()
                || self.sample_ids.iter().any(|id| unique.contains(id))
            {
                return Err(procedure_error(format!(
                    "terminal procedure `{}` role `{role}` sample_ids must be non-empty, unique and disjoint from its input rows",
                    self.port_name
                )));
            }
        }
        let mut names = BTreeSet::new();
        for output in &self.outputs {
            output.validate()?;
            if !names.insert(output.name()) {
                return Err(procedure_error(format!(
                    "terminal procedure `{}` returned output `{}` twice",
                    self.port_name,
                    output.name()
                )));
            }
        }
        Ok(())
    }
}

/// Check a controller's procedure results against the requests of its task:
/// every requested port exactly once, nothing else, and well-formed outputs.
pub fn validate_terminal_procedure_results(
    node_id: &crate::ids::NodeId,
    requests: &[TerminalProcedureRequest],
    results: &[TerminalProcedureResult],
) -> Result<()> {
    let requested = requests
        .iter()
        .map(|request| request.port_name.as_str())
        .collect::<BTreeSet<_>>();
    let mut returned = BTreeSet::new();
    for result in results {
        if !requested.contains(result.port_name.as_str()) || !returned.insert(&result.port_name) {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{node_id}` returned unrequested or duplicate terminal procedure result `{}`",
                result.port_name
            )));
        }
        result.validate()?;
        let request = requests
            .iter()
            .find(|request| request.port_name == result.port_name)
            .expect("requested port");
        let expected_rows = request
            .role_inputs
            .keys()
            .filter(|role| *role != PROCEDURE_AXIS_ROLE);
        if !result.role_sample_ids.keys().eq(expected_rows) {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{node_id}` terminal procedure result `{}` must report the rows of exactly its requested roles",
                result.port_name
            )));
        }
    }
    if returned.len() != requested.len() {
        return Err(DagMlError::RuntimeValidation(format!(
            "node `{node_id}` did not return every requested terminal procedure result"
        )));
    }
    Ok(())
}

/// A chart fits nothing, so its terminal procedures observe raw input only:
/// each procedure input port must be the direct target of one of the node's
/// data bindings and of no graph edge. Otherwise an upstream node could feed
/// the procedure derived content while the plan binds only the raw input
/// identity. Model procedures observe the model's own terminal outputs and are
/// not concerned.
pub(crate) fn validate_chart_procedure_inputs(
    graph: &GraphSpec,
    node: &NodeSpec,
    bindings: &[DataBinding],
) -> Result<()> {
    if node.kind != NodeKind::Chart {
        return Ok(());
    }
    for (port, spec) in terminal_procedure_specs(node)? {
        for input in std::iter::once(&spec.input_port).chain(spec.role_inputs.values()) {
            let bound = bindings
                .iter()
                .any(|binding| binding.node_id == node.id && binding.input_name == *input);
            let fed = graph
                .edges
                .iter()
                .any(|edge| edge.target.node_id == node.id && edge.target.port_name == *input);
            if !bound || fed {
                return Err(DagMlError::GraphValidation(format!(
                    "chart `{}` terminal procedure `{port}` input `{input}` must be directly bound by a data binding and fed by no edge: a chart procedure observes raw input only",
                    node.id
                )));
            }
        }
    }
    Ok(())
}

/// Data input ports of a chart that hold a procedure reference role
/// (`role_inputs`, [`PROCEDURE_REFERENCE_ROLES`]) or a row-paired role
/// ([`PROCEDURE_PAIRED_ROLES`]). Each binding is an explicitly bound role
/// input with its own envelope and ordered sample IDs, never a predict cohort:
/// a reference population (disjoint from the procedure rows, the same in
/// REFIT and PREDICT) or the row-paired values of exactly the REFIT procedure
/// rows ([`chart_procedure_paired_ports`]). A target role names the procedure
/// input itself and is not listed here.
pub fn chart_procedure_role_ports(node: &NodeSpec) -> Result<BTreeSet<String>> {
    Ok(terminal_procedure_specs(node)?
        .into_values()
        .flat_map(|spec| {
            spec.role_inputs
                .into_iter()
                .filter(|(role, _)| {
                    is_procedure_reference_role(role) || is_procedure_paired_role(role)
                })
                .map(|(_, port)| port)
        })
        .collect())
}

/// Data input ports of a chart that hold a row-paired role
/// ([`PROCEDURE_PAIRED_ROLES`]): their rows are exactly the procedure rows, in
/// order, instead of a disjoint reference population.
pub fn chart_procedure_paired_ports(node: &NodeSpec) -> Result<BTreeSet<String>> {
    Ok(terminal_procedure_specs(node)?
        .into_values()
        .flat_map(|spec| {
            spec.role_inputs
                .into_iter()
                .filter(|(role, _)| is_procedure_paired_role(role))
                .map(|(_, port)| port)
        })
        .collect())
}

/// Data input ports of a chart whose rows a procedure reads with a target
/// role ([`PROCEDURE_TARGET_ROLES`]): their binding must attest target
/// content in REFIT, and a PREDICT cohort must be an `external_test` cohort.
pub fn chart_procedure_target_ports(node: &NodeSpec) -> Result<BTreeSet<String>> {
    if node.kind != NodeKind::Chart {
        return Ok(BTreeSet::new());
    }
    Ok(terminal_procedure_specs(node)?
        .into_values()
        .filter(|spec| {
            spec.role_inputs
                .keys()
                .any(|role| is_procedure_target_role(role))
        })
        .map(|spec| spec.input_port)
        .collect())
}

/// Validated procedure declarations of a node, keyed by output port. A node
/// without the metadata key and without procedure ports has none.
pub fn terminal_procedure_specs(
    node: &NodeSpec,
) -> Result<BTreeMap<String, TerminalProcedureSpec>> {
    let invalid = |reason: String| {
        Err(DagMlError::GraphValidation(format!(
            "node `{}` terminal procedures: {reason}",
            node.id
        )))
    };
    let declared = node.metadata.get(TERMINAL_PROCEDURES_METADATA_KEY);
    let specs: BTreeMap<String, TerminalProcedureSpec> = match declared {
        None => BTreeMap::new(),
        Some(value) => serde_json::from_value(value.clone()).map_err(|error| {
            DagMlError::GraphValidation(format!(
                "node `{}` carries invalid `{TERMINAL_PROCEDURES_METADATA_KEY}` metadata: {error}",
                node.id
            ))
        })?,
    };
    let ports = node
        .ports
        .outputs
        .iter()
        .filter(|port| port.representation.as_deref() == Some(TERMINAL_PROCEDURE_REPRESENTATION))
        .collect::<Vec<_>>();
    if specs.is_empty() && ports.is_empty() {
        return Ok(specs);
    }
    if !matches!(node.kind, NodeKind::Model | NodeKind::Chart) && !node.kind.is_data_refit_step() {
        return invalid(
            "only a model, chart or data-only terminal step can declare terminal procedures"
                .to_string(),
        );
    }
    if ports.len() != specs.len()
        || ports
            .iter()
            .any(|port| port.kind != PortKind::Metric || !specs.contains_key(&port.name))
    {
        return invalid(format!(
            "every declaration needs exactly one `metric` output port with representation `{TERMINAL_PROCEDURE_REPRESENTATION}`"
        ));
    }
    // A model observes one of its terminal outputs; a chart fits nothing and
    // observes its own Data input.
    let (candidates, side) = if node.kind == NodeKind::Chart {
        (&node.ports.inputs, "input")
    } else {
        (&node.ports.outputs, "output")
    };
    for (port, spec) in &specs {
        spec.method_id()?;
        let input = candidates
            .iter()
            .find(|candidate| candidate.name == spec.input_port);
        if !input.is_some_and(|input| input.kind == PortKind::Data) {
            return invalid(format!(
                "procedure `{port}` input `{}` is not a Data {side} port of the node",
                spec.input_port
            ));
        }
        if !spec.role_inputs.is_empty() && node.kind != NodeKind::Chart {
            return invalid(format!(
                "procedure `{port}` binds input roles; only a chart procedure reads a role from a raw input"
            ));
        }
        if spec.role_inputs.contains_key(PAIRED_DOMAIN_ROLE)
            && spec.role_inputs.contains_key("target_domain")
        {
            return invalid(format!(
                "procedure `{port}` may declare only one X_target domain role"
            ));
        }
        let mut role_ports = BTreeSet::new();
        for (role, role_port) in &spec.role_inputs {
            if is_procedure_input_role(role) {
                if *role_port != spec.input_port {
                    return invalid(format!(
                        "procedure `{port}` role `{role}` must name its input port `{}`, not `{}`",
                        spec.input_port,
                        role_port.escape_debug()
                    ));
                }
                continue;
            }
            if !is_procedure_reference_role(role) && !is_procedure_paired_role(role) {
                return invalid(format!(
                    "procedure `{port}` role `{}` is not routable; a chart routes only `{PROCEDURE_AXIS_ROLE}`, {PROCEDURE_REFERENCE_ROLES:?}, {PROCEDURE_TARGET_ROLES:?} and {PROCEDURE_PAIRED_ROLES:?}",
                    role.escape_debug()
                ));
            }
            let declared = node
                .ports
                .inputs
                .iter()
                .find(|input| input.name == *role_port);
            if *role_port == spec.input_port
                || !role_ports.insert(role_port)
                || !declared.is_some_and(|input| input.kind == PortKind::Data)
            {
                return invalid(format!(
                    "procedure `{port}` role `{role}` port `{}` must be a distinct Data input port of the chart, other than its input `{}`",
                    role_port.escape_debug(),
                    spec.input_port
                ));
            }
            if let Some(representation) = procedure_paired_representation(role) {
                if declared.and_then(|input| input.representation.as_deref())
                    != Some(representation)
                {
                    return invalid(format!(
                        "procedure `{port}` row-paired role `{role}` port `{}` must declare representation `{representation}`",
                        role_port.escape_debug()
                    ));
                }
            }
        }
    }
    // A role port holds one role class for every procedure of the chart: a
    // reference population is never read as row-paired values or the reverse,
    // and one row-paired port feeds one named role.
    let mut port_roles = BTreeMap::<&String, &String>::new();
    for (role, role_port) in specs
        .values()
        .flat_map(|spec| spec.role_inputs.iter())
        .filter(|(role, _)| !is_procedure_input_role(role))
    {
        if port_roles
            .insert(role_port, role)
            .is_some_and(|previous| previous != role)
        {
            return invalid(format!(
                "role port `{}` holds more than one role",
                role_port.escape_debug()
            ));
        }
    }
    // A role port holds a reference population; it is never the rows that a
    // procedure describes.
    let role_ports = specs
        .values()
        .flat_map(|spec| {
            spec.role_inputs
                .iter()
                .filter(|(role, _)| !is_procedure_input_role(role))
                .map(|(_, port)| port)
        })
        .collect::<BTreeSet<_>>();
    if let Some(spec) = specs
        .values()
        .find(|spec| role_ports.contains(&spec.input_port))
    {
        return invalid(format!(
            "input `{}` is both a procedure input and a role port",
            spec.input_port
        ));
    }
    Ok(specs)
}

fn procedure_error(message: String) -> DagMlError {
    DagMlError::RuntimeValidation(message)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn outputs_round_trip_with_explicit_non_finite_tokens_and_shape() {
        let wire = json!([
            {"kind": "scalar", "name": "ucl", "value": 7.25},
            {"kind": "scalar", "name": "undefined", "value": "NaN"},
            {"kind": "double_matrix", "name": "t2", "rows": 1, "cols": 3,
             "values": [[0.5, "Infinity", -0.0]]},
            {"kind": "double_matrix", "name": "empty", "rows": 0, "cols": 4, "values": []},
            {"kind": "int_vector", "name": "status", "values": [0, -1, 2147483647]},
            {"kind": "int64_vector", "name": "rows",
             "values": [9007199254740991_i64, "9007199254740993", "-9223372036854775808"]},
            {"kind": "string_vector", "name": "labels", "values": ["a", ""]}
        ]);
        let outputs: Vec<ProcedureOutput> = serde_json::from_value(wire.clone()).unwrap();
        let result = TerminalProcedureResult {
            port_name: "qc".into(),
            sample_ids: vec![SampleId::new("s1").unwrap()],
            outputs: outputs.clone(),
            role_sample_ids: BTreeMap::new(),
        };
        result.validate().unwrap();
        assert_eq!(serde_json::to_value(&outputs).unwrap(), wire);
        let text = serde_json::to_string(&outputs).unwrap();
        let back: Vec<ProcedureOutput> = serde_json::from_str(&text).unwrap();
        assert_eq!(back, outputs);
        let ProcedureOutput::DoubleMatrix { values, .. } = &back[2] else {
            panic!("matrix")
        };
        assert_eq!(values[0][2].0.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(
            names(&back),
            [
                "ucl",
                "undefined",
                "t2",
                "empty",
                "status",
                "rows",
                "labels"
            ]
        );
    }

    fn names(outputs: &[ProcedureOutput]) -> Vec<&str> {
        outputs.iter().map(ProcedureOutput::name).collect()
    }

    #[test]
    fn malformed_outputs_are_refused() {
        for wire in [
            json!({"kind": "double_matrix", "name": "m", "rows": 2, "cols": 1, "values": [[1.0]]}),
            json!({"kind": "double_matrix", "name": "m", "rows": 1, "cols": 2, "values": [[1.0]]}),
            json!({"kind": "scalar", "name": " padded", "value": 1.0}),
            json!({"kind": "scalar", "name": "caf\u{e9}", "value": 1.0}),
            json!({"kind": "scalar", "name": "a b", "value": 1.0}),
            json!({"kind": "string_vector", "name": "s", "values": ["a\u{0}b"]}),
        ] {
            let output: ProcedureOutput = serde_json::from_value(wire).unwrap();
            assert!(output.validate().is_err());
        }
        for wire in [
            json!({"kind": "scalar", "name": "x", "value": "nan"}),
            json!({"kind": "scalar", "name": "x", "value": [1.0]}),
            json!({"kind": "complex", "name": "x", "value": 1.0}),
            json!({"kind": "scalar", "name": "x", "value": 1.0, "unit": "s"}),
            json!({"kind": "int_vector", "name": "x", "values": [2147483648_i64]}),
            json!({"kind": "int_vector", "name": "x", "values": [1.5]}),
            // A wide int64 must be a decimal string, a safe one a JSON integer,
            // and a string must be canonical.
            json!({"kind": "int64_vector", "name": "x", "values": [9007199254740993_i64]}),
            json!({"kind": "int64_vector", "name": "x", "values": ["12"]}),
            json!({"kind": "int64_vector", "name": "x", "values": ["+9007199254740993"]}),
            json!({"kind": "int64_vector", "name": "x", "values": ["09007199254740993"]}),
            // An integer token for a double must be exact.
            json!({"kind": "scalar", "name": "x", "value": 9007199254740993_i64}),
            json!({"kind": "scalar", "name": "x", "value": true}),
        ] {
            assert!(serde_json::from_value::<ProcedureOutput>(wire).is_err());
        }
        let duplicate = TerminalProcedureResult {
            port_name: "qc".into(),
            sample_ids: vec![SampleId::new("s1").unwrap()],
            outputs: vec![
                ProcedureOutput::Scalar {
                    name: "a".into(),
                    value: ProcedureF64(1.0),
                },
                ProcedureOutput::IntVector {
                    name: "a".into(),
                    values: vec![],
                },
            ],
            role_sample_ids: BTreeMap::new(),
        };
        assert!(duplicate.validate().is_err());
    }

    #[test]
    fn results_must_answer_exactly_the_requests() {
        let node = crate::ids::NodeId::new("model:m").unwrap();
        let request = TerminalProcedureRequest {
            port_name: "qc".into(),
            operator: "n4m:utilities.hotelling_t2".into(),
            input_port: "x_transformed".into(),
            params: BTreeMap::new(),
            role_inputs: BTreeMap::new(),
        };
        let result = TerminalProcedureResult {
            port_name: "qc".into(),
            sample_ids: vec![SampleId::new("s1").unwrap()],
            outputs: vec![ProcedureOutput::Scalar {
                name: "ucl".into(),
                value: ProcedureF64(1.0),
            }],
            role_sample_ids: BTreeMap::new(),
        };
        validate_terminal_procedure_results(
            &node,
            std::slice::from_ref(&request),
            std::slice::from_ref(&result),
        )
        .unwrap();
        assert!(
            validate_terminal_procedure_results(&node, std::slice::from_ref(&request), &[])
                .is_err()
        );
        assert!(
            validate_terminal_procedure_results(&node, &[], std::slice::from_ref(&result)).is_err()
        );
        assert!(
            validate_terminal_procedure_results(&node, &[request], &[result.clone(), result])
                .is_err()
        );
    }

    #[test]
    fn operator_must_name_one_methods_method() {
        let spec = |operator: &str| TerminalProcedureSpec {
            operator: operator.into(),
            input_port: "x".into(),
            params: BTreeMap::new(),
            role_inputs: BTreeMap::new(),
        };
        assert_eq!(
            spec("n4m:utilities.q_residuals").method_id().unwrap(),
            "utilities.q_residuals"
        );
        for operator in [
            "utilities.q_residuals",
            "n4m:",
            "n4m: a",
            "n4m:a:b",
            "sklearn:pca",
            "n4m:not_dotted",
            "n4m:../../etc/passwd",
            "n4m:a\u{feff}b.c",
            "n4m:Utilities.q",
            "n4m:utilities..q",
            "n4m:utilities.q ",
        ] {
            assert!(spec(operator).method_id().is_err(), "{operator}");
        }
    }

    fn digest(outputs: &[ProcedureOutput]) -> String {
        let mut hasher = Sha256::new();
        hash_procedure_outputs(&mut hasher, outputs);
        format!("{:x}", hasher.finalize())
    }

    #[test]
    fn output_digest_is_lossless_where_tcv1_normalizes() {
        let scalar = |value: f64| {
            vec![ProcedureOutput::Scalar {
                name: "v".into(),
                value: ProcedureF64(value),
            }]
        };
        // Signed zero is kept; every NaN payload is one canonical NaN.
        assert_ne!(digest(&scalar(0.0)), digest(&scalar(-0.0)));
        assert_eq!(
            digest(&scalar(f64::NAN)),
            digest(&scalar(f64::from_bits(0x7ff8_0000_0000_0001)))
        );
        // NFC and NFD spellings of a value are distinct results.
        let text = |value: &str| {
            vec![ProcedureOutput::StringVector {
                name: "s".into(),
                values: vec![value.into()],
            }]
        };
        assert_ne!(digest(&text("\u{e9}")), digest(&text("e\u{301}")));
        // Order, kind and shape are bound.
        let pair = vec![scalar(1.0).remove(0), text("a").remove(0)];
        let reversed = vec![text("a").remove(0), scalar(1.0).remove(0)];
        assert_ne!(digest(&pair), digest(&reversed));
        let int32 = vec![ProcedureOutput::IntVector {
            name: "v".into(),
            values: vec![1],
        }];
        let int64 = vec![ProcedureOutput::Int64Vector {
            name: "v".into(),
            values: vec![ProcedureI64(1)],
        }];
        assert_ne!(digest(&int32), digest(&int64));
        // An exact integer token for a double is the same value: a JavaScript
        // or R writer that prints 15.0 as 15 changes neither value nor digest.
        let from_integer: ProcedureOutput =
            serde_json::from_value(json!({"kind": "scalar", "name": "v", "value": 15})).unwrap();
        assert_eq!(digest(&[from_integer]), digest(&scalar(15.0)));
    }

    #[test]
    fn methods_manifest_admits_only_x_only_generic_procedures() {
        let manifest = json!({"abi": "2.26.0", "methods": [
            {"method_id": "utilities.hotelling_t2", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "none", "target_domain": "none"}},
            {"method_id": "diagnostics.local_density", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "none", "target_domain": "optional"}},
            {"method_id": "diagnostics.regression_metrics", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "required"}},
            {"method_id": "models.pls.pls_regression", "roles": ["regressor"],
             "node_kinds": ["model"], "kind": "estimator", "inputs": {"y": "required"}},
            {"method_id": "splitters.kfold", "roles": ["splitter"], "node_kinds": ["split"],
             "kind": "procedure", "inputs": {"y": "none"}},
            {"method_id": "utilities.future", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "conditional"}}
        ]})
        .to_string();
        assert_eq!(
            n4m_terminal_procedure_refs(&manifest).unwrap(),
            [
                "n4m:utilities.hotelling_t2",
                "n4m:diagnostics.local_density"
            ]
        );
        // A manifest without kinds or inputs (before ABI 2.26) admits nothing.
        let old = json!({"abi": "2.20.0", "methods": [
            {"method_id": "utilities.hotelling_t2", "roles": ["generic"], "node_kinds": []}
        ]})
        .to_string();
        assert!(n4m_terminal_procedure_refs(&old).unwrap().is_empty());
        assert!(n4m_terminal_procedure_role_refs(&old).unwrap().is_empty());
    }

    #[test]
    fn methods_manifest_admits_routable_roles_only_without_other_inputs() {
        let manifest = json!({"abi": "2.26.0", "methods": [
            {"method_id": "diagnostics.local_density", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "none", "target_domain": "optional"}},
            {"method_id": "diagnostics.pca_reference_qc", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"target_domain": "required", "axis": "none"}},
            {"method_id": "diagnostics.pls_monitoring", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "required", "target_domain": "required"}},
            {"method_id": "diagnostics.regression_metrics", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "required", "target_domain": "none"}},
            {"method_id": "model_selection.ranking", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"target_domain": "optional"}},
            {"method_id": "utilities.transfer_metrics", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"target_domain": "required"}},
            {"method_id": "utilities.sweep", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "required", "fold_ids": "optional"}},
            {"method_id": "utilities.signal_type_detector", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"axis": "optional"}},
            {"method_id": "diagnostics.permanova", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"labels": "required", "groups": "optional", "y": "none"}},
            {"method_id": "diagnostics.factor_association_exact", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "required", "labels": "required"}},
            {"method_id": "diagnostics.weighted_groups", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"groups": "required", "sample_weight": "optional"}},
            {"method_id": "utilities.hotelling_t2", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "none", "target_domain": "none"}},
            {"method_id": "models.dipls", "roles": ["regressor"], "node_kinds": ["model"],
             "kind": "estimator", "inputs": {"target_domain": "required"}}
        ]})
        .to_string();
        let refs = n4m_terminal_procedure_role_refs(&manifest).unwrap();
        assert_eq!(
            serde_json::to_value(&refs).unwrap(),
            json!({
                "n4m:diagnostics.factor_association_exact": {"labels": "required", "y": "required"},
                "n4m:diagnostics.local_density": {"target_domain": "optional"},
                "n4m:diagnostics.pca_reference_qc": {"target_domain": "required"},
                "n4m:diagnostics.permanova": {"groups": "optional", "labels": "required"},
                "n4m:diagnostics.pls_monitoring": {"target_domain": "required", "y": "required"},
                "n4m:diagnostics.regression_metrics": {"y": "required"},
                "n4m:model_selection.ranking": {"paired_target_domain": "optional"},
                "n4m:utilities.signal_type_detector": {"axis": "optional"},
                "n4m:utilities.transfer_metrics": {"paired_target_domain": "required"},
                "n4m:utilities.sweep": {"fold_ids": "optional", "y": "required"}
            })
        );
    }

    #[test]
    fn target_role_rows_equal_the_procedure_rows_in_order() {
        let result = |roles: serde_json::Value| {
            serde_json::from_value::<TerminalProcedureResult>(json!({
                "port_name": "metrics", "sample_ids": ["s:1", "s:2"],
                "outputs": [{"kind": "scalar", "name": "rmse", "value": 1.0}],
                "role_sample_ids": roles}))
            .unwrap()
        };
        result(json!({"y": ["s:1", "s:2"]})).validate().unwrap();
        result(json!({"labels": ["s:1", "s:2"], "groups": ["s:1", "s:2"]}))
            .validate()
            .unwrap();
        for roles in [
            json!({"y": ["s:2", "s:1"]}),
            json!({"y": ["s:1"]}),
            json!({"y": ["s:1", "s:2", "s:3"]}),
            json!({"labels": ["s:2", "s:1"]}),
            json!({"groups": ["s:1"]}),
            json!({"labels": ["s:1", "s:2", "s:3"]}),
        ] {
            let error = result(roles).validate().unwrap_err().to_string();
            assert!(
                error.contains("must equal its input rows in order"),
                "{error}"
            );
        }
        result(json!({"paired_target_domain": ["s:1", "s:2"]}))
            .validate()
            .unwrap();
        assert!(result(json!({"paired_target_domain": ["s:2", "s:1"]}))
            .validate()
            .is_err());
        // A reference role stays disjoint from the procedure rows.
        let error = result(json!({"target_domain": ["s:1"]}))
            .validate()
            .unwrap_err()
            .to_string();
        assert!(error.contains("disjoint"), "{error}");
    }

    fn chart(specs: serde_json::Value, inputs: &[&str]) -> NodeSpec {
        let ports = specs
            .as_object()
            .unwrap()
            .keys()
            .map(|name| {
                serde_json::from_value(json!({"name": name, "kind": "metric",
                    "representation": TERMINAL_PROCEDURE_REPRESENTATION, "cardinality": "one"}))
                .unwrap()
            })
            .collect();
        serde_json::from_value::<NodeSpec>(json!({
            "id": "chart:c", "kind": "chart", "operator": null, "params": {},
            "ports": {"inputs": inputs.iter().map(|name| json!({"name": name, "kind": "data",
                "representation": "tabular_numeric", "cardinality": "one"})).collect::<Vec<_>>(),
                "outputs": []},
            "metadata": {TERMINAL_PROCEDURES_METADATA_KEY: specs},
        }))
        .map(|mut node: NodeSpec| {
            node.ports.outputs = ports;
            node
        })
        .unwrap()
    }

    #[test]
    fn feature_axis_uses_the_primary_port_and_never_reports_sample_ids() {
        let declaration = |port: &str| {
            json!({"signal": {"operator": "n4m:utilities.signal_type_detector", "input_port": "x",
                "role_inputs": {"axis": port}}})
        };
        let node = chart(declaration("x"), &["x"]);
        let specs = terminal_procedure_specs(&node).unwrap();
        assert!(chart_procedure_role_ports(&node).unwrap().is_empty());
        assert!(chart_procedure_target_ports(&node).unwrap().is_empty());
        assert!(terminal_procedure_specs(&chart(declaration("axis"), &["x", "axis"])).is_err());
        let request = TerminalProcedureRequest::new("signal", &specs["signal"]);
        let mut result: TerminalProcedureResult = serde_json::from_value(json!({
            "port_name": "signal", "sample_ids": ["s:1", "s:2"],
            "outputs": [{"kind": "scalar", "name": "signal_type", "value": 2.0}],
        }))
        .unwrap();
        validate_terminal_procedure_results(
            &node.id,
            std::slice::from_ref(&request),
            std::slice::from_ref(&result),
        )
        .unwrap();
        result
            .role_sample_ids
            .insert(PROCEDURE_AXIS_ROLE.to_owned(), result.sample_ids.clone());
        assert!(validate_terminal_procedure_results(&node.id, &[request], &[result]).is_err());
    }

    #[test]
    fn chart_role_inputs_name_distinct_raw_data_ports() {
        let lof = |roles: serde_json::Value| {
            json!({"lof": {"operator": "n4m:diagnostics.local_density", "input_port": "x",
                "params": {"mode": "novelty"}, "role_inputs": roles}})
        };
        let node = chart(
            lof(json!({"target_domain": "x_reference"})),
            &["x", "x_reference"],
        );
        let specs = terminal_procedure_specs(&node).unwrap();
        assert_eq!(specs["lof"].role_inputs["target_domain"], "x_reference");
        assert_eq!(
            chart_procedure_role_ports(&node).unwrap(),
            BTreeSet::from(["x_reference".to_string()])
        );
        // Roles without a typed contract stay unrouted.
        let error = terminal_procedure_specs(&chart(
            lof(json!({"sample_weight": "x_reference"})),
            &["x", "x_reference"],
        ))
        .unwrap_err()
        .to_string();
        assert!(error.contains("not routable"), "{error}");
        // A target role names the procedure input itself, never another port.
        let supervised = chart(
            lof(json!({"y": "x", "target_domain": "x_reference"})),
            &["x", "x_reference"],
        );
        assert_eq!(
            chart_procedure_role_ports(&supervised).unwrap(),
            BTreeSet::from(["x_reference".to_string()])
        );
        assert_eq!(
            chart_procedure_target_ports(&supervised).unwrap(),
            BTreeSet::from(["x".to_string()])
        );
        assert!(chart_procedure_target_ports(&node).unwrap().is_empty());
        let error = terminal_procedure_specs(&chart(
            lof(json!({"y": "x_reference"})),
            &["x", "x_reference"],
        ))
        .unwrap_err()
        .to_string();
        assert!(error.contains("must name its input port `x`"), "{error}");
        // A row-paired role names its own typed per-sample metadata port.
        let paired_chart = |roles: serde_json::Value, representation: &str| {
            let mut node = chart(lof(roles), &["x", "x_labels", "x_groups"]);
            for input in node
                .ports
                .inputs
                .iter_mut()
                .filter(|input| input.name != "x")
            {
                input.representation = Some(representation.to_string());
            }
            node
        };
        let paired = paired_chart(
            json!({"labels": "x_labels", "groups": "x_groups"}),
            PROCEDURE_PAIRED_REPRESENTATION,
        );
        let ports = BTreeSet::from(["x_groups".to_string(), "x_labels".to_string()]);
        assert_eq!(chart_procedure_role_ports(&paired).unwrap(), ports);
        assert_eq!(chart_procedure_paired_ports(&paired).unwrap(), ports);
        assert!(chart_procedure_paired_ports(&node).unwrap().is_empty());
        for (roles, representation, expected) in [
            (
                json!({"labels": "x_labels"}),
                "tabular_numeric",
                "must declare representation `sample_metadata`",
            ),
            (
                json!({"labels": "x"}),
                PROCEDURE_PAIRED_REPRESENTATION,
                "must be a distinct Data input port",
            ),
            (
                json!({"labels": "x_labels", "groups": "x_labels"}),
                PROCEDURE_PAIRED_REPRESENTATION,
                "must be a distinct Data input port",
            ),
        ] {
            let error = terminal_procedure_specs(&paired_chart(roles, representation))
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{error}");
        }
        // One port never holds two roles across the procedures of a chart.
        let mut two = paired_chart(
            json!({"labels": "x_labels"}),
            PROCEDURE_PAIRED_REPRESENTATION,
        );
        let mut specs = two.metadata[TERMINAL_PROCEDURES_METADATA_KEY].clone();
        specs["other"] = json!({"operator": "n4m:diagnostics.group_means", "input_port": "x",
            "params": {}, "role_inputs": {"groups": "x_labels"}});
        two.metadata
            .insert(TERMINAL_PROCEDURES_METADATA_KEY.to_string(), specs);
        two.ports.outputs.push(two.ports.outputs[0].clone());
        two.ports.outputs[1].name = "other".to_string();
        let error = terminal_procedure_specs(&two).unwrap_err().to_string();
        assert!(error.contains("holds more than one role"), "{error}");
        // The role port must be another declared Data input of the chart.
        for (roles, inputs) in [
            (json!({"target_domain": "x"}), &["x", "x_reference"][..]),
            (
                json!({"target_domain": "x_missing"}),
                &["x", "x_reference"][..],
            ),
        ] {
            let error = terminal_procedure_specs(&chart(lof(roles), inputs))
                .unwrap_err()
                .to_string();
            assert!(error.contains("distinct Data input port"), "{error}");
        }
        // A role port is never the rows another procedure describes.
        let mixed = json!({
            "lof": {"operator": "n4m:diagnostics.local_density", "input_port": "x",
                "role_inputs": {"target_domain": "x_reference"}},
            "t2": {"operator": "n4m:utilities.hotelling_t2", "input_port": "x_reference"}
        });
        let error = terminal_procedure_specs(&chart(mixed, &["x", "x_reference"]))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("both a procedure input and a role port"),
            "{error}"
        );
        // X-only declarations serialize without the field.
        let x_only: TerminalProcedureSpec = serde_json::from_value(
            json!({"operator": "n4m:utilities.hotelling_t2", "input_port": "x"}),
        )
        .unwrap();
        assert!(!serde_json::to_string(&x_only)
            .unwrap()
            .contains("role_inputs"));
    }
}
