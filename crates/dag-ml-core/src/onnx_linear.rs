//! Structural admission of one ONNX ML linear regression profile.
//!
//! [`inspect`] is the structural authority for this profile. It reads the raw
//! model bytes and derives every reported fact from the graph. It neither
//! executes the model nor supports ONNX in general.
//!
//! An admitted model has:
//!
//! - IR version 8, `ai.onnx.ml` operator set 1 and optionally the unused
//!   default operator set;
//! - one float32 input `[batch, features]` and one float32 output
//!   `[batch, targets]`, sharing the same dynamic batch dimension;
//! - one `LinearRegressor`, optionally preceded by one `Scaler`, and nothing
//!   else. Both operators treat each row independently;
//! - finite weights whose counts match the declared widths, and no post
//!   transform.
//!
//! The bytes must equal the canonical encoding of the fields described in the
//! private `wire` module. This refuses initializers, functions, training
//! information, metadata, any other unlisted field, repeated singular fields
//! and alternative encodings at every depth.

use prost::Message;
use thiserror::Error;

pub(super) mod wire;

use wire::{
    Attribute, Dimension, DimensionValue, Graph, Model, Node, Opset, ValueInfo, ATTRIBUTE_FLOATS,
    ATTRIBUTE_INT, TENSOR_FLOAT,
};

const IR_VERSION: i64 = 8;
const ML_DOMAIN: &str = "ai.onnx.ml";
const ML_OPSET: i64 = 1;
/// Newest default operator set released with IR version 8 (ONNX 1.13).
const MAX_DEFAULT_OPSET: i64 = 18;

const SCALER: &str = "Scaler";
const LINEAR_REGRESSOR: &str = "LinearRegressor";

/// Facts derived from an admitted graph.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct LinearGraph {
    pub input_name: String,
    pub output_name: String,
    pub feature_count: usize,
    pub target_count: usize,
    /// Shared batch dimension name, or `None` when the graph leaves it unnamed.
    pub batch_symbol: Option<String>,
    /// Whether a `Scaler` precedes the regressor.
    pub scaled: bool,
}

/// Why [`inspect`] refused a model.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum OnnxLinearError {
    #[error("ONNX model bytes cannot be decoded: {0}")]
    Malformed(String),

    #[error("ONNX model has an unsupported field or a non-canonical encoding; the first difference is at byte {offset}")]
    NonCanonical { offset: usize },

    #[error("ONNX model is outside the linear regression profile: {0}")]
    Profile(String),
}

type Result<T> = std::result::Result<T, OnnxLinearError>;

/// Check raw ONNX bytes against the profile and describe the admitted graph.
///
/// Memory use is proportional to the input length. The caller bounds the size
/// of the bytes it accepts.
pub fn inspect(bytes: &[u8]) -> std::result::Result<LinearGraph, OnnxLinearError> {
    let model =
        Model::decode(bytes).map_err(|error| OnnxLinearError::Malformed(error.to_string()))?;
    let canonical = model.encode_to_vec();
    if canonical != bytes {
        let offset = bytes
            .iter()
            .zip(&canonical)
            .position(|(actual, expected)| actual != expected)
            .unwrap_or(bytes.len().min(canonical.len()));
        return Err(OnnxLinearError::NonCanonical { offset });
    }

    if model.ir_version != Some(IR_VERSION) {
        return refuse(format!("the IR version must be {IR_VERSION}"));
    }
    check_opsets(&model.opsets)?;
    match &model.graph {
        Some(graph) => inspect_graph(graph),
        None => refuse("the model has no graph"),
    }
}

fn refuse<T>(reason: impl Into<String>) -> Result<T> {
    Err(OnnxLinearError::Profile(reason.into()))
}

/// Exporters may repeat an import, so identical repetitions are accepted.
fn check_opsets(opsets: &[Opset]) -> Result<()> {
    let mut default_version: Option<i64> = None;
    let mut ml_version: Option<i64> = None;
    for opset in opsets {
        let Some(version) = opset.version else {
            return refuse("an operator set import has no version");
        };
        // An absent domain means the default one, as an empty string does.
        let known = match opset.domain.as_deref().unwrap_or_default() {
            "" => &mut default_version,
            ML_DOMAIN => &mut ml_version,
            _ => return refuse("an operator set import has an unknown domain"),
        };
        if known.is_some_and(|previous| previous != version) {
            return refuse("operator set imports give conflicting versions for one domain");
        }
        *known = Some(version);
    }
    if ml_version != Some(ML_OPSET) {
        return refuse(format!("{ML_DOMAIN} operator set {ML_OPSET} is required"));
    }
    if default_version.is_some_and(|version| !(1..=MAX_DEFAULT_OPSET).contains(&version)) {
        return refuse(format!(
            "the default operator set version must be in 1..={MAX_DEFAULT_OPSET}"
        ));
    }
    Ok(())
}

fn inspect_graph(graph: &Graph) -> Result<LinearGraph> {
    let input = Port::read(&graph.inputs, "input").map_err(OnnxLinearError::Profile)?;
    let output = Port::read(&graph.outputs, "output").map_err(OnnxLinearError::Profile)?;
    if input.batch != output.batch {
        return refuse("the graph input and output have different batch dimensions");
    }
    if input.name == output.name {
        return refuse("the graph input and output have the same name");
    }

    let (scaler, regressor) = match graph.nodes.as_slice() {
        [regressor] => (None, regressor),
        [scaler, regressor] => (Some(scaler), regressor),
        nodes => return refuse(format!("expected one or two nodes, found {}", nodes.len())),
    };
    let mut source = input.name;
    if let Some(scaler) = scaler {
        source = check_scaler(scaler, source, input.width)?;
        if source == input.name || source == output.name {
            return refuse("the Scaler output reuses a graph input or output name");
        }
    }
    if check_regressor(regressor, source, input.width, output.width)? != output.name {
        return refuse("the LinearRegressor does not produce the graph output");
    }

    Ok(LinearGraph {
        input_name: input.name.to_owned(),
        output_name: output.name.to_owned(),
        feature_count: input.width,
        target_count: output.width,
        batch_symbol: input.batch.map(str::to_owned),
        scaled: scaler.is_some(),
    })
}

/// A graph input or output of shape `[batch, width]`.
pub(super) struct Port<'a> {
    pub(super) name: &'a str,
    pub(super) batch: Option<&'a str>,
    pub(super) width: usize,
}

impl<'a> Port<'a> {
    pub(super) fn read(values: &'a [ValueInfo], role: &str) -> std::result::Result<Self, String> {
        Self::read_typed(values, role, TENSOR_FLOAT)
    }

    pub(super) fn read_typed(
        values: &'a [ValueInfo],
        role: &str,
        expected: i32,
    ) -> std::result::Result<Self, String> {
        let [value] = values else {
            return Err(format!("expected one graph {role}, found {}", values.len()));
        };
        let name = value.name.as_deref().unwrap_or_default();
        if name.is_empty() {
            return Err(format!("the graph {role} has no name"));
        }
        let Some(tensor) = value.value_type.as_ref().and_then(|ty| ty.tensor.as_ref()) else {
            return Err(format!("the graph {role} is not a tensor"));
        };
        if tensor.elem_type != Some(expected) {
            let dtype = if expected == TENSOR_FLOAT {
                "float32"
            } else {
                "float64"
            };
            return Err(format!("the graph {role} element type is not {dtype}"));
        }
        let dimensions: &[Dimension] = match &tensor.shape {
            Some(shape) => &shape.dimensions,
            None => &[],
        };
        let [batch, width] = dimensions else {
            return Err(format!("the graph {role} must have a rank-2 shape"));
        };
        let batch = match &batch.value {
            None => None,
            Some(DimensionValue::Symbol(symbol)) if !symbol.is_empty() => Some(symbol.as_str()),
            Some(_) => {
                return Err(format!(
                    "the graph {role} batch dimension must be unset or a non-empty symbol"
                ))
            }
        };
        let width = match &width.value {
            Some(DimensionValue::Size(size)) => usize::try_from(*size).unwrap_or(0),
            _ => 0,
        };
        if width == 0 {
            return Err(format!(
                "the graph {role} width must be a positive, addressable integer"
            ));
        }
        Ok(Self { name, batch, width })
    }
}

/// Validate the scaler and return the name of its output.
fn check_scaler<'a>(node: &'a Node, source: &str, features: usize) -> Result<&'a str> {
    let output = unary_output(node, SCALER, source)?;
    let [offset, scale] = named_attributes(node, SCALER, ["offset", "scale"])?;
    check_floats(offset, "Scaler offset", features)?;
    check_floats(scale, "Scaler scale", features)?;
    Ok(output)
}

/// Validate the regressor and return the name of its output.
///
/// `post_transform` is not admitted, so its `NONE` default applies.
fn check_regressor<'a>(
    node: &'a Node,
    source: &str,
    features: usize,
    targets: usize,
) -> Result<&'a str> {
    let output = unary_output(node, LINEAR_REGRESSOR, source)?;
    let [coefficients, intercepts, declared_targets] = named_attributes(
        node,
        LINEAR_REGRESSOR,
        ["coefficients", "intercepts", "targets"],
    )?;
    let Some(weights) = features.checked_mul(targets) else {
        return refuse("the LinearRegressor coefficient count is not addressable");
    };
    check_floats(coefficients, "LinearRegressor coefficients", weights)?;
    check_floats(intercepts, "LinearRegressor intercepts", targets)?;
    // The operator defines a default of one target.
    let declared_targets = match declared_targets {
        None => 1,
        Some(attribute) => match attribute.integer {
            Some(count) if attribute.kind == Some(ATTRIBUTE_INT) && attribute.floats.is_empty() => {
                count
            }
            _ => return refuse("LinearRegressor targets must be an INT attribute"),
        },
    };
    if usize::try_from(declared_targets) != Ok(targets) {
        return refuse(format!(
            "LinearRegressor declares {declared_targets} targets, but the graph output has {targets}"
        ));
    }
    Ok(output)
}

/// Check the operator identity and its single input, then return its single
/// output name.
fn unary_output<'a>(node: &'a Node, operator: &str, source: &str) -> Result<&'a str> {
    if node.domain.as_deref() != Some(ML_DOMAIN) || node.op_type.as_deref() != Some(operator) {
        return refuse(format!(
            "expected an {ML_DOMAIN} {operator} node in this position"
        ));
    }
    match (node.inputs.as_slice(), node.outputs.as_slice()) {
        ([input], [output]) if input == source && !output.is_empty() => Ok(output),
        ([_], [output]) if !output.is_empty() => {
            refuse(format!("the {operator} input is not the preceding tensor"))
        }
        _ => refuse(format!(
            "the {operator} node must have one input and one named output"
        )),
    }
}

/// Find attributes by name, in any order, refusing duplicates and extras.
fn named_attributes<'a, const N: usize>(
    node: &'a Node,
    operator: &str,
    names: [&str; N],
) -> Result<[Option<&'a Attribute>; N]> {
    let mut found = [None; N];
    for attribute in &node.attributes {
        let name = attribute.name.as_deref().unwrap_or_default();
        let Some(index) = names.iter().position(|known| *known == name) else {
            return refuse(format!(
                "the {operator} node has an unsupported attribute; expected only {}",
                names.join(", ")
            ));
        };
        if found[index].replace(attribute).is_some() {
            return refuse(format!("the {operator} node repeats attribute {name}"));
        }
    }
    Ok(found)
}

fn check_floats(attribute: Option<&Attribute>, label: &str, count: usize) -> Result<()> {
    let Some(attribute) = attribute else {
        return refuse(format!("{label} is missing"));
    };
    if attribute.kind != Some(ATTRIBUTE_FLOATS) || attribute.integer.is_some() {
        return refuse(format!("{label} must be a FLOATS attribute"));
    }
    if attribute.floats.len() != count {
        return refuse(format!(
            "{label} must have {count} values, found {}",
            attribute.floats.len()
        ));
    }
    if !attribute.floats.iter().all(|value| value.is_finite()) {
        return refuse(format!("{label} must be finite"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
