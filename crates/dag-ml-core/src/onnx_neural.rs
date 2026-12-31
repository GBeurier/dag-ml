//! Structural admission of an embedded, float32, opset-18 regression MLP.
//! Each hidden affine layer has a ReLU; the output affine layer is unactivated.
//! Optional feature-wise centering and positive scaling precede the first layer.
//! A double input requires double standardization followed by a cast to float32.
//! Gemm uses unit alpha and beta, an untransposed input, a rank-two weight
//! matrix in either orientation, and one bias value per output feature. Each
//! initializer uses finite values in raw little-endian or float_data storage.
//! No operator is executed during inspection.

mod wire;

use crate::onnx_linear::{
    wire::{ATTRIBUTE_INT, TENSOR_DOUBLE, TENSOR_FLOAT},
    Port,
};
use prost::Message;
use std::collections::{HashMap, HashSet};
use thiserror::Error;
use wire::{Graph, Initializer, Model, Node};

/// Precision of the model input before any fitted standardization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum InputDtype {
    Float32,
    Float64,
}

/// Facts derived from an admitted neural regression graph.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct NeuralGraph {
    pub input_name: String,
    pub input_dtype: InputDtype,
    pub output_name: String,
    pub feature_count: usize,
    pub target_count: usize,
    pub batch_symbol: Option<String>,
    /// Both Sub and Div apply finite embedded vectors before the first Gemm.
    pub scaled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum OnnxNeuralError {
    #[error("ONNX model bytes cannot be decoded: {0}")]
    Malformed(String),
    #[error("ONNX neural model contains unsupported fields or a non-canonical encoding")]
    NonCanonical,
    #[error("ONNX model is outside the neural regression profile: {0}")]
    Profile(String),
}

fn profile(reason: impl Into<String>) -> OnnxNeuralError {
    OnnxNeuralError::Profile(reason.into())
}

type Result<T> = std::result::Result<T, OnnxNeuralError>;

/// Inspect a canonical ONNX IR 8 model with one shared dynamic batch symbol.
/// Only the default opset 18 is admitted. External-data references and unknown
/// protobuf fields, including training graphs and local functions, are refused.
pub fn inspect(bytes: &[u8]) -> Result<NeuralGraph> {
    let model = Model::decode(bytes).map_err(|e| OnnxNeuralError::Malformed(e.to_string()))?;
    if model.encode_to_vec() != bytes {
        return Err(OnnxNeuralError::NonCanonical);
    }
    let [opset] = model.opsets.as_slice() else {
        return Err(profile("expected one default opset import"));
    };
    if model.ir_version != Some(8)
        || opset.version != Some(18)
        || !opset.domain.as_deref().unwrap_or_default().is_empty()
    {
        return Err(profile("expected IR 8 and default opset 18"));
    }
    inspect_graph(
        model
            .graph
            .as_ref()
            .ok_or_else(|| profile("missing graph"))?,
    )
}

fn inspect_graph(graph: &Graph) -> Result<NeuralGraph> {
    let scaled = graph.nodes.first().and_then(|n| n.operator.as_deref()) == Some("Sub");
    let double = scaled && graph.nodes.get(2).and_then(|n| n.operator.as_deref()) == Some("Cast");
    let input_type = if double { TENSOR_DOUBLE } else { TENSOR_FLOAT };
    let input = Port::read_typed(&graph.inputs, "input", input_type).map_err(profile)?;
    let output = Port::read(&graph.outputs, "output").map_err(profile)?;
    if input.batch.is_none() || input.batch != output.batch {
        return Err(profile(
            "expected the same named dynamic input and output batch dimension",
        ));
    }
    let mut constants = HashMap::new();
    let mut names = HashSet::from([input.name]);
    for tensor in &graph.initializers {
        let name = tensor.name.as_deref().unwrap_or_default();
        if name.is_empty() || !names.insert(name) {
            return Err(profile("missing or duplicate initializer name"));
        }
        check_tensor(tensor)?;
        constants.insert(name, tensor);
    }
    let offset = if double {
        3
    } else if scaled {
        2
    } else {
        0
    };
    if graph.nodes.len() < offset + 3 || (graph.nodes.len() - offset) % 2 != 1 {
        return Err(profile(
            "expected one or more Gemm/Relu hidden layers and a final Gemm",
        ));
    }
    let mut source = input.name;
    let mut width = input.width;
    let mut used = HashSet::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        let operator = if index < offset {
            ["Sub", "Div", "Cast"][index]
        } else if (index - offset) % 2 == 0 {
            "Gemm"
        } else {
            "Relu"
        };
        if node.operator.as_deref() != Some(operator)
            || !node.domain.as_deref().unwrap_or_default().is_empty()
            || node.inputs.first().map(String::as_str) != Some(source)
        {
            return Err(profile(format!(
                "expected default-domain {operator} connected to the previous value"
            )));
        }
        let [next] = node.outputs.as_slice() else {
            return Err(profile("expected one node output"));
        };
        if next.is_empty() || !names.insert(next.as_str()) {
            return Err(profile("empty or reused node output name"));
        }
        let mut initializer = |name: &String| {
            let (&key, &value) = constants
                .get_key_value(name.as_str())
                .ok_or_else(|| profile(format!("missing embedded initializer {name}")))?;
            used.insert(key);
            Ok::<_, OnnxNeuralError>(value)
        };
        match (operator, &node.inputs[1..]) {
            ("Gemm", [weights, bias]) => {
                let transposed = gemm_attributes(node)?;
                let weight = initializer(weights)?;
                let bias = initializer(bias)?;
                if weight.data_type != Some(TENSOR_FLOAT) || bias.data_type != Some(TENSOR_FLOAT) {
                    return Err(profile("expected float32 Gemm weights and bias"));
                }
                let [rows, cols] = weight.dims.as_slice() else {
                    return Err(profile("Gemm weights must be a matrix"));
                };
                let (features, targets) = if transposed {
                    (*cols, *rows)
                } else {
                    (*rows, *cols)
                };
                if usize::try_from(features) != Ok(width) || bias.dims != [targets] {
                    return Err(profile(
                        "Gemm weight or bias shape does not match the layer",
                    ));
                }
                width =
                    usize::try_from(targets).map_err(|_| profile("unaddressable Gemm output"))?;
            }
            ("Sub" | "Div", [vector]) if node.attributes.is_empty() => {
                let tensor = initializer(vector)?;
                if tensor.data_type != Some(input_type)
                    || tensor.dims != [input.width as i64]
                    || (operator == "Div" && !values(tensor).all(|x| x > 0.0))
                {
                    return Err(profile(
                        "expected a feature vector and strictly positive divisors",
                    ));
                }
            }
            ("Cast", [])
                if matches!(node.attributes.as_slice(), [attr]
                if attr.name.as_deref() == Some("to") && attr.kind == Some(ATTRIBUTE_INT)
                && attr.integer == Some(i64::from(TENSOR_FLOAT)) && attr.scalar.is_none()) => {}
            ("Relu", []) if node.attributes.is_empty() => {}
            _ => {
                return Err(profile(format!(
                    "invalid inputs or attributes on {operator}"
                )))
            }
        }
        source = next;
    }
    if source != output.name || width != output.width || used.len() != constants.len() {
        return Err(profile(
            "output name, width or used initializer set does not match the graph",
        ));
    }
    Ok(NeuralGraph {
        input_name: input.name.into(),
        input_dtype: if double {
            InputDtype::Float64
        } else {
            InputDtype::Float32
        },
        output_name: output.name.into(),
        feature_count: input.width,
        target_count: output.width,
        batch_symbol: input.batch.map(str::to_owned),
        scaled,
    })
}

fn values(tensor: &Initializer) -> impl Iterator<Item = f64> + '_ {
    let double = tensor.data_type == Some(TENSOR_DOUBLE);
    tensor.floats.iter().copied().map(f64::from).chain(
        tensor
            .raw
            .as_deref()
            .unwrap_or_default()
            .chunks_exact(if double { 8 } else { 4 })
            .map(move |b| {
                if double {
                    f64::from_le_bytes(b.try_into().expect("eight-byte chunk"))
                } else {
                    f64::from(f32::from_le_bytes(b.try_into().expect("four-byte chunk")))
                }
            }),
    )
}

fn check_tensor(tensor: &Initializer) -> Result<()> {
    if !tensor.external_data.is_empty() || tensor.location.unwrap_or(0) != 0 {
        return Err(profile("external tensor data is unsupported"));
    }
    let bytes = match tensor.data_type {
        Some(TENSOR_FLOAT) => 4,
        Some(TENSOR_DOUBLE) => 8,
        _ => return Err(profile("expected an embedded float32 or float64 tensor")),
    };
    let length = tensor.dims.iter().try_fold(1usize, |n, &d| {
        usize::try_from(d)
            .ok()
            .filter(|v| *v > 0)
            .and_then(|d| n.checked_mul(d))
    });
    let count = match &tensor.raw {
        Some(raw) if raw.len() % bytes == 0 && tensor.floats.is_empty() => raw.len() / bytes,
        None if bytes == 4 => tensor.floats.len(),
        _ => return Err(profile("invalid or conflicting tensor storage")),
    };
    if length != Some(count) || !values(tensor).all(f64::is_finite) {
        return Err(profile("invalid tensor shape, length or nonfinite value"));
    }
    Ok(())
}

fn gemm_attributes(node: &Node) -> Result<bool> {
    let mut seen = HashSet::new();
    let mut transpose_b = false;
    for attr in &node.attributes {
        let name = attr.name.as_deref().unwrap_or_default();
        if !seen.insert(name) {
            return Err(profile("duplicate Gemm attribute"));
        }
        match (name, attr.kind, attr.scalar, attr.integer) {
            ("alpha" | "beta", Some(1), Some(1.0), None) | ("transA", Some(2), None, Some(0)) => {}
            ("transB", Some(2), None, Some(value @ (0 | 1))) => transpose_b = value == 1,
            _ => return Err(profile("unsupported Gemm attribute or value")),
        }
    }
    Ok(transpose_b)
}

#[cfg(test)]
mod tests;
