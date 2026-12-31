use super::*;
use crate::onnx_linear::wire::DimensionValue;

// Synthetic CPU PyTorch export, seed 173, standardization followed by
// Linear(5,12), ReLU, Linear(12,2). All initializers are learned on generated
// rows. Keeping the original producer bytes also tests canonical wire admission.
const TRAINED: &[u8] = include_bytes!("mlp_opset18.onnx");

fn changed(mutate: impl FnOnce(&mut Graph)) -> Vec<u8> {
    let mut model = Model::decode(TRAINED).unwrap();
    mutate(model.graph.as_mut().unwrap());
    model.encode_to_vec()
}

#[test]
fn admits_trained_model_and_keeps_linear_profile_separate() {
    assert_eq!(
        inspect(TRAINED).unwrap(),
        NeuralGraph {
            input_name: "spectra".into(),
            input_dtype: InputDtype::Float32,
            output_name: "prediction".into(),
            feature_count: 5,
            target_count: 2,
            batch_symbol: Some("batch".into()),
            scaled: true,
        }
    );
    assert!(crate::onnx_linear::inspect(TRAINED).is_err());
}

fn double_scaler(g: &mut Graph) {
    g.inputs[0]
        .value_type
        .as_mut()
        .unwrap()
        .tensor
        .as_mut()
        .unwrap()
        .elem_type = Some(TENSOR_DOUBLE);
    for vector in &mut g.initializers[..2] {
        let raw = values(vector).flat_map(f64::to_le_bytes).collect();
        vector.raw = Some(raw);
        vector.data_type = Some(TENSOR_DOUBLE);
    }
    let cast = Node {
        inputs: g.nodes[1].outputs.clone(),
        outputs: vec!["scaled_f32".into()],
        operator: Some("Cast".into()),
        attributes: vec![wire::Attribute {
            name: Some("to".into()),
            kind: Some(ATTRIBUTE_INT),
            integer: Some(i64::from(TENSOR_FLOAT)),
            ..Default::default()
        }],
        ..Default::default()
    };
    g.nodes[2].inputs[0] = cast.outputs[0].clone();
    g.nodes.insert(2, cast);
}

#[test]
fn double_inputs_require_two_double_vectors_and_an_exact_cast_before_the_network() {
    let info = inspect(&changed(double_scaler)).unwrap();
    assert_eq!(info.input_dtype, InputDtype::Float64);
    assert!(info.scaled);
    let reject = |change: fn(&mut Graph)| {
        refused(|g| {
            double_scaler(g);
            change(g);
        })
    };
    reject(|g| g.nodes[2].attributes[0].integer = Some(i64::from(TENSOR_DOUBLE)));
    reject(|g| g.nodes[2].attributes.clear());
    reject(|g| g.nodes[2].inputs.push("extra".into()));
    reject(|g| {
        g.nodes.remove(2);
        g.nodes[2].inputs[0] = g.nodes[1].outputs[0].clone();
    });
    reject(|g| {
        g.initializers[1].raw.as_mut().unwrap()[..8].copy_from_slice(&0.0_f64.to_le_bytes())
    });
    reject(|g| {
        g.initializers[0].raw.as_mut().unwrap()[..8].copy_from_slice(&f64::NAN.to_le_bytes())
    });
    reject(|g| {
        g.initializers[0].raw = Some(vec![0; 20]);
        g.initializers[0].data_type = Some(TENSOR_FLOAT);
    });
    reject(|g| {
        g.initializers[2].raw = Some(vec![0; 5 * 12 * 8]);
        g.initializers[2].data_type = Some(TENSOR_DOUBLE);
    });
}

#[test]
fn admits_plain_network_and_an_additional_hidden_layer() {
    let bytes = changed(|g| {
        g.nodes.drain(..2);
        g.initializers.drain(..2);
        g.nodes[0].inputs[0] = "spectra".into();
        let mut hidden = g.nodes[0].clone();
        hidden.inputs = vec![
            g.nodes[1].outputs[0].clone(),
            "square".into(),
            g.nodes[0].inputs[2].clone(),
        ];
        hidden.outputs = vec!["affine".into()];
        let mut relu = g.nodes[1].clone();
        relu.inputs = hidden.outputs.clone();
        relu.outputs = vec!["activated".into()];
        g.nodes[2].inputs[0] = "activated".into();
        g.nodes.splice(2..2, [hidden, relu]);
        g.initializers.push(Initializer {
            name: Some("square".into()),
            dims: vec![12, 12],
            data_type: Some(TENSOR_FLOAT),
            floats: vec![0.125; 144],
            ..Default::default()
        });
    });
    assert!(!inspect(&bytes).unwrap().scaled);
}

#[test]
fn admits_default_gemm_weight_orientation() {
    let bytes = changed(|g| {
        g.nodes[2].attributes.clear();
        // This is a different valid model with a [5,12] right operand.
        g.initializers[2].dims.swap(0, 1);
    });
    assert_eq!(inspect(&bytes).unwrap().target_count, 2);
}

fn refused(mutate: impl FnOnce(&mut Graph)) {
    assert!(inspect(&changed(mutate)).is_err());
}

#[test]
fn refuses_nonfinite_or_external_parameters_and_invalid_scale() {
    for value in [f32::NAN, f32::INFINITY, 0.0, -0.5] {
        refused(|g| {
            g.initializers[1].raw.as_mut().unwrap()[..4].copy_from_slice(&value.to_le_bytes())
        });
    }
    for i in [0, 2, 3, 4, 5] {
        refused(|g| {
            g.initializers[i].raw.as_mut().unwrap()[..4].copy_from_slice(&f32::NAN.to_le_bytes())
        });
    }
    let external = changed(|g| {
        g.initializers[2].raw = None;
        g.initializers[2].location = Some(1);
        g.initializers[2]
            .external_data
            .push(wire::ExternalDataEntry {
                key: Some("location".into()),
                value: Some("weights.bin".into()),
            });
    });
    assert!(
        matches!(inspect(&external), Err(OnnxNeuralError::Profile(reason)) if reason.contains("external tensor data"))
    );
    refused(|g| {
        g.initializers[2].raw.as_mut().unwrap().pop();
    });
    refused(|g| g.initializers[2].floats.push(0.0));
    refused(|g| g.initializers[2].dims = vec![i64::MAX, i64::MAX]);
}

#[test]
fn refuses_wrong_shapes_axes_connections_and_operators() {
    refused(|g| g.nodes[3].operator = Some("Softmax".into()));
    refused(|g| g.nodes[2].domain = Some("custom".into()));
    refused(|g| g.nodes[1].inputs.swap(0, 1));
    refused(|g| g.nodes[3].outputs = g.nodes[0].outputs.clone());
    refused(|g| g.nodes[4].inputs[0] = "spectra".into());
    refused(|g| g.initializers[2].dims.swap(0, 1));
    refused(|g| {
        g.initializers.pop();
    });
    refused(|g| g.initializers.push(g.initializers[0].clone()));
    refused(|g| {
        g.initializers[0].name = Some("spectra".into());
    });
    refused(|g| {
        let mut t = g.initializers[0].clone();
        t.name = Some("unused".into());
        g.initializers.push(t);
    });
    refused(|g| {
        let duplicate = g.nodes[2].attributes[1].clone();
        g.nodes[2].attributes.push(duplicate);
    });
    refused(|g| g.nodes[2].attributes[0].scalar = Some(0.5));
    refused(|g| g.nodes[2].attributes[2].name = Some("transA".into()));
    refused(|g| {
        g.nodes.drain(2..4);
    });
    refused(|g| {
        g.outputs[0]
            .value_type
            .as_mut()
            .unwrap()
            .tensor
            .as_mut()
            .unwrap()
            .shape
            .as_mut()
            .unwrap()
            .dimensions[0]
            .value = Some(DimensionValue::Symbol("another".into()))
    });
}

#[test]
fn refuses_malformed_unknown_fields_and_unspecified_opsets() {
    assert!(matches!(
        inspect(&[0x80]),
        Err(OnnxNeuralError::Malformed(_))
    ));
    let mut unknown = TRAINED.to_vec();
    unknown.extend_from_slice(&[0x78, 0x01]);
    assert!(matches!(
        inspect(&unknown),
        Err(OnnxNeuralError::NonCanonical)
    ));
    let mut model = Model::decode(TRAINED).unwrap();
    model.opsets[0].version = Some(17);
    assert!(inspect(&model.encode_to_vec()).is_err());
}
