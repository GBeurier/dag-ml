use super::wire::{Tensor, TensorShape, Type};
use super::*;

fn opset(domain: &str, version: i64) -> Opset {
    Opset {
        domain: Some(domain.into()),
        version: Some(version),
    }
}

fn port(name: &str, width: i64) -> ValueInfo {
    let dimensions = vec![
        Dimension { value: None },
        Dimension {
            value: Some(DimensionValue::Size(width)),
        },
    ];
    ValueInfo {
        name: Some(name.into()),
        value_type: Some(Type {
            tensor: Some(Tensor {
                elem_type: Some(TENSOR_FLOAT),
                shape: Some(TensorShape { dimensions }),
            }),
        }),
    }
}

fn dimension(value: &mut ValueInfo, index: usize) -> &mut Option<DimensionValue> {
    let tensor = value.value_type.as_mut().unwrap().tensor.as_mut().unwrap();
    &mut tensor.shape.as_mut().unwrap().dimensions[index].value
}

fn floats(name: &str, count: usize) -> Attribute {
    Attribute {
        name: Some(name.into()),
        integer: None,
        floats: vec![0.5; count],
        kind: Some(ATTRIBUTE_FLOATS),
    }
}

fn integer(name: &str, value: i64) -> Attribute {
    Attribute {
        name: Some(name.into()),
        integer: Some(value),
        floats: Vec::new(),
        kind: Some(ATTRIBUTE_INT),
    }
}

fn node(operator: &str, input: &str, output: &str, attributes: Vec<Attribute>) -> Node {
    Node {
        inputs: vec![input.into()],
        outputs: vec![output.into()],
        name: Some(operator.into()),
        op_type: Some(operator.into()),
        attributes,
        domain: Some(ML_DOMAIN.into()),
    }
}

fn model(features: usize, targets: usize, scaled: bool) -> Model {
    let mut nodes = Vec::new();
    let mut source = "X";
    if scaled {
        let attributes = vec![floats("offset", features), floats("scale", features)];
        nodes.push(node(SCALER, source, "scaled", attributes));
        source = "scaled";
    }
    let mut attributes = vec![
        floats("coefficients", features * targets),
        floats("intercepts", targets),
    ];
    if targets != 1 {
        attributes.push(integer("targets", targets as i64));
    }
    nodes.push(node(LINEAR_REGRESSOR, source, "variable", attributes));
    Model {
        ir_version: Some(IR_VERSION),
        producer_name: Some("test".into()),
        producer_version: Some("1".into()),
        domain: Some("ai.onnx".into()),
        model_version: Some(0),
        doc_string: Some(String::new()),
        graph: Some(Graph {
            nodes,
            name: Some("linear".into()),
            inputs: vec![port("X", features as i64)],
            outputs: vec![port("variable", targets as i64)],
        }),
        opsets: vec![opset(ML_DOMAIN, 1), opset("", 17), opset("", 17)],
    }
}

fn graph(model: &mut Model) -> &mut Graph {
    model.graph.as_mut().unwrap()
}

/// Mutate a valid scaled model with three features and two targets.
fn mutated(mutate: impl FnOnce(&mut Model)) -> std::result::Result<LinearGraph, OnnxLinearError> {
    let mut model = model(3, 2, true);
    mutate(&mut model);
    inspect(&model.encode_to_vec())
}

#[track_caller]
fn refused(expected: &str, mutate: impl FnOnce(&mut Model)) {
    match mutated(mutate) {
        Err(OnnxLinearError::Profile(reason)) if reason.contains(expected) => {}
        other => panic!("expected a refusal containing {expected:?}, got {other:?}"),
    }
}

#[test]
fn describes_unscaled_and_scaled_graphs() {
    for (features, targets, scaled) in [(3, 1, false), (1, 1, true), (5, 2, false), (4, 3, true)] {
        let bytes = model(features, targets, scaled).encode_to_vec();
        let expected = LinearGraph {
            input_name: "X".into(),
            output_name: "variable".into(),
            feature_count: features,
            target_count: targets,
            batch_symbol: None,
            scaled,
        };
        assert_eq!(inspect(&bytes), Ok(expected));
    }
}

#[test]
fn accepts_equivalent_declarations() {
    let named = mutated(|model| {
        *dimension(&mut graph(model).inputs[0], 0) = Some(DimensionValue::Symbol("N".into()));
        *dimension(&mut graph(model).outputs[0], 0) = Some(DimensionValue::Symbol("N".into()));
    });
    assert_eq!(named.unwrap().batch_symbol.as_deref(), Some("N"));

    mutated(|model| graph(model).nodes[1].attributes.reverse()).unwrap();
    mutated(|model| model.opsets.truncate(1)).unwrap();
    mutated(|model| model.opsets[1].domain = None).unwrap();

    let mut single = model(3, 1, false);
    let attributes = &mut graph(&mut single).nodes[0].attributes;
    attributes.push(integer("targets", 1));
    assert_eq!(inspect(&single.encode_to_vec()).unwrap().target_count, 1);
}

#[test]
fn refuses_unsupported_versions() {
    refused("IR version", |model| model.ir_version = Some(9));
    refused("IR version", |model| model.ir_version = None);
    refused("no graph", |model| model.graph = None);
    refused("is required", |model| model.opsets.clear());
    refused("is required", |model| {
        model.opsets[0].version = Some(3);
    });
    refused("no version", |model| model.opsets[1].version = None);
    refused("conflicting", |model| model.opsets[2].version = Some(16));
    refused("conflicting", |model| {
        model.opsets.push(opset(ML_DOMAIN, 2))
    });
    refused("unknown domain", |model| {
        model.opsets.push(opset("com.example", 1));
    });
    for version in [i64::MIN, 0, 19] {
        refused("default operator set", |model| {
            model.opsets[1].version = Some(version);
            model.opsets[2].version = Some(version);
        });
    }
}

#[test]
fn refuses_other_ports() {
    refused("one graph input", |model| graph(model).inputs.clear());
    refused("one graph output", |model| {
        graph(model).outputs.push(port("other", 2));
    });
    refused("input has no name", |model| {
        graph(model).inputs[0].name = Some(String::new());
    });
    refused("not a tensor", |model| {
        graph(model).inputs[0].value_type = Some(Type { tensor: None });
    });
    refused("not float32", |model| {
        let value_type = graph(model).outputs[0].value_type.as_mut().unwrap();
        value_type.tensor.as_mut().unwrap().elem_type = Some(11);
    });
    refused("rank-2", |model| {
        let value_type = graph(model).inputs[0].value_type.as_mut().unwrap();
        value_type.tensor.as_mut().unwrap().shape = None;
    });
    for value in [
        DimensionValue::Size(8),
        DimensionValue::Symbol(String::new()),
    ] {
        refused("batch dimension must", |model| {
            *dimension(&mut graph(model).inputs[0], 0) = Some(value);
        });
    }
    refused("different batch", |model| {
        *dimension(&mut graph(model).inputs[0], 0) = Some(DimensionValue::Symbol("N".into()));
    });
    for value in [
        None,
        Some(DimensionValue::Symbol("F".into())),
        Some(DimensionValue::Size(0)),
        Some(DimensionValue::Size(-1)),
    ] {
        refused("input width", |model| {
            *dimension(&mut graph(model).inputs[0], 1) = value;
        });
    }
}

#[test]
fn refuses_overflowing_dimensions() {
    let result = mutated(|model| {
        let graph = graph(model);
        graph.nodes.remove(0);
        graph.nodes[0].inputs[0] = "X".into();
        *dimension(&mut graph.inputs[0], 1) = Some(DimensionValue::Size(i64::MAX));
        *dimension(&mut graph.outputs[0], 1) = Some(DimensionValue::Size(i64::MAX));
    });
    // The refusing check depends on the pointer width.
    match result {
        Err(OnnxLinearError::Profile(reason)) => assert!(reason.contains("addressable")),
        other => panic!("expected a profile refusal, got {other:?}"),
    }
}

#[test]
fn refuses_other_nodes_and_wiring() {
    refused("one or two nodes, found 0", |model| {
        graph(model).nodes.clear();
    });
    refused("one or two nodes, found 3", |model| {
        let extra = graph(model).nodes[0].clone();
        graph(model).nodes.push(extra);
    });
    refused("Scaler node in this position", |model| {
        graph(model).nodes.reverse();
    });
    refused("LinearRegressor node in this position", |model| {
        graph(model).nodes[1].op_type = Some("LinearClassifier".into());
    });
    refused("LinearRegressor node in this position", |model| {
        graph(model).nodes[1].domain = None;
    });
    refused("same name", |model| {
        graph(model).outputs[0].name = Some("X".into());
    });
    refused("Scaler input is not", |model| {
        graph(model).nodes[0].inputs[0] = "other".into();
    });
    refused("LinearRegressor input is not", |model| {
        graph(model).nodes[1].inputs[0] = "X".into();
    });
    refused("does not produce", |model| {
        graph(model).nodes[1].outputs[0] = "other".into();
    });
    refused("one input and one named output", |model| {
        graph(model).nodes[1].outputs.push("other".into());
    });
    refused("one input and one named output", |model| {
        graph(model).nodes[0].outputs[0].clear();
    });
    for name in ["X", "variable"] {
        refused("reuses a graph", |model| {
            graph(model).nodes[0].outputs[0] = name.into();
        });
    }
}

#[test]
fn refuses_invalid_attributes() {
    refused("Scaler offset must have 3 values, found 1", |model| {
        graph(model).nodes[0].attributes[0].floats.truncate(1);
    });
    refused("coefficients must have 6 values, found 7", |model| {
        graph(model).nodes[1].attributes[0].floats.push(0.0);
    });
    refused("intercepts is missing", |model| {
        graph(model).nodes[1].attributes.remove(1);
    });
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        refused("scale must be finite", |model| {
            graph(model).nodes[0].attributes[1].floats[2] = value;
        });
    }
    refused("repeats attribute offset", |model| {
        graph(model).nodes[0].attributes.push(floats("offset", 3));
    });
    refused("unsupported attribute", |model| {
        let attributes = &mut graph(model).nodes[1].attributes;
        attributes.push(integer("post_transform", 0));
    });
    refused("must be a FLOATS attribute", |model| {
        graph(model).nodes[1].attributes[0].kind = Some(ATTRIBUTE_INT);
    });
    refused("must be a FLOATS attribute", |model| {
        graph(model).nodes[1].attributes[0].integer = Some(1);
    });
    refused("must be an INT attribute", |model| {
        graph(model).nodes[1].attributes[2].kind = None;
    });
    refused("must be an INT attribute", |model| {
        graph(model).nodes[1].attributes[2].floats.push(2.0);
    });
    for count in [-2, 0, 3] {
        refused("but the graph output has 2", |model| {
            graph(model).nodes[1].attributes[2].integer = Some(count);
        });
    }
    refused("declares 1 targets", |model| {
        graph(model).nodes[1].attributes.truncate(2);
    });
}

/// Encode a length-delimited field. Its key is also a varint.
fn field(tag: usize, payload: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    prost::encode_length_delimiter((tag << 3) | 2, &mut bytes).unwrap();
    prost::encode_length_delimiter(payload.len(), &mut bytes).unwrap();
    bytes.extend_from_slice(payload);
    bytes
}

/// Assemble a valid unscaled model by hand, with custom attribute encoding and
/// extra bytes at the end of its graph.
fn assembled(attribute: impl Fn(&Attribute) -> Vec<u8>, graph_suffix: &[u8]) -> Vec<u8> {
    let mut head = model(3, 1, false);
    let opsets = std::mem::take(&mut head.opsets);
    let mut graph = head.graph.take().unwrap();
    let mut node = graph.nodes.remove(0);
    let attributes = std::mem::take(&mut node.attributes);
    let node_domain = node.domain.take();

    let mut node_bytes = node.encode_to_vec();
    for item in &attributes {
        node_bytes.extend(field(5, &attribute(item)));
    }
    let node_tail = Node {
        domain: node_domain,
        ..Default::default()
    };
    node_bytes.extend(node_tail.encode_to_vec());

    let mut graph_bytes = field(1, &node_bytes);
    graph_bytes.extend(graph.encode_to_vec());
    graph_bytes.extend_from_slice(graph_suffix);

    let mut bytes = head.encode_to_vec();
    bytes.extend(field(7, &graph_bytes));
    let tail = Model {
        opsets,
        ..Default::default()
    };
    bytes.extend(tail.encode_to_vec());
    bytes
}

#[track_caller]
fn non_canonical(bytes: &[u8]) {
    let result = inspect(bytes);
    assert!(
        matches!(result, Err(OnnxLinearError::NonCanonical { .. })),
        "expected a canonical encoding refusal, got {result:?}"
    );
}

#[test]
fn refuses_unknown_fields_and_other_encodings() {
    let valid = model(3, 1, false).encode_to_vec();
    assert_eq!(assembled(Attribute::encode_to_vec, &[]), valid);

    // Model metadata, training information and functions.
    for tag in [14, 20, 25] {
        non_canonical(&[valid.clone(), field(tag, &[])].concat());
    }
    // Graph initializers, documentation and intermediate value types.
    for tag in [5, 10, 13] {
        non_canonical(&assembled(Attribute::encode_to_vec, &field(tag, &[])));
    }
    // A string payload in an attribute.
    non_canonical(&assembled(
        |attribute| [attribute.encode_to_vec(), field(4, b"NONE")].concat(),
        &[],
    ));

    // Repeated singular fields: the IR version, graph name and attribute type.
    non_canonical(&[&[0x08, 0x08][..], &valid[..]].concat());
    non_canonical(&assembled(Attribute::encode_to_vec, &field(2, b"linear")));
    non_canonical(&assembled(
        |attribute| [attribute.encode_to_vec(), vec![0xa0, 0x01, 0x06]].concat(),
        &[],
    ));

    // The IR version as an overlong varint.
    assert_eq!(valid[..2], [0x08, 0x08]);
    non_canonical(&[&[0x08, 0x88, 0x00][..], &valid[2..]].concat());

    // Packed floats.
    non_canonical(&assembled(
        |attribute| {
            let mut head = attribute.clone();
            let kind = head.kind.take();
            let values: Vec<u8> = std::mem::take(&mut head.floats)
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            let tail = Attribute {
                kind,
                ..Default::default()
            };
            [
                head.encode_to_vec(),
                field(7, &values),
                tail.encode_to_vec(),
            ]
            .concat()
        },
        &[],
    ));
}

#[test]
fn refuses_damaged_bytes_without_panicking() {
    let valid = model(3, 2, true).encode_to_vec();
    assert!(matches!(
        inspect(&valid[..valid.len() - 1]),
        Err(OnnxLinearError::Malformed(_))
    ));
    for index in 0..valid.len() {
        // Dropping only a repeated default import leaves a valid model.
        let _ = inspect(&valid[..index]);
        let mut damaged = valid.clone();
        damaged[index] ^= 0xff;
        let _ = inspect(&damaged);
    }
    assert!(matches!(inspect(&[]), Err(OnnxLinearError::Profile(_))));
}

#[test]
fn serializes_the_derived_facts() {
    let facts = inspect(&model(3, 1, false).encode_to_vec()).unwrap();
    assert_eq!(
        serde_json::to_value(facts).unwrap(),
        serde_json::json!({
            "input_name": "X",
            "output_name": "variable",
            "feature_count": 3,
            "target_count": 1,
            "batch_symbol": null,
            "scaled": false,
        })
    );
}
