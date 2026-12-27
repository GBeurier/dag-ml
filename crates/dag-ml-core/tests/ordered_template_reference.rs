//! The generators against the values of `nirs4all` 1.10.0, whose expansion was written in
//! Python: the recipes of its tests, and others for each keyword. `values: null` is a refusal.

use dag_ml_core::generation::template::{
    OrderedTemplate, TemplateSpec, TemplateValue, ORDERED_PYTHON_V1,
};
use serde::Deserialize;
use serde_json::{json, Value};

/// Equal types, and equal numbers up to the last digits of `ln`, `exp` and `cos`.
fn same(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Array(left), Value::Array(right)) => {
            left.len() == right.len() && left.iter().zip(right).all(|(a, b)| same(a, b))
        }
        (Value::Object(left), Value::Object(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .all(|(key, a)| right.get(key).is_some_and(|b| same(a, b)))
        }
        (Value::Number(left), Value::Number(right)) if left.is_f64() && right.is_f64() => {
            let (left, right) = (left.as_f64().unwrap(), right.as_f64().unwrap());
            (left - right).abs() <= 1e-12 * right.abs()
        }
        _ => left == right,
    }
}

#[derive(Deserialize)]
struct Case {
    /// Not a `Value`: the order of the keys gives the order of the variants.
    template: TemplateValue,
    seed: u64,
    #[serde(default)]
    estimate: usize,
    values: Option<Vec<Value>>,
}

/// The candidates that a transfer compares belong to its step, not to the variants of the recipe.
#[test]
fn a_choice_beside_the_candidates_of_a_transfer_leaves_them_whole() {
    let candidates = json!({"_or_": ["snv", "msc"]});
    let step = |top_k: Value| json!([{"auto_transfer_preproc": {"top_k": top_k, "preprocessing_spec": candidates}}, "ridge"]);
    let template = OrderedTemplate::compile(TemplateSpec {
        profile: ORDERED_PYTHON_V1.into(),
        template: serde_json::from_value(step(json!({"_or_": [1, 2]}))).unwrap(),
        constraint_key: None,
        seed: None,
        entropy: 0,
    });
    let page = serde_json::to_value(template.unwrap().page(0, None).unwrap()).unwrap();
    let variants = page["variants"].as_array().unwrap();
    let got = Vec::from_iter(variants.iter().map(|variant| variant["value"].clone()));
    assert_eq!(got, [step(json!(1)), step(json!(2))]);
    let choices = |variant: &Value| variant["choices"].as_array().unwrap().len();
    assert!(
        variants.iter().all(|variant| choices(variant) == 1),
        "{page}"
    );
}

#[test]
fn every_keyword_gives_the_variants_of_the_reference() {
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("fixtures/ordered_template_reference.v1.json")).unwrap();
    assert!(cases.len() > 150);
    for case in cases {
        let text = serde_json::to_string(&case.template).unwrap();
        let page = OrderedTemplate::compile(TemplateSpec {
            profile: ORDERED_PYTHON_V1.into(),
            template: case.template,
            constraint_key: None,
            seed: Some(case.seed),
            entropy: 0,
        })
        .and_then(|template| template.page(0, None));
        let Some(expected) = case.values else {
            assert!(page.is_err(), "{text}");
            continue;
        };
        let page = serde_json::to_value(page.unwrap()).unwrap();
        let variants = page["variants"].as_array().unwrap();
        let got = Value::from_iter(variants.iter().map(|variant| variant["value"].clone()));
        assert!(
            same(&got, &Value::Array(expected.clone())),
            "{text}: {got}, expected {expected:?}"
        );
        let estimate = OrderedTemplate::estimate(&text, ORDERED_PYTHON_V1);
        assert_eq!(estimate.unwrap(), case.estimate, "{text}");
    }
}
