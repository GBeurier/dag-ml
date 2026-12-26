//! The nirs4all `residual` step: a base model, and a learner of what the base
//! misses out of fold. The prediction is `base + lam * gate * learner`.

use super::*;

type Object = serde_json::Map<String, serde_json::Value>;

pub(crate) const RESIDUAL_KEYS: [&str; 7] = [
    "base",
    "learner",
    "lam",
    "gate",
    "rli_threshold",
    "train_params",
    "name",
];

impl CompatDslLowerer {
    /// Lower a residual model to its base in one branch, then the learner that
    /// reads the predictions of the base. The compiler adds their fusion.
    pub(crate) fn lower_residual_step(
        &mut self,
        object: &Object,
        path: &str,
    ) -> Result<Vec<PipelineDslStep>> {
        refuse_unread_keys(object, &["residual", "train_params"], path, "residual")?;
        let path = format!("{path}.residual");
        let invalid = |detail: &str| DagMlError::GraphValidation(format!("{path}: {detail}"));
        let options = object["residual"]
            .as_object()
            .ok_or_else(|| invalid("a residual model is a mapping with `base` and `learner`"))?;
        refuse_unread_keys(options, &RESIDUAL_KEYS, &path, "residual")?;
        let given = |key: &str| options.get(key).filter(|value| !value.is_null());
        let number = |key: &str, default: f64| match given(key).map(serde_json::Value::as_f64) {
            None => Ok(default),
            Some(Some(value)) => Ok(value),
            Some(None) => Err(invalid(&format!("`{key}` must be a number"))),
        };
        let gate = match given("gate") {
            None | Some(serde_json::Value::Bool(true)) => serde_json::json!("auto"),
            Some(gate) if gate == "auto" || gate == false || gate.is_number() => gate.clone(),
            Some(_) => return Err(invalid("`gate` must be \"auto\", false or a number")),
        };
        let mut model = |key: &str| {
            let model = given(key)
                .ok_or_else(|| invalid("a residual model needs both `base` and `learner`"))?;
            if model.get("residual").is_some() {
                return Err(invalid("the base or the learner is a residual model"));
            }
            let path = format!("{path}.{key}");
            let step = match model.as_object().filter(|step| step.contains_key("model")) {
                Some(step) => step.clone(),
                None => Object::from_iter([("model".to_string(), model.clone())]),
            };
            if key == "learner" {
                let read = ["model", "params", "train_params", "name", "metadata"];
                refuse_unread_keys(&step, &read, &path, "the learner of a residual model")?;
            }
            self.compat_operator_step(Some(&step), "model", &step["model"], None, None, &path)
        };
        let base = model("base")?;
        let mut learner = model("learner")?;
        for (key, value) in [
            ("residual_target_execution", "nested_oof_v1".into()),
            ("stacking_refit_oof", "partitioned_inner_v1".into()),
            ("residual_lambda", number("lam", 1.0)?.into()),
            ("residual_gate", gate),
            (
                "residual_rli_threshold",
                number("rli_threshold", 0.0)?.into(),
            ),
        ] {
            learner.metadata.insert(key.to_string(), value);
        }
        // The nearer to the learner, the stronger.
        let mut train_params = Object::new();
        for given in [object.get("train_params"), given("train_params")] {
            match given {
                None | Some(serde_json::Value::Null) => {}
                Some(serde_json::Value::Object(params)) => train_params.extend(params.clone()),
                Some(_) => return Err(invalid("`train_params` takes an object")),
            }
        }
        train_params.extend(std::mem::take(&mut learner.train_params));
        if let Some(name) = given("name") {
            learner
                .metadata
                .insert("dsl_name".to_string(), name.clone());
        }
        let steps = serde_json::json!([
            {"kind": "branch", "mode": "duplication", "branches": [
                {"id": "branch_0", "steps": [PipelineDslStep::Model(base)]},
            ]},
            {
                "kind": "merge_model", "id": learner.id, "operator": learner.operator,
                "params": learner.params, "include_original_data": true,
                "metadata": learner.metadata,
                "train_params": train_params,
            },
        ]);
        deserialize_value(steps, "residual model")
    }
}
