//! Descriptive scores of arrays and validation folds. The caller supplies the scalar procedures.
use super::{
    probability_class, project_classification_diagnostics, reduce_regression_diagnostics,
    validation_diagnostic_plan, ValidationOperand,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

type Report = BTreeMap<String, f64>;
type Procedure<'a> = dyn Fn(&str, &[f64], &[f64]) -> Result<Report, String> + 'a;

fn number(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        json!({"float":x.to_string().to_lowercase()})
    }
}

fn rows(value: &Value) -> Result<Vec<Vec<Value>>, String> {
    let list = value.as_array().ok_or("Expected a vector or matrix")?;
    let rows: Vec<_> = list
        .iter()
        .map(|v| match v {
            Value::Array(row) => row.clone(),
            v => vec![v.clone()],
        })
        .collect();
    if rows.is_empty() || rows[0].is_empty() || rows.iter().any(|r| r.len() != rows[0].len()) {
        return Err("Expected a non-empty rectangular vector or matrix".into());
    }
    Ok(rows)
}

fn real(value: &Value) -> Result<f64, String> {
    value
        .as_f64()
        .ok_or_else(|| "Expected real numeric values".into())
}

// Preserve signed and unsigned integers when both occur in one vocabulary.
#[derive(Clone, Ord, PartialOrd, Eq, PartialEq)]
enum Label {
    Id(i128),
    Text(String),
}
fn label(value: &Value) -> Result<Label, String> {
    match value {
        Value::String(name) => Ok(Label::Text(name.clone())),
        Value::Bool(v) => Ok(Label::Id(i128::from(*v))),
        Value::Number(n) => n
            .as_i128()
            .or_else(|| {
                n.as_f64()
                    .filter(|v| v.fract() == 0. && v.abs() < i128::MAX as f64)
                    .map(|v| v as i128)
            })
            .map(Label::Id)
            .ok_or_else(|| "Class labels must be finite integers or strings".into()),
        _ => Err("Class labels must be finite integers or strings".into()),
    }
}
fn vocabulary(values: &Value) -> Result<Vec<Label>, String> {
    if values.is_null() {
        return Ok(vec![]);
    }
    let names = values
        .as_array()
        .ok_or("Expected a class_labels array")?
        .iter()
        .map(label)
        .collect::<Result<Vec<_>, _>>()?;
    if names.is_empty() || names.iter().collect::<BTreeSet<_>>().len() != names.len() {
        return Err("class_labels must be unique and nonempty".into());
    }
    Ok(names)
}

fn classify(
    truth: &[Value],
    predicted: &[Vec<Value>],
    kind: &str,
    names: &[Label],
    request: &Value,
    run: &Procedure,
) -> Result<Report, String> {
    let decisions_only = request["decisions_only"] == true;
    let observed = truth.iter().map(label).collect::<Result<Vec<_>, _>>()?;
    let mut guesses = Vec::new();
    if kind == "labels" {
        guesses = predicted
            .iter()
            .map(|r| label(&r[0]))
            .collect::<Result<_, _>>()?;
    }
    let labels = observed.iter().chain(&guesses);
    if labels
        .clone()
        .chain(names)
        .any(|l| std::mem::discriminant(l) != std::mem::discriminant(&observed[0]))
    {
        return Err("Observed and predicted class labels have different types".into());
    }
    let codes: BTreeMap<_, _> = if names.is_empty() {
        labels
            .collect::<BTreeSet<_>>()
            .into_iter()
            .zip(0..)
            .collect()
    } else {
        names.iter().zip(0..).collect()
    };
    let encode = |values: &[Label]| {
        values
            .iter()
            .map(|v| {
                codes
                    .get(v)
                    .copied()
                    .map(f64::from)
                    .ok_or_else(|| "Unrecognised class label".to_string())
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let truth = encode(&observed)?;
    let mut scores = Report::new();
    let decisions = match kind {
        "labels" => encode(&guesses)?,
        "probabilities" | "binary_scores" => {
            let width = predicted[0].len();
            if codes.len() != width.max(2) {
                return Err("Score columns must match the complete class_labels vocabulary".into());
            }
            let values = predicted
                .iter()
                .flatten()
                .map(real)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| {
                    if kind == "probabilities" {
                        "Probabilities must be finite and in [0, 1]"
                    } else {
                        "Expected numeric scores without NaN or Inf"
                    }
                })?;
            if !decisions_only {
                scores = run(kind, &truth, &values)?;
            }
            if kind == "binary_scores" {
                if decisions_only {
                    return Err("Raw scores have no class decisions".into());
                }
                return Ok(scores);
            }
            values
                .chunks(width)
                .map(|r| {
                    probability_class(r.iter().copied())
                        .map(|i| i as f64)
                        .map_err(|e| e.to_string())
                })
                .collect::<Result<_, _>>()?
        }
        _ => return Err(format!("Unsupported prediction kind: {kind}")),
    };
    let multiple = request["multiclass"] == true
        || request["task"] == "multiclass_classification"
        || names.len() > 2
        || (kind != "labels" && codes.len() > 2);
    let mut labels = run("labels", &truth, &decisions)?;
    // The procedure leaves binary specificity undefined for a single class.
    // It is all true negatives for column zero, otherwise there are no negatives.
    if names.len() == 2 {
        if let Some(binary) = labels.get_mut("specificity_binary").filter(|v| v.is_nan()) {
            *binary = if truth[0] == 0. { 1. } else { 0. };
        }
    }
    if request["include_scalars"] == true {
        scores.extend(labels.clone());
    }
    let mut report =
        project_classification_diagnostics(labels, multiple).map_err(|e| e.to_string())?;
    report.extend(scores);
    Ok(report)
}

// Keep the order of the target mean in the original array report. Blocks of eight
// accumulate in separate lanes, and larger groups split at a block boundary.
fn target_sum(values: &[f64]) -> f64 {
    if values.len() > 128 {
        let middle = values.len() / 16 * 8;
        return target_sum(&values[..middle]) + target_sum(&values[middle..]);
    }
    let mut lanes = [0.; 8];
    let mut blocks = values.chunks_exact(8);
    for block in &mut blocks {
        for (sum, v) in lanes.iter_mut().zip(block) {
            *sum += v;
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
    blocks.remainder().iter().fold(sum, |sum, v| sum + v)
}

fn report(
    request: &Value,
    truth: &[Vec<Value>],
    predicted: &[Vec<Value>],
    names: &[Label],
    kind: &str,
    run: &Procedure,
) -> Result<Report, String> {
    if truth.len() != predicted.len() {
        return Err("Length mismatch between truth and predictions".into());
    }
    let width = truth[0].len();
    if request["task"] == "regression" {
        if width != predicted[0].len() {
            return Err("Target shape mismatch".into());
        }
        let mut reports = Vec::new();
        for i in 0..width {
            let column = |rows: &[Vec<Value>]| {
                rows.iter()
                    .map(|r| real(&r[i]))
                    .collect::<Result<Vec<_>, _>>()
            };
            reports.push(run("regression", &column(truth)?, &column(predicted)?)?);
        }
        let mut scores =
            reduce_regression_diagnostics(&reports, truth.len(), request["metric"].as_str())
                .map_err(|e| e.to_string())?;
        if request["include_scalars"] == true && width == 1 {
            // The procedure also reports other conventions for spread. Only R²
            // needs the sample-count rule of the reduction.
            let mut scalars = reports.pop().unwrap();
            scalars.remove("r2");
            scores.extend(scalars);
        }
        return Ok(scores);
    }
    if (kind == "labels" && width != predicted[0].len()) || (kind != "labels" && width != 1) {
        return Err("Expected one class label per row".into());
    }
    let mut scores = BTreeMap::<_, Vec<f64>>::new();
    for i in 0..width {
        let observed: Vec<_> = truth.iter().map(|r| r[i].clone()).collect();
        let column;
        let points = if width == 1 {
            predicted
        } else {
            column = predicted
                .iter()
                .map(|r| vec![r[i].clone()])
                .collect::<Vec<_>>();
            &column
        };
        for (key, value) in classify(&observed, points, kind, names, request, run)? {
            scores.entry(key).or_default().push(value);
        }
    }
    Ok(scores
        .into_iter()
        .map(|(key, values)| (key, target_sum(&values) / width as f64))
        .collect())
}

/// Score paired arrays, or pool validation rows by label. The procedure receives the prediction
/// kind, the observed column and the row-major predictions. Undefined scores keep their IEEE names.
/// For a single target, `include_scalars` keeps the procedure's own measures alongside the report.
pub fn array_diagnostics(request: &Value, run: &Procedure) -> Result<Value, String> {
    let task = request["task"].as_str().ok_or("Expected a task")?;
    if !matches!(
        task,
        "regression" | "classification" | "binary_classification" | "multiclass_classification"
    ) {
        return Err(format!("Unsupported task {task}"));
    }
    if request.get("folds").is_none() {
        let scores = report(
            request,
            &rows(&request["truth"])?,
            &rows(&request["predicted"])?,
            &vocabulary(&request["class_labels"])?,
            request["prediction_kind"].as_str().unwrap_or("labels"),
            run,
        )?;
        return Ok(Value::Object(
            scores.into_iter().map(|(k, v)| (k, number(v))).collect(),
        ));
    }
    let folds = request["folds"]
        .as_array()
        .ok_or("Expected an array of folds")?;
    let scores: Vec<_> = folds.iter().map(|f| f["score"].as_f64()).collect();
    let plan = validation_diagnostic_plan(
        task,
        request["metric"].as_str().unwrap_or_default(),
        &scores,
    )
    .map_err(|e| e.to_string())?;
    let answer =
        |score: Option<f64>| json!({"pooled":score.map(number),"mean":plan.mean_fold_score});
    let probabilities = plan.operand == ValidationOperand::Probabilities;
    let key = if probabilities {
        "probabilities"
    } else {
        "predicted"
    };
    let missing = |v: &Value| v.is_null() || v.as_array().is_some_and(Vec::is_empty);
    if folds.is_empty()
        || folds
            .iter()
            .any(|f| missing(&f["truth"]) || missing(&f[key]))
    {
        return Ok(answer(None));
    }
    let declared = folds
        .iter()
        .map(|f| vocabulary(&f["class_labels"]))
        .collect::<Result<Vec<_>, _>>()?;
    let actual = folds
        .iter()
        .map(|f| rows(&f["truth"]))
        .collect::<Result<Vec<_>, _>>()?;
    let labels = if declared.iter().all(|l| !l.is_empty()) {
        let mut union = declared.iter().flatten().cloned().collect::<BTreeSet<_>>();
        for value in actual.iter().flatten().flatten() {
            union.insert(label(value)?);
        }
        super::common_order(declared.iter().map(Vec::as_slice), union.len())
            .map_or_else(|| union.into_iter().collect(), <[_]>::to_vec)
    } else {
        if probabilities && declared.iter().any(|l| !l.is_empty()) {
            return Err("Probability folds must all supply class_labels or none".into());
        }
        Vec::new()
    };
    let mut truth = Vec::new();
    let mut predicted = Vec::new();
    for ((fold, names), actual) in folds.iter().zip(declared).zip(actual) {
        let mut points = rows(&fold[key])?;
        if actual.len() != points.len() {
            return Err("Length mismatch between truth and predictions".into());
        }
        if let Some(ids) = fold["sample_ids"].as_array() {
            if !ids.is_empty()
                && (ids.len() != actual.len()
                    || ids
                        .iter()
                        .map(Value::to_string)
                        .collect::<BTreeSet<_>>()
                        .len()
                        != ids.len())
            {
                return Err(
                    "Validation identities must match the rows and be unique within each fold"
                        .into(),
                );
            }
        }
        if probabilities && points[0].len() == 1 && (names.is_empty() || names.len() == 2) {
            for row in &mut points {
                row.insert(0, json!(1. - real(&row[0])?));
            }
        }
        if probabilities && names != labels {
            let columns: Vec<_> = names
                .iter()
                .map(|l| labels.iter().position(|v| v == l).unwrap())
                .collect();
            for row in &mut points {
                if row.len() != names.len() {
                    return Err(
                        "Probability columns must match the unique class_labels of their fold"
                            .into(),
                    );
                }
                let mut aligned = vec![json!(0.); labels.len()];
                for (&i, value) in columns.iter().zip(row.drain(..)) {
                    aligned[i] = value;
                }
                *row = aligned;
            }
        }
        if (!probabilities && actual[0].len() != points[0].len())
            || truth
                .first()
                .is_some_and(|r: &Vec<Value>| r.len() != actual[0].len())
            || predicted
                .first()
                .is_some_and(|r: &Vec<Value>| r.len() != points[0].len())
        {
            return Err(
                "Validation targets and predictions must have the same shape across folds".into(),
            );
        }
        truth.extend(actual);
        predicted.extend(points);
    }
    if plan.operand == ValidationOperand::TargetCells {
        let flatten = |rows: Vec<Vec<Value>>| {
            rows.into_iter()
                .flatten()
                .map(|v| real(&v))
                .collect::<Result<Vec<_>, _>>()
        };
        return Ok(answer(Some(
            *run("regression", &flatten(truth)?, &flatten(predicted)?)?
                .get("rmse")
                .ok_or("Missing RMSE")?,
        )));
    }
    let kind = if probabilities {
        "probabilities"
    } else {
        "labels"
    };
    let scores = report(request, &truth, &predicted, &labels, kind, run)?;
    Ok(answer(Some(
        *scores.get(plan.metric).ok_or("Metric unavailable")?,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn target_means_keep_pairwise_order() {
        let values = [1., 1e-16, 1e-16, 1e-16, 1e-16, 1e-16, 1e-16, 1e-16];
        assert_eq!(target_sum(&values), 1.0000000000000007);
    }

    #[test]
    fn folds_use_the_complete_class_order() {
        let partial = json!({"truth":[0,1],"predicted":[1,1],"class_labels":[1]});
        let full = json!({"truth":[1],"predicted":[1],"class_labels":[0,1]});
        for folds in [vec![&partial], vec![&partial, &full], vec![&full, &partial]] {
            let request = json!({"task":"classification","metric":"specificity","folds":folds});
            let error = array_diagnostics(&request, &|_, _, decisions| {
                assert_eq!(decisions, vec![1.; folds.len() + 1]);
                Err("checked".into())
            })
            .unwrap_err();
            assert_eq!(error, "checked");
        }
    }

    #[test]
    fn folds_pool_one_and_two_binary_columns() {
        let request = json!({"task":"classification","metric":"roc_auc","folds":[
            {"truth":["a"],"probabilities":[0.3],"class_labels":["a","b"]},
            {"truth":["b"],"probabilities":[[0.1,0.9]],"class_labels":["a","b"]}]});
        let error = array_diagnostics(&request, &|_, _, values| {
            assert_eq!(values, [0.7, 0.3, 0.1, 0.9]);
            Err("checked".into())
        })
        .unwrap_err();
        assert_eq!(error, "checked");
    }

    #[test]
    fn folds_align_binary_columns_and_keep_each_appearance() {
        let folds = json!({"task":"classification","metric":"roc_auc","folds":[
            {"truth":["b","c"],"probabilities":[0.75,0.5],"class_labels":["a","b"],"score":0.5},
            {"truth":["c"],"probabilities":[[0.75,0.25]],"class_labels":["c","a"],"score":1.0}]});
        let error = array_diagnostics(&folds, &|kind, truth, values| {
            assert_eq!(kind, "probabilities");
            assert_eq!(truth, [1., 2., 2.]);
            assert_eq!(values, [0.25, 0.75, 0., 0.5, 0.5, 0., 0.25, 0., 0.75]);
            Err("checked".into())
        })
        .unwrap_err();
        assert_eq!(error, "checked");
    }
    #[test]
    fn folds_pool_target_cells_and_keep_the_mean_separate() {
        let mut request = json!({"task":"regression","metric":"mae","folds":[
            {"truth":[[1,2]],"predicted":[[3,4]],"score":0.5},
            {"truth":[[5,6]],"predicted":[[7,8]],"score":1.0}]});
        let run = |kind: &str, truth: &[f64], values: &[f64]| {
            assert_eq!(kind, "regression");
            assert_eq!(truth, [1., 2., 5., 6.]);
            assert_eq!(values, [3., 4., 7., 8.]);
            Ok(BTreeMap::from([("rmse".into(), 2.)]))
        };
        assert_eq!(
            array_diagnostics(&request, &run).unwrap(),
            json!({"pooled":2.,"mean":0.75})
        );
        request["folds"][1]["predicted"] = Value::Null;
        assert_eq!(
            array_diagnostics(&request, &run).unwrap(),
            json!({"pooled":null,"mean":0.75})
        );
    }
}
