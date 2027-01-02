//! The DSL recipe route, from a recipe to a trained outcome.
//!
//! The controllers below fit real, small models on eight samples. Every
//! expected prediction is recomputed here from the declared folds, without the
//! runtime, so fold membership, fit scope and selection are checked by value.

use dag_ml_core::cv_refit::{RefitCriterion, RefitRanking};
use dag_ml_core::generation::template::{OrderedTemplate, TemplateSpec};
use dag_ml_core::Relations;
use dag_ml_core::*;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

#[path = "dsl_training_request/fold_models.rs"]
mod fold_models;
#[path = "dsl_training_request/fold_words.rs"]
mod fold_words;
#[path = "dsl_training_request/run_units.rs"]
mod run_units;
#[path = "dsl_training_request/trained_recipe.rs"]
mod trained_recipe;
#[path = "dsl_training_request/unit_weights.rs"]
mod unit_weights;

type Rows = BTreeMap<SampleId, Vec<f64>>;
type FitCall = (Phase, VariantId, Option<FoldId>, Vec<SampleId>);
type ResidualFit = (Phase, Option<FoldId>, BTreeMap<SampleId, f64>);

fn sample(index: usize) -> SampleId {
    SampleId::new(format!("s{index}")).unwrap()
}

/// Two features; the target follows the second one with a small residual.
fn features() -> Rows {
    [
        [1.0, 2.0],
        [2.0, -1.0],
        [3.0, 4.0],
        [4.0, 0.5],
        [5.0, 3.0],
        [6.0, -2.0],
        [7.0, 1.0],
        [8.0, 5.0],
    ]
    .into_iter()
    .enumerate()
    .map(|(index, row)| (sample(index), row.to_vec()))
    .collect()
}

fn targets() -> BTreeMap<SampleId, f64> {
    [4.1, -1.8, 8.3, 0.7, 6.2, -4.1, 1.9, 9.8]
        .into_iter()
        .enumerate()
        .map(|(index, value)| (sample(index), value))
        .collect()
}

/// One-feature ridge regression with an intercept.
#[derive(Clone, Copy, Debug)]
struct Line {
    feature: usize,
    slope: f64,
    x_mean: f64,
    y_mean: f64,
}

impl Line {
    fn fit(rows: &Rows, ids: &[SampleId], feature: usize, alpha: f64) -> Self {
        Self::fit_target(rows, ids, &targets(), feature, alpha)
    }

    fn fit_target(
        rows: &Rows,
        ids: &[SampleId],
        y: &BTreeMap<SampleId, f64>,
        feature: usize,
        alpha: f64,
    ) -> Self {
        Self::fit_weighted(rows, ids, y, &BTreeMap::new(), feature, alpha)
    }

    /// A row without a weight counts for 1.
    fn fit_weighted(
        rows: &Rows,
        ids: &[SampleId],
        y: &BTreeMap<SampleId, f64>,
        weights: &BTreeMap<SampleId, f64>,
        feature: usize,
        alpha: f64,
    ) -> Self {
        let sum = |value: &dyn Fn(&SampleId) -> f64| -> f64 {
            let weight = |id| weights.get(id).copied().unwrap_or(1.0);
            ids.iter().map(|id| weight(id) * value(id)).sum()
        };
        let count = sum(&|_| 1.0);
        let x_mean = sum(&|id| rows[id][feature]) / count;
        let y_mean = sum(&|id| y[id]) / count;
        let covariance = sum(&|id| (rows[id][feature] - x_mean) * (y[id] - y_mean));
        let variance = sum(&|id| (rows[id][feature] - x_mean).powi(2));
        Self {
            feature,
            slope: covariance / (variance + alpha),
            x_mean,
            y_mean,
        }
    }

    fn predict(&self, row: &[f64]) -> f64 {
        self.y_mean + self.slope * (row[self.feature] - self.x_mean)
    }
}

/// Divide each feature by its root mean square over the fitted samples. The
/// scale depends on the fitted rows, so a leak changes the ridge predictions.
fn scale(rows: &Rows, ids: &[SampleId]) -> Rows {
    scale_weighted(rows, ids, &BTreeMap::new())
}

fn scale_weighted(rows: &Rows, ids: &[SampleId], weights: &BTreeMap<SampleId, f64>) -> Rows {
    let weight = |id| weights.get(id).copied().unwrap_or(1.0);
    let width = rows.values().next().unwrap().len();
    let scales = (0..width)
        .map(|column| {
            let squares = ids.iter().map(|id| weight(id) * rows[id][column].powi(2));
            (squares.sum::<f64>() / ids.iter().map(weight).sum::<f64>()).sqrt()
        })
        .collect::<Vec<_>>();
    rows.iter()
        .map(|(id, row)| {
            let row = row.iter().zip(&scales).map(|(value, scale)| value / scale);
            (id.clone(), row.collect())
        })
        .collect()
}

#[derive(Default)]
struct Lab {
    tables: Mutex<Vec<Rows>>,
    fits: Mutex<Vec<FitCall>>,
    trial_scales: Mutex<BTreeMap<FoldId, Vec<u64>>>,
    lines: Mutex<BTreeMap<String, Line>>,
    /// The lines that wait for the final fit that starts from them.
    starts: Mutex<BTreeMap<(NodeId, Option<VariantId>), Line>>,
    /// Flagged rows of the table that a tag node published, by handle.
    flagged: Mutex<BTreeMap<u64, BTreeSet<SampleId>>>,
    /// The mark that each node of a row branch takes, read from the graph.
    marks: BTreeMap<NodeId, String>,
    /// The rows of the group that each node of a branch by metadata takes.
    groups: BTreeMap<NodeId, BTreeSet<SampleId>>,
    /// The targets that a residual learner received.
    residuals: Mutex<Vec<ResidualFit>>,
    /// Rows whose features and target have other values than the data.
    changed: Mutex<BTreeSet<SampleId>>,
    /// The class of each row; empty for a regression.
    classes: BTreeMap<SampleId, String>,
    /// The models that return the scores of the classes to a stack.
    probabilities: BTreeSet<NodeId>,
    /// The scores of the classes that each model gave, by node and fold.
    scores: Mutex<BTreeMap<(String, String), Rows>>,
    /// The target of each row whose unit counts once.
    unit_targets: BTreeMap<SampleId, f64>,
}

impl Lab {
    fn publish(&self, rows: Rows, owner: &ControllerId, kind: HandleKind) -> HandleRef {
        let mut tables = self.tables.lock().unwrap();
        tables.push(rows);
        HandleRef {
            handle: tables.len() as u64,
            kind,
            owner_controller: owner.clone(),
        }
    }

    /// A graph head receives a provider view; other nodes a transform output.
    fn input(task: &NodeTask) -> &HandleRef {
        task.input_handles
            .get("x")
            .or_else(|| task.input_handles.get("data:x"))
            // The learner of a residual model.
            .or_else(|| task.input_handles.get("x_original"))
            .or_else(|| task.input_handles.get("data:x_original"))
            .unwrap_or_else(|| panic!("no x input in {:?}", task.input_handles.keys()))
    }

    fn rows(&self, task: &NodeTask) -> Rows {
        let handle = Self::input(task);
        match handle.kind {
            HandleKind::Data => self.tables.lock().unwrap()[handle.handle as usize - 1].clone(),
            _ => {
                let mut rows = features();
                for (index, id) in self.changed.lock().unwrap().iter().enumerate() {
                    rows.insert(id.clone(), vec![70.0 + index as f64, -90.0]);
                }
                rows
            }
        }
    }

    fn targets(&self) -> BTreeMap<SampleId, f64> {
        let names = class_names(&self.classes);
        let code = |class| names.iter().position(|name| name == class).unwrap() as f64;
        let codes = (self.classes.iter()).map(|(id, class)| (id.clone(), code(class)));
        let mut y = targets();
        y.extend(codes);
        y.extend(self.unit_targets.clone());
        for id in self.changed.lock().unwrap().iter() {
            y.insert(id.clone(), 500.0);
        }
        y
    }
}

struct Provider {
    lab: Arc<Lab>,
    relations: Relations,
    identities: Vec<TrainingDataIdentity>,
}

impl Provider {
    fn handle(kind: HandleKind) -> HandleRef {
        HandleRef {
            handle: 1,
            kind,
            owner_controller: ControllerId::new("controller:data").unwrap(),
        }
    }
}

impl RuntimeDataProvider for Provider {
    fn materialize(&self, _request: &DataMaterializationRequest) -> Result<HandleRef> {
        Ok(Self::handle(HandleKind::Data))
    }
    fn make_view(&self, _request: &DataViewRequest) -> Result<HandleRef> {
        Ok(Self::handle(HandleKind::DataView))
    }
    fn training_data_identity(
        &self,
        binding: &DataBinding,
    ) -> Result<Option<TrainingDataIdentity>> {
        let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
        Ok(self
            .identities
            .iter()
            .find(|identity| identity.requirement_key == key)
            .cloned())
    }
    fn coordinator_relations(&self, _binding: &DataBinding) -> Result<Option<Relations>> {
        Ok(Some(self.relations.clone()))
    }
    fn training_targets(
        &self,
        _binding: &DataBinding,
        samples: &[SampleId],
    ) -> Result<Option<TrainingTargets>> {
        let y = self.lab.targets();
        Ok(Some(TrainingTargets {
            sample_ids: samples.to_vec(),
            values: samples.iter().map(|id| y[id]).collect(),
            mask: None,
            names: vec!["protein".into()],
        }))
    }
}

fn class_names(classes: &BTreeMap<SampleId, String>) -> Vec<String> {
    let names = classes.values().cloned().collect::<BTreeSet<_>>();
    names.into_iter().collect()
}

/// One line on `column` for each class, fitted on the rows `fitted` and read on `read`.
fn class_scores(
    classes: &BTreeMap<SampleId, String>,
    fitted: (&Rows, &[SampleId]),
    read: (&Rows, &[SampleId]),
    column: usize,
    alpha: f64,
) -> Rows {
    let lines = class_names(classes).into_iter().map(|name| {
        let y = (classes.iter()).map(|(id, class)| (id.clone(), f64::from(*class == name)));
        Line::fit_target(fitted.0, fitted.1, &y.collect(), column, alpha)
    });
    let lines = lines.collect::<Vec<_>>();
    let scores = |id: &SampleId| lines.iter().map(|line| line.predict(&read.0[id])).collect();
    let rows = read.1.iter();
    rows.map(|id| (id.clone(), scores(id))).collect()
}

/// Positive scores with the sum one, in the same order.
fn softmax(scores: &mut [f64]) {
    scores.iter_mut().for_each(|score| *score = score.exp());
    let sum = scores.iter().sum::<f64>();
    scores.iter_mut().for_each(|score| *score /= sum);
}

fn best_class(scores: &[f64]) -> f64 {
    let scores = scores.iter().enumerate();
    let best = scores.max_by(|left, right| left.1.total_cmp(right.1));
    best.unwrap().0 as f64
}

/// The predictions of the first-level models by row, in the order of the task.
fn stacking_table(task: &NodeTask, delivery: StackingDelivery) -> Rows {
    let mut table = Rows::new();
    for source in &task.stacking_features[&delivery] {
        let input = &task.prediction_inputs[&source.key];
        for (id, row) in input.sample_ids.iter().zip(&input.values) {
            let row = source.column.map_or(row, |column| &row[column..=column]);
            table.entry(id.clone()).or_default().extend(row);
        }
    }
    table
}

/// The columns of `more` after those of `rows`, for the rows of `more`.
fn beside(rows: &Rows, more: Rows) -> Rows {
    let join = |(id, more): (SampleId, Vec<f64>)| {
        let row = [&rows[&id][..], &more].concat();
        (id, row)
    };
    more.into_iter().map(join).collect()
}

struct Operator {
    id: ControllerId,
    lab: Arc<Lab>,
}

impl RuntimeController for Operator {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let node = &task.node_plan;
        let ids = |key: &str| {
            task.data_views
                .get(key)
                .or_else(|| {
                    task.data_views
                        .get(&key.replace("data:x", "data:x_original"))
                })
                .and_then(|view| view.sample_ids.clone())
        };
        let mut params = node.params.clone();
        if let Some(variant) = &task.variant {
            params = variant.effective_params_for_node(&node.node_id, &params)?;
        }
        // A join of rows has no operator.
        let method = params
            .get("method_id")
            .map_or("join", |method| method.as_str().unwrap())
            .to_string();
        let mut result = NodeResult {
            schema_version: None,
            node_id: node.node_id.clone(),
            outputs: BTreeMap::new(),
            predictions: Vec::new(),
            classification_probabilities: Vec::new(),
            observation_predictions: Vec::new(),
            aggregated_predictions: Vec::new(),
            explanations: Vec::new(),
            shape_deltas: Vec::new(),
            artifacts: Vec::new(),
            artifact_handles: BTreeMap::new(),
            fit_influence_diagnostics: Vec::new(),
            regression_targets: Vec::new(),
            procedure_results: Vec::new(),
            operator_elapsed_ns: None,
            rows_without_prediction: Default::default(),
            consumed_data_views: BTreeMap::new(),
            lineage: LineageRecord {
                record_id: LineageId::new(format!(
                    "lineage:{}:{}:{}:{}",
                    node.node_id,
                    task.phase.as_str(),
                    task.variant_id
                        .as_ref()
                        .map(VariantId::as_str)
                        .unwrap_or("base"),
                    task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
                ))?,
                run_id: task.run_id.clone(),
                node_id: node.node_id.clone(),
                phase: task.phase,
                controller_id: self.id.clone(),
                controller_version: node.controller_version.clone(),
                variant_id: task.variant_id.clone(),
                fold_id: task.fold_id.clone(),
                branch_path: task.branch_path.clone(),
                input_lineage: Vec::new(),
                artifact_refs: Vec::new(),
                params_fingerprint: node.params_fingerprint.clone(),
                data_model_shape_fingerprint: None,
                aggregation_policy_fingerprint: None,
                seed: task.seed,
                unsafe_flags: BTreeSet::new(),
                metrics: BTreeMap::new(),
                loss_attestations: Vec::new(),
                early_stopping_records: Vec::new(),
                fit_observation: None,
                target_domain: None,
            },
        };
        if method == "join" {
            let handles = task.input_handles.values();
            let handles = handles.filter(|handle| handle.kind == HandleKind::Data);
            let handles = handles.map(|handle| handle.handle);
            let mut joined = Rows::new();
            let columns = node.kind == NodeKind::FeatureJoin;
            // A branch without a step gives the columns of the dataset.
            for _ in &node.data_bindings {
                for (id, row) in features() {
                    joined.entry(id).or_default().extend(row);
                }
            }
            for handle in handles.collect::<BTreeSet<_>>() {
                for (id, row) in self.lab.tables.lock().unwrap()[handle as usize - 1].clone() {
                    let known = joined.entry(id).or_default();
                    assert!(columns || known.is_empty(), "a row joins once");
                    known.extend(row);
                }
            }
            result.outputs.insert(
                "x_out".into(),
                self.lab.publish(joined, &self.id, HandleKind::Data),
            );
            return Ok(result);
        }
        if method == "tall" {
            // Flag the rows above the mean of the fitted rows in the first feature.
            let fit = ids("data:x").expect("fit view");
            let rows = self.lab.rows(task);
            let mean = fit.iter().map(|id| rows[id][0]).sum::<f64>() / fit.len() as f64;
            let tall = rows.iter().filter(|(_, row)| row[0] > mean);
            let flagged = tall.map(|(id, _)| id.clone()).collect();
            let handle = self.lab.publish(rows, &self.id, HandleKind::Data);
            let mut marks = self.lab.flagged.lock().unwrap();
            marks.insert(handle.handle, flagged);
            result.outputs.insert("x_out".into(), handle);
            if task.phase == Phase::Refit {
                self.store(task, &mut result)?;
            }
            return Ok(result);
        }
        if method == "scale" {
            if task.run_id.as_str().starts_with("run:host_hpo:") {
                self.lab
                    .trial_scales
                    .lock()
                    .unwrap()
                    .entry(task.fold_id.clone().unwrap())
                    .or_default()
                    .push(task.seed.unwrap());
            }
            let mut fit = ids("data:x").expect("fit view");
            let mut rows = self.lab.rows(task);
            // The first node of a chain reads the tag node and takes its rows.
            let flagged = self.lab.flagged.lock().unwrap();
            if let Some(flagged) = flagged.get(&Lab::input(task).handle) {
                let mark = &self.lab.marks[&node.node_id];
                let takes = |id: &SampleId| flagged.contains(id) == (mark == ROW_MARK_FLAGGED);
                rows.retain(|id, _| takes(id));
                fit.retain(takes);
            } else if let Some(group) = self.lab.groups.get(&node.node_id) {
                // A fold without a row of the group learns from all training rows.
                if fit.iter().any(|id| group.contains(id)) {
                    fit.retain(|id| group.contains(id));
                }
                let scaled = scale(&rows, &fit);
                rows = scaled
                    .into_iter()
                    .filter(|(id, _)| group.contains(id))
                    .collect();
                self.record(task, fit);
                result.outputs.insert(
                    "x_out".into(),
                    self.lab.publish(rows, &self.id, HandleKind::Data),
                );
                return Ok(result);
            } else {
                fit.retain(|id| rows.contains_key(id));
            }
            let rows = match params.get("power").and_then(Value::as_u64) {
                Some(0) => rows,
                _ if params.get("power") == Some(&json!("random"))
                    && task.seed.unwrap().is_multiple_of(2) =>
                {
                    rows
                }
                _ => scale_weighted(&rows, &fit, &unit_weights::received(task)),
            };
            self.record(task, fit);
            result.outputs.insert(
                "x_out".into(),
                self.lab.publish(rows, &self.id, HandleKind::Data),
            );
            return Ok(result);
        }
        let weights = unit_weights::received(task);
        let mut fit = Vec::new();
        let mut scores = Rows::new();
        let classes = &self.lab.classes;
        let (predicted_ids, values): (Vec<SampleId>, Vec<Vec<f64>>) = if !classes.is_empty() {
            // One line for each class; the label is the class with the best score.
            let cv = task.phase == Phase::FitCv;
            let (table, read, predicted) = if method == "stack_mean" {
                let read = [StackingDelivery::Oof, StackingDelivery::Outer][usize::from(cv)];
                let (table, read) = (
                    stacking_table(task, StackingDelivery::Oof),
                    stacking_table(task, read),
                );
                fit = table.keys().cloned().collect();
                let predicted = read.keys().cloned().collect();
                (table, read, predicted)
            } else {
                let rows = self.lab.rows(task);
                fit = ids("data:x").expect("fit view");
                let held = ids(if cv { "data:x:validation" } else { "data:x" });
                let mut held = held.expect("prediction view");
                if let Some(group) = self.lab.groups.get(&node.node_id) {
                    fit.retain(|id| group.contains(id));
                    held.retain(|id| group.contains(id));
                }
                (rows.clone(), rows, held)
            };
            let number = |key: &str| params.get(key).and_then(Value::as_f64);
            let column = number("column").or(number("feature")).unwrap_or(1.0) as usize;
            let alpha = number("alpha").unwrap_or(0.0);
            scores = class_scores(
                &self.lab.classes,
                (&table, &fit),
                (&read, &predicted),
                column,
                alpha,
            );
            if params.contains_key("softmax") {
                scores.values_mut().for_each(|row| softmax(row));
            }
            let fold = task.fold_id.as_ref().map_or("refit", FoldId::as_str);
            let key = (node.node_id.to_string(), fold.to_string());
            (self.lab.scores.lock().unwrap()).insert(key, scores.clone());
            let label = |id: &SampleId| vec![best_class(&scores[id])];
            let values = predicted.iter().map(label).collect();
            (predicted, values)
        } else if method == "stack_mean" {
            // The mean of the first-level models, or with `column` a line that is
            // fitted on the out-of-fold predictions of one of them.
            let read = if task.phase == Phase::FitCv {
                StackingDelivery::Outer
            } else {
                StackingDelivery::Oof
            };
            // At its port `x`, the features that it learns from beside the predictions.
            let mut features = ["x", "data:x"].iter();
            let features = features.any(|port| task.input_handles.contains_key(*port));
            let features = features.then(|| self.lab.rows(task));
            let table = |delivery| match (&features, stacking_table(task, delivery)) {
                (Some(rows), table) => beside(rows, table),
                (None, table) => table,
            };
            let read = table(read);
            let line = params.get("column").map(|column| {
                let table = table(StackingDelivery::Oof);
                fit = table.keys().cloned().collect();
                let column = column.as_u64().unwrap() as usize;
                Line::fit_target(&table, &fit, &self.lab.targets(), column, 0.0)
            });
            if let (Some(line), Phase::Refit) = (line, task.phase) {
                let mut lines = self.lab.lines.lock().unwrap();
                lines.insert(node.node_id.to_string(), line);
            }
            let mean = |row: &[f64]| row.iter().sum::<f64>() / row.len() as f64;
            let value = |row: &[f64]| line.map_or_else(|| mean(row), |line| line.predict(row));
            let values = read.values().map(|row| vec![value(row)]).collect();
            (read.into_keys().collect(), values)
        } else {
            let rows = self.lab.rows(task);
            fit = ids("data:x").unwrap_or_else(|| {
                panic!(
                    "model `{}` has no fit view: {:?}",
                    node.node_id,
                    task.data_views.keys()
                )
            });
            // The model of a group fits and predicts the rows of its group only.
            let group = self.lab.groups.get(&node.node_id);
            let own = |id: &SampleId| group.is_none_or(|group| group.contains(id));
            fit.retain(own);
            assert!(!fit.is_empty(), "`{}` has nothing to fit", node.node_id);
            let y = match &task.residual_targets {
                None => self.lab.targets(),
                Some(residual) => {
                    let values = residual.values.iter().map(|row| row[0]);
                    let y = residual.sample_ids.iter().cloned().zip(values);
                    let y = y.collect::<BTreeMap<_, _>>();
                    let mut residuals = self.lab.residuals.lock().unwrap();
                    residuals.push((task.phase, task.fold_id.clone(), y.clone()));
                    y
                }
            };
            let alpha = params
                .get("alpha")
                .map_or(0.0, |value| value.as_f64().unwrap());
            if alpha < 0.0 {
                let error = "ValueError: alpha is negative";
                return Err(DagMlError::operator_failure("the model failed", error));
            }
            if params.contains_key("refit_fails") && task.phase == Phase::Refit {
                let error = "ValueError: too many rows";
                return Err(DagMlError::operator_failure("the refit failed", error));
            }
            let mut line = Line::fit_weighted(
                &rows,
                &fit,
                &y,
                &weights,
                params
                    .get("feature")
                    .map_or(1, |value| value.as_u64().unwrap() as usize),
                alpha,
            );
            if let Some(source) = &task.warm_start_fold {
                let key = (node.node_id.clone(), task.variant_id.clone());
                let mut starts = self.lab.starts.lock().unwrap();
                if task.phase == Phase::FitCv {
                    assert_eq!(task.fold_id.as_ref(), Some(source));
                    starts.insert(key, line);
                } else {
                    // Half of the way from the slope of the fold to its own slope.
                    let start = starts.remove(&key).expect("the fold ran before");
                    line.slope = (start.slope + line.slope) / 2.0;
                }
            }
            if task.phase == Phase::Refit {
                self.lab
                    .lines
                    .lock()
                    .unwrap()
                    .insert(node.node_id.to_string(), line);
            }
            let mut predicted_ids = if task.phase == Phase::FitCv {
                ids("data:x:validation").expect("validation view")
            } else {
                fit.clone()
            };
            predicted_ids.retain(own);
            let values = predicted_ids
                .iter()
                .map(|id| vec![line.predict(&rows[id])])
                .collect();
            (predicted_ids, values)
        };
        self.record(task, fit);
        result.outputs.insert(
            "oof".into(),
            HandleRef {
                handle: 1,
                kind: HandleKind::Prediction,
                owner_controller: self.id.clone(),
            },
        );
        if predicted_ids.is_empty() {
            return Ok(result);
        }
        if self.lab.probabilities.contains(&node.node_id) {
            let handle = result.outputs["oof"].clone();
            result.outputs.insert("proba".into(), handle);
            result.predictions.push(PredictionBlock {
                prediction_id: None,
                producer_node: node.node_id.clone(),
                producer_port: Some("proba".into()),
                partition: if task.phase == Phase::FitCv {
                    PredictionPartition::Validation
                } else {
                    PredictionPartition::Final
                },
                fold_id: task.fold_id.clone(),
                sample_ids: predicted_ids.clone(),
                values: predicted_ids.iter().map(|id| scores[id].clone()).collect(),
                target_names: class_names(&self.lab.classes),
            });
        }
        result.predictions.push(PredictionBlock {
            prediction_id: Some(format!(
                "prediction:{}:{}:{}",
                node.node_id,
                task.phase.as_str(),
                task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
            )),
            producer_node: node.node_id.clone(),
            producer_port: (!scores.is_empty()).then(|| "oof".into()),
            partition: if task.phase == Phase::FitCv {
                PredictionPartition::Validation
            } else {
                PredictionPartition::Final
            },
            fold_id: task.fold_id.clone(),
            sample_ids: predicted_ids.clone(),
            values: values.into(),
            target_names: vec!["protein".into()],
        });
        if task.phase == Phase::FitCv {
            let y = self.lab.targets();
            result.regression_targets.push(RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                unit_ids: predicted_ids
                    .iter()
                    .cloned()
                    .map(PredictionUnitId::Sample)
                    .collect(),
                values: predicted_ids.iter().map(|id| vec![y[id]]).collect(),
                target_names: vec!["protein".into()],
            });
        }
        if task.stores_model() {
            self.store(task, &mut result)?;
        }
        Ok(result)
    }

    /// Leave out blocks of `block` consecutive samples, `count` times at most, or each
    /// group in turn with `block: 0`.
    fn invoke_split(
        &self,
        task: &SplitControllerTask,
        _data_provider: &dyn RuntimeDataProvider,
    ) -> Result<SplitControllerResult> {
        let block = task.params["block"].as_u64().unwrap() as usize;
        let count = task.sample_ids.len();
        if let (0, Some(codes)) = (block, &task.group_codes) {
            let rows =
                |keep: &dyn Fn(i64) -> bool| (0..count).filter(|row| keep(codes[*row])).collect();
            let groups = codes.iter().copied().collect::<BTreeSet<_>>();
            let folds = groups.into_iter().map(|group| SplitFoldIndices {
                train: rows(&|code| code != group),
                validation: rows(&|code| code == group),
                repetition: 0,
            });
            return Ok(SplitControllerResult {
                schema: SPLIT_CONTROLLER_RESULT_SCHEMA.into(),
                folds: folds.collect(),
            });
        }
        let most = task.params.get("count").and_then(Value::as_u64);
        let unused = task.params.get("unused").and_then(Value::as_u64);
        let unused = unused.unwrap_or_default() as usize;
        Ok(SplitControllerResult {
            schema: SPLIT_CONTROLLER_RESULT_SCHEMA.into(),
            folds: (unused..count)
                .step_by(block)
                .take(most.unwrap_or(u64::MAX) as usize)
                .map(|start| {
                    let held = |row: &usize| (start..start + block).contains(row);
                    SplitFoldIndices {
                        train: (unused..count).filter(|row| !held(row)).collect(),
                        validation: (unused..count).filter(held).collect(),
                        repetition: 0,
                    }
                })
                .collect(),
        })
    }
}

impl Operator {
    /// Report the state that the node fitted, of a final model or of a fold.
    fn store(&self, task: &NodeTask, result: &mut NodeResult) -> Result<()> {
        let fold = task.fold_id.iter().map(|fold| format!(":{fold}"));
        let fold = fold.collect::<String>();
        let artifact = ArtifactRef {
            id: ArtifactId::new(format!("artifact:{}{fold}", task.node_plan.node_id))?,
            kind: "line".into(),
            controller_id: self.id.clone(),
            backend: None,
            uri: None,
            content_fingerprint: None,
            size_bytes: Some(8),
            plugin: None,
            plugin_version: None,
            abi_major: None,
            abi_min_minor: None,
            native_predictor_descriptor: None,
            native_estimator_descriptor: None,
        };
        result.artifact_handles.insert(
            artifact.id.clone(),
            HandleRef {
                handle: 1,
                kind: HandleKind::Artifact,
                owner_controller: self.id.clone(),
            },
        );
        result.lineage.artifact_refs.push(artifact.clone());
        result.artifacts.push(artifact);
        Ok(())
    }

    fn record(&self, task: &NodeTask, fit: Vec<SampleId>) {
        self.lab.fits.lock().unwrap().push((
            task.phase,
            task.variant_id.clone().unwrap(),
            task.fold_id.clone(),
            fit,
        ));
    }
}

fn fixture(name: &str) -> String {
    std::fs::read_to_string(format!("../../examples/fixtures/training/{name}")).unwrap()
}

/// A transform, a model and a split controller of the `toy:` namespace.
fn manifests() -> Vec<ControllerManifest> {
    serde_json::from_str(&fixture("dsl_training_controllers.v1.json")).unwrap()
}

/// Eight samples `s0` to `s7` with one regression target.
fn facts() -> TrainingDataFacts {
    TrainingDataFacts::from_json(&fixture("dsl_training_data.v1.json")).unwrap()
}

fn set_relations(facts: &mut TrainingDataFacts, edit: impl Fn(usize, &mut SampleRelation)) {
    for (index, record) in facts.relations.records.iter_mut().enumerate() {
        edit(index, record);
    }
    facts.envelope.relation_fingerprint = Some(facts.relations.fingerprint().unwrap());
    facts.envelope.coordinator_relations = Some(facts.relations.clone());
}

/// The recipe is text: generator semantics depend on its key order.
fn recipe(dsl: &str, generation: &str) -> DslTrainingRecipe {
    DslTrainingRecipe::from_json(&format!(
        r#"{{"schema":"dag-ml.pipeline-dsl.v1","dsl":{dsl},"generation":{{"profile":"ordered-python-v1",{generation}}}}}"#
    ))
    .unwrap()
}

fn compile(dsl: &str) -> Result<TrainingRequest> {
    compile_training_request(&recipe(dsl, r#""seed":null"#), &manifests(), &facts())
}

struct Run {
    request: TrainingRequest,
    outcome: TrainingOutcome,
    lab: Arc<Lab>,
}

fn train(request: TrainingRequest, facts: &TrainingDataFacts) -> Run {
    try_train(request, facts).unwrap()
}

/// The toy controllers and the data of a request.
fn bench(
    request: &TrainingRequest,
    facts: &TrainingDataFacts,
) -> (Arc<Lab>, RuntimeControllerRegistry, Provider) {
    let (mut marks, mut groups) = (BTreeMap::new(), BTreeMap::new());
    for node in &request.graph.nodes {
        let Some(view) = node.metadata.get("dsl_branch_view_plan") else {
            continue;
        };
        let view: BranchViewPlan = serde_json::from_value(view.clone()).unwrap();
        if let Some((column, value)) = view.selector.metadata.iter().next() {
            let rows = facts.relations.records.iter();
            let rows = rows.filter(|row| row.metadata.get(column) == Some(value));
            let rows = rows.map(|row| row.sample_id.clone()).collect();
            groups.insert(node.id.clone(), rows);
        } else {
            marks.insert(node.id.clone(), view.selector.tags.concat());
        }
    }
    let nodes = request.graph.nodes.iter();
    let probabilities = nodes.filter(|node| {
        let ports = node.metadata.get("auxiliary_prediction_ports");
        ports == Some(&json!(["proba"]))
    });
    let lab = Arc::new(Lab {
        classes: facts.sample_classes.clone(),
        probabilities: probabilities.map(|node| node.id.clone()).collect(),
        marks,
        groups,
        unit_targets: unit_weights::targets_of(&request.graph),
        ..Lab::default()
    });
    let mut controllers = RuntimeControllerRegistry::new();
    for manifest in &request.controller_manifests {
        controllers
            .register(Box::new(Operator {
                id: manifest.controller_id.clone(),
                lab: lab.clone(),
            }))
            .unwrap();
    }
    controllers.register_metric(Arc::new(NotTooGood)).unwrap();
    let provider = Provider {
        lab: lab.clone(),
        relations: facts.relations.clone(),
        identities: request.data_identities.clone(),
    };
    (lab, controllers, provider)
}

/// The metric of a user: the RMSE, where a value under 1 is not believed.
struct NotTooGood;

impl HostMetric for NotTooGood {
    fn name(&self) -> &str {
        "not_too_good"
    }

    fn objective(&self) -> MetricObjective {
        MetricObjective::Minimize
    }

    fn score(
        &self,
        measured: &[f64],
        predicted: &[f64],
        _width: usize,
    ) -> std::result::Result<f64, String> {
        let squares = measured.iter().zip(predicted).map(|(y, p)| (y - p).powi(2));
        let rmse = (squares.sum::<f64>() / measured.len() as f64).sqrt();
        match rmse < 1.0 {
            true => Err("the error is too small to be true".into()),
            false => Ok(rmse),
        }
    }
}

fn try_train(request: TrainingRequest, facts: &TrainingDataFacts) -> Result<Run> {
    try_train_with(request, facts, &[], None)
}

fn try_train_with(
    request: TrainingRequest,
    facts: &TrainingDataFacts,
    changed: &[usize],
    optimizer: Option<&ScopeOptimizer<'_>>,
) -> Result<Run> {
    try_train_ranks(request, facts, changed, optimizer, &[]).map(|(run, _)| run)
}

fn try_train_ranks(
    request: TrainingRequest,
    facts: &TrainingDataFacts,
    changed: &[usize],
    optimizer: Option<&ScopeOptimizer<'_>>,
    refit: &[RefitCriterion],
) -> Result<(Run, Vec<RankedTraining>)> {
    let train = |request: TrainingRequest, support: TrainingSupport<'_>| {
        try_train_supported(request, facts, changed, optimizer, refit, support)
    };
    let trained = train(request.clone(), TrainingSupport::default());
    run_units::assert_units_agree(&trained, train, &request);
    trained
}

fn try_train_supported(
    mut request: TrainingRequest,
    facts: &TrainingDataFacts,
    changed: &[usize],
    optimizer: Option<&ScopeOptimizer<'_>>,
    refit: &[RefitCriterion],
    support: TrainingSupport<'_>,
) -> Result<(Run, Vec<RankedTraining>)> {
    // The toy controllers keep their fitted state in memory.
    request.options.artifacts.fitted_artifacts = FittedArtifactMode::AllowHostSidecar;
    request.request_fingerprint = request.compute_fingerprint().unwrap();
    let (lab, controllers, provider) = bench(&request, facts);
    *lab.changed.lock().unwrap() = changed.iter().copied().map(sample).collect();
    let request =
        materialize_training_split(&request, &facts.relations, &provider, &controllers).unwrap();
    let influence = TrainingInfluenceManifest::derive_for_projection(
        &request.project()?,
        &request,
        &facts.relations,
    )
    .unwrap();
    let mut store = InMemoryArtifactStore::new();
    let input = TrainingExecutionInput {
        request: &request,
        outcome_id: "outcome:dsl".into(),
        run_id: RunId::new("run:dsl").unwrap(),
        bundle_id: BundleId::new("bundle:dsl").unwrap(),
        controllers: &controllers,
        data_provider: &provider,
        relations: &facts.relations,
        training_influence: Some(&influence),
        artifact_store: &mut store,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    };
    let outcome = execute_ranked_training(input, optimizer, refit, support);
    if matches!(outcome, Err(DagMlError::TrainingRecipeRefused(_))) {
        let fits = lab.fits.lock().unwrap();
        assert!(fits.is_empty(), "a refusal comes before any fit");
    }
    let (mut outcome, mut others) = outcome?;
    outcome.sign()?;
    for other in &mut others {
        other.outcome.sign()?;
    }
    // The saved outcome validates again, including the ranking and its ties.
    TrainingOutcome::from_json(&serde_json::to_string(&outcome).unwrap()).unwrap();
    let run = Run {
        request,
        outcome,
        lab,
    };
    Ok((run, others))
}

impl Run {
    fn variants(&self) -> Vec<VariantId> {
        self.outcome
            .effective_plan
            .variants
            .iter()
            .map(|variant| variant.variant_id.clone())
            .collect()
    }

    fn selected_ordinal(&self) -> usize {
        self.variants()
            .iter()
            .position(|variant| variant == &self.outcome.selected_variant_id)
            .unwrap()
    }

    fn trained_pipeline(&self) -> usize {
        let graph = &self.outcome.effective_plan.graph_plan.graph;
        DslTrainingRecipe::trained_pipeline(graph).unwrap()
    }

    /// Out-of-fold predictions of one variant, by sample.
    fn oof(&self, ordinal: usize) -> BTreeMap<SampleId, f64> {
        let variant = &self.variants()[ordinal];
        let averages = if variant == &self.outcome.selected_variant_id {
            &self.outcome.oof_averages
        } else {
            &self
                .outcome
                .variant_oof_averages
                .iter()
                .find(|entry| &entry.variant_id == variant)
                .unwrap()
                .oof_averages
        };
        // A model whose group comes late in the folds is after the join.
        let joins = |id: &NodeId| {
            let mut nodes = self.request.graph.nodes.iter();
            let node = nodes.find(|node| &node.id == id).unwrap();
            let mean = node.metadata.get("merge_mode") == Some(&json!("fusion"));
            mean || node.metadata.contains_key(GROUP_MODELS_METADATA_KEY)
        };
        let mut joined = averages.iter();
        let joined = joined.find(|average| joins(&average.predictions.producer_node));
        let terminal = joined.or(averages.last()).unwrap();
        terminal
            .predictions
            .unit_ids
            .iter()
            .zip(&terminal.predictions.values)
            .map(|(unit, row)| match unit {
                PredictionUnitId::Sample(id) => (id.clone(), row[0]),
                other => panic!("unexpected unit {other:?}"),
            })
            .collect()
    }

    fn scores(&self) -> BTreeMap<String, f64> {
        self.outcome
            .execution_bundle
            .selections
            .values()
            .next()
            .unwrap()
            .ranked_candidates
            .iter()
            .map(|candidate| (candidate.candidate_id.clone(), candidate.score))
            .collect()
    }
}

struct Config {
    scaled: bool,
    feature: usize,
    alpha: f64,
}

fn config(scaled: bool, feature: usize, alpha: f64) -> Config {
    Config {
        scaled,
        feature,
        alpha,
    }
}

type Folds = Vec<(Vec<SampleId>, Vec<SampleId>)>;

/// Independent out-of-fold predictions: fit each fold on its training rows only.
fn expected_oof(config: &Config, folds: &Folds) -> BTreeMap<SampleId, f64> {
    let mut oof = BTreeMap::new();
    for (train, validation) in folds {
        let rows = if config.scaled {
            scale(&features(), train)
        } else {
            features()
        };
        let line = Line::fit(&rows, train, config.feature, config.alpha);
        for id in validation {
            assert!(oof.insert(id.clone(), line.predict(&rows[id])).is_none());
        }
    }
    oof
}

fn rmse(oof: &BTreeMap<SampleId, f64>) -> f64 {
    let y = targets();
    (oof.iter()
        .map(|(id, value)| (value - y[id]).powi(2))
        .sum::<f64>()
        / oof.len() as f64)
        .sqrt()
}

fn assert_close(left: f64, right: f64) {
    assert!((left - right).abs() < 1e-12, "{left} != {right}");
}

fn assert_same_oof(left: &BTreeMap<SampleId, f64>, right: &BTreeMap<SampleId, f64>) {
    assert_eq!(
        left.keys().collect::<Vec<_>>(),
        right.keys().collect::<Vec<_>>()
    );
    for (id, value) in left {
        assert_close(*value, right[id]);
    }
}

/// The default split: fold 0 validates samples 0, 2, 4 and 6.
fn alternating() -> Folds {
    let half = |parity| (parity..8).step_by(2).map(sample).collect::<Vec<_>>();
    vec![(half(1), half(0)), (half(0), half(1))]
}

fn materialized_folds(request: &TrainingRequest) -> Folds {
    request
        .campaign
        .split_invocation
        .as_ref()
        .unwrap()
        .fold_set
        .as_ref()
        .unwrap()
        .folds
        .iter()
        .map(|fold| {
            (
                fold.train_sample_ids.clone(),
                fold.validation_sample_ids.clone(),
            )
        })
        .collect()
}

/// Check every fit call and prediction of a run against its configurations.
fn assert_run_is_sound(run: &Run, configs: &[Config], folds: &Folds) {
    let variants = run.variants();
    assert_eq!(variants.len(), configs.len());
    let scores = run.scores();
    let mut best = 0;
    let expected = configs
        .iter()
        .map(|config| expected_oof(config, folds))
        .collect::<Vec<_>>();
    for (ordinal, oof) in expected.iter().enumerate() {
        assert_same_oof(&run.oof(ordinal), oof);
        assert_close(scores[variants[ordinal].as_str()], rmse(oof));
        if rmse(oof) < rmse(&expected[best]) - 1e-12 {
            best = ordinal;
        }
    }
    assert_eq!(run.selected_ordinal(), best);

    // Every node of every survivor fits exactly the training rows of its fold.
    let fits = run.lab.fits.lock().unwrap();
    let sorted = |ids: &[SampleId]| ids.iter().cloned().collect::<BTreeSet<_>>();
    let split = run.request.campaign.split_invocation.as_ref().unwrap();
    let fold_ids = split.fold_set.as_ref().unwrap().folds.iter();
    let trains = fold_ids
        .zip(folds)
        .map(|(fold, (train, _))| (fold.fold_id.clone(), sorted(train)))
        .collect::<BTreeMap<_, _>>();
    for (ordinal, config) in configs.iter().enumerate() {
        let nodes = 1 + usize::from(config.scaled);
        for (fold, train) in &trains {
            let calls = fits
                .iter()
                .filter(|(phase, variant, call_fold, _)| {
                    *phase == Phase::FitCv
                        && variant == &variants[ordinal]
                        && call_fold.as_ref() == Some(fold)
                })
                .collect::<Vec<_>>();
            assert_eq!(calls.len(), nodes, "survivor {ordinal} {fold}");
            assert!(calls.iter().all(|(.., ids)| &sorted(ids) == train));
        }
    }
    // Only the winner is refitted, on every training row.
    let refits = fits
        .iter()
        .filter(|(phase, ..)| *phase == Phase::Refit)
        .collect::<Vec<_>>();
    assert_eq!(refits.len(), 1 + usize::from(configs[best].scaled));
    let everyone = features().into_keys().collect::<BTreeSet<_>>();
    for (_, variant, fold, ids) in refits {
        assert_eq!((variant, fold), (&variants[best], &None));
        assert_eq!(sorted(ids), everyone);
    }
    let lines = run.lab.lines.lock().unwrap();
    assert_eq!(lines.len(), 1);
    let ids = features().into_keys().collect::<Vec<_>>();
    let rows = if configs[best].scaled {
        scale(&features(), &ids)
    } else {
        features()
    };
    let refit = Line::fit(&rows, &ids, configs[best].feature, configs[best].alpha);
    let line = lines.values().next().unwrap();
    for row in rows.values() {
        assert_close(line.predict(row), refit.predict(row));
    }
}

const SWEEP: &str = r#"[
    {"_or_": [null, "toy:scale"]},
    {"_or_": [
        {"model": {"class": "toy:ridge", "params": {"feature": 0, "alpha": 0.5}}},
        {"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 2.0}}},
        {"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 0.1}}}
    ]}
]"#;

fn sweep_configs() -> Vec<Config> {
    let mut configs = Vec::new();
    for scaled in [false, true] {
        for (feature, alpha) in [(0, 0.5), (1, 2.0), (1, 0.1)] {
            configs.push(config(scaled, feature, alpha));
        }
    }
    configs
}

/// The RMSE of the six pipelines are 7.07, 1.25, 0.36, 6.42, 3.67 and 0.54.
#[test]
fn the_metric_of_a_user_chooses_another_pipeline_than_the_rmse() {
    let best = [RefitCriterion::best(1)];
    let (usual, _) = try_train_ranks(compile(SWEEP).unwrap(), &facts(), &[], None, &best).unwrap();
    assert_eq!(usual.selected_ordinal(), 2);
    let record = usual.outcome.selection.as_ref().unwrap();
    assert_eq!(record.score, "cv.rmse");
    assert_eq!((record.common_rows, record.ranked.len()), (8, 6));
    assert!(record.excluded.is_empty() && record.scales.is_none());

    let text = format!(
        r#"{{"schema":"dag-ml.pipeline-dsl.v1","dsl":{SWEEP},
            "selection":{{"metric":"not_too_good","direction":"minimize"}},
            "generation":{{"profile":"ordered-python-v1","seed":null}}}}"#
    );
    let recipe = DslTrainingRecipe::from_json(&text).unwrap();
    let request = compile_training_request(&recipe, &manifests(), &facts()).unwrap();
    let (run, _) = try_train_ranks(request, &facts(), &[], None, &best).unwrap();
    assert_eq!(run.selected_ordinal(), 1);
    let record = run.outcome.selection.as_ref().unwrap();
    assert_eq!(record.score, "cv.not_too_good");
    assert_eq!(record.objective, MetricObjective::Minimize);
    let (variants, usual) = (run.variants(), usual.scores());
    let place = |id: &VariantId| variants.iter().position(|variant| variant == id).unwrap();
    let ranked = record.ranked.iter().map(|one| place(&one.variant_id));
    assert_eq!(ranked.collect::<Vec<_>>(), [1, 4, 3, 0]);
    for one in &record.ranked {
        assert_close(one.value, usual[one.variant_id.as_str()]);
    }
    let excluded = record.excluded.iter().map(|one| {
        assert!(
            one.reason.contains("too small to be true"),
            "{}",
            one.reason
        );
        place(&one.variant_id)
    });
    assert_eq!(excluded.collect::<BTreeSet<_>>(), BTreeSet::from([2, 5]));
    let [refit] = &record.refits[..] else {
        panic!("one refit");
    };
    assert_eq!(refit.variant_id, run.outcome.selected_variant_id);
    assert_eq!(refit.selected_by, "cv.not_too_good");
}

/// The eight targets have the mean 3.1375 and the variance 244.33 / 8 - 3.1375^2 = 20.69734375.
#[test]
fn the_scaled_error_divides_by_the_deviation_of_the_training_targets() {
    let text = format!(
        r#"{{"schema":"dag-ml.pipeline-dsl.v1","dsl":{SWEEP},"selection":{{"metric":"rmse_scaled"}},
            "generation":{{"profile":"ordered-python-v1","seed":null}}}}"#
    );
    let recipe = DslTrainingRecipe::from_json(&text).unwrap();
    let request = compile_training_request(&recipe, &manifests(), &facts()).unwrap();
    let run = try_train(request.clone(), &facts()).unwrap();
    let usual = try_train(compile(SWEEP).unwrap(), &facts()).unwrap();
    let record = run.outcome.selection.as_ref().unwrap();
    let scales = record.scales.as_ref().unwrap();
    assert_eq!((record.score.as_str(), scales.len()), ("cv.rmse_scaled", 1));
    let deviation = 20.69734375_f64.sqrt();
    assert_close(scales[0], deviation);
    assert_eq!(run.selected_ordinal(), 2);
    let errors = usual.scores();
    for one in &record.ranked {
        assert_close(one.value, errors[one.variant_id.as_str()] / deviation);
    }

    // Every target is 500: there is nothing to divide by, and nothing is fitted.
    let every = (0..8).collect::<Vec<_>>();
    let error = try_train_with(request, &facts(), &every, None)
        .err()
        .unwrap();
    let text = error.to_string();
    assert!(text.contains("for the target `protein`"), "{text}");
    assert!(text.contains("selection={\"metric\""), "{text}");
}

#[test]
fn a_fixed_pipeline_trains_on_the_default_folds() {
    let request = compile(
        r#"["toy:scale", {"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 0.5}}}]"#,
    )
    .unwrap();
    assert!(!request
        .graph
        .metadata
        .contains_key("training_operator_source_dsl"));
    let run = train(request, &facts());
    assert_eq!(materialized_folds(&run.request), alternating());
    assert_run_is_sound(&run, &[config(true, 1, 0.5)], &alternating());
}

#[test]
fn a_sweep_selects_on_out_of_fold_scores_and_refits_the_winner_once() {
    let run = train(compile(SWEEP).unwrap(), &facts());
    assert_run_is_sound(&run, &sweep_configs(), &alternating());
    assert_eq!(run.trained_pipeline(), run.selected_ordinal());
}

#[test]
fn declared_folds_index_the_declared_sample_order() {
    let mut facts = facts();
    let order = [3, 1, 0, 2, 7, 5, 6, 4];
    facts.input_sample_ids = Some(order.into_iter().map(sample).collect());
    facts.declared_folds = vec![
        SplitFoldIndices {
            train: vec![0, 1, 2, 3, 4],
            validation: vec![5, 6, 7],
            repetition: 0,
        },
        SplitFoldIndices {
            train: vec![5, 6, 7],
            validation: vec![0, 1, 2, 3, 4],
            repetition: 0,
        },
    ];
    let pick = |range: std::ops::Range<usize>| range.map(|i| sample(order[i])).collect::<Vec<_>>();
    let folds = vec![(pick(0..5), pick(5..8)), (pick(5..8), pick(0..5))];
    let request =
        compile_training_request(&recipe(SWEEP, r#""seed":null"#), &manifests(), &facts).unwrap();
    let run = train(request, &facts);
    assert_run_is_sound(&run, &sweep_configs(), &folds);
}

#[test]
fn the_final_model_does_not_learn_from_rows_in_no_fold() {
    let request = compile(
        r#"[{"split": "toy:blocks", "params": {"block": 2, "unused": 2}}, {"model": "toy:ridge"}]"#,
    );
    let run = train(request.unwrap(), &facts());
    assert_eq!(materialized_folds(&run.request).len(), 3);
    let fits = run.lab.fits.lock().unwrap();
    let last = fits.iter().filter(|(phase, ..)| *phase == Phase::Refit);
    let last = last.map(|(.., rows)| rows.clone()).collect::<Vec<_>>();
    assert_eq!(last, [(2..8).map(sample).collect::<Vec<_>>()]);
    assert_eq!(
        run.outcome.warnings,
        ["2 of 8 training rows are in no fold, so the final model does not learn from them either"]
    );
}

type FoldRows<'a> = (&'a [usize], &'a [usize]);

/// Facts whose data declares these folds of row positions.
fn declaring(folds: &[FoldRows]) -> TrainingDataFacts {
    let mut facts = facts();
    let folds = folds.iter().map(|(train, validation)| SplitFoldIndices {
        train: train.to_vec(),
        validation: validation.to_vec(),
        repetition: 0,
    });
    facts.declared_folds = folds.collect();
    facts
}

fn declared(dsl: &str, facts: &TrainingDataFacts) -> Result<TrainingRequest> {
    compile_training_request(&recipe(dsl, r#""seed":null"#), &manifests(), facts)
}

fn partition_mode(request: &TrainingRequest) -> FoldPartitionMode {
    let split = request.campaign.split_invocation.as_ref().unwrap();
    split.fold_set.as_ref().unwrap().partition_mode
}

#[test]
fn one_declared_fold_ranks_on_its_validation_rows_and_refits_on_every_row() {
    let facts = declaring(&[(&[0, 2, 3, 5, 6], &[1, 4, 7])]);
    for (dsl, configs) in [
        (SWEEP, sweep_configs()),
        (r#"[{"model": "toy:ridge"}]"#, vec![config(false, 1, 0.0)]),
    ] {
        let run = train(declared(dsl, &facts).unwrap(), &facts);
        assert_eq!(partition_mode(&run.request), FoldPartitionMode::Resampled);
        let folds = materialized_folds(&run.request);
        assert_eq!(folds[0].1, [1, 4, 7].map(sample));
        assert_run_is_sound(&run, &configs, &folds);
        assert!(run.outcome.holdout.is_none());
    }
}

#[test]
fn declared_folds_may_validate_a_row_several_times_or_never() {
    // Rows 0 and 4 are validated twice. Row 7 is only trained on.
    let facts = declaring(&[
        (&[2, 3, 5, 6, 7], &[0, 1, 4]),
        (&[0, 1, 3, 4, 7], &[2, 5, 6]),
        (&[1, 2, 5, 6, 7], &[0, 3, 4]),
    ]);
    let run = train(declared(SWEEP, &facts).unwrap(), &facts);
    assert_eq!(partition_mode(&run.request), FoldPartitionMode::Resampled);
    let folds = materialized_folds(&run.request);
    let scores = run.scores();
    for (ordinal, config) in sweep_configs().iter().enumerate() {
        let mut visits = BTreeMap::<SampleId, Vec<f64>>::new();
        let mut squares = Vec::new();
        for fold in &folds {
            for (id, value) in expected_oof(config, &vec![fold.clone()]) {
                squares.push((value - targets()[&id]).powi(2));
                visits.entry(id).or_default().push(value);
            }
        }
        let average = visits
            .into_iter()
            .map(|(id, values)| (id, values.iter().sum::<f64>() / values.len() as f64))
            .collect();
        assert_same_oof(&run.oof(ordinal), &average);
        // Each of the nine predictions counts once in the score.
        let pooled = (squares.iter().sum::<f64>() / 9.0).sqrt();
        assert_eq!(squares.len(), 9);
        assert_close(scores[run.variants()[ordinal].as_str()], pooled);
    }
}

/// Two halves, then two others. The mean of the two predictions of a row is best with the steep
/// line, and the models themselves are best with the almost flat one.
#[test]
fn repeated_folds_choose_the_model_by_the_score_of_each_repetition() {
    let mut facts = declaring(&[
        (&[1, 3, 4, 5], &[0, 2, 6, 7]),
        (&[0, 2, 6, 7], &[1, 3, 4, 5]),
        (&[2, 5, 6, 7], &[0, 1, 3, 4]),
        (&[0, 1, 3, 4], &[2, 5, 6, 7]),
    ]);
    for fold in &mut facts.declared_folds[2..] {
        fold.repetition = 1;
    }
    let ridge = |alpha: f64| json!({"model": {"class": "toy:ridge", "params": {"feature": 0, "alpha": alpha}}});
    let dsl = json!([{"_or_": [ridge(0.0), ridge(300.0)]}]).to_string();
    let by = |metric: RegressionMetricKind| RefitCriterion {
        metric: Some(Criterion::from(metric).selection().unwrap()),
        ..RefitCriterion::best(1)
    };
    for (criterion, metric, cv, average) in [
        (
            RefitCriterion::best(1),
            "rmse",
            [5.826305717603457, 5.7643493562723],
            [5.654970776655588, 5.704591893165239],
        ),
        (
            by(RegressionMetricKind::Mae),
            "mae",
            [5.061550572519084, 4.889856970051515],
            [4.7721755725190835, 4.829050518438612],
        ),
        (
            by(RegressionMetricKind::R2),
            "r2",
            [-0.6749100446448325, -0.6528335218089978],
            [-0.5450627322565824, -0.572296863821792],
        ),
    ] {
        let request = declared(&dsl, &facts).unwrap();
        let (run, _) = try_train_ranks(request, &facts, &[], None, &[criterion]).unwrap();
        assert_eq!(run.selected_ordinal(), 1, "{metric}");
        for (ordinal, variant) in run.variants().iter().enumerate() {
            for (fold, expected) in [("cv", cv), ("avg", average)] {
                let mut reports = run.outcome.score_set.reports.iter();
                let report = reports.find(|report| {
                    report.variant_id.as_ref() == Some(variant)
                        && report.partition == PredictionPartition::Validation
                        && report.fold_id.as_ref().unwrap().as_str() == fold
                });
                assert_close(report.unwrap().metrics[metric], expected[ordinal]);
            }
        }
        // A score `cv` that the folds do not give is refused.
        let mut other = run.outcome.clone();
        let mut reports = other.score_set.reports.iter_mut();
        let report = reports.find(|report| report.fold_id.as_ref().unwrap().as_str() == "cv");
        *report.unwrap().metrics.get_mut("mse").unwrap() += 0.1;
        other.execution_bundle.scores = Some(other.score_set.clone());
        other.outcome_fingerprint = other.compute_fingerprint().unwrap();
        let refused = other.validate().unwrap_err().to_string();
        assert!(refused.contains("scores of its folds"), "{refused}");
    }
}

#[test]
fn the_steps_that_the_host_applied_have_no_node() {
    let (split, cut) = (
        json!({"split": "folds.csv"}),
        json!({"y_processing": ["toy:cut"]}),
    );
    let ridge = json!({"model": "toy:ridge"});
    let written = recipe(
        &json!([split, cut, "toy:scale", ridge]).to_string(),
        r#""seed":null"#,
    );
    let needs = written.host_needs().unwrap();
    assert_eq!(needs.split, Some(split.clone()));
    assert_eq!(needs.target, Some((cut.clone(), json!("toy:cut"))));
    assert!(needs.splits && !needs.searches && !needs.seeded && !needs.stacks);
    let chosen = json!([{"_or_": [split, {"split": "other.csv"}]}, ridge]);
    let chosen = recipe(&chosen.to_string(), r#""seed":null"#);
    let needs = chosen.host_needs().unwrap();
    assert!(needs.splits && needs.split.is_none());
    assert!(
        !recipe(&json!([ridge]).to_string(), r#""seed":null"#)
            .host_needs()
            .unwrap()
            .splits
    );
    let mut facts = declaring(&[
        (&[0, 1, 2, 3], &[4, 5, 6, 7]),
        (&[4, 5, 6, 7], &[0, 1, 2, 3]),
    ]);
    let plain = declared(r#"["toy:scale", {"model": "toy:ridge"}]"#, &facts).unwrap();
    facts.applied_steps = vec![split.clone(), cut.clone()];
    let request = compile_training_request(&written, &manifests(), &facts).unwrap();
    // The run keeps the recipe as the user wrote it.
    assert_eq!(
        request.campaign.metadata[DSL_TRAINING_RECIPE_METADATA_KEY],
        written.signed_value().unwrap()
    );
    let operators = |request: &TrainingRequest| {
        let nodes = request.graph.nodes.iter();
        nodes.map(|node| node.operator.clone()).collect::<Vec<_>>()
    };
    assert_eq!(operators(&request), operators(&plain));
    for (steps, message) in [
        (
            json!([split, ridge]),
            "a step that the recipe does not have",
        ),
        (
            json!([split, ridge, cut, ridge]),
            "one pipeline for each of the two tasks",
        ),
        (
            json!([split, cut, {"y_processing": "toy:scale"}, ridge]),
            "remove that step",
        ),
    ] {
        let error = declared(&steps.to_string(), &facts)
            .unwrap_err()
            .to_string();
        assert!(error.contains(message), "{error}");
    }
}

#[test]
fn a_host_reads_the_exclude_steps_before_the_models() {
    let site = json!({"class": "toy:site", "params": {"drop": ["B"]}});
    let step = json!({"exclude": [site, "toy:tall"], "mode": "all", "keep_in_oof": false});
    let ridge = json!({"model": "toy:ridge"});
    let after = json!({"exclude": "toy:tall"});
    let kept = json!({"exclude": "toy:tall", "keep_in_oof": true});
    let unread = json!({"exclude": "toy:tall", "speed": 3});
    let steps = json!([step, kept, unread, ridge, after, ridge]).to_string();
    let needs = recipe(&steps, r#""seed":null"#).host_needs().unwrap();
    let [found] = needs.excludes.as_slice() else {
        panic!("{:?}", needs.excludes)
    };
    assert_eq!((&found.step, found.mode), (&step, FilterMode::All));
    let params = BTreeMap::from([("drop".to_string(), json!(["B"]))]);
    let expected = [
        ("toy:site".into(), params),
        ("toy:tall".into(), BTreeMap::new()),
    ];
    assert_eq!(found.filters, expected);
    // The step leaves the recipe when the host has applied it.
    let written = recipe(
        &json!([step, "toy:scale", ridge]).to_string(),
        r#""seed":null"#,
    );
    let mut facts = facts();
    let plain = compile_training_request(
        &recipe(r#"["toy:scale", {"model": "toy:ridge"}]"#, r#""seed":null"#),
        &manifests(),
        &facts,
    );
    facts.applied_steps = vec![step];
    let request = compile_training_request(&written, &manifests(), &facts).unwrap();
    assert_eq!(request.graph.nodes.len(), plain.unwrap().graph.nodes.len());
}

#[test]
fn the_charts_of_a_recipe_leave_its_training() {
    let steps = json!([
        {"chart_2d": {"renderer": "toy:draw"}}, {"fold_site": null}, {"split": {"class": "toy:folds"}}, "fold_chart",
        "toy:scale", {"y_chart": {}}, {"model": "toy:ridge"}
    ]);
    let written = recipe(&steps.to_string(), r#""seed":null"#);
    let charts = written.charts().unwrap();
    assert_eq!(charts[0].renderer.as_ref().unwrap().name(), "toy:draw");
    let shown = charts.iter().map(|chart| {
        let column = chart.column.as_deref();
        (chart.keyword.as_str(), chart.chart, column)
    });
    assert_eq!(
        shown.collect::<Vec<_>>(),
        [
            ("chart_2d", "spectra", None),
            ("fold_site", "folds", Some("site")),
            ("fold_chart", "folds", None),
            ("y_chart", "targets", None),
        ]
    );
    let left = json!(written.without_charts().dsl);
    let plain = json!([{"split": {"class": "toy:folds"}}, "toy:scale", {"model": "toy:ridge"}]);
    assert_eq!(left, plain);
    for (steps, message) in [
        (
            json!(["fold", "spectra_chart"]),
            "there is no chart of this name",
        ),
        (json!([{"chart_2d": {"renderer": ""}}]), "renderer"),
        (
            json!([{"chart_2d": {"max_rows": 3}}]),
            "no option `max_rows`",
        ),
        (
            json!([{"y_chart": {"include_excluded": 1}}]),
            "with the value 1",
        ),
        (
            json!([{"fold_chart": {"include_excluded": true}}]),
            "no option",
        ),
        (
            json!([{"exclude": "toy:tall"}, {"exclusion_chart": {"color_by": "site"}}]),
            "`color_by` takes `status`, `y` or `reason`",
        ),
        (
            json!([{"exclude": "toy:tall"}, {"exclusion_chart": {"partition": "test"}}]),
            "`partition` takes `train` or `all`",
        ),
        (
            json!([{"exclude": "toy:tall"}, {"exclusion_chart": {"max_samples": 5}}]),
            "no option `max_samples`",
        ),
        (
            json!([{"augment_chart": {"max_samples": 0}}]),
            "`max_samples` takes a whole number from 1",
        ),
        (
            json!([{"augment_chart": {"alpha_original": 2}}]),
            "`alpha_original` takes a number from 0 to 1",
        ),
        (json!(["exclusion_chart"]), "there is none before it"),
        (
            json!([{"branch": {"a": ["toy:scale", "chart_2d"], "b": ["toy:scale"]}}]),
            "write it after the branch",
        ),
        (
            json!([{"branch": [[{"branch": [["y_chart"]]}], ["toy:scale"]]}]),
            "write it after the branch",
        ),
        (
            json!([{"exclude": "toy:tall"}, "toy:scale", "exclusion_chart"]),
            "before the first step that changes the columns",
        ),
        (
            json!([{"exclude": "toy:tall"}, "toy:scale", {"chart_2d": {"highlight_excluded": true}}]),
            "before the first step that changes the columns",
        ),
    ] {
        let error = recipe(&steps.to_string(), r#""seed":null"#).charts();
        let error = error.unwrap_err();
        assert!(error.is_unsupported(), "{error}");
        assert!(error.to_string().contains(message), "{error}");
    }
    let removed = json!(["toy:scale", {"exclude": "toy:tall"}, null, {"chart_2d": {"highlight_excluded": true}}]);
    let charts = recipe(&removed.to_string(), r#""seed":null"#).charts();
    let [chart] = &charts.unwrap()[..] else {
        panic!("one chart")
    };
    assert!(chart.include_excluded && chart.highlight_excluded);
    // The targets do not change with the columns, so this chart can stand after them.
    let after =
        json!([{"exclude": "toy:tall"}, "toy:scale", {"y_chart": {"highlight_excluded": true}}]);
    let charts = recipe(&after.to_string(), r#""seed":null"#).charts();
    assert!(charts.unwrap()[0].highlight_excluded);
}

#[test]
fn a_chart_keeps_the_options_of_its_step() {
    let steps = json!([
        {"exclude": "toy:tall"},
        {"exclusion_chart": {"color_by": "y", "n_components": 3, "partition": "all", "title": "Out", "show_legend": false}},
        {"augment_details_chart": {"max_samples": 10, "alpha_original": 1, "alpha_augmented": 0.4}},
        "augment_chart"
    ]);
    let charts = recipe(&steps.to_string(), r#""seed":null"#)
        .charts()
        .unwrap();
    let options = charts.iter().map(|chart| json!(chart.options));
    assert_eq!(
        options.collect::<Vec<_>>(),
        [
            steps[1]["exclusion_chart"].clone(),
            json!({"max_samples": 10, "alpha_original": 1.0, "alpha_augmented": 0.4}),
            json!({}),
        ]
    );
}

/// The nodes that each chart shows, for each pipeline, with the short names of a sweep.
fn shown(steps: serde_json::Value) -> Result<Vec<Vec<Vec<String>>>> {
    let mut drawn = recipe(&steps.to_string(), r#""seed":null"#);
    let charts = drawn.charts()?;
    let plain = drawn.clone().without_charts();
    drawn = plain.clone();
    drawn.charts = charts;
    let (manifests, facts) = (manifests(), facts());
    let admit = &mut |_: DslOperatorBinding<'_>| Ok(());
    let (request, places) =
        compile_training_request_with_places(&drawn, &manifests, &facts, admit)?;
    let (same, none) = compile_training_request_with_places(&plain, &manifests, &facts, admit)?;
    assert_eq!((request.clone(), none.charts.len()), (same, 0));
    let known = |id: &NodeId| request.graph.nodes.iter().any(|node| node.id == *id);
    let of_chart = |place: &DslChartPlace| {
        assert!(place
            .shown
            .iter()
            .all(|id| known(id) && place.before.contains(id)));
        let short = |id: &NodeId| {
            id.as_str()
                .replace("transform_compat.", "transform:compat.")
        };
        let shown = place.shown.iter().map(short);
        shown
            .map(|id| {
                id.rsplit_once('_')
                    .filter(|_| id.starts_with("gen:"))
                    .map_or(id.clone(), |(id, _)| id.into())
            })
            .collect()
    };
    Ok(places
        .charts
        .iter()
        .map(|places| places.iter().map(of_chart).collect())
        .collect())
}

#[test]
fn a_chart_stands_after_the_steps_before_it() {
    let (scale, ridge) = (json!("toy:scale"), json!({"model": "toy:ridge"}));
    let nothing = Vec::<String>::new;
    let node = |id: usize| vec![format!("transform:compat.{id}")];
    // Before any step, between two steps, before and after the model.
    let split = json!({"split": "toy:blocks", "params": {"block": 2}});
    let steps = json!([
        "chart_2d", split, "y_chart", scale, "chart_2d", null, scale, "chart_2d", ridge, "chart_2d"
    ]);
    let places = shown(steps).unwrap();
    assert_eq!(places, [[nothing(), nothing(), node(0), node(1), node(1)]]);
    // Each pipeline of a choice has its own place.
    let steps = json!([{"_or_": [null, scale]}, "chart_2d", scale, "chart_2d", ridge]);
    let places = shown(steps).unwrap();
    let sweep = |variant: usize, at: usize| {
        vec![format!("gen:sweep:c{variant}:n{at}.transform:compat.{at}")]
    };
    assert_eq!(
        places,
        [[nothing(), sweep(0, 0)], [sweep(1, 0), sweep(1, 1)]]
    );
    // Two chains that are not joined: the model after them runs in each one.
    let branch = json!({"branch": {"a": [scale], "b": [scale, scale]}});
    let places = shown(json!([scale, branch, "chart_2d", ridge])).unwrap();
    let places = places
        .iter()
        .map(|charts| charts[0].concat())
        .collect::<Vec<_>>();
    assert_eq!(
        places,
        [
            "gen:sweep:c0:n1.transform:compat.1",
            "gen:sweep:c1:n2.transform:compat.3"
        ]
    );
}

#[test]
fn the_host_replaces_the_step_of_a_transfer() {
    let (split, ridge) = (json!({"split": "folds.csv"}), json!({"model": "toy:ridge"}));
    let step = json!({"auto_transfer_preproc": {"top_k": 2}});
    let read = |steps: serde_json::Value| recipe(&steps.to_string(), r#""seed":null"#);
    let written = read(json!([split, "toy:scale", {"y_processing": "toy:cut"}, step, ridge]));
    let found = written.host_needs().unwrap().transfer.unwrap();
    assert_eq!(found.options, json!({"top_k": 2}));
    assert_eq!(found.views, [[json!("toy:scale")]]);
    let views = |action: &str| {
        let more = json!({"feature_augmentation": ["toy:a", ["toy:b", "toy:c"]], "action": action});
        let steps = json!(["toy:scale", more, more, "toy:cut", step, ridge]);
        json!(read(steps).host_needs().unwrap().transfer.unwrap().views)
    };
    let view = |steps: &[&str]| {
        let nested = |name: &&str| match *name {
            "b" => json!(["toy:b", "toy:c"]),
            name => json!(format!("toy:{name}")),
        };
        let steps = steps.iter().map(nested);
        steps.chain([json!("toy:cut")]).collect::<Vec<_>>()
    };
    let (raw, a, b) = (
        view(&["scale"]),
        view(&["scale", "a"]),
        view(&["scale", "b"]),
    );
    let twice = [["a", "a"], ["b", "a"], ["a", "b"], ["b", "b"]];
    let twice = twice.map(|[one, two]| view(&["scale", one, two]));
    let [aa, ba, ab, bb] = &twice;
    assert_eq!(views("extend"), json!([raw, a, b]));
    assert_eq!(views("replace"), json!(twice));
    assert_eq!(views("add"), json!([raw, a, b, a, aa, ba, b, ab, bb]));
    let chosen = [json!({"_or_": [["toy:scale"], []]})];
    let left = json!(written.with_transfer_steps(&chosen).unwrap().dsl);
    let expected = json!([split, "toy:scale", {"y_processing": "toy:cut"}, chosen[0], ridge]);
    assert_eq!(left, expected);
    let none = read(json!([ridge]));
    assert_eq!(none.host_needs().unwrap().transfer, None);
    assert!(none.with_transfer_steps(&chosen).is_err());
    for (steps, message) in [
        (
            json!([{"_or_": [step, "toy:scale"]}, ridge]),
            "of a generator",
        ),
        (
            json!([step, step, ridge]),
            "one step of the pipeline itself",
        ),
        (
            json!([{"exclude": "toy:outliers"}, step, ridge]),
            "after plain steps only",
        ),
        (
            json!([{"feature_augmentation": [{"_or_": ["toy:a", "toy:b"]}]}, step, ridge]),
            "after plain steps only",
        ),
    ] {
        let error = read(steps).host_needs().unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }
}

#[test]
fn a_declared_partition_keeps_its_request() {
    let facts = declaring(&[
        (&[4, 5, 6, 7], &[0, 1, 2, 3]),
        (&[0, 1, 2, 3], &[4, 5, 6, 7]),
    ]);
    let request = declared(SWEEP, &facts).unwrap();
    assert_eq!(partition_mode(&request), FoldPartitionMode::Partition);
    assert_eq!(
        request.request_id,
        "training:dsl:0b57df446e281ed8e7d2679f3a99ab1a.a36950015dabe288889bfade1b8d9378"
    );
    assert_eq!(
        request.request_fingerprint,
        "9c706a781a37e67f27986414a889102707ca6b7830f41e55525513e658a55ccc"
    );
    // The result too, with its folds, scores, predictions and lineage.
    let run = train(request, &facts);
    assert_eq!(
        run.outcome.outcome_fingerprint,
        "35aae628414f7de8556b5a8e9b8b30127131bae57f91c5defb07dd59bf884acc"
    );
}

#[test]
fn the_names_of_the_declared_folds_reach_the_results() {
    let mut facts = declaring(&[(&[0, 2, 3, 5, 6], &[1, 4, 7])]);
    let unnamed = declared(SWEEP, &facts).unwrap();
    assert!(!serde_json::to_string(&facts)
        .unwrap()
        .contains("declared_fold_ids"));
    let name = FoldId::new("holdout").unwrap();
    facts.declared_fold_ids = vec![name.clone()];
    let run = train(declared(SWEEP, &facts).unwrap(), &facts);
    assert_ne!(run.request.request_id, unnamed.request_id);
    let folds = materialized_folds(&unnamed);
    let split = run.request.campaign.split_invocation.as_ref().unwrap();
    assert_eq!(split.fold_set.as_ref().unwrap().folds[0].fold_id, name);
    let reports = &run.outcome.score_set.reports;
    assert!(reports.iter().any(|r| r.fold_id.as_ref() == Some(&name)));
    assert_run_is_sound(&run, &sweep_configs(), &folds);

    facts.declared_fold_ids.push(FoldId::new("other").unwrap());
    let error = declared(SWEEP, &facts).unwrap_err().to_string();
    assert!(error.contains("1 declared folds have 2 names"), "{error}");
}

#[test]
fn a_declared_fold_that_leaks_or_validates_nothing_is_refused() {
    let model = r#"[{"model": "toy:ridge"}]"#;
    let refused = |facts: &TrainingDataFacts, expected: &str| {
        let error = declared(model, facts).unwrap_err().to_string();
        assert!(error.contains(expected), "{error} lacks {expected}");
    };
    refused(&declaring(&[(&[0, 1, 2], &[2, 3])]), "overlap");
    refused(&declaring(&[(&[0, 1, 2, 3], &[])]), "no validation samples");
    refused(
        &declaring(&[(&[], &[0, 1, 2, 3, 4, 5, 6, 7])]),
        "no training samples",
    );
    refused(&declaring(&[(&[0, 1, 2], &[3, 3])]), "duplicate");
    refused(
        &declaring(&[(&[0, 1, 2], &[8])]),
        "outside the 8 training samples",
    );
    // Rows 0 and 1 are one group; the only fold separates them.
    let mut facts = declaring(&[(&[0, 2, 3, 4], &[1, 5, 6, 7])]);
    set_relations(&mut facts, |index, record| {
        record.group_id = Some(GroupId::new(format!("g{}", index / 2)).unwrap());
    });
    refused(&facts, "train/validation");
}

#[test]
fn a_split_controller_materializes_the_folds_of_a_sweep() {
    let steps = SWEEP.trim_start().strip_prefix('[').unwrap();
    let request = compile(&format!(
        r#"[{{"split": "toy:blocks", "params": {{"block": 2}}}}, {steps}"#
    ))
    .unwrap();
    let split = request.campaign.split_invocation.as_ref().unwrap();
    assert_eq!(
        split.controller_id.as_ref().unwrap().as_str(),
        "controller:toy.split"
    );
    assert_eq!(
        split.params,
        BTreeMap::from([
            ("block".to_string(), json!(2)),
            ("method_id".to_string(), json!("blocks"))
        ])
    );
    let folds = (0..4)
        .map(|fold| {
            let held = |index: &usize| index / 2 == fold;
            (
                (0..8).filter(|index| !held(index)).map(sample).collect(),
                (0..8).filter(held).map(sample).collect(),
            )
        })
        .collect::<Folds>();
    let run = train(request, &facts());
    assert_eq!(materialized_folds(&run.request), folds);
    assert_run_is_sound(&run, &sweep_configs(), &folds);
}

#[test]
fn folds_are_dealt_in_relation_order() {
    // The relation order differs from the sorted sample ids.
    let order = [3, 1, 0, 2, 7, 5, 6, 4];
    let mut facts = facts();
    let records = facts.relations.records.clone();
    facts.relations.records = order.map(|row| records[row].clone()).to_vec();
    set_relations(&mut facts, |_, _| {});
    let build = |facts: &TrainingDataFacts| {
        compile_training_request(
            &recipe(
                r#"[{"split": "toy:blocks", "block": 4}, {"model": "toy:ridge"}]"#,
                r#""seed":null"#,
            ),
            &manifests(),
            facts,
        )
    };
    let pick = |rows: [usize; 4]| rows.map(|row| sample(order[row])).to_vec();
    let (first, second) = (pick([0, 1, 2, 3]), pick([4, 5, 6, 7]));
    let folds = vec![(second.clone(), first.clone()), (first, second)];
    let run = train(build(&facts).unwrap(), &facts);
    assert_eq!(materialized_folds(&run.request), folds);
    assert_run_is_sound(&run, &[config(false, 1, 0.0)], &folds);

    // The dataset may hold rows that are not used for training.
    let mut rows = order.map(sample).to_vec();
    rows.insert(3, SampleId::new("held_out").unwrap());
    facts.input_sample_ids = Some(rows.clone());
    let request = build(&facts).unwrap();
    assert_eq!(request.campaign.metadata["input_sample_ids"], json!(rows));

    // The row order of the caller changes no fold that it did not declare.
    let default = |facts: &TrainingDataFacts| {
        let dsl = recipe(r#"[{"model": "toy:ridge"}]"#, r#""seed":null"#);
        let request = compile_training_request(&dsl, &manifests(), facts).unwrap();
        materialized_folds(&request)
    };
    let folds = (materialized_folds(&run.request), default(&facts));
    facts.input_sample_ids = Some((0..8).map(sample).collect());
    let run = train(build(&facts).unwrap(), &facts);
    assert_eq!((materialized_folds(&run.request), default(&facts)), folds);
}

/// The same search written by hand: one linear graph and one generation
/// dimension of parameter overrides.
fn hand_written_request(alphas: &[f64]) -> TrainingRequest {
    let facts = facts();
    let port = |name: &str, kind: &str, representation: Value| {
        json!({"name": name, "kind": kind, "representation": representation,
               "cardinality": "one", "description": ""})
    };
    let x = port("x", "data", json!("tabular_numeric"));
    let binding: DataBinding = serde_json::from_value(json!({
        "node_id": "transform:scale", "input_name": "x", "request_id": "data:hand",
        "schema_fingerprint": "1".repeat(64), "plan_fingerprint": "2".repeat(64),
        "relation_fingerprint": facts.envelope.relation_fingerprint,
        "output_representation": "tabular_numeric", "feature_set_id": "spectra",
        "source_ids": ["nir"], "require_relations": true,
        "view_policy": {"fit_partition": "fold_train", "predict_partition": "fold_validation"}
    }))
    .unwrap();
    let folds = alternating();
    let mut request: TrainingRequest = serde_json::from_value(json!({
        "schema_version": TRAINING_REQUEST_SCHEMA_VERSION,
        "request_id": "training:hand", "plan_id": "plan:hand",
        "graph": {
            "id": "hand",
            "interface": {"inputs": [x], "outputs": [port("prediction", "prediction", Value::Null)]},
            "nodes": [
                {"id": "transform:scale", "kind": "transform", "operator": "toy:scale",
                 "params": {"method_id": "scale"}, "metadata": {}, "seed_label": null,
                 "ports": {"inputs": [x], "outputs": [port("x_out", "data", json!("tabular_numeric"))]}},
                {"id": "model:ridge", "kind": "model", "operator": "toy:ridge",
                 "params": {"method_id": "ridge", "feature": 1}, "metadata": {}, "seed_label": null,
                 "ports": {"inputs": [x], "outputs": [port("oof", "prediction", Value::Null)]}}
            ],
            "edges": [{
                "source": {"node_id": "transform:scale", "port_name": "x_out"},
                "target": {"node_id": "model:ridge", "port_name": "x"},
                "contract": {"kind": "data", "representation": "tabular_numeric", "requires_oof": false,
                             "requires_fold_alignment": true, "propagates_lineage": true}
            }],
            "search_space_fingerprint": null, "metadata": {}
        },
        "campaign": {
            "id": "campaign:hand", "root_seed": 7,
            "split_invocation": {"id": "split:hand", "params": {"kind": "precomputed"}, "fold_set": {
                "id": "split:hand", "sample_ids": (0..8).map(sample).collect::<Vec<_>>(), "folds": [
                    {"fold_id": "fold:a", "train_sample_ids": folds[0].0, "validation_sample_ids": folds[0].1},
                    {"fold_id": "fold:b", "train_sample_ids": folds[1].0, "validation_sample_ids": folds[1].1}
                ]}},
            "generation": {"strategy": "cartesian", "max_variants": alphas.len(), "dimensions": [{
                "name": "alpha", "choices": alphas.iter().enumerate().map(|(index, alpha)| json!({
                    "label": format!("alpha{index}"), "value": alpha, "active_subsequence": null,
                    "param_overrides": [{"node_id": "model:ridge", "params": {"alpha": alpha}}]
                })).collect::<Vec<_>>()
            }]},
            "data_bindings": {"transform:scale": [binding]}
        },
        "controller_manifests": [],
        "data_identities": [TrainingDataIdentity::from_binding_envelope(&binding, &facts.envelope).unwrap()],
        "parameter_patches": [], "patch_policies": [], "influence_requirements": [],
        "options": {
            "refit": true, "refit_strategy": "refit_one", "seed": 7,
            "selection": {"id": "selection:rmse", "metric": {"name": "rmse", "objective": "minimize"},
                          "required_metric_level": "sample", "require_finite": true, "evaluation_scope": "oof"},
            "selection_output_id": "output:prediction",
            "outputs": [{"output_id": "output:prediction", "node_id": "model:ridge", "port_name": "oof",
                         "prediction_level": "sample", "unit_level": "physical_sample",
                         "prediction_kind": "regression_point", "target_names": ["protein"],
                         "target_units": ["percent"], "class_labels": [[]],
                         "output_order": "target_order", "target_space": "raw"}],
            "scheduler": {"kind": "sequential", "backend": null, "workers": 1},
            "resources": {"cpu_threads": 1, "gpu_devices": []},
            "artifacts": {"cv_artifacts": "discard", "prediction_caches": "retain",
                          "fitted_artifacts": "allow_host_sidecar"}
        },
        "request_fingerprint": "0".repeat(64)
    }))
    .unwrap();
    request.controller_manifests = manifests();
    request
        .controller_manifests
        .sort_by(|left, right| left.controller_id.cmp(&right.controller_id));
    request
}

#[test]
fn a_parameter_sweep_equals_the_hand_written_request() {
    // In this order the winner is neither first nor last.
    let alphas = [4.0, 0.02, 60.0];
    let request = compile(
        r#"["toy:scale", {"_or_": [
            {"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 4.0}}},
            {"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 0.02}}},
            {"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 60.0}}}
        ]}]"#,
    )
    .unwrap();
    let dsl = train(request, &facts());
    let hand = train(hand_written_request(&alphas), &facts());
    let configs = alphas.map(|alpha| config(true, 1, alpha));
    assert_run_is_sound(&dsl, &configs, &alternating());
    assert_run_is_sound(&hand, &configs, &alternating());
    assert_eq!(dsl.selected_ordinal(), 1);
    assert_eq!(hand.selected_ordinal(), 1);
    for ordinal in 0..alphas.len() {
        assert_eq!(dsl.oof(ordinal), hand.oof(ordinal));
    }
    assert_eq!(
        dsl.outcome.outputs[0].predictions[0].values,
        hand.outcome.outputs[0].predictions[0].values
    );
}

#[test]
fn equal_survivors_stay_separate_and_the_first_one_wins_a_tie() {
    let model = |alpha: f64| {
        format!(r#"{{"model":{{"class":"toy:ridge","params":{{"feature":1,"alpha":{alpha:?}}}}}}}"#)
    };
    // Variant ids are hashes, so several positions are needed to prove that the
    // ordinal, and not the id order, breaks the tie.
    for worse in 0..4 {
        let mut models = vec![model(50.0); worse];
        models.extend(vec![model(0.1); 4]);
        let request = compile(&format!(r#"[{{"_or_":[{}]}}]"#, models.join(","))).unwrap();
        let run = train(request, &facts());
        assert_eq!(run.variants().len(), worse + 4);
        assert_eq!(
            run.variants().iter().collect::<BTreeSet<_>>().len(),
            worse + 4
        );
        assert_eq!(run.selected_ordinal(), worse);
        let decision = run
            .outcome
            .execution_bundle
            .selections
            .values()
            .next()
            .unwrap();
        // Tied candidates are ranked by ordinal, before the worse survivors.
        let ranked = decision
            .ranked_candidates
            .iter()
            .map(|candidate| {
                run.variants()
                    .iter()
                    .position(|variant| variant.as_str() == candidate.candidate_id)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            ranked,
            (worse..worse + 4).chain(0..worse).collect::<Vec<_>>()
        );
    }
}

#[test]
fn a_requested_rank_refits_that_ordinal() {
    let mut request = compile(SWEEP).unwrap();
    request.options.selection.requested_rank = Some(2);
    let run = train(request, &facts());
    let mut order = (0..6).collect::<Vec<_>>();
    let scores = sweep_configs()
        .iter()
        .map(|config| rmse(&expected_oof(config, &alternating())))
        .collect::<Vec<_>>();
    order.sort_by(|left, right| scores[*left].total_cmp(&scores[*right]));
    assert_eq!(run.selected_ordinal(), order[1]);
}

#[test]
fn one_cross_validation_refits_the_best_pipelines() {
    let facts = facts();
    let (run, others) = try_train_ranks(
        compile(SWEEP).unwrap(),
        &facts,
        &[],
        None,
        &[RefitCriterion::best(3)],
    )
    .unwrap();
    let one = train(compile(SWEEP).unwrap(), &facts);
    // The record of the choice also names the other refits.
    let chosen = |run: &Run| {
        let mut outcome = run.outcome.clone();
        let refits = std::mem::take(&mut outcome.selection.as_mut().unwrap().refits);
        (outcome, refits)
    };
    let ((outcome, refits), (of_one, refit)) = (chosen(&run), chosen(&one));
    assert_eq!(outcome, of_one);
    assert_eq!((refits.len(), &refits[..1]), (3, &refit[..]));
    let cv_fits = |run: &Run| {
        let fits = run.lab.fits.lock().unwrap();
        fits.iter()
            .filter(|(phase, ..)| *phase == Phase::FitCv)
            .count()
    };
    for (rank, member) in (2..).zip(&others) {
        // Each member is what a run of its own gives for its rank.
        let mut request = compile(SWEEP).unwrap();
        request.options.selection.requested_rank = Some(rank);
        let alone = train(request, &facts);
        assert_eq!(member.request, alone.request);
        assert_eq!(
            member.outcome.selected_variant_id,
            alone.outcome.selected_variant_id
        );
        assert_eq!(member.outcome.score_set, alone.outcome.score_set);
        assert_eq!(
            member.outcome.outputs[0].predictions,
            alone.outcome.outputs[0].predictions
        );
        assert_eq!(
            member.outcome.outcome_id,
            format!("outcome:dsl:rank:{rank}")
        );
        TrainingOutcome::from_json(&serde_json::to_string(&member.outcome).unwrap()).unwrap();
    }
    assert_eq!(others.len(), 2);
    assert_eq!(cv_fits(&run), cv_fits(&one));
}

/// The best variant of each model that the recipe writes gets its refit, whatever its rank.
#[test]
fn each_written_model_has_a_refit_of_its_best_variant() {
    let ridge = |feature: usize, alpha: f64| json!({"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": alpha}}});
    let refitted = |dsl: Value, top_k: usize| {
        let request = compile(&dsl.to_string()).unwrap();
        let (run, others) =
            try_train_ranks(request, &facts(), &[], None, &[RefitCriterion::best(top_k)]).unwrap();
        let ordinal = |chosen: &VariantId| {
            let variants = run.variants();
            variants.iter().position(|one| one == chosen).unwrap()
        };
        let chosen = others.iter().map(|member| &member.outcome);
        let chosen = std::iter::once(&run.outcome).chain(chosen);
        let chosen = chosen.map(|one| ordinal(&one.selected_variant_id));
        let chosen = chosen.collect::<BTreeSet<_>>();
        let scores = run.scores();
        let scores = run
            .variants()
            .iter()
            .map(|one| scores[one.as_str()])
            .collect::<Vec<_>>();
        (chosen, scores)
    };
    let best = |scores: &[f64], ordinals: &[usize]| {
        let best = ordinals.iter().copied();
        best.min_by(|left, right| scores[*left].total_cmp(&scores[*right]))
            .unwrap()
    };
    let alphas = |feature: usize| json!({"_or_": [ridge(feature, 0.5), ridge(feature, 30.0), ridge(feature, 90.0)]});
    // Two models with three choices of the first one: variants 0, 2, 3, and 1 for the other model.
    let (chosen, scores) = refitted(json!([alphas(0), ridge(1, 0.5)]), 1);
    let expected = [best(&scores, &[0, 2, 3]), 1];
    assert_eq!(chosen, BTreeSet::from(expected));
    // `top_k` adds the best pipelines of the recipe to them.
    let (chosen, scores) = refitted(json!([alphas(1), ridge(0, 90.0)]), 3);
    let mut order = Vec::from_iter(0..4);
    order.sort_by(|left, right| scores[*left].total_cmp(&scores[*right]));
    let mut expected = BTreeSet::from_iter(order[..3].iter().copied());
    expected.extend([best(&scores, &[0, 2, 3]), 1]);
    assert_eq!(chosen, expected);
    // A choice of one model or two before another model: each of the three has its fit.
    let moved =
        json!([{"_or_": [[ridge(0, 0.5)], [ridge(0, 0.5), ridge(0, 30.0)]]}, ridge(1, 0.5)]);
    assert_eq!(refitted(moved, 1).0, BTreeSet::from([0, 1, 2]));
    // A model in each branch, and one model with choices.
    let branch = json!([{"branch": [["toy:scale", ridge(1, 0.5)], [ridge(0, 0.5)]]}]);
    assert_eq!(refitted(branch, 1).0, BTreeSet::from([0, 1]));
    assert_eq!(refitted(json!([alphas(0)]), 1).0.len(), 1);
}

/// The first criterion gives the winner, and each criterion gets its own refits.
#[test]
fn a_refit_ranks_by_its_own_score() {
    let mean = |ranking, metric, top_k| RefitCriterion {
        top_k,
        ranking,
        metric: Some(Criterion::from(metric).selection().unwrap()),
    };
    let (folds, pooled) = (RefitRanking::FoldMean, RefitRanking::Pooled);
    let mae = RegressionMetricKind::Mae;
    let r2 = RegressionMetricKind::R2;
    let mut winners = BTreeSet::new();
    for criteria in [
        vec![mean(folds, mae, 1)],
        vec![mean(folds, r2, 1)],
        vec![mean(pooled, mae, 2)],
        vec![
            mean(folds, r2, 1),
            RefitCriterion::best(2),
            mean(pooled, mae, 1),
        ],
    ] {
        let request = compile(SWEEP).unwrap();
        let (run, others) = try_train_ranks(request, &facts(), &[], None, &criteria).unwrap();
        let reports = &run.outcome.score_set.reports;
        let mut expected = Vec::new();
        for criterion in &criteria {
            let own = criterion.metric.as_ref().map(|metric| &metric.name[..]);
            let metric = own.unwrap_or("rmse");
            let score = |variant: &VariantId| {
                let own = reports.iter().filter(|report| {
                    let fold = report.fold_id.as_ref().unwrap().as_str();
                    report.variant_id.as_ref() == Some(variant)
                        && report.partition == PredictionPartition::Validation
                        && (fold == "avg") == (criterion.ranking == pooled)
                        && fold != "w_avg"
                });
                let own = own.map(|report| report.metrics[metric]);
                let own = own.collect::<Vec<_>>();
                let score = own.iter().sum::<f64>() / own.len() as f64;
                if metric == "r2" {
                    -score
                } else {
                    score
                }
            };
            let mut order = run.variants();
            order.sort_by(|left, right| score(left).total_cmp(&score(right)));
            for variant in order.into_iter().take(criterion.top_k) {
                if !expected.contains(&variant) {
                    expected.push(variant);
                }
            }
        }
        assert_eq!(run.outcome.selected_variant_id, expected[0]);
        let refitted = others.iter().map(|member| &member.outcome);
        let refitted = std::iter::once(&run.outcome).chain(refitted);
        let refitted = refitted.map(|one| one.selected_variant_id.clone());
        assert_eq!(
            refitted.collect::<BTreeSet<_>>(),
            BTreeSet::from_iter(expected),
            "{criteria:?}"
        );
        winners.insert(run.selected_ordinal());
    }
    assert!(!winners.is_empty());
}

/// The cross-validation of a campaign is not lost with one final model.
#[test]
fn a_failed_refit_keeps_the_cross_validation() {
    let ridge = |alpha: f64, fails: bool| {
        let mut params = json!({"feature": 0, "alpha": alpha});
        if fails {
            params["refit_fails"] = true.into();
        }
        json!({"model": {"class": "toy:ridge", "params": params}})
    };
    let recipe = |fails| json!([{"_or_": [ridge(90.0, fails), ridge(0.5, false)]}]).to_string();
    let top = [RefitCriterion::best(2)];
    let fit = |fails| {
        let request = compile(&recipe(fails)).unwrap();
        try_train_ranks(request, &facts(), &[], None, &top).unwrap()
    };
    let ((run, others), (sound, _)) = (fit(true), fit(false));
    assert_eq!(run.selected_ordinal(), 0);
    assert_eq!(run.outcome.refit.status, TrainingRefitStatus::Skipped);
    assert!(run.outcome.execution_bundle.refit_artifacts.is_empty());
    assert!(run
        .outcome
        .warnings
        .iter()
        .any(|told| { told.contains("has no final model") && told.contains("the refit failed") }));
    let scores = |run: &Run| {
        run.scores()
            .into_values()
            .map(f64::to_bits)
            .collect::<BTreeSet<_>>()
    };
    assert_eq!(scores(&run), scores(&sound));
    // The other pipeline has its final model.
    assert_eq!(
        others[0].outcome.refit.status,
        TrainingRefitStatus::Completed
    );
    // One pipeline alone has nothing else to keep: its error is the answer.
    let request = compile(&json!([ridge(0.5, true)]).to_string()).unwrap();
    let error = try_train(request, &facts()).err().unwrap();
    assert!(
        matches!(error, DagMlError::OperatorFailure { .. }),
        "{error}"
    );
}

#[test]
fn a_refit_of_more_pipelines_than_the_recipe_has_takes_them_all() {
    let (run, others) = try_train_ranks(
        compile(SWEEP).unwrap(),
        &facts(),
        &[],
        None,
        &[RefitCriterion::best(9)],
    )
    .unwrap();
    assert_eq!(others.len(), 5);
    let warnings = &run.outcome.warnings;
    assert!(warnings
        .iter()
        .any(|w| w.contains("the 9 best pipelines, but the cross-validation ranks 6")));
}

/// Parameters of every survivor's model, in variant order.
fn survivor_params(request: &TrainingRequest) -> Vec<(u64, Value)> {
    let mut models = request
        .graph
        .nodes
        .iter()
        .filter(|node| node.kind == NodeKind::Model)
        .map(|node| {
            let ordinal = node.metadata["dsl_generator_choice_metadata"]["survivor"]
                .as_u64()
                .unwrap();
            let mut params = node.params.clone();
            params.remove("method_id");
            (ordinal, json!(params))
        })
        .collect::<Vec<_>>();
    models.sort_by_key(|(ordinal, _)| *ordinal);
    models
}

#[test]
fn a_sibling_sweep_keeps_the_fixed_parameters() {
    let model = |params: &str, sweep: &str| {
        let dsl = format!(r#"[{{"model":{{"class":"toy:ridge"{params}}},{sweep}}}]"#);
        let request = compile(&dsl).unwrap_or_else(|error| panic!("{dsl}: {error}"));
        let choices = request.campaign.metadata[DSL_SURVIVORS_METADATA_KEY]["choices"].clone();
        let params = survivor_params(&request);
        let ordinals = params.iter().map(|(ordinal, _)| *ordinal);
        assert!(ordinals.eq(0..params.len() as u64));
        (
            params.into_iter().map(|(_, params)| params).collect(),
            choices,
        )
    };
    let fixed = r#","params":{"fit":true}"#;
    // The first written key varies slowest, whatever its name.
    let grid = r#""_grid_":{"tol":[1,2],"alpha":[0.1,0.5]}"#;
    let (rows, choices): (Vec<Value>, _) = model(fixed, grid);
    assert_eq!(
        rows,
        [
            json!({"fit": true, "tol": 1, "alpha": 0.1}),
            json!({"fit": true, "tol": 1, "alpha": 0.5}),
            json!({"fit": true, "tol": 2, "alpha": 0.1}),
            json!({"fit": true, "tol": 2, "alpha": 0.5}),
        ]
    );
    // The same sweep without fixed parameters has the same order and choices.
    let (bare, bare_choices): (Vec<Value>, _) = model("", grid);
    assert_eq!(
        bare,
        [
            json!({"tol": 1, "alpha": 0.1}),
            json!({"tol": 1, "alpha": 0.5}),
            json!({"tol": 2, "alpha": 0.1}),
            json!({"tol": 2, "alpha": 0.5}),
        ]
    );
    assert_eq!(choices, bare_choices);
    assert_eq!(choices[1], json!([{"_grid_": {"tol": 1, "alpha": 0.5}}]));

    let zip = r#""_zip_":{"tol":[1,2],"alpha":[0.1,0.5]}"#;
    let (rows, choices): (Vec<Value>, _) = model(fixed, zip);
    assert_eq!(
        rows,
        [
            json!({"fit": true, "tol": 1, "alpha": 0.1}),
            json!({"fit": true, "tol": 2, "alpha": 0.5}),
        ]
    );
    assert_eq!(choices, model("", zip).1);

    // A swept value replaces the fixed one, for a grid as for a range.
    let fixed = r#","params":{"alpha":{"_or_":[7,8]},"fit":true}"#;
    let expected = [
        json!({"fit": true, "alpha": 1}),
        json!({"fit": true, "alpha": 2}),
    ];
    for sweep in [
        r#""_range_":[1,2],"param":"alpha""#,
        r#""_grid_":{"alpha":[1,2]}"#,
        r#""_zip_":{"alpha":[1,2]}"#,
    ] {
        assert_eq!(model(fixed, sweep).0, expected, "{sweep}");
    }

    // `count` limits the sweep, and stays a possible parameter name.
    let (rows, _): (Vec<Value>, _) = model(
        r#","params":{"count":3}"#,
        r#""_grid_":{"alpha":[1,2,3]},"count":2,"_seed_":4"#,
    );
    let (bare, _): (Vec<Value>, _) =
        model("", r#""_grid_":{"alpha":[1,2,3]},"count":2,"_seed_":4"#);
    assert_eq!(bare.len(), 2);
    for (row, bare) in rows.iter().zip(&bare) {
        assert_eq!(row, &json!({"count": 3, "alpha": bare["alpha"]}));
    }
    assert_eq!(rows.len(), 2);
}

#[test]
fn a_sibling_sweep_of_a_preprocessing_step_keeps_the_fixed_parameters() {
    for (sweep, expected) in [
        (
            r#""_grid_":{"width":[5,7],"order":[1,2]}"#,
            vec![(5, 1), (5, 2), (7, 1), (7, 2)],
        ),
        (
            r#""_zip_":{"width":[5,7],"order":[1,2]}"#,
            vec![(5, 1), (7, 2)],
        ),
    ] {
        let request = compile(&format!(
            r#"[{{"class":"toy:scale","params":{{"mode":"edge"}},{sweep}}},{{"model":"toy:ridge"}}]"#
        ))
        .unwrap();
        let mut rows = request
            .graph
            .nodes
            .iter()
            .filter(|node| node.kind == NodeKind::Transform)
            .map(|node| {
                let ordinal = node.metadata["dsl_generator_choice_metadata"]["survivor"].as_u64();
                assert_eq!(node.params["mode"], json!("edge"));
                (
                    ordinal,
                    node.params["width"].clone(),
                    node.params["order"].clone(),
                )
            })
            .collect::<Vec<_>>();
        rows.sort_by_key(|row| row.0);
        let expected = expected
            .into_iter()
            .enumerate()
            .map(|(index, (width, order))| (Some(index as u64), json!(width), json!(order)))
            .collect::<Vec<_>>();
        assert_eq!(rows, expected);
    }
}

/// The search templates of the hosts keep their published expansion.
#[test]
fn the_public_template_still_returns_a_sweep_beside_fixed_parameters() {
    let dsl = r#"{"model":{"class":"toy:ridge","params":{"fit":true}},"_grid_":{"alpha":[1,2]}}"#;
    let page = OrderedTemplate::compile(TemplateSpec {
        profile: "ordered-python-v1".into(),
        template: serde_json::from_str(dsl).unwrap(),
        constraint_key: None,
        seed: None,
        entropy: 0,
    })
    .unwrap()
    .page(0, None)
    .unwrap();
    assert_eq!(page.total_count, 1);
    assert_eq!(serde_json::to_string(&page.variants[0].value).unwrap(), dsl);
}

/// The forest step of the nirs4all example `06_generator_syntax`, with its written key order.
#[test]
fn the_forest_sweep_of_the_generator_syntax_example_compiles() {
    let request = compile(
        r#"[{"model":{"class":"toy:ridge","params":{"random_state":42}},
             "_grid_":{"n_estimators":[50,100],"max_depth":[5,10]}}]"#,
    )
    .unwrap();
    let expected = [(50, 5), (50, 10), (100, 5), (100, 10)]
        .into_iter()
        .enumerate()
        .map(|(index, (trees, depth))| {
            let params = json!({"random_state": 42, "n_estimators": trees, "max_depth": depth});
            (index as u64, params)
        })
        .collect::<Vec<_>>();
    assert_eq!(survivor_params(&request), expected);
}

#[test]
fn seeded_generators_keep_the_ordered_template_survivors_and_multiplicity() {
    let alphas = "0.5, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0";
    let dsl = format!(
        r#"[{{"_or_": [{}], "count": 5}}]"#,
        alphas
            .split(", ")
            .map(|alpha| format!(
                r#"{{"model":{{"class":"toy:ridge","params":{{"alpha":{alpha}}}}}}}"#
            ))
            .collect::<Vec<_>>()
            .join(",")
    );
    let mut draws = BTreeSet::new();
    for seed in 0..6u64 {
        let request = compile_training_request(
            &recipe(&dsl, &format!(r#""seed":{seed}"#)),
            &manifests(),
            &facts(),
        )
        .unwrap();
        let template = OrderedTemplate::compile(TemplateSpec {
            profile: "ordered-python-v1".into(),
            template: serde_json::from_str(&dsl).unwrap(),
            constraint_key: None,
            seed: Some(seed),
            entropy: 0,
        })
        .unwrap();
        let page = template.page(0, None).unwrap();
        let expected = page
            .variants
            .iter()
            .map(|variant| {
                let value = serde_json::to_value(&variant.value).unwrap();
                (variant.index as u64, value[0]["model"]["params"].clone())
            })
            .collect::<Vec<_>>();
        assert_eq!(expected.len(), 5);
        assert_eq!(survivor_params(&request), expected);
        let record = &request.campaign.metadata[DSL_SURVIVORS_METADATA_KEY];
        assert_eq!(record["seed"], json!(seed));
        assert_eq!(record["total_count"], json!(5));
        // The record writes a whole number as an integer: 5.0 becomes 5.
        let choices = page
            .variants
            .iter()
            .map(|variant| &variant.choices)
            .collect::<Vec<_>>();
        let choices = serde_json::to_string(&choices).unwrap().replace(".0}", "}");
        assert_eq!(
            record["choices"],
            serde_json::from_str::<Value>(&choices).unwrap()
        );
        draws.insert(serde_json::to_string(&expected).unwrap());
    }
    assert!(draws.len() > 1, "the seed must change the draw");
}

/// The owner of the operators sees each one once, with its kind, and decides
/// how its numbers are written. Two spellings then sign the same request.
#[test]
fn the_operator_owner_types_or_refuses_the_parameters() {
    let compile = |dsl: &str, admit: &mut dyn FnMut(DslOperatorBinding<'_>) -> Result<()>| {
        compile_training_request_with(
            &recipe(dsl, r#""seed":null"#),
            &manifests(),
            &facts(),
            admit,
        )
    };
    let dsl = |one: &str, four: &str| {
        format!(
            r#"[{{"split": "toy:blocks", "block": 2}}, {{"class": "toy:scale"}},
                {{"model": {{"class": "toy:ridge", "params": {{"alpha": {{"_or_": [{one}, {four}]}}}}}}}}]"#
        )
    };
    let mut seen = Vec::new();
    let mut typed = |step: DslOperatorBinding<'_>| {
        seen.push((step.path.to_string(), step.kind, step.operator.clone()));
        if let Some(alpha) = step.params.get_mut("alpha") {
            *alpha = json!(alpha.as_f64().unwrap());
        }
        Ok(())
    };
    let whole = compile(&dsl("1", "4"), &mut typed).unwrap();
    let decimal = compile(&dsl("1.0", "4.0"), &mut typed).unwrap();
    assert_eq!(whole, decimal);
    assert_eq!(
        whole.campaign.metadata[DSL_TRAINING_RECIPE_METADATA_KEY],
        recipe(&dsl("1.0", "4.0"), r#""seed":null"#)
            .signed_value()
            .unwrap()
    );
    let untyped = compile(&dsl("1", "4"), &mut |_| Ok(())).unwrap();
    assert_ne!(untyped.request_id, whole.request_id);
    let survivor = |index: usize| {
        [
            (
                format!("survivor[{index}].split"),
                NodeKind::Split,
                json!("toy:blocks"),
            ),
            (
                format!("survivor[{index}].steps[0]"),
                NodeKind::Transform,
                json!("toy:scale"),
            ),
            (
                format!("survivor[{index}].steps[1]"),
                NodeKind::Model,
                json!("toy:ridge"),
            ),
        ]
    };
    assert_eq!(seen[..6], [survivor(0), survivor(1)].concat());

    let error = compile(&dsl("1", "4"), &mut |step| match step.kind {
        NodeKind::Model => Err(DagMlError::ControllerValidation(step.path.to_string())),
        _ => Ok(()),
    })
    .unwrap_err();
    assert!(error.to_string().contains("survivor[0].steps[1]"));

    // A misspelled key beside a model reaches the owner as a parameter.
    let misspelled = r#"[{"model": "toy:ridge", "parmas": {"alpha": 5}}]"#;
    let error = compile(misspelled, &mut |step| {
        let mut names = step.params.keys();
        let unknown = names.find(|name| !["alpha", "method_id"].contains(&name.as_str()));
        unknown.map_or(Ok(()), |name| {
            Err(DagMlError::ControllerValidation(name.clone()))
        })
    })
    .unwrap_err();
    assert!(error.to_string().contains("parmas"), "{error}");
}

/// nirs4all joins the columns of named branches in written order. A transform such as
/// Savitzky-Golay after the merge depends on it.
#[test]
fn named_branches_join_in_their_written_order() {
    let mut controllers: Value =
        serde_json::from_str(&fixture("dsl_training_controllers.v1.json")).unwrap();
    let mut join = controllers[0].clone();
    join["controller_id"] = json!("controller:toy.join");
    join["operator_kind"] = json!("feature_join");
    join["operator_selectors"] = json!([]);
    join["input_ports"] = json!([]);
    controllers.as_array_mut().unwrap().push(join);
    let manifests: Vec<ControllerManifest> = serde_json::from_value(controllers).unwrap();
    let join_inputs = |first: &str, second: &str| {
        let dsl = format!(
            r#"[{{"branch": {{"{first}": ["toy:scale"], "{second}": ["toy:scale"]}}}},
                {{"merge": "features"}}, "toy:scale", {{"model": "toy:ridge"}}]"#
        );
        let request =
            compile_training_request(&recipe(&dsl, r#""seed":null"#), &manifests, &facts())
                .unwrap();
        let mut nodes = request.graph.nodes.iter();
        let join = nodes
            .find(|node| node.kind == NodeKind::FeatureJoin)
            .unwrap();
        join.ports
            .inputs
            .iter()
            .map(|port| port.name.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(join_inputs("zeta", "alpha"), ["zeta_x", "alpha_x"]);
    assert_eq!(join_inputs("alpha", "zeta"), ["alpha_x", "zeta_x"]);
}

#[test]
fn an_unseeded_draw_needs_its_entropy_and_replays_from_it() {
    let dsl = r#"[{"_or_": [
        {"model": {"class": "toy:ridge", "params": {"alpha": 1.0}}},
        {"model": {"class": "toy:ridge", "params": {"alpha": 2.0}}},
        {"model": {"class": "toy:ridge", "params": {"alpha": 3.0}}}
    ], "count": 2}]"#;
    let error = compile(dsl).unwrap_err().to_string();
    assert!(error.contains("explicit entropy"), "{error}");
    let unseeded = |options: &str| recipe(dsl, options).draws_unseeded().unwrap();
    assert!(unseeded(r#""seed":null"#) && !unseeded(r#""seed":4"#));
    let build = |entropy: u64| {
        compile_training_request(
            &recipe(dsl, &format!(r#""seed":null,"entropy":{entropy}"#)),
            &manifests(),
            &facts(),
        )
        .unwrap()
    };
    assert_eq!(build(11), build(11));
    assert_eq!(
        build(11).campaign.metadata[DSL_SURVIVORS_METADATA_KEY]["entropy"],
        json!(11)
    );
}

/// The seed of a run draws the other generators. A chain keeps its first choices, unless
/// it has a seed of its own.
#[test]
fn a_chain_keeps_its_first_choices_under_the_seed_of_the_run() {
    let alphas = |options: &str| {
        let steps = (1..=6)
            .map(|alpha| {
                format!(r#"{{"model":{{"class":"toy:ridge","params":{{"alpha":{alpha}}}}}}}"#)
            })
            .collect::<Vec<_>>()
            .join(",");
        let dsl = format!(r#"[{{"_chain_":[{steps}],"count":3{options}}}]"#);
        let request =
            compile_training_request(&recipe(&dsl, r#""seed":5"#), &manifests(), &facts()).unwrap();
        survivor_params(&request)
            .into_iter()
            .map(|(_, params)| params["alpha"].as_u64().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(alphas(""), [1, 2, 3]);
    assert_eq!(alphas(r#","_seed_":null"#), [1, 2, 3]);
    // `random.Random(3).sample(range(6), 3)` of Python is [1, 4, 5].
    assert_eq!(alphas(r#","_seed_":3"#), [2, 5, 6]);
}

/// A constraint that names no choice removes nothing. The run says so and goes on.
#[test]
fn an_unmatched_constraint_member_is_recorded_with_the_survivors() {
    let warnings = |member: &str| {
        let request = compile(&format!(
            r#"[{{"_or_":["toy:scale","toy:scale"],"pick":1,"_requires_":[["{member}","toy:scale"]]}},
                {{"model":"toy:ridge"}}]"#
        ));
        let request = request.unwrap();
        request.campaign.metadata[DSL_SURVIVORS_METADATA_KEY]["warnings"].clone()
    };
    let text = warnings("toy:scall");
    let text = text[0].as_str().unwrap();
    assert!(
        text.contains("_requires_[0][0]: 'toy:scall' not in choices"),
        "{text}"
    );
    assert_eq!(warnings("toy:scale"), Value::Null);
}

#[test]
fn ids_follow_the_recipe_and_the_data() {
    let first = compile(SWEEP).unwrap();
    assert_eq!(first, compile(SWEEP).unwrap());
    let mut other = facts();
    other.envelope.data_content_fingerprint = Some("5".repeat(64));
    let moved =
        compile_training_request(&recipe(SWEEP, r#""seed":null"#), &manifests(), &other).unwrap();
    let edited = compile(&SWEEP.replace("0.1", "0.2")).unwrap();
    let ids = [&first, &moved, &edited].map(|request| request.request_id.clone());
    assert_eq!(ids.iter().collect::<BTreeSet<_>>().len(), 3);
    let plans = [&first, &moved, &edited].map(|request| request.plan_id.clone());
    assert_eq!(plans.iter().collect::<BTreeSet<_>>().len(), 3);
}

const STACK: &str = r#"[
    {"branch": [
        [{"model": {"class": "toy:ridge", "params": {"feature": 0, "alpha": 0.0}}}],
        [{"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 0.0}}}]
    ]},
    {"merge": "predictions"},
    {"model": "toy:stack_mean"}
]"#;

#[test]
fn a_stack_reads_the_features_of_the_steps_before_it() {
    let dsl = STACK.replacen('[', r#"["toy:scale", "#, 1);
    let run = train(compile(&dsl).unwrap(), &facts());
    let folds = alternating();
    let first = expected_oof(&config(true, 0, 0.0), &folds);
    let second = expected_oof(&config(true, 1, 0.0), &folds);
    let stacked = first.iter().map(|(id, value)| {
        let value = (value + second[id]) / 2.0;
        (id.clone(), value)
    });
    assert_same_oof(&run.oof(0), &stacked.collect());
}

/// Steps after a merge of predictions read one table, which each final model learns from.
#[test]
fn the_steps_after_a_prediction_merge_read_one_table() {
    let mut manifests = residual_manifests();
    let join = manifests.last_mut().unwrap();
    let data = dag_ml_core::manifest_kind_template(&NodeKind::Transform);
    let original = PortSpec {
        name: "x_original".into(),
        ..data.input_ports[0].clone()
    };
    join.input_ports.push(original);
    join.output_ports.extend(data.output_ports);
    let branch =
        r#"{"branch": [["toy:ridge"], ["toy:scale", "toy:ridge"]]}, {"merge": "predictions"}"#;
    let last = r#"{"model": "toy:ridge"}"#;
    let residual = residual_step("");
    for (steps, finals, rule) in [
        (format!(r#""toy:scale", {last}"#), 1, "outer_or_inner"),
        // The model before the step reads the table too.
        (
            format!(r#"{last}, "toy:scale", {last}"#),
            2,
            "outer_or_inner",
        ),
        (residual.clone(), 1, "partitioned_inner"),
    ] {
        let recipe = recipe(&format!("[{branch}, {steps}]"), r#""seed":null"#);
        let request = compile_training_request(&recipe, &manifests, &facts()).unwrap();
        let graph = &request.graph;
        let kind = |id: &NodeId| {
            let mut nodes = graph.nodes.iter();
            nodes.find(|node| node.id == *id).unwrap().kind.clone()
        };
        let tables = graph.nodes.iter().filter(|node| {
            node.kind == NodeKind::PredictionJoin && node.metadata.contains_key("stacking_features")
        });
        let tables = tables.collect::<Vec<_>>();
        assert_eq!(tables.len(), finals, "{steps}");
        for table in tables {
            let refit = table.metadata["stacking_refit_oof"].as_str().unwrap();
            assert!(refit.contains(rule), "{refit}");
            let read = graph.edges.iter();
            let read = read.filter(|edge| edge.target.node_id == table.id);
            let read = read.map(|edge| (kind(&edge.source.node_id), edge.contract.requires_oof));
            assert_eq!(
                read.collect::<Vec<_>>(),
                [(NodeKind::Model, true), (NodeKind::Model, true)]
            );
            let readers = graph.edges.iter();
            let readers = readers.filter(|edge| edge.source.node_id == table.id);
            assert!(readers.clone().count() > 0);
            assert!(readers
                .into_iter()
                .all(|edge| edge.contract.kind == PortKind::Data));
        }
    }
    // Without a branch before the merge, the residual model reads the features.
    let steps = format!(r#"["toy:ridge", {{"merge": "predictions"}}, {last}, {residual}]"#);
    let request = recipe(&steps, r#""seed":null"#);
    let request = compile_training_request(&request, &manifests, &facts()).unwrap();
    let is_table = |node: &NodeSpec| {
        node.kind == NodeKind::PredictionJoin && node.metadata.contains_key("stacking_features")
    };
    assert!(!request.graph.nodes.iter().any(is_table));
}

/// A list among the choices of a branch holds the steps of one branch.
#[test]
fn a_generated_branch_keeps_its_steps_together() {
    let long = r#"["toy:scale", "toy:scale", "toy:scale"]"#;
    let steps =
        format!(r#"[{{"branch": {{"_or_": [{long}, ["toy:scale"]]}}}}, {{"model": "toy:ridge"}}]"#);
    let request = recipe(&steps, r#""seed":null"#);
    let request = compile_training_request(&request, &residual_manifests(), &facts()).unwrap();
    let of_kind = |kind| {
        let nodes = request.graph.nodes.iter();
        nodes.filter(|node| node.kind == kind).count()
    };
    assert_eq!(
        (of_kind(NodeKind::Transform), of_kind(NodeKind::Model)),
        (4, 2)
    );
    // An operator alone is a list of one step, and its keys are no names of branches.
    let generated = |first: &str, second: &str| {
        let branch = format!(r#"{{"branch": {{"_or_": [{first}, {second}]}}}}"#);
        compile(&format!(r#"[{branch}, {{"model": "toy:ridge"}}]"#))
    };
    let scale = |x: i64| format!(r#"{{"class": "toy:scale", "params": {{"x": {x}}}}}"#);
    let alone = generated(&scale(2), &scale(3)).unwrap();
    let listed = generated(&format!("[{}]", scale(2)), &format!("[{}]", scale(3)));
    assert_eq!(alone.graph, listed.unwrap().graph);
}

/// A single step is a choice of a branch too, with its parameters.
#[test]
fn a_generated_branch_takes_single_steps() {
    let ridge =
        |alpha: f64| json!({"class": "toy:ridge", "params": {"feature": 1, "alpha": alpha}});
    let run = |choices: serde_json::Value| {
        let dsl = json!([{"branch": {"_or_": choices}}]).to_string();
        train(compile_sites(&dsl, &facts()).unwrap(), &facts())
    };
    let one = run(json!([{"model": ridge(0.0)}, {"model": ridge(3.0)}]));
    for (ordinal, alpha) in [0.0, 3.0].into_iter().enumerate() {
        let expected = expected_oof(&config(false, 1, alpha), &alternating());
        assert_same_oof(&one.oof(ordinal), &expected);
    }
    let scaled = json!([{"branch": {"_or_": ["toy:scale", {"class": "toy:scale", "params": {}}, null]}},
        {"model": ridge(3.0)}]);
    let run = train(
        compile_sites(&scaled.to_string(), &facts()).unwrap(),
        &facts(),
    );
    for (ordinal, scale) in [true, true, false].into_iter().enumerate() {
        let expected = expected_oof(&config(scale, 1, 3.0), &alternating());
        assert_same_oof(&run.oof(ordinal), &expected);
    }
}

/// Three models in one branch and two in the other are five candidates, not one for each of
/// the six pairs.
#[test]
fn the_choices_of_a_branch_leave_the_models_of_the_others_as_they_are() {
    let choice = |feature: usize, alphas: &[f64]| {
        let model = |alpha: &f64| json!({"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": alpha}}});
        json!([{"_or_": alphas.iter().map(model).collect::<Vec<_>>()}])
    };
    let branches = json!({"a": choice(0, &[0.0, 1.0, 3.0]), "b": choice(1, &[0.0, 3.0])});
    let dsl = json!([{ "branch": branches }]).to_string();
    let run = train(compile_sites(&dsl, &facts()).unwrap(), &facts());
    let sorted = |mut scores: Vec<f64>| {
        scores.sort_by(f64::total_cmp);
        scores
    };
    let models = [(0, 0.0), (0, 1.0), (0, 3.0), (1, 0.0), (1, 3.0)];
    let expected = models.map(|(feature, alpha)| {
        rmse(&expected_oof(
            &config(false, feature, alpha),
            &alternating(),
        ))
    });
    let scores = sorted(run.scores().values().copied().collect());
    assert_eq!(scores.len(), 5);
    for (score, expected) in scores.into_iter().zip(sorted(expected.into())) {
        assert_close(score, expected);
    }
}

/// The parameter `opt` or the value of alpha of each candidate.
fn candidates(steps: Value) -> Vec<Value> {
    let request = compile_sites(&steps.to_string(), &facts()).unwrap();
    let models = request.graph.nodes.iter();
    let models = models.filter(|node| node.kind == NodeKind::Model);
    let read = |node: &NodeSpec| {
        node.params
            .get("opt")
            .unwrap_or(&node.params["alpha"])
            .clone()
    };
    models.map(read).collect()
}

fn model_of(alpha: f64) -> Value {
    json!({"model": {"class": "toy:ridge", "params": {"feature": 0, "alpha": alpha}}})
}

#[test]
fn a_choice_that_moves_a_model_does_not_make_it_a_second_candidate() {
    let (a, b, c) = (model_of(1.0), model_of(2.0), model_of(3.0));
    let choice = json!({"_or_": [[a], [a, b]]});
    let branches = json!([{"branch": {"p": [choice], "q": [c]}}]);
    assert_eq!(candidates(branches), [1.0, 3.0, 2.0]);
    assert_eq!(candidates(json!([choice, c])), [1.0, 3.0, 2.0]);
    // Two models that the recipe writes are two, also when they are equal.
    let equal = json!([{"branch": {"p": [{"_or_": [[a], [a, a]]}], "q": [a]}}]);
    assert_eq!(candidates(equal), [1.0, 1.0, 1.0]);
}

#[test]
fn a_choice_between_folds_is_refused_with_several_models_too() {
    let folds = |count: usize| json!({"split": "kfold", "n_splits": count});
    let split = json!({"_or_": [folds(2), folds(4)]});
    for models in [vec![model_of(1.0)], vec![model_of(1.0), model_of(2.0)]] {
        let steps = [vec![split.clone()], models].concat();
        let refused = compile_sites(&json!(steps).to_string(), &facts()).unwrap_err();
        assert!(
            refused
                .to_string()
                .contains("the choices give different folds"),
            "{refused}"
        );
    }
}

/// The ids of the nodes are not values: a parameter with the text of one stays as written.
#[test]
fn a_parameter_that_looks_like_the_id_of_a_node_is_a_value() {
    for text in ["model:compat.0", "compat.0", "other"] {
        let opt = json!([text, {"node": 0}]);
        let model = json!({"model": {"class": "toy:ridge", "params":
            {"feature": 0, "alpha": 1.0, "opt": {"_or_": opt}}}});
        assert_eq!(
            candidates(json!([model])),
            [json!(text), json!({"node": 0})]
        );
        let found = candidates(json!([model, model_of(2.0)]));
        assert_eq!(found, [json!(text), json!(2.0), json!({"node": 0})]);
    }
}

/// The names and the classes are those of the models of each pipeline, however they are written.
#[test]
fn a_stack_chooses_its_models_by_name_and_by_class() {
    let named = |name: &str, model: Value| json!({"name": name, "model": model});
    let line = |alpha: f64| model_of(alpha)["model"].clone();
    let stack = |name: &str| named(name, json!("toy:stack_mean"));
    let ended = |before: Vec<Value>, select: Value| {
        let merge = json!({"merge": {"predictions": [{"select": select}]}});
        [before, vec![merge, stack("last")]].concat()
    };
    let read_by_last = |steps: Vec<Value>| {
        let steps = json!(steps);
        compile_sites(&steps.to_string(), &facts()).map(|request| {
            let name = |id: &NodeId| {
                let node = request.graph.nodes.iter().find(|node| node.id == *id);
                node.unwrap().metadata["dsl_name"]
                    .as_str()
                    .unwrap()
                    .to_string()
            };
            let last = request
                .graph
                .nodes
                .iter()
                .find(|node| node.metadata.get("dsl_name") == Some(&json!("last")));
            let last = &last.unwrap().id;
            let edges = request
                .graph
                .edges
                .iter()
                .filter(|edge| edge.target.node_id == *last && edge.contract.requires_oof);
            edges
                .map(|edge| name(&edge.source.node_id))
                .collect::<Vec<_>>()
        })
    };
    let read = |before: Vec<Value>, select: Value| read_by_last(ended(before, select));
    let models = vec![
        named("a", line(1.0)),
        named("b", line(2.0)),
        named("m", json!("toy:stack_mean")),
    ];
    let every = json!({"previous": {}});
    assert_eq!(
        read(models.clone(), every.clone()).unwrap(),
        ["a", "b", "m"]
    );
    let some = json!({"names": ["b", "x"], "strict": false});
    assert_eq!(read(models.clone(), some).unwrap(), ["b"]);
    for class in ["ridge", "Ridge"] {
        let others = json!({"previous": {"exclude_classes": [class]}});
        assert_eq!(read(models.clone(), others).unwrap(), ["m"]);
    }
    // A second level reads the first one, and its models again.
    let merge = json!({"merge": "predictions"});
    let two = [models.clone(), vec![merge, stack("first")]].concat();
    assert_eq!(
        read(two.clone(), every.clone()).unwrap(),
        ["a", "b", "m", "first"]
    );
    let apart = json!({"previous": {"stacks": false}});
    assert_eq!(read(two.clone(), apart).unwrap(), ["a", "b", "m"]);
    assert_eq!(read(two, json!("all")).unwrap(), ["first"]);
    // After a branch, the models of the branch.
    let branch = json!({"branch": {"p": [models[1]], "q": [models[2]]}});
    assert_eq!(
        read(vec![models[0].clone(), branch], every.clone()).unwrap(),
        ["b", "m"]
    );
    // At the end of a branch, the models of this branch: not the one before the branch, and not
    // those of the other branch.
    let inside = ended(vec![models[1].clone()], every);
    let branch = json!({"branch": {"p": inside, "q": [models[2]]}});
    assert_eq!(
        read_by_last(vec![models[0].clone(), branch]).unwrap(),
        ["b"]
    );
    for (select, word) in [
        (
            json!({"names": ["x"], "strict": true}),
            "is no model before this merge",
        ),
        (
            json!({"names": ["x"], "strict": false}),
            "reads no model before the merge",
        ),
        (json!({"previous": {"classes": []}}), "exclude_classes"),
        (json!({"names": ["a"], "loose": true}), "loose"),
    ] {
        let refused = read(models.clone(), select).unwrap_err().to_string();
        assert!(refused.contains(word), "{refused}");
    }
}

/// The branch that a merge names is a value, and its choices are no steps.
#[test]
fn a_merge_can_choose_its_branch() {
    let run = |branch: Value| {
        let other = json!({"class": "toy:ridge", "params": {"feature": 1, "alpha": 2.0}});
        let branches = json!({"branch": {"p": [model_of(1.0)], "q": [{"model": other}]}});
        let merge = json!({"merge": {"predictions": [{"branch": branch}]}});
        let steps = json!([branches, merge, {"model": "toy:stack_mean"}]);
        train(compile(&steps.to_string()).unwrap(), &facts())
    };
    let both = run(json!({"_or_": ["p", "q"]}));
    for (ordinal, name) in ["p", "q"].into_iter().enumerate() {
        assert_same_oof(&both.oof(ordinal), &run(json!(name)).oof(0));
    }
}

/// Branches with one line on `feature` each and a final line on the predictions of
/// one branch, by hand.
struct StackByHand<'a> {
    features: &'a [usize],
    column: usize,
}

impl StackByHand<'_> {
    fn dsl(&self) -> String {
        let model = |feature: &usize| json!([{"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": 0.5}}}]);
        let branches = self.features.iter().map(model).collect::<Vec<_>>();
        json!([{"branch": branches}, {"merge": "predictions"},
            {"model": {"class": "toy:stack_mean", "params": {"column": self.column}}}])
        .to_string()
    }

    /// The final line when `folds` give the out-of-fold predictions that it learns from.
    fn line(&self, folds: &[(Vec<SampleId>, Vec<SampleId>)]) -> Line {
        let (x, feature) = (features(), self.features[self.column]);
        let mut table = Rows::new();
        for (train, held) in folds {
            let base = Line::fit(&x, train, feature, 0.5);
            for id in held {
                assert!(table
                    .insert(id.clone(), vec![base.predict(&x[id])])
                    .is_none());
            }
        }
        let rows = table.keys().cloned().collect::<Vec<_>>();
        Line::fit(&table, &rows, 0, 0.0)
    }

    /// The predictions of `new` rows by a stack that is fitted on `rows`.
    fn predict(
        &self,
        rows: &[SampleId],
        new: &[SampleId],
        inner: &[(Vec<SampleId>, Vec<SampleId>)],
    ) -> BTreeMap<SampleId, f64> {
        let (x, line) = (features(), self.line(inner));
        let base = Line::fit(&x, rows, self.features[self.column], 0.5);
        let new = new.iter();
        new.map(|id| (id.clone(), line.predict(&[base.predict(&x[id])])))
            .collect()
    }

    fn oof(&self, folds: &Folds) -> BTreeMap<SampleId, f64> {
        let folds = folds.iter();
        folds
            .flat_map(|(train, held)| self.predict(train, held, &ByHand::halves(train)))
            .collect()
    }

    /// The final line of the run and the folds of the out-of-fold predictions that
    /// only the refit makes.
    fn refit(run: &Run) -> (Line, usize) {
        let nodes = run.request.graph.nodes.iter();
        let node = nodes.last().unwrap().id.as_str();
        let line = run.lab.lines.lock().unwrap()[node];
        let fits = run.lab.fits.lock().unwrap();
        let folds = fits.iter().filter_map(|(_, _, fold, _)| fold.as_ref());
        let folds = folds.filter(|fold| fold.as_str().starts_with("stacking.refit"));
        (line, folds.collect::<BTreeSet<_>>().len())
    }
}

fn assert_same_line(left: Line, right: Line) {
    for value in [1.0, -3.0] {
        assert_close(left.predict(&[value; 6]), right.predict(&[value; 6]));
    }
}

#[test]
fn a_final_model_learns_from_rows_that_its_branches_did_not_see() {
    let stack = StackByHand {
        features: &[1, 0],
        column: 0,
    };
    let thirds: [FoldRows; 3] = [
        (&[1, 2, 4, 5, 7], &[0, 3, 6]),
        (&[0, 2, 3, 5, 6], &[1, 4, 7]),
        (&[0, 1, 3, 4, 6, 7], &[2, 5]),
    ];
    let facts = declaring(&thirds);
    let run = train(declared(&stack.dsl(), &facts).unwrap(), &facts);
    let folds = materialized_folds(&run.request);
    let expected = stack.oof(&folds);
    // The wrong stack learns from out-of-fold predictions that the held-out rows made.
    let (train_rows, held) = &folds[0];
    let leaked = |id: &SampleId| {
        let other = folds.iter().filter(|(_, held)| !held.contains(id)).cloned();
        stack.predict(train_rows, held, &other.collect::<Vec<_>>())
    };
    assert!((leaked(&held[0])[&held[0]] - expected[&held[0]]).abs() > 1e-3);
    let column = StackByHand { column: 1, ..stack };
    assert!((column.oof(&folds)[&held[0]] - expected[&held[0]]).abs() > 1e-3);
    assert_same_oof(&run.oof(0), &expected);
    assert_close(run.scores()[run.variants()[0].as_str()], rmse(&run.oof(0)));
    // The folds hold out every row once: the refit learns from their predictions.
    let (line, refit_folds) = StackByHand::refit(&run);
    assert_same_line(line, stack.line(&folds));
    assert_eq!(refit_folds, 0);

    // Another value of two held-out rows changes no prediction of the third.
    let moved = try_train_with(run.request.clone(), &facts, &[0, 3], None).unwrap();
    let (before, after) = (run.oof(0), moved.oof(0));
    assert_eq!(before[&sample(6)], after[&sample(6)]);
    assert_ne!(before[&sample(1)], after[&sample(1)]);
}

/// A splitter names the group of every sample. Groups of one sample each are not dependent.
#[test]
fn a_stack_after_a_splitter_runs_when_each_sample_is_its_own_group() {
    let stack = StackByHand {
        features: &[1, 0],
        column: 0,
    };
    let mut facts = facts();
    set_relations(&mut facts, |index, record| {
        record.group_id = Some(GroupId::new(format!("g{index}")).unwrap());
    });
    let split = r#"[{"split": "toy:blocks", "params": {"block": 2}}, "#;
    let dsl = stack.dsl().replacen('[', split, 1);
    let run = train(declared(&dsl, &facts).unwrap(), &facts);
    let folds = materialized_folds(&run.request);
    assert_same_oof(&run.oof(0), &stack.oof(&folds));
}

#[test]
fn a_refit_without_one_prediction_for_each_row_makes_two_inner_folds() {
    let stack = StackByHand {
        features: &[1, 0],
        column: 0,
    };
    let everyone = features().into_keys().collect::<Vec<_>>();
    let inner = ByHand::halves(&everyone);
    let one: &[FoldRows] = &[(&[0, 2, 3, 5, 6], &[1, 4, 7])];
    let repeated: &[FoldRows] = &[
        (&[1, 2, 3, 5, 7], &[0, 4, 6]),
        (&[0, 2, 4, 6, 7], &[1, 3, 5]),
        (&[0, 1, 3, 4, 5], &[2, 6, 7]),
    ];
    for folds in [one, repeated] {
        let facts = declaring(folds);
        let run = train(declared(&stack.dsl(), &facts).unwrap(), &facts);
        let (line, refit_folds) = StackByHand::refit(&run);
        assert_same_line(line, stack.line(&inner));
        assert_eq!(refit_folds, 2);
        if folds.len() == 1 {
            let folds = materialized_folds(&run.request);
            assert_same_oof(&run.oof(0), &stack.oof(&folds));
        }
    }
    // One fold of a splitter, then the same fold with a refit on its training rows only.
    let split = stack.dsl().replacen(
        '[',
        r#"[{"split": "toy:blocks", "params": {"block": 3, "count": 1}}, "#,
        1,
    );
    let mut request = compile(&split).unwrap();
    for scope in [RefitScope::FullTrain, RefitScope::HoldoutTrain] {
        let split = request.campaign.split_invocation.as_mut().unwrap();
        split.refit_scope = scope;
        let run = train(request.clone(), &facts());
        let folds = materialized_folds(&run.request);
        assert_same_oof(&run.oof(0), &stack.oof(&folds));
        let (rows, score) = match scope {
            RefitScope::FullTrain => (&everyone, "cv.rmse"),
            _ => (&folds[0].0, "validation.rmse"),
        };
        let selection = run.outcome.selection.as_ref().unwrap();
        assert_eq!(selection.score, score);
        assert_eq!(selection.refits[0].selected_by, score);
        let (line, refit_folds) = StackByHand::refit(&run);
        assert_eq!(refit_folds, 2);
        assert_same_line(line, stack.line(&ByHand::halves(rows)));
    }
}

#[test]
fn the_columns_of_a_stack_follow_the_written_order_of_its_branches() {
    // By text, the branch 10 comes before the branch 2.
    let stack = StackByHand {
        features: &[0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        column: 2,
    };
    let run = train(compile(&stack.dsl()).unwrap(), &facts());
    assert_same_oof(&run.oof(0), &stack.oof(&alternating()));
    // Two models in one branch, and names that sort in another order.
    let model = |feature: usize| json!({"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": 0.5}}});
    for (column, feature) in [(0, 1), (1, 0), (2, 1)] {
        let dsl = format!(
            r#"[{{"branch": {{"z": [{}, {}], "a": [{}]}}}}, {{"merge": "predictions"}},
                {{"model": {{"class": "toy:stack_mean", "params": {{"column": {column}}}}}}}]"#,
            model(1),
            model(0),
            model(1),
        );
        let run = train(compile(&dsl).unwrap(), &facts());
        let one = StackByHand {
            features: &[feature],
            column: 0,
        };
        assert_same_oof(&run.oof(0), &one.oof(&alternating()));
    }
}

#[test]
fn a_stack_keeps_each_group_whole_at_both_levels() {
    let stack = StackByHand {
        features: &[1, 0],
        column: 0,
    };
    let pairs: [FoldRows; 4] = [
        (&[2, 3, 4, 5, 6, 7], &[0, 1]),
        (&[0, 1, 4, 5, 6, 7], &[2, 3]),
        (&[0, 1, 2, 3, 6, 7], &[4, 5]),
        (&[0, 1, 2, 3, 4, 5], &[6, 7]),
    ];
    let grouped = |folds: &[FoldRows]| {
        let mut facts = declaring(folds);
        set_relations(&mut facts, |index, record| {
            record.group_id = Some(GroupId::new(format!("g{}", index / 2)).unwrap());
        });
        facts
    };
    let facts = grouped(&pairs);
    let run = train(declared(&stack.dsl(), &facts).unwrap(), &facts);
    let fits = run.lab.fits.lock().unwrap();
    let inner = fits.iter().filter(|(_, _, fold, _)| {
        let fold = fold.as_ref();
        fold.is_some_and(|fold| fold.as_str().contains(".inner."))
    });
    assert_eq!(inner.count(), 4 * 2 * 2, "folds, inner folds, branches");
    for (.., rows) in fits.iter() {
        for pair in 0..4 {
            let pair = [sample(2 * pair), sample(2 * pair + 1)];
            assert_eq!(rows.contains(&pair[0]), rows.contains(&pair[1]), "{rows:?}");
        }
    }
    let refused = |facts: &TrainingDataFacts, reason: &str| {
        let request = declared(&stack.dsl(), facts).unwrap();
        let error = try_train(request, facts).err().unwrap().to_string();
        assert!(error.contains(reason), "{error}");
        assert!(error.contains("a stack makes two inner folds"), "{error}");
    };
    refused(
        &grouped(&[(&[0, 1], &[2, 3, 4, 5, 6, 7])]),
        "has only one group",
    );
    refused(
        &declaring(&[(&[4], &[0, 1, 2, 3, 5, 6, 7])]),
        "has only one training row",
    );
}

#[test]
fn stacks_that_cannot_run_are_refused() {
    let models = r#"{"branch": [["toy:ridge"], ["toy:scale", "toy:ridge"]]}"#;
    let merge = r#"{"merge": "predictions"}"#;
    let last = r#"{"model": "toy:stack_mean"}"#;
    let by_site = by_site(r#"["toy:scale"]"#);
    let row = "a stack after a branch by filter, tag or metadata does not run";
    let open = "write one model after this merge, or `merge: mean`";
    for (steps, path, reason) in [
        (format!("{models}, {merge}"), "steps[1]", open),
        (format!(r#"{models}, {{"merge": "all"}}"#), "steps[1]", open),
        (
            format!(r#"{models}, {merge}, {{"exclude": "toy:tall"}}, {last}"#),
            "steps[2]",
            "trains no model of a stack; put this step before the branch",
        ),
        (
            format!(r#""toy:ridge", "toy:scale", {merge}, {last}"#),
            "steps",
            "no later step reads `transform:",
        ),
        (
            format!(
                r#"{models}, {{"merge": {{"predictions": [{{"branch": 0, "proba": true}}]}}}}, {last}"#
            ),
            "steps[1]",
            "a regression has no class probabilities",
        ),
        (
            format!(r#"{{"branch": [["toy:scale"], ["toy:ridge"]]}}, {merge}, {last}"#),
            "steps[1]",
            "the branch `branch_0` has no model",
        ),
        (
            format!(
                r#"{}, {{"merge": "features"}}, {models}, {merge}, {last}"#,
                by_filter("toy:tall")
            ),
            "steps[1]",
            row,
        ),
        (
            format!(r#"{by_site}, {{"merge": "features"}}, {models}, {merge}, {last}"#),
            "steps[0]",
            row,
        ),
        (
            format!(
                r#"{{"branch": [[{{"exclude": "toy:tall"}}, "toy:ridge"], ["toy:ridge"]]}}, {merge}, {last}"#
            ),
            "steps[0].steps[0]",
            "put this step before the branch",
        ),
    ] {
        let error = compile_sites(&format!("[{steps}]"), &sites(SITES))
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{steps}: {error}");
        assert!(error.contains(path), "{steps}: {error}");
    }
    let mut facts = facts();
    facts.task = TrainingTask::Classification;
    let error = declared(STACK, &facts).unwrap_err().to_string();
    assert!(
        error.contains("a stack of classifiers learns one target, with the class of each"),
        "{error}"
    );
    facts.sample_classes.insert(sample(0), "low".into());
    let error = declared(STACK, &facts).unwrap_err().to_string();
    assert!(
        error.contains("the class of every training sample"),
        "{error}"
    );
}

/// The folds of a final model by hand: a line on one column of the table that `table` makes
/// for the training rows of a fold and the parts that hold out the rows of the table.
fn stacked_by_hand(
    folds: &Folds,
    column: usize,
    table: impl Fn(&[SampleId], &[(Vec<SampleId>, Vec<SampleId>)]) -> Rows,
) -> BTreeMap<SampleId, f64> {
    let mut oof = BTreeMap::new();
    for (train, held) in folds {
        let line = Line::fit(&table(train, &ByHand::halves(train)), train, column, 0.0);
        let read = table(train, &[(train.clone(), held.clone())]);
        oof.extend(held.iter().map(|id| (id.clone(), line.predict(&read[id]))));
    }
    oof
}

/// The held-out predictions of a ridge on one feature, for `folds`.
fn held_out(
    feature: usize,
    alpha: f64,
    folds: &[(Vec<SampleId>, Vec<SampleId>)],
) -> Vec<(SampleId, f64)> {
    let x = features();
    let parts = folds.iter().flat_map(|(train, held)| {
        let line = Line::fit(&x, train, feature, alpha);
        let held = held.iter();
        held.map(|id| (id.clone(), line.predict(&x[id])))
            .collect::<Vec<_>>()
    });
    parts.collect()
}

fn notices(request: &TrainingRequest) -> Vec<String> {
    let warnings = &request.campaign.metadata[DSL_SURVIVORS_METADATA_KEY]["warnings"];
    let warnings = warnings.as_array().into_iter().flatten();
    warnings.map(|text| text.as_str().unwrap().into()).collect()
}

/// Without its own metric, a merge ranks and weighs the models, and the models of the folds, by
/// the metric of the run.
#[test]
fn a_stack_ranks_and_weighs_by_the_metric_of_the_run() {
    let read = |choice: &str, own: &str, run: &str| {
        let dsl = STACK.replacen(
            r#"{"merge": "predictions"}"#,
            &format!(
                r#"{{"merge": {{"predictions": [{{{choice}{own}}}], "test_aggregation": "best_fold"}}}}"#
            ),
            1,
        );
        let text = format!(
            r#"{{"schema":"dag-ml.pipeline-dsl.v1","dsl":{dsl}{run},"generation":{{"profile":"ordered-python-v1","seed":null}}}}"#
        );
        let recipe = DslTrainingRecipe::from_json(&text).unwrap();
        let request = compile_training_request(&recipe, &manifests(), &facts()).unwrap();
        let node = request.graph.nodes.last().unwrap();
        let metric = &node.metadata["selectors"][0]["metric"];
        [metric, &node.metadata["stacking_test_metric"]].map(|name| name.as_str().unwrap().into())
    };
    let r2 = r#", "selection": {"metric": "r2"}"#;
    for choice in [
        r#""select": "best""#,
        r#""select": {"top_k": 1, "ascending": true}"#,
        r#""select": {"per_class": {"top_k": 1}}"#,
        r#""select": "all", "aggregate": "weighted_mean""#,
    ] {
        let found: [String; 2] = read(choice, "", "");
        assert_eq!(found, ["rmse", "rmse"], "{choice}");
        assert_eq!(read(choice, "", r2), ["r2", "r2"], "{choice}");
        let own = read(choice, r#", "metric": "mae""#, r2);
        assert_eq!(own, ["mae", "r2"], "{choice}");
    }
}

#[test]
fn a_stack_reads_the_models_that_its_merge_chooses() {
    let models = [("far", 0, 0.5), ("flat", 1, 60.0), ("near", 1, 0.5)];
    let step = |(name, feature, alpha): (&str, usize, f64)| json!({"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": alpha}}, "name": name});
    let dsl = |predictions: Value, column: usize| {
        json!([
            {"branch": {"a": [step(models[0])], "b": [step(models[1]), step(models[0]), step(models[2])]}},
            {"merge": {"predictions": predictions}},
            {"model": {"class": "toy:stack_mean", "params": {"column": column}}}
        ])
        .to_string()
    };
    // The best models first: the ranking reads the inner folds of the training rows.
    let ranked = |train: &[SampleId]| {
        let y = targets();
        let mut models = [models[1], models[0], models[2]];
        let error = |(_, feature, alpha): &(&str, usize, f64)| {
            let oof = held_out(*feature, *alpha, &ByHand::halves(train));
            oof.iter()
                .map(|(id, value)| (value - y[id]).powi(2))
                .sum::<f64>()
        };
        models.sort_by(|left, right| error(left).total_cmp(&error(right)));
        models
    };
    let everyone = features().into_keys().collect::<Vec<_>>();
    let names = ranked(&everyone).map(|(name, ..)| name);
    assert_eq!(names, ["near", "flat", "far"], "not the written order");
    type Models = Vec<(&'static str, usize, f64)>;
    type Chosen<'a> = Box<dyn Fn(&[SampleId]) -> Models + 'a>;
    let cases: Vec<(Value, usize, Chosen<'_>)> = vec![
        (
            json!([{"branch": "b", "select": "best", "metric": "rmse"}]),
            1,
            Box::new(|train| ranked(train)[..1].to_vec()),
        ),
        (
            json!([{"branch": "b", "select": {"top_k": 2}}]),
            2,
            Box::new(|train| ranked(train)[..2].to_vec()),
        ),
        (
            json!([{"branch": "b"}, {"branch": "a"}]),
            4,
            Box::new(|_| vec![models[1], models[0], models[2], models[0]]),
        ),
        (
            json!([{"branch": "b", "select": ["near", "flat"]}]),
            2,
            Box::new(|_| vec![models[2], models[1]]),
        ),
        (
            json!([{"select": ["near", "flat"]}]),
            2,
            Box::new(|_| vec![models[2], models[1]]),
        ),
    ];
    for (predictions, width, chosen) in cases {
        for column in 0..width {
            let run = train(
                compile(&dsl(predictions.clone(), column)).unwrap(),
                &facts(),
            );
            let expected = stacked_by_hand(&alternating(), column, |train, folds| {
                let mut table = Rows::new();
                for (_, feature, alpha) in chosen(train) {
                    for (id, value) in held_out(feature, alpha, folds) {
                        table.entry(id).or_default().push(value);
                    }
                }
                table
            });
            assert_same_oof(&run.oof(0), &expected);
        }
    }
    // A mean of the two best models is one column.
    let mean = json!([{"branch": "b", "select": {"top_k": 2}, "aggregate": "mean"}]);
    let run = train(compile(&dsl(mean, 0)).unwrap(), &facts());
    let expected = stacked_by_hand(&alternating(), 0, |train, folds| {
        let mut table = Rows::new();
        for (_, feature, alpha) in &ranked(train)[..2] {
            for (id, value) in held_out(*feature, *alpha, folds) {
                table.entry(id).or_insert_with(|| vec![0.0])[0] += value / 2.0;
            }
        }
        table
    });
    assert_same_oof(&run.oof(0), &expected);

    // A model that no selector reads trains nothing, and the user is told.
    let request = compile(&dsl(json!([{"branch": "b"}]), 0)).unwrap();
    assert_eq!(
        notices(&request),
        ["dsl.steps[1]: the merge does not read `far`, so this model is not trained"]
    );
    let kinds = request.graph.nodes.iter();
    assert_eq!(
        kinds.filter(|node| node.kind == NodeKind::Model).count(),
        3 + 1
    );
    // So does a model outside of a branch: the result is the stack, whatever that model scores.
    // A later stack can still read it.
    let named = |names: &[&str]| json!({"merge": {"predictions": [{"select": names}]}});
    let last =
        json!({"model": {"class": "toy:stack_mean", "params": {"column": 1}}, "name": "first"});
    let flat = json!([
        step(models[0]),
        step(models[1]),
        step(models[2]),
        named(&["near", "flat"]),
        last
    ]);
    let run = train(compile(&flat.to_string()).unwrap(), &facts());
    assert_eq!(run.variants().len(), 1);
    let expected = stacked_by_hand(&alternating(), 1, |_, folds| {
        let mut table = Rows::new();
        for (_, feature, alpha) in [models[2], models[1]] {
            for (id, value) in held_out(feature, alpha, folds) {
                table.entry(id).or_default().push(value);
            }
        }
        table
    });
    assert_same_oof(&run.oof(0), &expected);
    assert_eq!(
        notices(&run.request),
        ["dsl.steps[3]: the merge does not read `far`, so this model is not trained"]
    );
    let mut two_levels = flat.as_array().unwrap().clone();
    two_levels.extend([named(&["far", "first"]), json!({"model": "toy:stack_mean"})]);
    let request = compile(&json!(two_levels).to_string()).unwrap();
    let kinds = request.graph.nodes.iter().map(|node| &node.kind);
    assert_eq!(kinds.filter(|kind| **kind == NodeKind::Model).count(), 5);

    // The stack of a branch that the merge does not read, and the models that it reads.
    let stacked = json!([step(models[1]), {"merge": "predictions"}, last]);
    let mixed = json!([
        {"branch": {"a": [step(models[0])], "b": stacked}},
        {"merge": {"predictions": [{"branch": "a"}]}},
        {"model": "toy:stack_mean"}
    ]);
    let request = compile(&mixed.to_string()).unwrap();
    let told = notices(&request);
    assert_eq!(told.len(), 2, "{told:?}");
    assert!(
        told.iter()
            .any(|text| text.contains("this stack is not trained")),
        "{told:?}"
    );
    let kinds = request.graph.nodes.iter().map(|node| &node.kind);
    assert_eq!(kinds.filter(|kind| **kind == NodeKind::Model).count(), 2);

    // More models than the branch has.
    let request = compile(&dsl(json!([{"branch": "b", "select": {"top_k": 9}}]), 0)).unwrap();
    assert!(notices(&request)[0].contains("the branch has fewer models: all are read"));
    let none = compile(&dsl(json!([{"branch": "b", "select": []}]), 0)).unwrap_err();
    assert!(none.to_string().contains("reads no model"), "{none}");

    // Folds that would separate the rows of one sample.
    let split = r#"[{"split": "toy:blocks", "params": {"block": 2}, "ignore_repetition": true}, {"model": "toy:ridge"}]"#;
    let notice = notices(&compile(split).unwrap());
    assert!(notice[0].contains("`ignore_repetition`: the option has no effect"));
    assert_eq!(notice.len(), 1);
}

#[test]
fn a_final_model_learns_from_features_beside_the_predictions() {
    let ridge = |feature: usize| json!({"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": 0.5}}});
    let last =
        |column: usize| json!({"model": {"class": "toy:stack_mean", "params": {"column": column}}});
    let predictions = |table: &mut Rows, folds: &[(Vec<SampleId>, Vec<SampleId>)]| {
        for feature in [1, 0] {
            for (id, value) in held_out(feature, 0.5, folds) {
                table.get_mut(&id).unwrap().push(value);
            }
        }
    };
    // The features that enter the branch, then the two predictions.
    for column in 0..4 {
        for merge in [
            json!({"merge": "predictions", "include_original": true}),
            json!({"merge": {"predictions": [1, 0], "include_original": true}}),
        ] {
            let swapped = merge["merge"].is_object();
            let branches = if swapped {
                [[ridge(0)], [ridge(1)]]
            } else {
                [[ridge(1)], [ridge(0)]]
            };
            let dsl = json!([{"branch": branches}, merge, last(column)]).to_string();
            let run = train(compile(&dsl).unwrap(), &facts());
            let expected = stacked_by_hand(&alternating(), column, |_, folds| {
                let mut table = features();
                predictions(&mut table, folds);
                table
            });
            assert_same_oof(&run.oof(0), &expected);
        }
    }
    // `merge: all` reads the features of each branch, also of one that holds only a model.
    for column in 0..6 {
        let dsl = json!([{"branch": [[ridge(1)], [ridge(0)]]}, {"merge": "all"}, last(column)]);
        let run = train(compile_sites(&dsl.to_string(), &facts()).unwrap(), &facts());
        let expected = stacked_by_hand(&alternating(), column, |_, folds| {
            let mut table = beside(&features(), features());
            predictions(&mut table, folds);
            table
        });
        assert_same_oof(&run.oof(0), &expected);
    }
    // The features of the branches, whose steps learn from the training rows, then the
    // predictions of the models. The original features come first, without the scale of the branches.
    let scaled = |ids: &[SampleId]| scale(&features(), ids);
    for (column, original) in (0..4).map(|c| (c, false)).chain((0..6).map(|c| (c, true))) {
        let merge = json!({"merge": "all", "include_original": original});
        let steps = [
            json!(["toy:scale", ridge(1)]),
            json!(["toy:scale", ridge(0)]),
        ];
        let mut head = json!(["toy:scale", {"branch": steps}, merge, last(column)]);
        if original {
            head.as_array_mut().unwrap().remove(0);
        }
        let run = train(
            compile_sites(&head.to_string(), &facts()).unwrap(),
            &facts(),
        );
        let expected = stacked_by_hand(&alternating(), column, |train, folds| {
            // The scale of scaled rows is one.
            let one = scaled(train);
            let mut table = beside(&one, one.clone());
            if original {
                table = beside(&features(), table);
            }
            for feature in [1, 0] {
                for (rows, held) in folds {
                    let x = scaled(rows);
                    let line = Line::fit(&x, rows, feature, 0.5);
                    for id in held {
                        table.get_mut(id).unwrap().push(line.predict(&x[id]));
                    }
                }
            }
            table
        });
        assert_same_oof(&run.oof(0), &expected);
    }
}

#[test]
fn a_model_in_each_branch_leaves_the_features_to_their_merge() {
    for models in [
        r#"{"branch": [["toy:scale"], ["toy:scale", "toy:scale"]]}, {"model": "toy:ridge"}"#,
        r#"{"branch": [["toy:scale", {"model": "toy:ridge"}], ["toy:scale", "toy:scale", {"model": "toy:ridge"}]]}"#,
    ] {
        let dsl = format!(r#"[{models}, {{"merge": "features"}}, {{"model": "toy:ridge"}}]"#);
        let run = train(compile_sites(&dsl, &facts()).unwrap(), &facts());
        let models = run.request.graph.nodes.iter();
        let models = models.filter(|node| node.kind == NodeKind::Model);
        assert_eq!(models.count(), 3, "{dsl}");
    }
}

/// The steps between a branch and its merge, or the end of the recipe, run on every branch.
#[test]
fn a_step_after_a_branch_runs_on_each_branch() {
    let ridge = |feature: usize, alpha: f64| json!({"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": alpha}}});
    let branch = json!({"branch": {"raw": [null], "scaled": ["toy:scale"]}});
    let of = |steps: Value| {
        train(
            compile_sites(&steps.to_string(), &facts()).unwrap(),
            &facts(),
        )
    };
    let expected = |scaled: bool, feature: usize, alpha: f64| {
        expected_oof(&config(scaled, feature, alpha), &alternating())
    };
    // Two models, and a step that only the second one reads.
    let run = of(json!([branch, ridge(0, 0.5), "toy:scale", ridge(1, 3.0)]));
    let finals = [
        (false, 0, 0.5),
        (true, 1, 3.0),
        (true, 0, 0.5),
        (true, 1, 3.0),
    ];
    assert_eq!(run.variants().len(), finals.len());
    for (ordinal, (scaled, feature, alpha)) in finals.into_iter().enumerate() {
        assert_same_oof(&run.oof(ordinal), &expected(scaled, feature, alpha));
    }
    // A choice of the shared model is the same one in each branch.
    let choice = json!({"_or_": [ridge(0, 0.5), ridge(1, 3.0)]});
    let run = of(json!([branch, choice]));
    let mut found = (0..4).map(|at| run.oof(at)).collect::<Vec<_>>();
    for feature_alpha in [(0, 0.5), (1, 3.0)] {
        for scaled in [false, true] {
            let expected = expected(scaled, feature_alpha.0, feature_alpha.1);
            let close = |one: &BTreeMap<SampleId, f64>| {
                one.iter()
                    .all(|(id, value)| (value - expected[id]).abs() < 1e-9)
            };
            let at = found.iter().position(close).expect("one final model");
            found.remove(at);
        }
    }
    assert!(found.is_empty());
    // A stack reads the model of each branch.
    let merge = json!({"merge": "predictions"});
    let last =
        |column: usize| json!({"model": {"class": "toy:stack_mean", "params": {"column": column}}});
    let written =
        json!({"branch": {"raw": [ridge(1, 0.5)], "scaled": ["toy:scale", ridge(1, 0.5)]}});
    let [raw, scaled] = [0, 1].map(|column| {
        let run = of(json!([branch, ridge(1, 0.5), merge, last(column)]));
        let alone = of(json!([written, merge, last(column)]));
        assert_same_oof(&run.oof(0), &alone.oof(0));
        run.oof(0)
    });
    assert_ne!(raw, scaled);
}

#[test]
fn a_merge_of_features_reads_the_branches_that_it_names() {
    let ridge = |feature: usize| json!({"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": 0.5}}});
    let last = json!({"model": {"class": "toy:stack_mean", "params": {"column": 0}}});
    let compiled = |dsl: Value| compile_sites(&dsl.to_string(), &facts()).unwrap();
    let transforms = |request: &TrainingRequest| {
        let nodes = request.graph.nodes.iter();
        nodes
            .filter(|node| node.kind == NodeKind::Transform)
            .count()
    };
    let branch = json!({"branch": [["toy:scale"], ["toy:scale", "toy:scale"], ["toy:scale"]]});
    let alone = json!(["toy:scale", {"merge": "features"}, ridge(1)]);
    assert!(compile_sites(&alone.to_string(), &facts()).is_err());
    let invalid = json!([branch, {"merge": {"features": [0, 5]}}, ridge(1)]);
    assert!(compile_sites(&invalid.to_string(), &facts()).is_err());
    for (named, kept) in [(json!([0, 1]), 3), (json!([2]), 1), (json!("all"), 4)] {
        let merge = json!({"merge": {"features": named}});
        let request = compiled(json!([branch, merge, ridge(1)]));
        assert_eq!(
            (transforms(&request), notices(&request).len()),
            (kept, 4 - kept)
        );
        let run = train(request, &facts());
        assert_same_oof(
            &run.oof(0),
            &train(compiled(json!(["toy:scale", ridge(1)])), &facts()).oof(0),
        );
    }
    let merge = json!({"merge": "features"});
    let both = train(
        compiled(json!([branch, merge, ridge(0), ridge(1)])),
        &facts(),
    );
    assert_eq!(both.variants().len(), 2);
    for column in 0..2 {
        let one = train(compiled(json!([branch, merge, ridge(column)])), &facts());
        assert_same_oof(&both.oof(column), &one.oof(0));
    }
    // The model of the first branch is not read: the branch gives the features that enter it.
    let branch = json!({"branch": [[ridge(0)], ["toy:scale", ridge(1)]]});
    let merge = json!({"merge": {"predictions": [{"branch": 1}], "features": "all"}});
    let request = compiled(json!([branch, merge, last]));
    let models = request.graph.nodes.iter();
    let models = models.filter(|node| node.kind == NodeKind::Model).count();
    assert_eq!((models, notices(&request).len()), (2, 1));
}

#[test]
fn each_final_model_has_its_scores_and_its_rank() {
    let ridge = |feature: usize, alpha: f64| json!({"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": alpha}}});
    let alone = |steps: Value| train(compile(&steps.to_string()).unwrap(), &facts());
    let assert_finals = |dsl: Value, finals: &[Value]| {
        let run = alone(dsl);
        assert_eq!(run.variants().len(), finals.len());
        let expected = finals.iter().map(|steps| alone(steps.clone()));
        let expected = expected.map(|run| run.oof(0)).collect::<Vec<_>>();
        let scores = run.scores();
        for (ordinal, expected) in expected.iter().enumerate() {
            assert_same_oof(&run.oof(ordinal), expected);
            assert_close(scores[run.variants()[ordinal].as_str()], rmse(expected));
        }
        let mut best = (0..finals.len()).collect::<Vec<_>>();
        best.sort_by(|left, right| rmse(&expected[*left]).total_cmp(&rmse(&expected[*right])));
        assert_eq!(run.selected_ordinal(), best[0]);
        run
    };
    let (first, second, third) = (ridge(0, 0.5), ridge(1, 0.5), ridge(1, 30.0));
    // One after the other, with a step between them.
    assert_finals(
        json!([first, "toy:scale", second, third]),
        &[
            json!([first]),
            json!(["toy:scale", second]),
            json!(["toy:scale", third]),
        ],
    );
    // A branch without a merge.
    assert_finals(
        json!([{"branch": [["toy:scale", third], [first, second]]}]),
        &[json!(["toy:scale", third]), json!([first]), json!([second])],
    );
    // A stack, the other final model on the same merge, and a model after them.
    let last =
        |column: usize| json!({"model": {"class": "toy:stack_mean", "params": {"column": column}}});
    let branch = json!({"branch": [[first], [second]]});
    let merge = json!({"merge": "predictions"});
    assert_finals(
        json!([branch, merge, last(0), last(1)]),
        &[
            json!([branch, merge, last(0)]),
            json!([branch, merge, last(1)]),
        ],
    );
    // Two choices with two final models each: the last one is the same in both.
    let run = assert_finals(
        json!([{"_or_": [first, second]}, third]),
        &[json!([first]), json!([third]), json!([second])],
    );
    let record = &run.request.campaign.metadata[DSL_SURVIVORS_METADATA_KEY];
    assert_eq!(record["total_count"], json!(3));
    assert_eq!(run.trained_pipeline(), run.selected_ordinal() / 2);
    assert_eq!(record["choices"][0], record["choices"][1]);
    assert_ne!(record["choices"][1], record["choices"][2]);
    // A step after the last model.
    let run = assert_finals(json!([first, "toy:scale"]), &[json!([first])]);
    let expected =
        "dsl.steps[1]: no model follows this step, so it changes no prediction and does not run";
    assert_eq!(notices(&run.request), [expected]);
    assert_eq!(run.request.graph.nodes.len(), 1);
    for (key, operator) in [("y_processing", "toy:scale"), ("exclude", "toy:tall")] {
        for value in [json!(operator), json!([operator])] {
            let dsl = json!([first, {key: value}]).to_string();
            let error = compile_sites(&dsl, &facts()).unwrap_err().to_string();
            let message = format!("`{key}`: no model follows this step; write");
            assert!(error.contains(&message), "{error}");
        }
    }
    // A branch that leads nowhere, as a misspelled option of `branch` does: the recipe would
    // train one model for all the sites.
    for (branch, dead) in [
        (
            json!({"by_metadatta": "site", "steps": [first]}),
            "by_metadatta",
        ),
        (
            json!({"scaled": ["toy:scale"], "fitted": [first]}),
            "scaled",
        ),
    ] {
        let dsl = json!([{"branch": branch}]).to_string();
        let error = compile_sites(&dsl, &facts()).unwrap_err().to_string();
        assert!(
            error.contains(&format!(
                "{dead}` key `branch`: this branch leads to no model"
            )),
            "{error}"
        );
    }
}

#[test]
fn an_option_that_changes_the_rows_of_a_fit_or_a_score_is_refused_with_its_reason() {
    let ridge = r#"{"model": "toy:ridge"}"#;
    let scaled = |key: &str| format!(r#"[{{"preprocessing": "toy:scale"{key}}}, {ridge}]"#);
    let excluded = |key: &str| format!(r#"[{{"exclude": "toy:tall"{key}}}, {ridge}]"#);
    let mut rows = HostControllerSpec::new("controller:toy.rows", "1", NodeKind::Exclude);
    rows.operator_selectors = vec![OperatorSelector {
        refs: BTreeSet::from(["toy:tall".into()]),
        ..OperatorSelector::default()
    }];
    let mut manifests = manifests();
    manifests.push(rows.derive().unwrap());
    let compile =
        |dsl: &str| compile_training_request(&recipe(dsl, r#""seed":null"#), &manifests, &facts());
    let graph = |dsl: &str| compile(dsl).unwrap().graph;
    for (dsl, option) in [
        (scaled(""), scaled(r#", "fit_on_all": false"#)),
        (excluded(""), excluded(r#", "keep_in_oof": true"#)),
        (excluded(""), excluded(r#", "cascade_to_augmented": true"#)),
    ] {
        assert_eq!(graph(&dsl), graph(&option));
    }
    for (dsl, reason) in [
        (
            scaled(r#", "fit_on_all": true"#),
            "learns from the training rows only",
        ),
        (
            excluded(r#", "keep_in_oof": false"#),
            "the scores count every validation row",
        ),
        (
            excluded(r#", "cascade_to_augmented": false"#),
            "never trains by a copy",
        ),
    ] {
        let error = compile(&dsl).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}

/// A model on one feature, or a line on one column of the predictions of `branches`, by
/// hand: every level predicts rows that its models did not see.
enum Tree {
    Ridge(usize),
    Stack(Vec<Tree>, usize),
}

impl Tree {
    fn steps(&self) -> Vec<Value> {
        match self {
            Tree::Ridge(feature) => {
                vec![
                    json!({"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": 0.5}}}),
                ]
            }
            Tree::Stack(branches, column) => {
                let branches = branches.iter().map(Tree::steps).collect::<Vec<_>>();
                vec![
                    json!({ "branch": branches }),
                    json!({"merge": "predictions"}),
                    json!({"model": {"class": "toy:stack_mean", "params": {"column": column}}}),
                ]
            }
        }
    }

    fn dsl(&self) -> String {
        json!(self.steps()).to_string()
    }

    /// Two halves of the rows. The rows of each class are dealt in turn, the classes in
    /// the order of their first rows of all the data.
    fn halves(classes: &BTreeMap<SampleId, String>, rows: &[SampleId]) -> Halves {
        let mut order = Vec::new();
        for class in classes.values() {
            if !order.contains(&class) {
                order.push(class);
            }
        }
        let rank = |id: &SampleId| order.iter().position(|class| *class == &classes[id]);
        let mut rows = rows.to_vec();
        rows.sort_by_key(|id| ((!classes.is_empty()).then(|| rank(id)), id.clone()));
        [0, 1].map(|half| {
            let part = |held: bool| {
                let rows = rows.iter().enumerate();
                let rows = rows.filter(|(index, _)| (index % 2 == half) == held);
                rows.map(|(_, id)| id.clone()).collect()
            };
            (part(false), part(true))
        })
    }

    /// The columns that a final model reads: a prediction, the score of the second of two
    /// classes or the scores of every class, branch after branch.
    fn table(
        branches: &[Tree],
        classes: &BTreeMap<SampleId, String>,
        folds: &[(Vec<SampleId>, Vec<SampleId>)],
    ) -> Rows {
        let mut table = Rows::new();
        for (train, held) in folds {
            for branch in branches {
                for (id, row) in branch.predict(classes, train, held) {
                    let skip = usize::from(row.len() == 2);
                    table.entry(id).or_default().extend(&row[skip..]);
                }
            }
        }
        table
    }

    fn predict(
        &self,
        classes: &BTreeMap<SampleId, String>,
        rows: &[SampleId],
        new: &[SampleId],
    ) -> Rows {
        self.predict_from(classes, rows, new, &Self::halves(classes, rows))
    }

    /// `folds` give the predictions of `rows` that the final model learns from.
    fn predict_from(
        &self,
        classes: &BTreeMap<SampleId, String>,
        rows: &[SampleId],
        new: &[SampleId],
        folds: &[(Vec<SampleId>, Vec<SampleId>)],
    ) -> Rows {
        let (learned, read, column, alpha) = match self {
            Tree::Ridge(feature) => (features(), features(), *feature, 0.5),
            Tree::Stack(branches, column) => {
                let learned = Self::table(branches, classes, folds);
                assert!(learned
                    .values()
                    .all(|row| row.len() == learned[&rows[0]].len()));
                let read = Self::table(branches, classes, &[(rows.to_vec(), new.to_vec())]);
                (learned, read, *column, 0.0)
            }
        };
        if !classes.is_empty() {
            return class_scores(classes, (&learned, rows), (&read, new), column, alpha);
        }
        let line = Line::fit(&learned, rows, column, alpha);
        let new = new.iter();
        new.map(|id| (id.clone(), vec![line.predict(&read[id])]))
            .collect()
    }

    /// Every held-out prediction and every fit of the run, against the ones by hand.
    fn assert_run(&self, run: &Run, classes: &BTreeMap<SampleId, String>, partition: bool) {
        let last = run.request.graph.nodes.last().unwrap().id.to_string();
        let folds = materialized_folds(&run.request);
        let split = run.request.campaign.split_invocation.as_ref().unwrap();
        let ids = split.fold_set.as_ref().unwrap().folds.iter();
        let scores = run.lab.scores.lock().unwrap();
        let everyone = features().into_keys().collect::<Vec<_>>();
        let assert_rows = |left: &Rows, right: &Rows| {
            assert!(left.keys().eq(right.keys()));
            for (left, right) in left.values().zip(right.values()) {
                assert_eq!(left.len(), right.len());
                (left.iter().zip(right)).for_each(|(left, right)| assert_close(*left, *right));
            }
        };
        let oof = run.oof(0);
        for ((train, held), fold) in folds.iter().zip(ids) {
            let expected = self.predict(classes, train, held);
            if classes.is_empty() {
                held.iter()
                    .for_each(|id| assert_close(oof[id], expected[id][0]));
                continue;
            }
            let given = &scores[&(last.clone(), fold.fold_id.to_string())];
            assert_rows(given, &expected);
            for id in held {
                assert_eq!(oof[id], best_class(&expected[id]));
            }
        }
        let halves = Self::halves(classes, &everyone);
        let folds = if partition { &folds[..] } else { &halves[..] };
        // A stack in a branch learns, in the refit, from the same folds.
        let refit = self.refit(classes, &everyone, folds);
        if classes.is_empty() {
            let line = run.lab.lines.lock().unwrap()[&last];
            assert_same_line(line, refit.0);
        } else {
            let given = &scores[&(last, "refit".to_string())];
            assert_rows(given, &Self::one_score_each(classes, folds, self));
        }
    }

    fn refit(
        &self,
        classes: &BTreeMap<SampleId, String>,
        rows: &[SampleId],
        folds: &[(Vec<SampleId>, Vec<SampleId>)],
    ) -> (Line, Rows) {
        let Tree::Stack(branches, column) = self else {
            panic!("a stack")
        };
        let table = Self::table(branches, classes, folds);
        (Line::fit(&table, rows, *column, 0.0), table)
    }

    /// The toy final model of a refit predicts the table that it learned from.
    fn one_score_each(
        classes: &BTreeMap<SampleId, String>,
        folds: &[(Vec<SampleId>, Vec<SampleId>)],
        stack: &Tree,
    ) -> Rows {
        let rows = features().into_keys().collect::<Vec<_>>();
        let Tree::Stack(_, column) = stack else {
            panic!("a stack")
        };
        let table = stack.refit(classes, &rows, folds).1;
        class_scores(classes, (&table, &rows), (&table, &rows), *column, 0.0)
    }
}

/// The class of each row, by position.
fn classified(folds: &[FoldRows], names: [&str; 8]) -> TrainingDataFacts {
    let mut facts = declaring(folds);
    facts.task = TrainingTask::Classification;
    let names = names.iter().enumerate();
    facts.sample_classes = names
        .map(|(index, name)| (sample(index), name.to_string()))
        .collect();
    facts
}

const PAIRS: [FoldRows; 4] = [
    (&[2, 3, 4, 5, 6, 7], &[0, 1]),
    (&[0, 1, 4, 5, 6, 7], &[2, 3]),
    (&[0, 1, 2, 3, 6, 7], &[4, 5]),
    (&[0, 1, 2, 3, 4, 5], &[6, 7]),
];
/// The rows 3 and 7 are in no held-out part: the refit makes its own two folds.
const THREE_PAIRS: [FoldRows; 3] = [
    (&[2, 3, 4, 5, 6, 7], &[0, 1]),
    (&[0, 1, 3, 5, 6, 7], &[2, 4]),
    (&[0, 1, 2, 3, 4, 7], &[5, 6]),
];
const TWO_CLASSES: [&str; 8] = [
    "ripe", "green", "green", "ripe", "green", "ripe", "ripe", "green",
];
const THREE_CLASSES: [&str; 8] = ["mid", "low", "low", "top", "mid", "low", "mid", "top"];

#[test]
fn a_final_classifier_learns_from_probabilities_of_rows_that_its_branches_did_not_see() {
    for column in 0..2 {
        let stack = Tree::Stack(vec![Tree::Ridge(1), Tree::Ridge(0)], column);
        let facts = classified(&PAIRS, TWO_CLASSES);
        let run = train(declared(&stack.dsl(), &facts).unwrap(), &facts);
        stack.assert_run(&run, &facts.sample_classes, true);
    }
    let mut seen = Vec::new();
    for column in 0..6 {
        let stack = Tree::Stack(vec![Tree::Ridge(1), Tree::Ridge(0)], column);
        let facts = classified(&THREE_PAIRS, THREE_CLASSES);
        let run = train(declared(&stack.dsl(), &facts).unwrap(), &facts);
        stack.assert_run(&run, &facts.sample_classes, false);
        seen.push(format!("{:?}", run.lab.scores.lock().unwrap()));
        // Predictions of the held-out rows by a model that saw them are other ones.
        let (train_rows, held) = &materialized_folds(&run.request)[0];
        let own = [(train_rows.clone(), train_rows.clone())];
        let leaked = stack.predict_from(&facts.sample_classes, train_rows, held, &own);
        let right = stack.predict(&facts.sample_classes, train_rows, held);
        assert!((leaked[&held[0]][0] - right[&held[0]][0]).abs() > 1e-3);
    }
    assert_eq!(
        seen.iter().collect::<BTreeSet<_>>().len(),
        6,
        "one column each"
    );
}

#[test]
fn a_merge_of_classifiers_ranks_them_by_a_metric_of_their_probabilities() {
    let ridge = |feature: usize| json!({"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": 0.5}}});
    let facts = classified(&PAIRS, TWO_CLASSES);
    for (written, metric) in [("auc", "roc_auc"), ("log_loss", "log_loss")] {
        let best = json!({"branch": 0, "select": "best", "metric": written});
        let dsl = json!([
            {"branch": [[ridge(0), ridge(1)], [ridge(1)]]},
            {"merge": {"predictions": [best, {"branch": 1}]}},
            {"model": {"class": "toy:stack_mean", "params": {"column": 0}}}
        ]);
        let request = declared(&dsl.to_string(), &facts).unwrap();
        let text = serde_json::to_string(&request.graph).unwrap();
        assert!(text.contains(&format!(r#""metric":"{metric}""#)), "{text}");
    }
}

#[test]
fn a_weighted_mean_of_classifiers_counts_the_models_equally() {
    let facts = classified(&THREE_PAIRS, THREE_CLASSES);
    let request = |aggregate: &str| {
        let dsl = json!([
            {"branch": [["toy:ridge"], ["toy:scale", "toy:ridge"]]},
            {"merge": {"predictions": [
                {"branch": 0, "aggregate": aggregate},
                {"branch": 1, "aggregate": aggregate}
            ]}},
            {"model": {"class": "toy:stack_mean", "params": {"column": 0}}}
        ]);
        declared(&dsl.to_string(), &facts).unwrap()
    };
    let (weighted, mean) = (request("weighted_mean"), request("mean"));
    assert_eq!(weighted.graph, mean.graph);
    assert!(notices(&mean).is_empty());
    let [told] = &notices(&weighted)[..] else {
        panic!("{:?}", notices(&weighted));
    };
    assert!(told.contains("counts the models equally"), "{told}");
}

#[test]
fn other_names_of_the_classes_give_the_same_stack() {
    // The names sort in the other order: the scores of the class 0 are those of 2.
    let renamed = THREE_CLASSES.map(|name| match name {
        "low" => "9",
        "mid" => "5",
        _ => "1",
    });
    let run = |names, column| {
        let stack = Tree::Stack(vec![Tree::Ridge(1), Tree::Ridge(0)], column);
        let facts = classified(&THREE_PAIRS, names);
        train(declared(&stack.dsl(), &facts).unwrap(), &facts)
    };
    let (first, second) = (run(THREE_CLASSES, 1), run(renamed, 1));
    let rows = |run: &Run| {
        let fits = run.lab.fits.lock().unwrap();
        let fits = fits.iter().map(|(phase, _, fold, rows)| {
            let rows = rows.iter().collect::<BTreeSet<_>>();
            format!("{phase:?} {fold:?} {rows:?}")
        });
        fits.collect::<BTreeSet<_>>()
    };
    assert_eq!(rows(&first), rows(&second));
    for (id, code) in first.oof(0) {
        assert_eq!(code, 2.0 - second.oof(0)[&id]);
    }
}

#[test]
fn a_stack_of_classifiers_has_each_class_in_the_training_rows_of_its_inner_folds() {
    let stack = Tree::Stack(vec![Tree::Ridge(1), Tree::Ridge(0)], 0);
    let refused = |facts: &TrainingDataFacts, dsl: &str, reason: &str| {
        let request = declared(dsl, facts).unwrap();
        let error = try_train(request, facts).err().unwrap().to_string();
        assert!(error.contains(reason), "{error}");
        assert!(error.contains("a stack makes two inner folds"), "{error}");
    };
    let one = ["a", "a", "a", "b", "a", "b", "b", "a"];
    refused(
        &classified(&[(&[0, 1, 2, 3, 4], &[5, 6, 7])], one),
        &stack.dsl(),
        "has only one training row of class `b`",
    );
    refused(
        &classified(&[(&[0, 1, 2, 4], &[3, 5, 6, 7])], one),
        &stack.dsl(),
        "has no training row of class `b`",
    );
    // Three rows of a class are enough for one level and too few for two.
    let facts = classified(&PAIRS, ["a", "b", "a", "b", "a", "b", "a", "a"]);
    let run = train(declared(&stack.dsl(), &facts).unwrap(), &facts);
    stack.assert_run(&run, &facts.sample_classes, true);
    let nested = Tree::Stack(vec![stack, Tree::Ridge(0)], 0);
    refused(&facts, &nested.dsl(), "only one training row of class `b`");

    let grouped = |names| {
        let mut facts = classified(&PAIRS, names);
        set_relations(&mut facts, |index, record| {
            record.group_id = Some(GroupId::new(format!("g{}", index / 2)).unwrap());
        });
        facts
    };
    let stack = Tree::Stack(vec![Tree::Ridge(1), Tree::Ridge(0)], 1);
    let facts = grouped(["a", "b", "b", "a", "a", "b", "b", "a"]);
    let run = train(declared(&stack.dsl(), &facts).unwrap(), &facts);
    for (.., rows) in run.lab.fits.lock().unwrap().iter() {
        for pair in 0..4 {
            let pair = [sample(2 * pair), sample(2 * pair + 1)];
            assert_eq!(rows.contains(&pair[0]), rows.contains(&pair[1]), "{rows:?}");
        }
    }
    refused(
        &grouped(["a", "a", "b", "b", "a", "a", "b", "b"]),
        &stack.dsl(),
        "has only one group of class",
    );
}

#[test]
fn a_stack_in_a_branch_never_shows_a_model_the_rows_that_it_predicts() {
    let inner = || Tree::Stack(vec![Tree::Ridge(1), Tree::Ridge(0)], 1);
    let pairs = declaring(&PAIRS);
    for (facts, partition) in [(&pairs, true), (&declaring(&THREE_PAIRS), false)] {
        // A stack first, a stack after a model, and a stack of one stack.
        for stack in [
            Tree::Stack(vec![inner(), Tree::Ridge(1)], 0),
            Tree::Stack(vec![Tree::Ridge(1), inner()], 1),
            Tree::Stack(vec![inner()], 0),
        ] {
            let run = train(declared(&stack.dsl(), facts).unwrap(), facts);
            stack.assert_run(&run, &facts.sample_classes, partition);
            // Predictions of rows that the branch models saw give another final model.
            let (rows, held) = &materialized_folds(&run.request)[0];
            let own = [(rows.clone(), rows.clone())];
            let none = BTreeMap::new();
            let leaked = stack.predict_from(&none, rows, held, &own);
            assert!((leaked[&held[0]][0] - run.oof(0)[&held[0]]).abs() > 1e-3);
        }
    }
    // Six rows, then three, then one.
    let three = Tree::Stack(vec![Tree::Stack(vec![inner()], 0)], 0);
    let error = try_train(declared(&three.dsl(), &pairs).unwrap(), &pairs);
    let error = error.err().unwrap().to_string();
    assert!(error.contains("two inner folds at each level"), "{error}");

    // A second merge and model on the only model before them.
    let mut chain = inner().steps();
    let last = json!({"model": {"class": "toy:stack_mean", "params": {"column": 0}}});
    chain.extend([json!({"merge": "predictions"}), last]);
    let run = train(declared(&json!(chain).to_string(), &pairs).unwrap(), &pairs);
    Tree::Stack(vec![inner()], 0).assert_run(&run, &BTreeMap::new(), true);
    let mean = json!([{"branch": [inner().steps(), Tree::Ridge(1).steps()]}, {"merge": "mean"}]);
    let error = compile_sites(&mean.to_string(), &pairs).unwrap_err();
    let error = error.to_string();
    assert!(
        error.contains("a mean reads one or more models in each branch"),
        "{error}"
    );

    // The folds of the inner stack stay in the training rows of the folds of the outer one.
    let stack = Tree::Stack(vec![Tree::Ridge(1), inner()], 1);
    let run = train(declared(&stack.dsl(), &pairs).unwrap(), &pairs);
    let moved = try_train_with(run.request.clone(), &pairs, &[0], None).unwrap();
    // The row 0 has other values: the prediction of the row 1, held out with it, stays.
    assert_eq!(run.oof(0)[&sample(1)], moved.oof(0)[&sample(1)]);
    assert_ne!(run.oof(0)[&sample(2)], moved.oof(0)[&sample(2)]);
}

/// Two ridges on the features 0 and 1, and the mean of their predictions.
fn mean_of_two(merge: serde_json::Value) -> serde_json::Value {
    let ridge = |feature: usize| {
        json!({"model": {"class": "toy:ridge",
        "params": {"feature": feature, "alpha": 0.0}}})
    };
    json!([{"branch": {"b": [ridge(0)], "a": [ridge(1)]}}, {"merge": merge}])
}

#[test]
fn an_average_gives_the_mean_of_the_models_of_its_branches() {
    let folds = alternating();
    let first = expected_oof(&config(false, 0, 0.0), &folds);
    let second = expected_oof(&config(false, 1, 0.0), &folds);
    let mean = |id: &SampleId| (first[id] + second[id]) / 2.0;
    let mean = first.keys().map(|id| (id.clone(), mean(id)));
    let mean = mean.collect::<BTreeMap<_, _>>();
    assert!((rmse(&mean) - rmse(&first)).abs() > 1e-3);
    for merge in [
        json!("mean"),
        json!("average"),
        json!({"mode": "mean"}),
        json!({"predictions": "all", "aggregate": "mean"}),
    ] {
        let dsl = mean_of_two(merge).to_string();
        let run = train(compile_sites(&dsl, &facts()).unwrap(), &facts());
        assert_same_oof(&run.oof(0), &mean);
        assert_close(run.scores()[run.variants()[0].as_str()], rmse(&mean));
        // Two fits in each fold and two in the refit: the average fits nothing.
        let graph = &run.outcome.effective_plan.graph_plan.graph;
        let models = graph.nodes.iter();
        let models = models.filter(|node| node.kind == NodeKind::Model);
        assert_eq!(models.count(), 2);
        let states = &run.outcome.execution_bundle.refit_artifacts;
        assert_eq!(states.len(), 2);
        let output = &run.outcome.outputs[0];
        assert!(output.binding.node_id.as_str().starts_with("merge:"));
        // Without a test row, the outputs are the predictions of the two final models.
        let everyone = features().into_keys().collect::<Vec<_>>();
        let whole: Folds = vec![(everyone.clone(), everyone)];
        let last = |feature| expected_oof(&config(false, feature, 0.0), &whole);
        let (first, second) = (last(0), last(1));
        let block = &output.predictions[0];
        for (id, value) in block.sample_ids.iter().zip(&block.values) {
            assert_close(value[0], (first[id] + second[id]) / 2.0);
        }
        assert_eq!(block.sample_ids.len(), 8);
    }
}

/// A branch can have several models. A model before the branch is another final model.
#[test]
fn an_average_counts_each_model_of_its_branches_once() {
    let ridge = |feature: usize, alpha: f64| {
        json!({"model": {"class": "toy:ridge",
        "params": {"feature": feature, "alpha": alpha}}})
    };
    let oof = |dsl: serde_json::Value, ordinal: usize| {
        let request = compile_sites(&dsl.to_string(), &facts()).unwrap();
        train(request, &facts()).oof(ordinal)
    };
    let mean = |models: &[serde_json::Value]| {
        let models = models.iter().map(|steps| oof(steps.clone(), 0));
        let models = models.collect::<Vec<_>>();
        let ids = models[0].keys();
        let of = |id: &SampleId| models.iter().map(|oof| oof[id]).sum::<f64>();
        ids.map(|id| (id.clone(), of(id) / models.len() as f64))
            .collect::<BTreeMap<_, _>>()
    };
    let (first, second, third) = (ridge(0, 0.0), ridge(1, 1.0), ridge(1, 0.0));
    let three = json!([{"branch": [[first, "toy:scale", second], [third]]}, {"merge": "mean"}]);
    let alone = [json!([first]), json!(["toy:scale", second]), json!([third])];
    assert_same_oof(&oof(three.clone(), 0), &mean(&alone));

    let nested = json!([{"branch": [[[first, "toy:scale", second]], [third]]}, {"merge": "mean"}]);
    assert_same_oof(&oof(nested, 0), &mean(&alone));

    let both = json!([ridge(0, 1.0), three[0], three[1]]);
    assert_same_oof(&oof(both.clone(), 0), &oof(json!([ridge(0, 1.0)]), 0));
    assert_same_oof(&oof(both, 1), &mean(&alone));
}

#[test]
fn an_average_competes_with_a_single_model() {
    let mean = mean_of_two(json!("mean"));
    let single = json!({"model": {"class": "toy:ridge", "params": {"feature": 0, "alpha": 1.0}}});
    let choice = json!([{"_or_": [single, mean]}]).to_string();
    let run = train(compile_sites(&choice, &facts()).unwrap(), &facts());
    let alone = train(
        compile_sites(&mean.to_string(), &facts()).unwrap(),
        &facts(),
    );
    assert_same_oof(&run.oof(1), &alone.oof(0));
    assert_same_oof(
        &run.oof(0),
        &expected_oof(&config(false, 0, 1.0), &alternating()),
    );
    let scores = run.scores();
    let score = |ordinal: usize| scores[run.variants()[ordinal].as_str()];
    let best = usize::from(score(1) < score(0));
    assert_eq!(run.selected_ordinal(), best);
}

#[test]
fn a_model_after_an_average_reads_the_average() {
    let two = mean_of_two(json!("mean"))[0].clone();
    let last = json!({"model": "toy:stack_mean"});
    let oof = |merge: serde_json::Value| {
        let dsl = json!([two, {"merge": merge}, last]).to_string();
        train(compile_sites(&dsl, &facts()).unwrap(), &facts()).oof(0)
    };
    let expected = oof(json!({"predictions": [{"aggregate": "mean"}]}));
    assert_same_oof(&oof(json!("mean")), &expected);
    let written = json!({"predictions": "all", "aggregate": "mean"});
    assert_same_oof(&oof(written), &expected);
}

#[test]
fn averages_that_cannot_run_are_refused() {
    let ridge = || json!({"model": "toy:ridge"});
    let mean = || json!({"merge": "mean"});
    let two = || json!({"branch": [[ridge()], ["toy:scale", ridge()]]});
    let ends = "the mean of the branches ends a recipe";
    let reads = "a mean reads one or more models in each branch";
    let write = "write `mean`, or a model after `merge: predictions`";
    let last = json!({"model": "toy:stack_mean"});
    let by_site: serde_json::Value = serde_json::from_str(&by_site(r#"["toy:ridge"]"#)).unwrap();
    for (dsl, reason) in [
        (json!([two(), mean(), "toy:scale", last]), ends),
        (
            json!([{"branch": [[two(), mean()], [ridge()]]}, {"merge": "predictions"}, last]),
            ends,
        ),
        (
            json!([{"branch": [["toy:scale"], [ridge()]]}, mean()]),
            reads,
        ),
        (json!([ridge(), mean()]), reads),
        (
            json!([by_site, mean()]),
            "the models of the groups end the recipe",
        ),
        (
            json!([two(), {"merge": "mean", "include_original": true}]),
            reads,
        ),
        (json!([two(), {"merge": "weighted_mean"}]), write),
        (
            json!([two(), {"merge": "proba_mean"}]),
            "a regression has no class probabilities",
        ),
        (
            json!([two(), {"merge": {"predictions": "all", "aggregate": "weighted_mean"}}]),
            write,
        ),
        (
            json!([two(), {"merge": {"predictions": [0], "aggregate": "mean"}}]),
            "merge mode `mean` does not read this `predictions` value",
        ),
        (
            json!([two(), {"merge": {"predictions": "all", "aggregate": "concat"}}]),
            "merge mode `predictions` does not read this `aggregate` value",
        ),
        (
            json!([two(), {"merge": {"features": "all", "aggregate": "mean"}}]),
            "merge mode `features` does not read this `aggregate` value",
        ),
    ] {
        let error = compile_sites(&dsl.to_string(), &sites(SITES));
        let error = error.unwrap_err().to_string();
        assert!(error.contains(reason), "{dsl}: {error}");
    }
}

#[test]
fn an_average_of_classifiers_is_the_class_of_their_mean_probabilities() {
    let ridge = |feature: usize| json!([{"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": 0.0, "softmax": true}}}]);
    for (folds, names) in [(&PAIRS[..], TWO_CLASSES), (&THREE_PAIRS, THREE_CLASSES)] {
        let facts = classified(folds, names);
        let classes = &facts.sample_classes;
        for merge in ["mean", "proba_mean"] {
            let dsl = json!([{"branch": [ridge(0), ridge(1)]}, {"merge": merge}]).to_string();
            let run = train(compile_sites(&dsl, &facts).unwrap(), &facts);
            let (x, oof) = (features(), run.oof(0));
            for (rows, held) in materialized_folds(&run.request) {
                let scores = [0, 1].map(|feature| {
                    let mut scores = class_scores(classes, (&x, &rows), (&x, &held), feature, 0.0);
                    scores.values_mut().for_each(|row| softmax(row));
                    scores
                });
                for id in &held {
                    let sum = scores[0][id].iter().zip(&scores[1][id]);
                    let sum = sum.map(|(left, right)| left + right).collect::<Vec<_>>();
                    assert_eq!(oof[id], best_class(&sum));
                }
            }
        }
    }
}

#[test]
fn a_stacked_survivor_competes_with_a_single_model() {
    let request = compile(
        r#"[{"_or_": [
            {"model": {"class": "toy:ridge", "params": {"feature": 0, "alpha": 1.0}}},
            [
                {"branch": [
                    [{"model": {"class": "toy:ridge", "params": {"feature": 0, "alpha": 0.0}}}],
                    [{"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 0.0}}}]
                ]},
                {"merge": "predictions"},
                {"model": "toy:stack_mean"}
            ]
        ]}]"#,
    )
    .unwrap();
    let run = train(request, &facts());
    let folds = alternating();
    assert_same_oof(&run.oof(0), &expected_oof(&config(false, 0, 1.0), &folds));
    let first = expected_oof(&config(false, 0, 0.0), &folds);
    let second = expected_oof(&config(false, 1, 0.0), &folds);
    let stacked = first
        .iter()
        .map(|(id, value)| (id.clone(), (value + second[id]) / 2.0))
        .collect::<BTreeMap<_, _>>();
    let scores = run.scores();
    assert_close(scores[run.variants()[1].as_str()], rmse(&stacked));
    assert_eq!(run.selected_ordinal(), 1);
}

/// Two splitters before the models have one role each.
#[test]
fn the_first_of_two_splitters_is_for_the_test_rows() {
    let [one, two] = ["toy:holdout", "toy:blocks"].map(|class| json!({"split": class}));
    let (scale, ridge) = (json!("toy:scale"), json!({"model": "toy:ridge"}));
    let read = |dsl: serde_json::Value| recipe(&dsl.to_string(), r#""seed":null"#);
    let both = read(json!([scale, one, scale, two, ridge]));
    let needs = both.host_needs().unwrap();
    assert_eq!(needs.test_split, Some(one.clone()));
    assert_eq!(needs.split, Some(two.clone()));
    assert!(!needs.compares);
    let alone = both.without_fold_split().unwrap().host_needs().unwrap();
    assert_eq!((alone.test_split, alone.split), (None, Some(one.clone())));
    // A splitter for each model gives other folds to the second one.
    for dsl in [
        json!([one, ridge]),
        json!([one, ridge, two, ridge]),
        json!([one, one, two, ridge]),
    ] {
        let needs = read(dsl).host_needs().unwrap();
        assert_eq!((needs.test_split, needs.split), (None, Some(one.clone())));
    }
    let choice = json!([one, {"_or_": [scale, null]}, ridge]);
    assert!(read(choice).host_needs().unwrap().compares);
}

#[test]
fn grouped_samples_need_folds_that_keep_the_groups_together() {
    let model = r#"[{"model": "toy:ridge"}]"#;
    let mut facts = facts();
    set_relations(&mut facts, |index, record| {
        record.group_id = Some(GroupId::new(format!("g{}", index / 2)).unwrap());
    });
    let build = |facts: &TrainingDataFacts| {
        compile_training_request(&recipe(model, r#""seed":null"#), &manifests(), facts)
    };
    // Without folds, the groups alternate as the samples do.
    let request = build(&facts).unwrap();
    assert_eq!(request.campaign.leakage_policy.split_unit, SplitUnit::Group);
    let folds = materialized_folds(&request);
    let ids = |rows: [usize; 4]| rows.map(|row| sample(row).to_string()).to_vec();
    let validation = folds.iter().map(|(_, validation)| {
        let ids = validation.iter().map(ToString::to_string);
        ids.collect::<Vec<_>>()
    });
    assert_eq!(
        validation.collect::<Vec<_>>(),
        [ids([0, 1, 4, 5]), ids([2, 3, 6, 7])]
    );
    let run = train(request, &facts);
    assert_run_is_sound(&run, &[config(false, 1, 0.0)], &folds);
    // One group cannot be on both sides.
    let mut one = facts.clone();
    set_relations(&mut one, |_, record| {
        record.group_id = Some(GroupId::new("g").unwrap());
    });
    let error = build(&one).unwrap_err().to_string();
    assert!(error.contains("whose samples stay together: 1"), "{error}");
    let fold = |train: [usize; 4], validation: [usize; 4]| SplitFoldIndices {
        train: train.to_vec(),
        validation: validation.to_vec(),
        repetition: 0,
    };
    // Samples 0 and 1 are one group.
    facts.declared_folds = vec![
        fold([0, 2, 4, 6], [1, 3, 5, 7]),
        fold([1, 3, 5, 7], [0, 2, 4, 6]),
    ];
    assert!(build(&facts).is_err(), "a group crosses the folds");
    facts.declared_folds = vec![
        fold([0, 1, 2, 3], [4, 5, 6, 7]),
        fold([4, 5, 6, 7], [0, 1, 2, 3]),
    ];
    let request = build(&facts).unwrap();
    assert_eq!(request.campaign.leakage_policy.split_unit, SplitUnit::Group);
    let folds = materialized_folds(&request);
    let run = train(request, &facts);
    assert_run_is_sound(&run, &[config(false, 1, 0.0)], &folds);
}

#[test]
fn repeated_units_stay_together_with_or_without_groups() {
    for grouped in [false, true] {
        // Samples 0 and 1 come from one unit; every declared group is alone.
        let mut facts = facts();
        set_relations(&mut facts, |index, record| {
            record.metadata.insert(
                "independent_unit_id".into(),
                json!(format!("u{}", index.max(1))),
            );
            record.group_id = grouped.then(|| GroupId::new(format!("g{index}")).unwrap());
        });
        let build = |facts: &TrainingDataFacts| {
            compile_training_request(
                &recipe(r#"[{"model": "toy:ridge"}]"#, r#""seed":null"#),
                &manifests(),
                facts,
            )
        };
        let request = build(&facts).unwrap();
        let folds = materialized_folds(&request);
        let together = |rows: &[SampleId]| rows.contains(&sample(0)) == rows.contains(&sample(1));
        assert!(folds.iter().all(|(train, _)| together(train)));
        let run = train(request, &facts);
        assert_run_is_sound(&run, &[config(false, 1, 0.0)], &folds);
        let split = |validation: [usize; 4]| SplitFoldIndices {
            train: (0..8).filter(|row| !validation.contains(row)).collect(),
            validation: validation.to_vec(),
            repetition: 0,
        };
        facts.declared_folds = vec![split([0, 2, 4, 6]), split([1, 3, 5, 7])];
        assert!(build(&facts).is_err(), "the unit crosses the folds");
        facts.declared_folds = vec![split([0, 1, 4, 6]), split([2, 3, 5, 7])];
        let request = build(&facts).unwrap();
        let folds = materialized_folds(&request);
        let run = train(request, &facts);
        assert_run_is_sound(&run, &[config(false, 1, 0.0)], &folds);
    }
}

#[test]
fn an_attested_test_cohort_is_predicted_only_after_the_refit() {
    let mut facts = facts();
    let without =
        compile_training_request(&recipe(SWEEP, r#""seed":null"#), &manifests(), &facts).unwrap();
    let held_out: Relations = serde_json::from_value(json!({"records": [
        {"observation_id": "t0", "sample_id": "t0", "tags": ["partition:test"]}
    ]}))
    .unwrap();
    let cohort = PredictCohort::from_relations(
        PredictCohortRole::ExternalTest,
        held_out,
        vec!["protein".into()],
        "3".repeat(64),
        Some("4".repeat(64)),
    )
    .unwrap();
    facts.envelope.schema_version = 2;
    facts.envelope.predict_cohort = Some(cohort.clone());
    let request =
        compile_training_request(&recipe(SWEEP, r#""seed":null"#), &manifests(), &facts).unwrap();
    assert!(request
        .campaign
        .data_bindings
        .values()
        .flatten()
        .all(|binding| binding.view_policy.include_refit_test_view));
    assert_eq!(
        request.campaign.metadata["external_test_cohort_fingerprint"],
        json!(cohort.cohort_fingerprint)
    );
    // The test rows change neither the folds nor the selection.
    assert_eq!(request.options, without.options);
    assert_eq!(
        request.campaign.split_invocation,
        without.campaign.split_invocation
    );
    assert!(without
        .campaign
        .data_bindings
        .values()
        .flatten()
        .all(|binding| !binding.view_policy.include_refit_test_view));
}

#[test]
fn cohorts_with_other_rows_are_refused() {
    let build = |edit: &dyn Fn(usize, &mut SampleRelation)| {
        let mut facts = facts();
        set_relations(&mut facts, edit);
        compile_training_request(
            &recipe(r#"[{"model": "toy:ridge"}]"#, r#""seed":null"#),
            &manifests(),
            &facts,
        )
        .unwrap_err()
        .to_string()
    };
    let test_row = build(&|index, record| {
        if index == 3 {
            record.tags = vec!["partition:test".into()];
        }
    });
    assert!(test_row.contains("not a train-partition row"), "{test_row}");
    let excluded = build(&|index, record| record.excluded = index == 3);
    assert!(excluded.contains("augmented or excluded"), "{excluded}");
    let repeated = build(&|index, record| {
        if index == 3 {
            record.sample_id = sample(2);
        }
    });
    assert!(repeated.contains("one relation per sample"), "{repeated}");
}

#[test]
fn unrepresentable_recipes_are_refused_with_their_location() {
    let ridge = r#"{"model": "toy:ridge"}"#;
    let refused = [
        // A seed or a split cannot differ between survivors.
        (
            format!(r#"{{"root_seed": {{"_or_": [1, 2]}}, "pipeline": [{ridge}]}}"#),
            "survivor[1]",
            "generation",
        ),
        (
            format!(r#"[{{"split": "toy:blocks", "block": {{"_or_": [1, 2]}}}}, {ridge}]"#),
            "survivor[1]",
            "split",
        ),
        // The split controller would not see the scaled rows.
        (
            format!(r#"["toy:scale", {{"split": "toy:blocks", "block": 2}}, {ridge}]"#),
            "dsl",
            "split",
        ),
        (
            format!(r#"[{{"split": "toy:unknown"}}, {ridge}]"#),
            "dsl",
            "split",
        ),
        // The registry, not the spelling of the name, decides the role.
        (
            format!(r#"["other:scale", {ridge}]"#),
            "dsl.steps[0]",
            "other:scale",
        ),
        (
            r#"[{"model": {"class": "toy:ridge", "params": {}, "alhpa": 1}}]"#.into(),
            "dsl.steps[0]",
            "alhpa",
        ),
        (
            r#"[{"model": "toy:ridge", "params": {"method_id": "scale"}}]"#.into(),
            "dsl.steps[0]",
            "method_id",
        ),
        (
            r#"[{"model": "toy:ridge", "finetune_params": {"n_trials": 5}}]"#.into(),
            "dsl.pipeline[0]",
            "finetune_params",
        ),
        (
            r#"[{"model": "toy:ridge", "tuning": {"n_trials": 5}}]"#.into(),
            "dsl.steps[0]",
            "tuning",
        ),
        (
            format!(r#"[{{"sources": ["mir"]}}, {ridge}]"#),
            "dsl",
            "sources",
        ),
        // A key that nothing reads, in each place where a recipe may hold one.
        (
            format!(r#"[{{"sample_filter": "toy:scale", "parmas": {{"limit": 2}}}}, {ridge}]"#),
            "dsl.pipeline[0]",
            "parmas",
        ),
        (
            r#"[{"model": "toy:ridge", "params": [5]}]"#.into(),
            "dsl.pipeline[0]",
            "params",
        ),
        (
            format!(r#"{{"pipeline": [{ridge}], "root_sed": 3}}"#),
            "dsl.$",
            "root_sed",
        ),
        (
            r#"{"id": "c", "steps": [{"kind": "model", "id": "model:a", "operator": "toy:ridge", "parms": {"alpha": 1.0}}]}"#
                .into(),
            "dsl.steps[0]",
            "parms",
        ),
        (
            r#"["toy:scale", {"kind": "model", "id": "model:a", "operator": "toy:ridge", "parms": {"alpha": 1.0}}]"#
                .into(),
            "dsl[1]",
            "parms",
        ),
        // Canonical DSL: a structural sweep.
        (
            r#"{"id": "c", "steps": [{"kind": "model", "id": "model:a", "operator": "toy:ridge",
                "param_generators": [{"kind": "or", "param": "alpha", "values": [1.0, 2.0]}]}]}"#
                .into(),
            "dsl.steps[0]",
            "variants",
        ),
    ];
    for (dsl, path, key) in refused {
        match compile(&dsl) {
            Err(DagMlError::TrainingRecipeRefused(refusal)) => {
                assert_eq!(
                    (refusal.path.as_str(), refusal.key.as_str()),
                    (path, key),
                    "{dsl}"
                );
            }
            other => panic!("{dsl} gave {:?}", other.map(|request| request.request_id)),
        }
    }
    let error = compile_training_request(
        &recipe(ridge, r#""seed":null"#),
        &manifests(),
        &TrainingDataFacts {
            task: TrainingTask::Classification,
            targets: vec![],
            ..facts()
        },
    )
    .unwrap_err();
    assert_eq!(error.category(), "validation");
}

/// A host may try another engine only for a recipe that is not supported yet.
#[test]
fn a_refusal_says_whether_the_recipe_is_wrong_or_not_supported_yet() {
    let ridge = r#"{"model": "toy:ridge"}"#;
    for (dsl, unsupported) in [
        (
            r#"[{"model": "toy:ridge", "finetune_params": {"model_params": {"l2": [1, 2]}, "timeout": 60}}]"#
                .into(),
            true,
        ),
        (
            format!(r#"[{{"split": "toy:folds"}}, {{"split": "toy:folds"}}, {ridge}]"#),
            true,
        ),
        (
            format!(r#"[{{"split": "toy:folds", "group_by": "site"}}, {ridge}]"#),
            false,
        ),
        (r#"[{"model": "toy:no_such_model"}]"#.into(), false),
        (
            format!(r#"[{ridge}, {{"y_processing": "toy:scale"}}]"#),
            false,
        ),
    ] {
        let error = compile(&dsl).unwrap_err();
        assert_eq!(error.is_unsupported(), unsupported, "{dsl}: {error}");
    }
}

/// A canonical or a compatible recipe whose split gives its folds: two folds, or
/// one that holds out the samples 6 and 7.
fn given_folds(canonical: bool, holdout: bool) -> Value {
    let ids = |range: std::ops::Range<usize>| range.map(sample).collect::<Vec<_>>();
    let fold = |id: &str, train: Vec<SampleId>, validation: Vec<SampleId>| json!({"fold_id": id, "train_sample_ids": train, "validation_sample_ids": validation});
    let folds = if holdout {
        vec![fold("fold:a", ids(0..6), ids(6..8))]
    } else {
        vec![
            fold("fold:a", ids(4..8), ids(0..4)),
            fold("fold:b", ids(0..4), ids(4..8)),
        ]
    };
    let split = json!({
        "id": "split:given", "params": {"kind": "precomputed"},
        "fold_set": {"id": "folds:given", "sample_ids": ids(0..8), "folds": folds}
    });
    if canonical {
        json!({"id": "c", "split_invocation": split,
               "steps": [{"kind": "model", "id": "model:a", "operator": "toy:ridge"}]})
    } else {
        json!({"split_invocation": split, "pipeline": [{"model": "toy:ridge"}]})
    }
}

/// `split_invocation` reads `refit_scope`, and its `fold_set` reads `partition_mode` and
/// `train_exclusion`. Elsewhere the run would not follow the declared value.
#[test]
fn split_settings_are_refused_where_nothing_reads_them() {
    let refusal = |dsl: &Value| match compile(&dsl.to_string()) {
        Err(DagMlError::TrainingRecipeRefused(refusal)) => refusal,
        other => panic!("{dsl} gave {:?}", other.map(|request| request.request_id)),
    };
    let split = "/split_invocation";
    let fold_set = "/split_invocation/fold_set";
    let params = "/split_invocation/params";
    for canonical in [true, false] {
        let root = if canonical { "dsl" } else { "dsl.$" };
        for (object, key, value, path) in [
            ("", "refit_scope", "holdout_train", root),
            ("", "partition_mode", "resampled", root),
            ("", "train_exclusion", "fold_local", root),
            (split, "partition_mode", "resampled", "dsl.split_invocation"),
            (
                split,
                "train_exclusion",
                "fold_local",
                "dsl.split_invocation",
            ),
            (
                fold_set,
                "refit_scope",
                "holdout_train",
                "dsl.split_invocation.fold_set",
            ),
            // Given folds leave no split controller to read the parameters.
            (params, "refit_scope", "holdout_train", "dsl.split"),
            // A default value does not make the place right.
            ("", "refit_scope", "full_train", root),
            (split, "partition_mode", "partition", "dsl.split_invocation"),
            (
                split,
                "train_exclusion",
                "relations",
                "dsl.split_invocation",
            ),
            // A misspelled key in the right place.
            (split, "refit_scop", "holdout_train", "dsl.split_invocation"),
        ] {
            let mut dsl = given_folds(canonical, false);
            dsl.pointer_mut(object).unwrap()[key] = json!(value);
            let refusal = refusal(&dsl);
            assert_eq!(
                (refusal.path.as_str(), refusal.key.as_str()),
                (path, key),
                "{dsl}"
            );
        }
    }

    let mut on_a_step = given_folds(true, false);
    on_a_step["steps"][0]["refit_scope"] = json!("holdout_train");
    assert_eq!(refusal(&on_a_step).path, "dsl.steps[0]");

    let folds = given_folds(true, false)["split_invocation"]["fold_set"].take();
    let mut beside = json!([
        {"split": {"kind": "precomputed"}, "fold_set": folds, "refit_scope": "holdout_train"},
        {"model": "toy:ridge"}
    ]);
    assert_eq!(refusal(&beside).path, "dsl.split");
    beside[0]["fold_set"]["refit_scope"] = beside[0]["refit_scope"].take();
    assert_eq!(refusal(&beside).path, "dsl[0].fold_set");

    let mut at_the_root = given_folds(true, false);
    at_the_root["refit_scope"] = json!("holdout_train");
    assert_eq!(
        compile(&at_the_root.to_string()).unwrap_err().to_string(),
        "training recipe refused at `dsl` key `refit_scope`: nothing reads the value \
         \"holdout_train\" here; the key belongs in `split_invocation`"
    );
}

/// The canonical form refuses the same keys. A compatible recipe lost them without a message.
#[test]
fn unread_keys_in_the_policies_and_splits_of_a_compatible_recipe_are_refused() {
    let refused = |dsl: &Value, path: &str, key: &str| match compile(&dsl.to_string()) {
        Err(DagMlError::TrainingRecipeRefused(refusal)) => {
            assert_eq!(
                (refusal.path.as_str(), refusal.key.as_str()),
                (path, key),
                "{dsl}"
            );
            refusal.detail
        }
        other => panic!("{dsl} gave {:?}", other.map(|request| request.request_id)),
    };
    let policies = [
        ("leakage_policy", json!({"split_unit": "sample"})),
        ("aggregation_policy", json!({"aggregation_level": "sample"})),
        ("input", json!({"description": "spectra"})),
        ("output", json!({"description": "protein"})),
        ("inner_cv", json!({"kind": "kfold", "n_splits": 2})),
    ];
    for (object, value) in &policies {
        for (key, unread) in [
            ("refit_scope", "holdout_train"),
            ("partition_mode", "resampled"),
            ("train_exclusion", "fold_local"),
            ("selection_metric_levl", "group"),
        ] {
            let mut dsl = given_folds(false, false);
            dsl[*object] = value.clone();
            dsl[*object][key] = json!(unread);
            refused(&dsl, &format!("dsl.{object}"), key);
        }
    }

    // Two splits, one of which gives the folds: no controller reads their parameters.
    let mut folds = given_folds(false, false)["split_invocation"]["fold_set"].take();
    folds["partition_mode"] = json!("resampled");
    folds["folds"][0]["metadata"] = json!({"refit_scope": "free text"});
    let chain = json!([
        {"split": "precomputed", "fold_set": folds},
        {"split": "toy:blocks", "block": 2},
        {"model": "toy:ridge"}
    ]);
    let split = compile(&chain.to_string())
        .unwrap()
        .campaign
        .into_value()
        .split_invocation
        .unwrap();
    assert_eq!(
        split.fold_set.unwrap().partition_mode,
        FoldPartitionMode::Resampled
    );
    for index in [0_usize, 1] {
        let mut dsl = chain.clone();
        dsl[index]["refit_scope"] = json!("holdout_train");
        let path = format!("dsl.split.compat_split_chain[{index}].params");
        assert_eq!(
            refused(&dsl, &path, "refit_scope"),
            "nothing reads the value \"holdout_train\" here; the key belongs in `split_invocation`"
        );
    }
    let mut misspelled = chain.clone();
    misspelled[1]["leakage_policy"] = json!({"split_unt": "group"});
    refused(&misspelled, "dsl[1].leakage_policy", "split_unt");

    // One level deeper than the parameters of the split.
    for canonical in [true, false] {
        let mut nested = given_folds(canonical, false);
        nested["split_invocation"]["params"]["params"] = json!({"refit_scope": "holdout_train"});
        refused(&nested, "dsl.split.params", "refit_scope");
    }

    // The known keys and comments stay accepted. An unknown key is refused with an empty value too.
    let mut accepted = given_folds(false, false);
    for (object, value) in &policies[..4] {
        accepted[*object] = value.clone();
        accepted[*object]["_comment"] = json!("free text");
        for (key, empty) in [("refit_scope", Value::Null), ("other", json!(false))] {
            let mut dsl = accepted.clone();
            dsl[*object][key] = empty;
            refused(&dsl, &format!("dsl.{object}"), key);
        }
    }
    accepted["metadata"] = json!({"refit_scope": "free text"});
    accepted["campaign_metadata"] =
        json!({"partition_mode": "free text", "leakage_policy": {"note": "free text"}});
    accepted["_comment"] = json!({"leakage_policy": {"note": "free text"}});
    compile(&accepted.to_string()).unwrap();
}

#[test]
fn split_settings_are_kept_where_the_split_reads_them() {
    let split = |dsl: &Value| {
        let request = compile(&dsl.to_string()).unwrap();
        request.campaign.into_value().split_invocation.unwrap()
    };
    for canonical in [true, false] {
        let mut holdout = given_folds(canonical, true);
        holdout["split_invocation"]["refit_scope"] = json!("holdout_train");
        holdout["split_invocation"]["fold_set"]["partition_mode"] = json!("resampled");
        let holdout = split(&holdout);
        assert_eq!(holdout.refit_scope, RefitScope::HoldoutTrain);
        assert_eq!(
            holdout.refit_sample_ids().unwrap(),
            (0..6).map(sample).collect::<Vec<_>>()
        );
        let folds = holdout.fold_set.unwrap();
        assert_eq!(folds.partition_mode, FoldPartitionMode::Resampled);

        let mut fold_local = given_folds(canonical, false);
        fold_local["split_invocation"]["fold_set"]["train_exclusion"] = json!("fold_local");
        let folds = split(&fold_local).fold_set.unwrap();
        assert_eq!(folds.train_exclusion, FoldTrainExclusion::FoldLocal);

        // The types do not write these defaults back.
        let plain = given_folds(canonical, false);
        let mut written = plain.clone();
        written["split_invocation"]["refit_scope"] = json!("full_train");
        written["split_invocation"]["fold_set"]["partition_mode"] = json!("partition");
        written["split_invocation"]["fold_set"]["train_exclusion"] = json!("relations");
        assert_eq!(split(&written), split(&plain));
    }
}

#[test]
fn a_split_wins_over_the_declared_folds_and_a_notice_says_so() {
    let dsl = r#"[{"split": "toy:blocks", "params": {"block": 2}}, {"model": "toy:ridge"}]"#;
    let with = declaring(&[
        (&[0, 1, 2, 3], &[4, 5, 6, 7]),
        (&[4, 5, 6, 7], &[0, 1, 2, 3]),
    ]);
    let request = declared(dsl, &with).unwrap();
    assert_eq!(
        notices(&request),
        ["The 2 folds of the dataset are not used: the splitter of the recipe decides."]
    );
    let (run, plain) = (
        train(request, &with),
        train(compile(dsl).unwrap(), &facts()),
    );
    assert_eq!(materialized_folds(&run.request).len(), 4);
    assert_eq!(
        materialized_folds(&run.request),
        materialized_folds(&plain.request)
    );
    assert_same_oof(&run.oof(0), &plain.oof(0));
}

#[test]
fn the_final_model_does_not_learn_from_a_declared_holdout() {
    let mut facts = declaring(&[(&[0, 2, 3, 5, 6], &[1, 4, 7])]);
    facts.refit_scope = RefitScope::HoldoutTrain;
    let run = train(declared(SWEEP, &facts).unwrap(), &facts);
    let fits = run.lab.fits.lock().unwrap();
    let last = fits.iter().filter(|(phase, ..)| *phase == Phase::Refit);
    let last = last.map(|(.., rows)| rows.clone()).collect::<Vec<_>>();
    // The scaling and the model.
    assert_eq!(last, vec![[0, 2, 3, 5, 6].map(sample).to_vec(); 2]);

    facts.declared_folds.clear();
    let error = declared(SWEEP, &facts).unwrap_err().to_string();
    assert!(error.contains("belongs beside declared folds"), "{error}");
}

/// Requests captured from the Core Rust crate for the same recipes and data.
#[test]
fn default_policies_equal_the_captured_core_requests() {
    let capture: Value =
        serde_json::from_str(include_str!("fixtures/core_native_pipeline_requests.json")).unwrap();
    let manifests: Vec<ControllerManifest> =
        serde_json::from_value(capture["manifests"].clone()).unwrap();
    let cases = capture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    for case in cases {
        let name = &case["name"];
        let steps = case["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|step| {
                let operator = json!({
                    "class": format!("n4m:{}", step["method_id"].as_str().unwrap()),
                    "params": step.get("params").cloned().unwrap_or(json!({}))
                });
                if step["role"] == "transformer" {
                    operator
                } else {
                    json!({ "model": operator })
                }
            })
            .collect::<Vec<_>>();
        let facts: TrainingDataFacts = serde_json::from_value(case["data"].clone()).unwrap();
        let request = compile_training_request(
            &recipe(&json!(steps).to_string(), r#""seed":null"#),
            &manifests,
            &facts,
        )
        .unwrap();
        // Result rows follow the caller's order. The captured Core version
        // still wrote the relation order here.
        let relation_order = facts.relations.records.iter().map(|row| &row.sample_id);
        let order = facts
            .input_sample_ids
            .clone()
            .unwrap_or_else(|| relation_order.cloned().collect());
        assert_eq!(request.campaign.metadata["input_sample_ids"], json!(order));
        assert_eq!(
            comparable(&serde_json::to_value(&request).unwrap()),
            comparable(&case["request"]),
            "{name}"
        );
    }
}

/// Drop what may differ between the two routes: identifiers, descriptions,
/// provenance metadata and the fingerprints derived from them.
fn comparable(request: &Value) -> Value {
    let mut request = request.clone();
    let nodes = request["graph"]["nodes"].as_array().unwrap().clone();
    let rename = nodes
        .iter()
        .enumerate()
        .map(|(index, node)| {
            (
                node["id"].as_str().unwrap().to_string(),
                format!("node{index}"),
            )
        })
        .collect::<BTreeMap<_, _>>();
    fn walk(value: &mut Value, rename: &BTreeMap<String, String>) {
        match value {
            Value::String(text) => {
                if let Some(name) = rename.get(text) {
                    *text = name.clone();
                } else if let Some((node, input)) = text.rsplit_once('.') {
                    if let Some(name) = rename.get(node) {
                        *text = format!("{name}.{input}");
                    }
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| walk(item, rename)),
            Value::Object(object) => {
                for key in ["identity_fingerprint", "request_id", "fold_id"] {
                    object.remove(key);
                }
                *object = std::mem::take(object)
                    .into_iter()
                    .map(|(key, mut value)| {
                        walk(&mut value, rename);
                        (rename.get(&key).cloned().unwrap_or(key), value)
                    })
                    .collect();
            }
            _ => {}
        }
    }
    walk(&mut request, &rename);
    for key in ["request_id", "plan_id", "request_fingerprint"] {
        request.as_object_mut().unwrap().remove(key);
    }
    let graph = request["graph"].as_object_mut().unwrap();
    graph.remove("id");
    graph.remove("metadata");
    for port in graph["interface"]["inputs"].as_array_mut().unwrap() {
        port["description"] = json!("");
    }
    for port in graph["interface"]["outputs"].as_array_mut().unwrap() {
        port["description"] = json!("");
    }
    for node in graph["nodes"].as_array_mut().unwrap() {
        node.as_object_mut().unwrap().remove("metadata");
    }
    let campaign = request["campaign"].as_object_mut().unwrap();
    campaign.remove("id");
    campaign.remove("metadata");
    // Core writes its single candidate as a one-choice dimension.
    campaign.remove("generation");
    let split = campaign["split_invocation"].as_object_mut().unwrap();
    split.remove("id");
    split["fold_set"].as_object_mut().unwrap().remove("id");
    request
}

#[test]
fn the_contract_fixtures_compile_or_refuse_as_declared() {
    let (manifests, facts) = (manifests(), facts());
    let recipe = DslTrainingRecipe::from_json(&fixture("dsl_training_recipe.v1.json")).unwrap();
    let run = train(
        compile_training_request(&recipe, &manifests, &facts).unwrap(),
        &facts,
    );
    // Two scaling choices, each with its two seeded draws out of three models.
    assert_eq!(run.variants().len(), 4);

    let refusals: Value =
        serde_json::from_str(&fixture("dsl_training_recipe_refusals.v1.json")).unwrap();
    let compile = |case: &Value| {
        DslTrainingRecipe::from_json(&case["recipe"].to_string())
            .and_then(|recipe| compile_training_request(&recipe, &manifests, &facts))
    };
    for case in refusals["schema_refusals"].as_array().unwrap() {
        assert!(compile(case).is_err(), "{}", case["name"]);
    }
    for case in refusals["compile_refusals"].as_array().unwrap() {
        let error = compile(case).unwrap_err();
        let context = error.context();
        assert_eq!(
            (json!(error.code()), &context["path"], &context["key"]),
            (case["code"].clone(), &case["path"], &case["key"]),
            "{}",
            case["name"]
        );
    }
}

/// The combination without any step is the reference of a preprocessing search.
#[test]
fn a_cartesian_choice_may_take_no_step() {
    let request = compile(
        r#"[{"_cartesian_": [{"_or_": [null, "toy:scale"]}, {"_or_": [null, "toy:scale"]}]},
            {"model": {"class": "toy:ridge"}}]"#,
    )
    .unwrap();
    let source = &request.graph.metadata["training_operator_source_dsl"];
    let chains = source["steps"][0]["branches"].as_array().unwrap();
    let scales = |chain: &Value| chain.to_string().matches("toy:scale").count();
    assert_eq!(chains.iter().map(scales).collect::<Vec<_>>(), [0, 1, 1, 2]);
}

/// Several filters of `exclude` are one node. Each filter goes to the owner of
/// the operators with its own parameters.
#[test]
fn several_filters_of_an_exclude_are_one_node() {
    let mut spec = HostControllerSpec::new("controller:toy.rows", "1", NodeKind::Exclude);
    spec.operator_selectors = vec![OperatorSelector {
        refs: BTreeSet::from(["toy:tall".into(), "toy:short".into()]),
        ..OperatorSelector::default()
    }];
    let mut manifests = manifests();
    manifests.push(spec.derive().unwrap());
    let nodes = |exclude: &str| {
        let dsl = format!(r#"[{{{exclude}}}, {{"model": {{"class": "toy:ridge"}}}}]"#);
        let mut seen = Vec::new();
        compile_training_request_with(
            &recipe(&dsl, r#""seed":null"#),
            &manifests,
            &facts(),
            &mut |binding| {
                if binding.kind == NodeKind::Exclude {
                    seen.push((binding.path.to_string(), binding.operator.clone()));
                    binding.params.insert("typed".into(), json!(true));
                }
                Ok(())
            },
        )
        .map(|request| (request.graph.nodes[0].clone(), seen))
    };
    let two = r#""exclude": ["toy:tall", {"class": "toy:short", "params": {"limit": 2}}]"#;
    for (options, mode) in [
        ("", "any"),
        (r#", "mode": "any""#, "any"),
        (r#", "mode": "all""#, "all"),
    ] {
        let (node, seen) = nodes(&format!("{two}{options}")).unwrap();
        assert_eq!(node.operator, Some(json!("toy:tall")));
        assert_eq!(
            json!(node.params),
            json!({"method_id": "tall", "typed": true, "combined_filters_v1": {"mode": mode, "filters": [
                {"operator": "toy:short", "params": {"method_id": "short", "limit": 2, "typed": true}}
            ]}})
        );
        assert_eq!(seen.len(), 2);
        assert!(seen[1].0.ends_with("steps[0].exclude[1]"), "{}", seen[1].0);
    }
    let inside = r#""sample_filter": {"filters": ["toy:tall", "toy:short"], "mode": "all"}"#;
    let beside = r#""exclude": ["toy:tall", "toy:short"], "mode": "all""#;
    assert_eq!(nodes(inside).unwrap().0, nodes(beside).unwrap().0);
    // One filter in a list, or beside a mode, is the filter alone.
    let alone = nodes(r#""exclude": "toy:tall""#).unwrap().0;
    for one in [
        r#""exclude": ["toy:tall"]"#,
        r#""exclude": "toy:tall", "mode": "all""#,
    ] {
        assert_eq!(nodes(one).unwrap().0, alone);
    }
    for (exclude, message) in [
        (r#""exclude": []"#.to_string(), "at least one filter"),
        (
            format!(r#"{two}, "mode": "most""#),
            "`mode` must be `any` or `all`",
        ),
        (
            format!(r#"{two}, "params": {{"limit": 1}}"#),
            "beside its class",
        ),
    ] {
        let error = nodes(&exclude).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }
}

/// Compile a recipe with the augmenters `toy:noise` and `toy:gain`, which append rows.
/// Also the operators that their owner saw, by path.
fn compile_copies(dsl: &str) -> Result<(TrainingRequest, Vec<(String, Value)>)> {
    let mut spec = HostControllerSpec::new("controller:toy.augmenter", "1", NodeKind::Augmentation);
    spec.added_capabilities = BTreeSet::from([ControllerCapability::AppendsSamples]);
    spec.operator_selectors = vec![OperatorSelector {
        refs: BTreeSet::from(["toy:noise".into(), "toy:gain".into()]),
        ..OperatorSelector::default()
    }];
    let mut manifests = manifests();
    manifests.push(spec.derive().unwrap());
    let mut seen = Vec::new();
    let mut admit = |binding: DslOperatorBinding<'_>| {
        if binding.kind == NodeKind::Augmentation {
            assert!(binding.augmentation_policy.is_some());
            seen.push((binding.path.to_string(), binding.operator.clone()));
            binding.params.insert("typed".into(), json!(true));
        }
        Ok(())
    };
    let recipe = recipe(dsl, r#""seed":null"#);
    let request = compile_training_request_with(&recipe, &manifests, &facts(), &mut admit)?;
    Ok((request, seen))
}

fn steps_of_copies(request: &TrainingRequest) -> Vec<SampleAugmentation> {
    let nodes = request.graph.nodes.iter();
    nodes
        .filter_map(|node| SampleAugmentation::of(&node.params).unwrap())
        .collect()
}

/// The augmenters of a step are one node. Each one goes to the owner of the operators
/// with its own parameters.
#[test]
fn a_sample_augmentation_is_one_node_with_its_options_and_seeds() {
    let ridge = r#"{"model": {"class": "toy:ridge"}}"#;
    let (request, seen) = compile_copies(&format!(
        r#"[{{"sample_augmentation": {{"transformers": ["toy:noise", {{"class": "toy:gain", "params": {{"seed": 7, "width": 2}}}}],
            "count": 3.0, "selection": "all", "random_state": 42}}}}, {ridge}]"#
    ))
    .unwrap();
    let node = &request.graph.nodes[0];
    assert_eq!(node.operator, Some(json!("toy:noise")));
    assert_eq!(
        json!(node.params),
        json!({"method_id": "noise", "typed": true, "sample_augmentation_v1": {
        "step": 0, "seed": 42, "selection": "all", "count": 3, "balance": null, "size": null, "augmenters": [
            {"operator": "toy:gain", "params": {"method_id": "gain", "seed": 7, "width": 2, "typed": true}}
        ]}})
    );
    assert!(seen[0].0.ends_with("steps[0]"), "{}", seen[0].0);
    assert!(
        seen[1].0.ends_with("steps[0].transformers[1]"),
        "{}",
        seen[1].0
    );

    // Without a seed, a step takes the one of the recipe.
    let noise = r#"{"sample_augmentation": "toy:noise"}"#;
    // One operator alone is a list of one operator.
    let list = r#"{"sample_augmentation": {"transformers": ["toy:noise"], "selection": "random"}}"#;
    let node = |step: &str| {
        let (request, _) = compile_copies(&format!("[{step}, {ridge}]")).unwrap();
        request.graph.nodes[0].clone()
    };
    assert_eq!(node(noise), node(list));
}

/// The number of a step counts the steps of augmentation only. Without a seed, a step
/// takes the one of the recipe.
#[test]
fn each_sample_augmentation_has_its_number() {
    let ridge = r#"{"model": {"class": "toy:ridge"}}"#;
    let noise = r#"{"sample_augmentation": "toy:noise"}"#;
    let steps = format!(r#"{noise}, "toy:scale", {noise}, {ridge}"#);
    for (dsl, seed) in [
        (format!("[{steps}]"), 91),
        (format!(r#"{{"root_seed": 5, "pipeline": [{steps}]}}"#), 5),
    ] {
        let (request, _) = compile_copies(&dsl).unwrap();
        let steps = steps_of_copies(&request);
        let steps = steps.iter().map(|step| (step.step, step.seed, step.count));
        assert_eq!(
            steps.collect::<Vec<_>>(),
            [(0, seed, None), (1, seed, None)]
        );
    }

    // In a choice, each pipeline counts its own steps, as when it is alone.
    let (request, _) = compile_copies(&format!(
        r#"[{{"_or_": [{noise}, null]}}, {noise}, {ridge}]"#
    ))
    .unwrap();
    let steps = steps_of_copies(&request);
    let steps = steps.iter().map(|step| step.step).collect::<Vec<_>>();
    assert_eq!(steps, [0, 1, 0]);
}

#[test]
fn a_sample_augmentation_refuses_what_it_does_not_do() {
    let step = |options: &str| {
        format!(
            r#"{{"sample_augmentation": {{"transformers": ["toy:noise", "toy:gain"]{options}}}}}"#
        )
    };
    for (steps, message) in [
        (step(r#", "selection": "every""#), "`selection` must be `random` or `all`, got \"every\""),
        (step(r#", "count": "2""#), "`count` must be a whole number of at least 0, got \"2\""),
        (step(r#", "selection": "rnd""#), "`selection` must be `random` or `all`, got \"rnd\""),
        (step(r#", "count": -1"#), "`count` must be a whole number of at least 0, got -1"),
        (step(r#", "count": 1.5"#), "`count` must be a whole number of at least 0, got 1.5"),
        (step(r#", "count": true"#), "`count` must be a whole number of at least 0, got true"),
        (
            step(r#", "balance": "y", "max_factor": 0"#),
            "`max_factor` must be above 0, got 0",
        ),
        (
            step(r#", "balance": "y", "target_size": "4""#),
            "`target_size` must be above 0, got \"4\"",
        ),
        (
            step(r#", "balance": "y", "max_factor": 2, "ref_percentage": 1"#),
            "give only one of `target_size`, `max_factor`, `ref_percentage`",
        ),
        (step(r#", "balance": 3"#), "`balance`: invalid type"),
        (step(r#", "balance": "y", "bins": 1"#), "`bins` must be from 2 to 1000, got 1"),
        (
            step(r#", "balance": "y", "bins": 1001"#),
            "`bins` must be from 2 to 1000, got 1001",
        ),
        (
            step(r#", "balance": "y", "binning_strategy": "kmeans""#),
            "`binning_strategy` must be `equal_width` or `quantile`, got \"kmeans\"",
        ),
        (
            step(r#", "balance": "y", "bin_balancing": "row""#),
            "`bin_balancing` must be `sample` or `value`, got \"row\"",
        ),
        (step(r#", "random_state": -4"#), "`random_state` must be a whole number"),
        (step(r#", "counts": 2"#), "sample_augmentation does not read `counts`"),
        (r#"{"sample_augmentation": {"transformers": []}}"#.into(), "sample_augmentation needs at least one augmenter in `transformers`"),
        (r#"{"sample_augmentation": {"count": 2}}"#.into(), "needs at least one augmenter"),
        (r#"{"sample_augmentation": ["toy:noise"]}"#.into(), "needs at least one augmenter in `transformers`"),
        (r#"{"sample_augmentation": "toy:noise", "count": 2}"#.into(), "sample_augmentation does not read `count`"),
        (r#"{"sample_augmentation": {"class": "toy:noise", "params": {"seed": -1}}}"#.into(), "`seed` must be a whole number of at least 0, got -1"),
        (r#"{"sample_augmentation": {"transformers": ["toy:noise", {"class": "toy:gain", "params": {"seed": "a"}}]}}"#.into(), "`seed` must be a whole number"),
        (r#"{"sample_augmentation": {"class": "toy:noise", "params": {"random_state": 0.5}}}"#.into(), "`random_state` must be a whole number"),
        (r#"{"sample_augmentation": {"transformers": ["toy:noise", "toy:gain"]}, "params": {"width": 1}}"#.into(), "sample_augmentation does not read `params`"),
        (r#"{"sample_augmentation": "toy:noise", "policy": {"apply_to": "none"}}"#.into(), "sample_augmentation does not read `policy`"),
    ] {
        let dsl = format!(r#"[{steps}, {{"model": {{"class": "toy:ridge"}}}}]"#);
        let error = compile_copies(&dsl).unwrap_err().to_string();
        assert!(error.contains(message), "{message} in {error}");
    }
    let warning = |options: &str| {
        let dsl = format!(
            r#"[{}, {{"model": {{"class": "toy:ridge"}}}}]"#,
            step(options)
        );
        steps_of_copies(&compile_copies(&dsl).unwrap().0)[0].warning()
    };
    assert_eq!(warning(""), None);
    assert_eq!(warning(r#", "selection": "all", "count": 2"#), None);
    assert_eq!(
        warning(r#", "selection": "all""#).unwrap(),
        "sample_augmentation, step 1: `selection: all` with `count: 1` uses 1 of 2 augmenters; use `count: 2` to use each one"
    );
    assert_eq!(
        warning(r#", "balance": "y", "count": 3, "max_factor": 2"#).unwrap(),
        "sample_augmentation, step 1: `count: 3` has no effect with `balance`"
    );
    assert_eq!(warning(r#", "balance": "site", "target_size": 4"#), None);
    assert_eq!(
        warning(r#", "ref_percentage": 0.5"#).unwrap(),
        "sample_augmentation, step 1: `ref_percentage` has no effect without `balance`"
    );
    assert_eq!(
        warning(r#", "count": 0"#).unwrap(),
        "sample_augmentation, step 1: `count: 0` adds no row"
    );
}

#[test]
fn steps_on_the_target_are_a_chain_before_the_model() {
    // The scaler of the features can also stand on the target.
    let mut spec = HostControllerSpec::new("controller:a.target", "1", NodeKind::YTransform);
    spec.operator_selectors = vec![OperatorSelector {
        refs: BTreeSet::from(["toy:scale".into()]),
        ..OperatorSelector::default()
    }];
    let target = spec.derive().unwrap();
    let mut manifests = manifests();
    for model in &mut manifests {
        if model.operator_kind == NodeKind::Model {
            model.input_ports.extend(target.input_ports.clone());
        }
    }
    manifests.push(target);
    let compile =
        |dsl: &str| compile_training_request(&recipe(dsl, r#""seed":null"#), &manifests, &facts());
    let scale = r#"{"class": "toy:scale"}"#;
    let model = r#"{"model": {"class": "toy:ridge"}}"#;
    let request = compile(&format!(
        r#"[{{"y_processing": ["toy:scale", {scale}]}}, {scale}, {model}]"#
    ))
    .unwrap();
    let kinds = request.graph.nodes.iter().map(|node| node.kind.clone());
    assert_eq!(
        kinds.collect::<Vec<_>>(),
        [
            NodeKind::YTransform,
            NodeKind::YTransform,
            NodeKind::Transform,
            NodeKind::Model
        ]
    );
    let edges = request.graph.edges.iter().map(|edge| {
        let (source, target) = (&edge.source, &edge.target);
        [
            source.node_id.as_str(),
            &source.port_name,
            target.node_id.as_str(),
            &target.port_name,
        ]
        .join(" ")
    });
    let names = request.graph.nodes.iter().map(|node| node.id.as_str());
    let [first, second, features, model_id] = names.collect::<Vec<_>>()[..] else {
        panic!("four nodes");
    };
    let expected = BTreeSet::from([
        format!("{first} y_out {second} y"),
        format!("{second} y_out {model_id} y"),
        format!("{features} x_out {model_id} x"),
    ]);
    assert_eq!(edges.collect::<BTreeSet<_>>(), expected);
    for (dsl, message) in [
        (
            format!(r#"[{{"y_processing": []}}, {model}]"#),
            "at least one operation",
        ),
        (
            format!(r#"[{{"y_processing": [{scale}], "params": {{}}}}, {model}]"#),
            "beside its class",
        ),
    ] {
        let error = compile(&dsl).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }
}

#[test]
fn several_filters_remove_the_rows_that_one_or_every_filter_flags() {
    let masks = [
        [true, true, false, false],
        [true, false, true, false],
        [true, true, true, false],
    ];
    for (mode, expected) in [
        (FilterMode::Any, [true, false, false, false]),
        (FilterMode::All, [true, true, true, false]),
    ] {
        let mut keep = masks[0];
        for other in &masks[1..] {
            mode.join(&mut keep, other);
        }
        assert_eq!(keep, expected);
    }
}

/// The toy controllers with two filters that mark rows from X and store their
/// state, one that needs y, one without a stored state, and the join of rows.
fn row_manifests() -> Vec<ControllerManifest> {
    let tag = |name: &str| {
        let mut spec =
            HostControllerSpec::new(format!("controller:toy.{name}"), "1", NodeKind::Tag);
        spec.operator_selectors = vec![OperatorSelector {
            refs: BTreeSet::from([format!("toy:{name}")]),
            ..OperatorSelector::default()
        }];
        spec
    };
    let stateful = [
        ControllerCapability::Stateful,
        ControllerCapability::EmitsArtifacts,
    ];
    let mut tall = tag("tall");
    tall.added_capabilities.extend(stateful);
    let mut extreme = tag("extreme_y");
    extreme.added_capabilities.extend(stateful);
    let port = |name: &str, kind: &str| json!({"name": name, "kind": kind, "cardinality": "one"});
    let ports = json!([port("x", "data"), port("y", "target")]);
    extreme.input_ports = Some(serde_json::from_value(ports).unwrap());
    let join = HostControllerSpec::new("controller:toy.join", "1", NodeKind::FeatureJoin);
    let mut all = manifests();
    for spec in [tall, extreme, tag("volatile"), join] {
        all.push(spec.derive().unwrap());
    }
    all
}

fn compile_rows(dsl: &str) -> Result<TrainingRequest> {
    compile_training_request(&recipe(dsl, r#""seed":null"#), &row_manifests(), &facts())
}

/// A recipe with `head` before the merge, and a sweep of `alphas` in the model.
fn row_recipe(head: &str, merge: &str) -> String {
    format!(
        r#"[{head}, {{"merge": {merge}}},
            {{"model": {{"class": "toy:ridge", "params": {{"alpha": 0.5}}}}}}]"#
    )
}

const CHAINS: &str = r#"{"low": ["toy:scale"], "high": ["toy:scale", "toy:scale"]}"#;

fn by_filter(filter: &str) -> String {
    format!(
        r#"{{"branch": {{"by_filter": "{filter}", "names": ["low", "high"], "steps": {CHAINS}}}}}"#
    )
}

/// The graph of a row branch. The branch views carry the mark that each chain takes.
#[test]
fn a_branch_by_filter_is_a_tag_two_marked_chains_and_a_join() {
    let request = compile_rows(&row_recipe(&by_filter("toy:tall"), r#""features""#)).unwrap();
    let node = |id: &str| {
        let mut nodes = request.graph.nodes.iter();
        nodes.find(|node| node.id.as_str() == id).unwrap()
    };
    let shape = request
        .graph
        .nodes
        .iter()
        .map(|node| {
            let view = &node.metadata.get("dsl_branch_view_plan");
            (
                node.id.as_str(),
                node.kind.clone(),
                view.map(|view| (view["branch_id"].clone(), view["selector"].clone())),
            )
        })
        .collect::<Vec<_>>();
    let view = |branch: &str, mark: &str| Some((json!(branch), json!({ "tags": [mark] })));
    assert_eq!(
        shape,
        [
            ("tag:compat.0", NodeKind::Tag, None),
            (
                "transform:compat.1",
                NodeKind::Transform,
                view("low", "kept")
            ),
            (
                "transform:compat.2",
                NodeKind::Transform,
                view("high", "flagged")
            ),
            (
                "transform:compat.3",
                NodeKind::Transform,
                view("high", "flagged")
            ),
            ("merge:compat.4", NodeKind::FeatureJoin, None),
            ("model:compat.5", NodeKind::Model, None),
        ]
    );
    assert_eq!(node("tag:compat.0").operator, Some(json!("toy:tall")));
    assert_eq!(node("merge:compat.4").metadata["merge_mode"], "concat");
    let edges = request
        .graph
        .edges
        .iter()
        .map(|edge| {
            let end = |port: &PortRef| format!("{}.{}", port.node_id, port.port_name);
            (end(&edge.source), end(&edge.target))
        })
        .collect::<BTreeSet<_>>();
    let expected = [
        ("tag:compat.0.x_out", "transform:compat.1.x"),
        ("tag:compat.0.x_out", "transform:compat.2.x"),
        ("transform:compat.2.x_out", "transform:compat.3.x"),
        ("transform:compat.1.x_out", "merge:compat.4.low_x"),
        ("transform:compat.3.x_out", "merge:compat.4.high_x"),
        ("merge:compat.4.x_out", "model:compat.5.x"),
    ];
    let expected = expected.map(|(from, to)| (from.to_string(), to.to_string()));
    assert_eq!(edges, BTreeSet::from(expected));
    // Only the tag node reads the data of the recipe.
    let bound = request.campaign.data_bindings.keys().collect::<Vec<_>>();
    assert_eq!(bound, [&node("tag:compat.0").id]);
}

/// Every spelling of the same routing gives the same graph and request.
#[test]
fn a_tag_with_a_branch_by_tag_is_the_same_request() {
    let id = |dsl: &str| compile_rows(dsl).unwrap().request_id;
    let expected = id(&row_recipe(&by_filter("toy:tall"), r#""features""#));
    assert_eq!(
        id(&row_recipe(&by_filter("toy:tall"), r#""concat""#)),
        expected
    );
    for tag in [
        r#"{"tag": {"height": "toy:tall"}}"#,
        r#"{"tag": "toy:tall", "tag_name": "height"}"#,
    ] {
        let branch = format!(
            r#"{tag}, {{"branch": {{"by_tag": "height",
                "values": {{"high": true, "low": false}}, "steps": {CHAINS}}}}}"#
        );
        assert_eq!(id(&row_recipe(&branch, r#""concat""#)), expected, "{tag}");
    }
    // Without names, the branches are `passing` and `failing`, or the two values of the tag.
    for (head, names) in [
        (
            r#"{"branch": {"by_filter": "toy:tall",
                "steps": {"failing": ["toy:scale"], "passing": ["toy:scale"]}}}"#,
            ["passing", "failing"],
        ),
        (
            r#"{"tag": {"height": "toy:tall"}}, {"branch": {"by_tag": "height",
                "steps": {"true": ["toy:scale"], "false": ["toy:scale"]}}}"#,
            ["False", "True"],
        ),
    ] {
        let request = compile_rows(&row_recipe(head, "true")).unwrap();
        let views = &request.campaign.branch_view_plans;
        let views = views
            .iter()
            .map(|view| (view.branch_id.as_str(), view.selector.tags.concat()));
        assert_eq!(
            views.collect::<Vec<_>>(),
            [
                (names[0], ROW_MARK_KEPT.to_string()),
                (names[1], ROW_MARK_FLAGGED.to_string())
            ]
        );
    }
}

/// One list of steps is one chain for every row. The filter routes nothing, so it may read y.
#[test]
fn one_list_of_steps_keeps_the_tag_without_routing() {
    for head in [
        r#"{"branch": {"by_filter": "toy:extreme_y", "steps": ["toy:scale"]}}"#,
        r#"{"tag": {"y": "toy:extreme_y"}}, {"branch": {"by_tag": "y", "steps": ["toy:scale"]}}"#,
    ] {
        let request = compile_rows(&row_recipe(head, r#""concat""#)).unwrap();
        let nodes = request.graph.nodes.iter().map(|node| node.id.as_str());
        assert_eq!(
            nodes.collect::<Vec<_>>(),
            ["tag:compat.0", "transform:compat.1", "model:compat.2"]
        );
        assert!(request.campaign.branch_view_plans.is_empty());
    }
}

#[test]
fn a_row_branch_that_cannot_route_new_rows_is_refused() {
    let steps = r#""steps": {"passing": ["toy:scale"], "failing": ["toy:scale"]}"#;
    let branch = |options: &str| format!(r#"{{"branch": {{{options}}}}}"#);
    let filter = |options: &str| branch(&format!(r#""by_filter": "toy:tall", {options}"#));
    let tagged = |options: &str| {
        let branch = branch(&format!(r#""by_tag": "height", {options}"#));
        format!(r#"{{"tag": {{"height": "toy:tall"}}}}, {branch}"#)
    };
    let two = "two different names";
    let chain = "one or more X transforms";
    let merge = r#""features""#;
    for (head, merge, reason) in [
        (by_filter("toy:extreme_y"), merge, "`toy:extreme_y`: the filter cannot choose the branch of new rows: it needs y"),
        (by_filter("toy:volatile"), merge, "`toy:volatile`: the filter cannot choose the branch of new rows: its fitted state cannot be stored"),
        (by_filter("toy:unknown"), merge, "no controller for exact native reference `toy:unknown`"),
        (filter(&format!(r#""names": ["a", "a"], {steps}"#)), merge, two),
        (filter(&format!(r#""names": ["a"], {steps}"#)), merge, two),
        (filter(&format!(r#""names": "ab", {steps}"#)), merge, two),
        (filter(&format!(r#""names": ["a", "b"], {steps}"#)), merge, "the branches `a` and `b`"),
        (filter(&format!(r#""values": {{"a": true, "b": false}}, {steps}"#)), merge, "`values`"),
        (filter(r#""steps": {"passing": ["toy:scale"]}"#), merge, "the branches `passing` and `failing`"),
        (filter(r#""steps": {"passing": ["toy:scale"], "failing": []}"#), merge, chain),
        (filter(r#""steps": [{"model": "toy:ridge"}]"#), merge, "holds X transforms and no model"),
        (filter(steps), r#""predictions""#, "needs {\"merge\""),
        (filter(steps), r#"{"features": [0]}"#, "needs {\"merge\""),
        (branch(&format!(r#""by_tag": "height", {steps}"#)), merge, "needs the step of its tag"),
        (tagged(&format!(r#""values": {{"passing": true, "failing": true}}, {steps}"#)), merge, "values must give"),
        (tagged(steps), merge, "the branches `False` and `True`"),
    ] {
        let error = compile_rows(&row_recipe(&head, merge)).unwrap_err();
        assert!(error.to_string().contains(reason), "{head}: {error}");
    }
    let open = format!(r#"[{}, {{"model": "toy:ridge"}}]"#, filter(steps));
    let error = compile_rows(&open).unwrap_err().to_string();
    assert!(error.contains("needs {\"merge\""), "{error}");
}

/// The canonical steps are admitted in the one shape that a row branch gives.
#[test]
fn a_canonical_branch_by_tag_needs_its_tag_and_its_join() {
    let step = |kind: &str, id: &str, operator: &str| json!({"kind": kind, "id": id, "operator": operator});
    let branch = |id: &str, mark: &str, node: &str| json!({"id": id, "selector": {"tag": mark}, "steps": [step("transform", node, "toy:scale")]});
    let steps = json!([
        step("tag", "t", "toy:tall"),
        {"kind": "branch", "mode": "by_tag",
         "branches": [branch("a", "kept", "x"), branch("b", "flagged", "y")]},
        {"kind": "merge", "id": "j", "merge_mode": "concat", "output_as": "features",
         "include_original_data": false},
        step("model", "m", "toy:ridge"),
    ]);
    let compile = |steps: Value| compile_rows(&json!({"id": "rows", "steps": steps}).to_string());
    compile(steps.clone()).unwrap();
    let edits: [fn(&mut Value); 5] = [
        |steps| steps[0]["kind"] = json!("transform"),
        |steps| steps[1]["branches"][1]["selector"]["tag"] = json!("other"),
        |steps| steps[1]["mode"] = json!("separation"),
        |steps| steps[2]["merge_mode"] = json!("features"),
        |steps| steps[2]["include_original_data"] = json!(true),
    ];
    for edit in edits {
        let mut steps = steps.clone();
        edit(&mut steps);
        match compile(steps.clone()) {
            Err(DagMlError::TrainingRecipeRefused(refusal)) => assert_eq!(refusal.key, "mode"),
            other => panic!("{steps} gave {:?}", other.map(|request| request.request_id)),
        }
    }
}

/// Every fold learns the filter and both chains from its own training rows, and
/// each variant of a sweep has its own branches.
#[test]
fn a_row_branch_trains_each_chain_on_the_rows_of_its_mark() {
    let dsl = row_recipe(&by_filter("toy:tall"), r#""features""#)
        .replace(r#""alpha": 0.5"#, r#""alpha": {"_or_": [0.5, 2.0]}"#);
    let run = train(compile_rows(&dsl).unwrap(), &facts());
    let folds = materialized_folds(&run.request);
    for (ordinal, alpha) in [0.5, 2.0].into_iter().enumerate() {
        let mut expected = BTreeMap::new();
        for (train, validation) in &folds {
            let rows = features();
            let mean = train.iter().map(|id| rows[id][0]).sum::<f64>() / train.len() as f64;
            let mut joined = Rows::new();
            for flagged in [false, true] {
                let takes = |id: &SampleId| (rows[id][0] > mean) == flagged;
                let fit = train.iter().filter(|id| takes(id)).cloned();
                let fit = fit.collect::<Vec<_>>();
                assert_eq!(fit.len(), 2);
                let own = scale(&rows, &fit).into_iter().filter(|(id, _)| takes(id));
                joined.extend(own);
            }
            let line = Line::fit(&joined, train, 1, alpha);
            for id in validation {
                expected.insert(id.clone(), line.predict(&joined[id]));
            }
        }
        assert_same_oof(&run.oof(ordinal), &expected);
    }
}

/// The eight samples with a text column `site`, one value for each of them.
fn sites(values: [&str; 8]) -> TrainingDataFacts {
    let mut facts = facts();
    set_relations(&mut facts, |index, record| {
        record.metadata = BTreeMap::from([("site".into(), json!(values[index]))]);
    });
    facts
}

/// Three groups; the rows do not show them in the order of the names.
const SITES: [&str; 8] = ["Lot é", "B", "A 1", "B", "Lot é", "A 1", "B", "A 1"];

fn compile_sites(dsl: &str, facts: &TrainingDataFacts) -> Result<TrainingRequest> {
    compile_training_request(&recipe(dsl, r#""seed":null"#), &residual_manifests(), facts)
}

fn by_site(steps: &str) -> String {
    format!(r#"{{"branch": {{"by_metadata": "site", "steps": {steps}}}}}"#)
}

/// The branch and the group of each node of a branch by metadata.
fn site_nodes(request: &TrainingRequest) -> Vec<(String, String, Value)> {
    let nodes = request.graph.nodes.iter().filter_map(|node| {
        let view = node.metadata.get("dsl_branch_view_plan")?;
        let (id, group) = (&view["branch_id"], &view["selector"]["metadata"]["site"]);
        assert_eq!(view["selector"], json!({"metadata": {"site": group}}));
        Some((
            node.id.to_string(),
            id.as_str().unwrap().into(),
            group.clone(),
        ))
    });
    nodes.collect()
}

/// One list of steps gives one chain to each group of the training rows, in the
/// order of the names. An object that names the groups gives the same branches.
#[test]
fn a_branch_by_metadata_is_one_chain_for_each_training_group_and_a_join() {
    let list = row_recipe(&by_site(r#"["toy:scale", "toy:scale"]"#), r#""features""#);
    let request = compile_sites(&list, &sites(SITES)).unwrap();
    let node = |id: &str, branch: &str, group: &str| (id.to_string(), branch.into(), json!(group));
    assert_eq!(
        site_nodes(&request),
        [
            node("transform:compat.0__A_1", "site__A_1", "A 1"),
            node("transform:compat.1__A_1", "site__A_1", "A 1"),
            node("transform:compat.0__B", "site__B", "B"),
            node("transform:compat.1__B", "site__B", "B"),
            node("transform:compat.0__Lot", "site__Lot", "Lot é"),
            node("transform:compat.1__Lot", "site__Lot", "Lot é"),
        ]
    );
    // The first step of each chain reads the data of the recipe.
    let bound = request.campaign.data_bindings.keys().map(NodeId::as_str);
    let first = ["A_1", "B", "Lot"].map(|group| format!("transform:compat.0__{group}"));
    assert_eq!(bound.collect::<Vec<_>>(), first);
    let join = request.graph.nodes.iter();
    let join = join.filter(|node| node.kind == NodeKind::FeatureJoin);
    let join = join.collect::<Vec<_>>();
    assert_eq!(join.len(), 1);
    assert_eq!(join[0].metadata["merge_mode"], "concat");
    assert_eq!(join[0].ports.inputs.len(), 3);

    // `concat` joins the same rows, and other rows with the same groups the same graph.
    let concat = compile_sites(&list.replace("features", "concat"), &sites(SITES)).unwrap();
    assert_eq!(concat.request_id, request.request_id);
    let mut reversed = SITES;
    reversed.reverse();
    let reversed = compile_sites(&list, &sites(reversed)).unwrap();
    assert_eq!(reversed.graph, request.graph);

    // The order of the names in the object has no effect.
    let named = [
        r#"{"Lot é": ["toy:scale"], "A 1": ["toy:scale", "toy:scale"], "B": ["toy:scale"]}"#,
        r#"{"B": ["toy:scale"], "Lot é": ["toy:scale"], "A 1": ["toy:scale", "toy:scale"]}"#,
    ]
    .map(|steps| {
        compile_sites(&row_recipe(&by_site(steps), r#""concat""#), &sites(SITES)).unwrap()
    });
    let branches = site_nodes(&named[0]);
    let branches = branches
        .iter()
        .map(|(_, branch, group)| (branch.as_str(), group));
    let expected = [
        ("site__A_1", "A 1"),
        ("site__A_1", "A 1"),
        ("site__B", "B"),
        ("site__Lot", "Lot é"),
    ];
    let expected = expected.map(|(branch, group)| (branch, json!(group)));
    assert!(branches.eq(expected.iter().map(|(branch, group)| (*branch, group))));
    assert_eq!(named[0].graph, named[1].graph);
}

/// Each group chooses for itself: its choices are combined with those of the other groups.
#[test]
fn the_choices_of_the_groups_are_combined() {
    let choice = r#"[{"_or_": ["toy:scale", {"class": "toy:scale", "params": {"x": 2}}]}]"#;
    let run = |steps: &str| {
        let dsl = row_recipe(&by_site(steps), r#""features""#);
        let request = compile_sites(&dsl, &sites(SITES)).unwrap();
        let mut chosen = BTreeMap::<String, Vec<(String, bool)>>::new();
        for node in &request.graph.nodes {
            let Some(view) = node.metadata.get("dsl_branch_view_plan") else {
                continue;
            };
            let variant = node.metadata["dsl_generator_choice"].as_str().unwrap();
            let group = view["selector"]["metadata"]["site"].as_str().unwrap();
            let own = (group.to_string(), node.params.contains_key("x"));
            chosen.entry(variant.into()).or_default().push(own);
        }
        chosen.into_values().collect::<BTreeSet<_>>()
    };
    let expected = (0..8).map(|index| {
        let own = |(at, group): (usize, &str)| (group.to_string(), index >> at & 1 == 1);
        ["A 1", "B", "Lot é"]
            .into_iter()
            .enumerate()
            .map(own)
            .collect()
    });
    let expected = expected.collect::<BTreeSet<Vec<_>>>();
    assert_eq!(run(choice), expected);
    // The same with one list for each group, or a choice between lists.
    let named = format!(r#"{{"B": {choice}, "A 1": {choice}, "Lot é": {choice}}}"#);
    assert_eq!(run(&named), expected);
    let lists = r#"{"_or_": [["toy:scale"], [{"class": "toy:scale", "params": {"x": 2}}]]}"#;
    assert_eq!(run(lists), expected);
    // 6 choices in 3 groups.
    let many = by_site(r#"[{"class": "toy:scale", "params": {"x": {"_range_": [1, 6]}}}]"#);
    let many = compile_sites(&row_recipe(&many, r#""features""#), &sites(SITES)).unwrap();
    let notices = many.campaign.metadata["dsl_survivors"]["warnings"].to_string();
    assert!(notices.contains("216 variants"), "{notices}");
}

/// Names that give the same letters get a short hash; the others keep their form.
#[test]
fn groups_with_close_names_keep_separate_branches() {
    let close = ["Site A", "Site-A", "Site_A", "北", "南", "B", "B", "B"];
    let dsl = row_recipe(&by_site(r#"["toy:scale"]"#), r#""features""#);
    let request = compile_sites(&dsl, &sites(close)).unwrap();
    let nodes = site_nodes(&request);
    let branch = |group: &str| {
        let mut nodes = nodes.iter().filter(|(_, _, value)| value == group);
        nodes.next().unwrap().1.clone()
    };
    assert_eq!(nodes.len(), 6);
    assert_eq!(branch("B"), "site__B");
    for (group, plain) in [
        ("Site A", "Site_A"),
        ("Site-A", "Site_A"),
        ("Site_A", "Site_A"),
        ("北", "empty"),
        ("南", "empty"),
    ] {
        let (name, prefix) = (branch(group), format!("site__{plain}_"));
        assert!(
            name.starts_with(&prefix) && name.len() == prefix.len() + 8,
            "{name}"
        );
    }
}

/// Every fold learns each chain from the training rows of its group, and a group
/// that has none from all training rows. A linear recipe is compared on the same rows.
#[test]
fn a_branch_by_metadata_trains_each_chain_on_the_rows_of_its_group() {
    let facts = sites(SITES);
    let ridge = r#"{"model": {"class": "toy:ridge", "params": {"alpha": 0.5}}}"#;
    let steps = [
        r#"["toy:scale"]"#,
        r#"{"B": ["toy:scale"], "A 1": ["toy:scale"], "Lot é": ["toy:scale"]}"#,
    ];
    for steps in steps {
        let branch = by_site(steps);
        let dsl = format!(
            r#"[{{"_or_": [[{branch}, {{"merge": "features"}}], ["toy:scale"]]}}, {ridge}]"#
        );
        let run = train(compile_sites(&dsl, &facts).unwrap(), &facts);
        let folds = alternating();
        assert_eq!(materialized_folds(&run.request), folds);
        let mut expected = BTreeMap::new();
        let mut borrowed = 0;
        for (train, validation) in &folds {
            let mut joined = Rows::new();
            for site in ["A 1", "B", "Lot é"] {
                let takes = |id: &SampleId| (0..8).any(|i| &sample(i) == id && SITES[i] == site);
                let own = train
                    .iter()
                    .filter(|id| takes(id))
                    .cloned()
                    .collect::<Vec<_>>();
                borrowed += usize::from(own.is_empty());
                let fit = if own.is_empty() { train } else { &own };
                let rows = scale(&features(), fit).into_iter();
                joined.extend(rows.filter(|(id, _)| takes(id)));
            }
            let line = Line::fit(&joined, train, 1, 0.5);
            for id in validation {
                expected.insert(id.clone(), line.predict(&joined[id]));
            }
        }
        // `Lot é` has rows 0 and 4 only: the fold that validates them has none to learn from.
        assert_eq!(borrowed, 1);
        assert_same_oof(&run.oof(0), &expected);
        assert_same_oof(&run.oof(1), &expected_oof(&config(true, 1, 0.5), &folds));
    }
}

/// One group is the whole population: its chain is the plain pipeline.
#[test]
fn a_branch_with_one_group_is_the_plain_pipeline() {
    let facts = sites(["A"; 8]);
    let dsl = row_recipe(&by_site(r#"["toy:scale"]"#), r#""concat""#);
    let run = train(compile_sites(&dsl, &facts).unwrap(), &facts);
    assert_same_oof(
        &run.oof(0),
        &expected_oof(&config(true, 1, 0.5), &alternating()),
    );
}

/// The joined features feed a residual model as those of any other branch.
#[test]
fn a_residual_model_follows_a_branch_by_metadata() {
    let branch = by_site(r#"["toy:scale"]"#);
    let dsl = format!(
        r#"[{branch}, {{"merge": "features"}}, {}]"#,
        residual_step("")
    );
    let facts = sites(SITES);
    let run = train(compile_sites(&dsl, &facts).unwrap(), &facts);
    assert_eq!(run.oof(0).len(), 8);
}

#[test]
fn a_branch_by_metadata_that_cannot_place_every_row_is_refused() {
    let merge = r#""features""#;
    let list = by_site(r#"["toy:scale"]"#);
    let with = |options: &str| list.replace(r#""steps""#, &format!(r#"{options}, "steps""#));
    let ridge = r#"{"model": "toy:ridge"}"#;
    for (head, merge, reason) in [
        (
            by_site(r#"{"A 1": ["toy:scale"], "B": ["toy:scale"]}"#),
            merge,
            r#"without steps: ["Lot é"]; without training rows: []"#,
        ),
        (
            by_site(
                r#"{"A 1": ["toy:scale"], "B": ["toy:scale"], "Lot é": ["toy:scale"], "C": ["toy:scale"]}"#,
            ),
            merge,
            r#"without steps: []; without training rows: ["C"]"#,
        ),
        (
            list.replace("site", "batch"),
            merge,
            "the training rows have no metadata column `batch`",
        ),
        (
            by_site(r#"{"A": ["toy:scale"]}"#).replace("site", "batch"),
            merge,
            "the training rows have no metadata column `batch`",
        ),
        (with(r#""values": ["B"]"#), merge, "`values`"),
        (with(r#""names": ["B"]"#), merge, "`names`"),
        (with(r#""min_samples": "x""#), merge, "is a number of rows"),
        (
            with(r#""min_samples": 30"#),
            merge,
            "`min_samples` asks for 30",
        ),
        (by_site("[]"), merge, "its list has no step"),
        (by_site("{}"), merge, "`steps` names no group"),
        (
            by_site(&format!("[{ridge}]")),
            merge,
            "the models of the groups end the recipe",
        ),
        (
            list.clone(),
            r#""predictions""#,
            "after a branch by metadata, this merge is",
        ),
        (
            list.replace(r#""site""#, r#"{"_or_": ["site", "batch"]}"#),
            merge,
            "the training rows have no metadata column `batch`",
        ),
        (
            by_site(r#"[{"_or_": ["toy:scale", null]}]"#)
                .replace(r#""site""#, r#"{"_or_": ["site", "batch"]}"#),
            merge,
            "the column of the branch is a choice too",
        ),
        (
            by_site(r#"[{"class": "toy:scale", "finetune_params": {"n_trials": 2}}]"#),
            merge,
            "a search changes parameters of the model",
        ),
    ] {
        match compile_sites(&row_recipe(&head, merge), &sites(SITES)) {
            Err(error) => assert!(error.to_string().contains(reason), "{head}: {error}"),
            Ok(_) => panic!("{head} is accepted"),
        }
    }
    // A model just after the branch is one model for each group.
    compile_sites(&format!("[{list}, {ridge}]"), &sites(SITES)).unwrap();

    // Two rows without a value, as null or as nothing.
    let mut facts = sites(SITES);
    set_relations(&mut facts, |index, record| match index {
        2 => drop(record.metadata.insert("site".into(), Value::Null)),
        5 => drop(record.metadata.remove("site")),
        _ => {}
    });
    let error = compile_sites(&row_recipe(&list, merge), &facts).unwrap_err();
    let expected = "2 row(s) have no value, first `s2`, `s5`";
    assert!(error.to_string().contains(expected), "{error}");

    // The held-out rows make no branch.
    let mut facts = sites(SITES);
    let held_out = json!({"records": [
        {"observation_id": "t0", "sample_id": "t0", "tags": ["partition:test"], "metadata": {"site": "C"}}
    ]});
    let cohort = PredictCohort::from_relations(
        PredictCohortRole::ExternalTest,
        serde_json::from_value::<Relations>(held_out).unwrap(),
        vec!["protein".into()],
        "3".repeat(64),
        Some("4".repeat(64)),
    );
    facts.envelope.schema_version = 2;
    facts.envelope.predict_cohort = Some(cohort.unwrap());
    let named = r#"{"A 1": ["toy:scale"], "B": ["toy:scale"], "Lot é": ["toy:scale"]}"#;
    for head in [list, by_site(named)] {
        let error = compile_sites(&row_recipe(&head, merge), &facts).unwrap_err();
        let expected = "no training partition for prediction sample `t0`";
        assert!(error.to_string().contains(expected), "{error}");
    }
}

/// One model for each group: transforms and a model in the list, and nothing after
/// the merge.
fn group_models(steps: &str) -> String {
    let ridge = r#"{"model": {"class": "toy:ridge", "params": {"alpha": 0.5}}}"#;
    format!(
        r#"[{}, {{"merge": "concat"}}]"#,
        by_site(&format!("[{steps}{ridge}]"))
    )
}

/// Folds that keep each group of `SITES` in training. The last one validates no row
/// of `Lot é`, the first one none of `A 1`.
const KEPT: [FoldRows; 3] = [
    (&[2, 3, 4, 5, 6, 7], &[0, 1]),
    (&[0, 1, 3, 5, 6, 7], &[2, 4]),
    (&[0, 1, 2, 4], &[3, 5, 6, 7]),
];

fn site_folds(folds: &[FoldRows], values: [&str; 8]) -> TrainingDataFacts {
    let mut facts = declaring(folds);
    let sites = sites(values);
    facts.relations = sites.relations;
    facts.envelope = sites.envelope;
    facts
}

/// The predictions for `new`, each row by the model of its group.
fn by_group(train: &[SampleId], new: &[SampleId], scaled: bool) -> BTreeMap<SampleId, f64> {
    let site = |id: &SampleId| SITES[id.as_str()[1..].parse::<usize>().unwrap()];
    let predict = |id: &SampleId| {
        let own = train.iter().filter(|row| site(row) == site(id)).cloned();
        let own = own.collect::<Vec<_>>();
        let rows = match scaled {
            true => scale(&features(), &own),
            false => features(),
        };
        Line::fit(&rows, &own, 1, 0.5).predict(&rows[id])
    };
    new.iter().map(|id| (id.clone(), predict(id))).collect()
}

/// Each fold and the refit fit one model for each group. The scores are those of the
/// joined predictions, and every row is predicted once by the model of its group.
#[test]
fn one_model_for_each_group_predicts_the_rows_of_its_group() {
    let facts = site_folds(&KEPT, SITES);
    for (steps, scaled) in [("", false), (r#""toy:scale", "#, true)] {
        let run = train(compile_sites(&group_models(steps), &facts).unwrap(), &facts);
        let mut expected = BTreeMap::new();
        for (train, validation) in materialized_folds(&run.request) {
            expected.extend(by_group(&train, &validation, scaled));
        }
        assert_eq!(expected.len(), 8);
        assert_same_oof(&run.oof(0), &expected);

        let [output] = run.outcome.outputs.as_slice() else {
            panic!("one output");
        };
        let merge = run.request.graph.nodes.iter();
        let merge = merge.filter(|node| node.kind == NodeKind::PredictionJoin);
        let merge = merge.collect::<Vec<_>>();
        assert_eq!(merge.len(), 1);
        assert_eq!(merge[0].metadata[GROUP_MODELS_METADATA_KEY], "site");
        assert_eq!(output.binding.node_id, merge[0].id);
        let rows = features().into_keys().collect::<Vec<_>>();
        let [block] = output.predictions.as_slice() else {
            panic!("one block of final predictions");
        };
        let values = block.values.iter().map(|row| row[0]);
        let last = block.sample_ids.iter().cloned().zip(values);
        assert_eq!(block.sample_ids.len(), 8);
        assert_same_oof(&last.collect(), &by_group(&rows, &rows, scaled));
        assert_eq!(run.outcome.execution_bundle.refit_artifacts.len(), 3);

        // The score of the comparison is the one of the join, over the eight rows.
        let reports = &run.outcome.score_set.reports;
        let average = reports.iter().find(|report| {
            report.producer_node == merge[0].id
                && report.partition == PredictionPartition::Validation
                && report
                    .fold_id
                    .as_ref()
                    .is_some_and(|id| id.as_str() == "avg")
        });
        assert_close(average.unwrap().metrics["rmse"], rmse(&expected));
    }
}

/// One group is the whole population, and a recipe with group models competes with
/// another one on the same rows.
#[test]
fn group_models_compete_with_a_single_model() {
    let facts = site_folds(&KEPT, SITES);
    let ridge = r#"{"model": {"class": "toy:ridge", "params": {"alpha": 0.5}}}"#;
    let groups = group_models("");
    let dsl = format!(r#"[{{"_or_": [{groups}, [{ridge}]]}}]"#);
    let run = train(compile_sites(&dsl, &facts).unwrap(), &facts);
    let folds = materialized_folds(&run.request);
    let joined = folds
        .iter()
        .flat_map(|(train, held)| by_group(train, held, false))
        .collect();
    let single = expected_oof(&config(false, 1, 0.5), &folds);
    assert_same_oof(&run.oof(0), &joined);
    assert_same_oof(&run.oof(1), &single);
    let scores = run.scores();
    let score = |ordinal: usize| scores[run.variants()[ordinal].as_str()];
    assert_close(score(0), rmse(&joined));
    assert_close(score(1), rmse(&single));

    let facts = sites(["A"; 8]);
    let run = train(compile_sites(&groups, &facts).unwrap(), &facts);
    let plain = expected_oof(&config(false, 1, 0.5), &alternating());
    assert_same_oof(&run.oof(0), &plain);
}

/// The out-of-fold predictions of the rows whose group is in the training part of their fold.
fn predictable(run: &Run) -> BTreeMap<SampleId, f64> {
    let site = |id: &SampleId| SITES[id.as_str()[1..].parse::<usize>().unwrap()];
    let folds = materialized_folds(&run.request).into_iter();
    let folds = folds.flat_map(|(train, mut held)| {
        held.retain(|id| train.iter().any(|row| site(row) == site(id)));
        by_group(&train, &held, false)
    });
    folds.collect()
}

/// Rows 0 and 4 are all those of `Lot é` and are held out together, so no fold can predict
/// them.
const LOST: [FoldRows; 2] = [
    (&[1, 3, 5, 7], &[0, 2, 4, 6]),
    (&[0, 2, 4, 6], &[1, 3, 5, 7]),
];

/// The other rows give the score, and the group has its final model.
#[test]
fn a_group_that_no_fold_can_predict_keeps_its_final_model() {
    let facts = site_folds(&LOST, SITES);
    let run = train(compile_sites(&group_models(""), &facts).unwrap(), &facts);
    let expected = predictable(&run);
    assert_eq!(expected.len(), 6);
    assert_same_oof(&run.oof(0), &expected);
    assert_close(run.scores()[run.variants()[0].as_str()], rmse(&expected));
    let warnings = run.outcome.warnings.iter();
    let warnings = warnings.filter(|text| text.contains("cannot be predicted"));
    let [warning] = warnings.collect::<Vec<_>>().try_into().unwrap();
    assert!(
        warning.starts_with(
            "2 training rows cannot be predicted in cross-validation, of the `site` `Lot é`: "
        ),
        "{warning}"
    );
    let rows = features().into_keys().collect::<Vec<_>>();
    let block = &run.outcome.outputs[0].predictions[0];
    let values = block.values.iter().map(|row| row[0]);
    let last = block.sample_ids.iter().cloned().zip(values);
    assert_same_oof(&last.collect(), &by_group(&rows, &rows, false));
    assert_eq!(run.outcome.execution_bundle.refit_artifacts.len(), 3);
}

/// A row that another fold predicts has its score, and the group no warning.
#[test]
fn a_group_absent_from_one_fold_is_predicted_by_the_others() {
    // Rows 0 and 4 are those of `Lot é`. The second fold trains on neither, and the third
    // one predicts row 4 from row 0.
    let folds: [FoldRows; 3] = [
        (&[0, 2, 3, 4, 5, 6, 7], &[1]),
        (&[1, 2, 3, 5, 6, 7], &[0, 4]),
        (&[0, 1, 2, 3, 5, 6, 7], &[4]),
    ];
    let facts = site_folds(&folds, SITES);
    let run = train(compile_sites(&group_models(""), &facts).unwrap(), &facts);
    let warnings = &run.outcome.warnings;
    assert!(
        warnings
            .iter()
            .any(|text| text.starts_with("1 training row cannot be predicted")),
        "{warnings:?}"
    );
    assert_same_oof(&run.oof(0), &predictable(&run));
}

/// Both recipes predict means, so the errors come by hand: 0.7 for the rows 2 and 6 of `A 1` and
/// 5.1 for its row 3, 9.8 and 5.15 for `B`, and 1.15 and 5.125 for the single model. No fold
/// predicts the rows 1 and 5 of `Lot é`, which are the hard ones of the single model: the groups
/// are better on all their rows, and the single model is on the six common rows.
#[test]
fn pipelines_are_compared_on_the_rows_that_all_of_them_predict() {
    let places = ["B", "Lot é", "A 1", "A 1", "B", "Lot é", "A 1", "B"];
    let facts = site_folds(&LOST, places);
    let mean = |errors: &[f64]| {
        let squares = errors.iter().map(|error| error * error).sum::<f64>();
        (squares / errors.len() as f64).sqrt()
    };
    let common = [2.95, 7.15, 4.425, 5.05, 0.75, 4.675];
    let every = [&common[..], &[2.95 - 9.875, 4.1 + 5.125]].concat();
    let own = mean(&[5.7, 7.6, 4.4, 3.6, 1.2, 4.65]);
    let (all, common) = (mean(&every), mean(&common));
    assert!(common < own && own < all);
    let close = |left: f64, right: f64| assert!((left - right).abs() < 1e-6, "{left} {right}");
    let groups_dsl = group_models("").replace("0.5", "1e9");
    let ridge = r#"[{"model": {"class": "toy:ridge", "params": {"alpha": 1e9}}}]"#;
    for order in [[0, 1], [1, 0]] {
        let choices = [groups_dsl.as_str(), ridge];
        let [first, second] = order.map(|index| choices[index]);
        let dsl = format!(r#"[{{"_or_": [{first}, {second}]}}]"#);
        let run = train(compile_sites(&dsl, &facts).unwrap(), &facts);
        let groups = order.iter().position(|index| *index == 0).unwrap();
        assert_eq!(run.selected_ordinal(), 1 - groups);
        let (scores, variants) = (run.scores(), run.variants());
        close(scores[variants[groups].as_str()], own);
        close(scores[variants[1 - groups].as_str()], common);
        // The score that the user reads counts the eight rows.
        close(rmse(&run.oof(1 - groups)), all);
        let mut reports = run.outcome.score_set.reports.iter();
        let report = reports.find(|report| {
            report.variant_id.as_ref() == Some(&variants[1 - groups])
                && (report.fold_id.as_ref()).is_some_and(|fold| fold.as_str() == "avg")
        });
        close(report.unwrap().metrics["rmse"], all);
        let left = &run.outcome.diagnostics["uncompared_rows"];
        assert_eq!(*left, json!([sample(1), sample(5)]));
        assert!(run.outcome.score_set.failed_variants.is_empty());
        let mut warnings = run.outcome.warnings.iter();
        assert!(!warnings.any(|text| text.starts_with("Not ranked")));
        run.outcome.validate().unwrap();
        // The outcome refuses a ranking that its predictions do not give.
        let mut other = run.outcome.clone();
        other.diagnostics.remove("uncompared_rows");
        other.outcome_fingerprint = other.compute_fingerprint().unwrap();
        let refused = other.validate().unwrap_err().to_string();
        assert!(
            refused.contains("ranking reconstructed from scores"),
            "{refused}"
        );
    }
}

/// The five rows of `Lot é` are validated together, so no fold has a model for them. The three other
/// rows are fewer than half of the eight rows of the single model.
#[test]
fn a_pipeline_scored_on_fewer_than_half_of_the_rows_leaves_the_comparison() {
    let folds: [FoldRows; 3] = [
        (&[5, 6, 7], &[0, 1, 2, 3, 4]),
        (&[0, 1, 2, 3, 4, 6, 7], &[5]),
        (&[0, 1, 2, 3, 4, 5], &[6, 7]),
    ];
    let facts = site_folds(
        &folds,
        ["Lot é", "Lot é", "Lot é", "Lot é", "Lot é", "B", "B", "B"],
    );
    // This model predicts one mean, so its score is the worse one.
    let ridge = r#"{"model": {"class": "toy:ridge", "params": {"alpha": 1e9}}}"#;
    for order in [[0, 1], [1, 0]] {
        let choices = [group_models(""), format!("[{ridge}]")];
        let [first, second] = order.map(|index| choices[index].clone());
        let dsl = format!(r#"[{{"_or_": [{first}, {second}]}}]"#);
        let run = train(compile_sites(&dsl, &facts).unwrap(), &facts);
        let groups = order.iter().position(|index| *index == 0).unwrap();
        let scores = run.scores();
        let variants = run.variants();
        assert_eq!(run.selected_ordinal(), 1 - groups);
        assert_eq!(run.oof(groups).len(), 3);
        assert_close(
            scores[variants[1 - groups].as_str()],
            rmse(&run.oof(1 - groups)),
        );
        assert!(!run.outcome.diagnostics.contains_key("uncompared_rows"));
        let [left_out] = run.outcome.score_set.failed_variants.as_slice() else {
            panic!("one variant is not ranked");
        };
        assert_eq!(left_out.variant_id, variants[groups]);
        let warnings = &run.outcome.warnings;
        let said = |text: &&String| {
            text.starts_with("Not ranked: ") && text.contains("no prediction for 5 rows: its score")
        };
        assert_eq!(warnings.iter().filter(said).count(), 1, "{warnings:?}");
        // The model of the two groups comes once, with their names.
        let said = warnings.iter().find(said).unwrap();
        assert_eq!(said.matches("toy:ridge").count(), 1, "{said}");
        assert!(said.contains(" in the branches `"), "{said}");
        assert!(said.contains("`Lot é`"), "{said}");
        assert!(!warnings
            .iter()
            .any(|text| text.contains("cannot be predicted")));
    }
}

#[test]
fn folds_that_predict_no_group_are_refused_before_the_fits() {
    let refused = |dsl: &str, facts: &TrainingDataFacts, expected: &str| {
        let request = compile_sites(dsl, facts).unwrap();
        match try_train(request, facts).map(|run| run.outcome.outcome_id) {
            Err(DagMlError::TrainingRecipeRefused(refusal)) => {
                assert_eq!(refusal.key, "site");
                assert_eq!(refusal.detail, expected);
            }
            other => panic!("{dsl}: {other:?}"),
        }
    };
    let folds: [FoldRows; 2] = [(&[0, 1, 2, 3], &[4, 5, 6]), (&[4, 5, 6, 7], &[0, 1, 2, 3])];
    let facts = site_folds(&folds, ["A", "A", "A", "A", "B", "B", "B", "B"]);
    refused(&group_models(""), &facts, "the branch by 'site' fits one model for each group, and 1 fold has no training row for 'A' (fold:declared:1: 4 validation rows), 1 fold has no training row for 'B' (fold:declared:0: 3 validation rows): no row can be predicted in cross-validation. Use folds that keep each group in training, or put one model after the merge.");
}

/// The rows of the two groups alternate, as two folds without a splitter do.
#[test]
fn folds_without_a_splitter_keep_each_group_in_training() {
    let facts = sites(["A", "B", "A", "B", "A", "B", "A", "B"]);
    let run = train(compile_sites(&group_models(""), &facts).unwrap(), &facts);
    let folds = materialized_folds(&run.request);
    let held = folds.iter().map(|(_, held)| BTreeSet::from_iter(held));
    let first = [0, 1, 4, 5].map(|row| facts.relations.records[row].sample_id.clone());
    let second = [2, 3, 6, 7].map(|row| facts.relations.records[row].sample_id.clone());
    let expected = [BTreeSet::from_iter(&first), BTreeSet::from_iter(&second)];
    assert_eq!(held.collect::<Vec<_>>(), expected);
}

/// Each group runs its list, then the steps after the branch. Each model of a list, and each other
/// model of the recipe, is one pipeline.
#[test]
fn each_model_of_a_list_is_one_model_for_each_group() {
    let facts = site_folds(&KEPT, SITES);
    let ridge = r#"{"model": {"class": "toy:ridge", "params": {"alpha": 0.5}}}"#;
    let two = format!(r#"[{ridge}, "toy:scale", {ridge}]"#);
    for (steps, scaled) in [
        (
            format!(r#"{}, {ridge}"#, by_site(r#"["toy:scale"]"#)),
            &[true][..],
        ),
        (
            format!(r#"{}, "toy:scale", {ridge}"#, by_site("[]")),
            &[true],
        ),
        (by_site(&two), &[false, true]),
        (
            format!(r#"{}, {{"merge": "concat"}}"#, by_site(&two)),
            &[false, true],
        ),
        (
            format!(
                r#"{}, "toy:scale", {ridge}"#,
                by_site(&format!("[{ridge}]"))
            ),
            &[false, true],
        ),
        (
            by_site(&format!(
                r#"[{{"branch": [[{ridge}], ["toy:scale", {ridge}]]}}]"#
            )),
            &[false, true],
        ),
    ] {
        let run = train(
            compile_sites(&format!("[{steps}]"), &facts).unwrap(),
            &facts,
        );
        assert_eq!(run.variants().len(), scaled.len(), "{steps}");
        for (ordinal, scaled) in scaled.iter().enumerate() {
            let folds = materialized_folds(&run.request);
            let expected = folds
                .iter()
                .flat_map(|(train, held)| by_group(train, held, *scaled))
                .collect();
            assert_same_oof(&run.oof(ordinal), &expected);
        }
    }

    let dsl = format!("[{ridge}, {}]", by_site(&format!("[{ridge}]")));
    let run = train(compile_sites(&dsl, &facts).unwrap(), &facts);
    let folds = materialized_folds(&run.request);
    assert_same_oof(&run.oof(0), &expected_oof(&config(false, 1, 0.5), &folds));
    assert_same_oof(&run.oof(1), &predictable(&run));
}

#[test]
fn group_models_that_cannot_run_are_refused() {
    let ridge = r#"{"model": "toy:ridge"}"#;
    let merge = r#"{"merge": "concat"}"#;
    let one = by_site(&format!("[{ridge}]"));
    let facts = site_folds(&KEPT, SITES);
    let listed = |list: &str| format!("{}, {merge}", by_site(list));
    for (steps, reason) in [
        (
            format!(r#"{one}, {{"merge": "features"}}"#),
            "end the recipe",
        ),
        (
            format!(r#"{one}, {{"merge": "predictions"}}"#),
            r#"this merge is {"merge": "concat"}"#,
        ),
        (format!("{one}, {merge}, {ridge}"), "end the recipe"),
        (
            format!("[{one}, {merge}], {ridge}"),
            "no step can follow them",
        ),
        (
            format!(
                r#"{{"branch": {{"a": [{one}, {merge}], "b": ["toy:scale"]}}}}, {{"merge": "features"}}, {ridge}"#
            ),
            "no step can follow them",
        ),
        (
            listed(&format!(r#"[{ridge}, "toy:scale"]"#)),
            "no model follows the last step",
        ),
        (
            listed(&format!(
                r#"[{{"branch": [[{ridge}], [{ridge}]]}}, {{"merge": "predictions"}}, {ridge}]"#
            )),
            "the list of a group holds",
        ),
        (
            listed(&format!(
                r#"{{"A 1": [{ridge}, {ridge}], "B": [{ridge}], "Lot é": [{ridge}]}}"#
            )),
            "the same number of models",
        ),
        (
            format!(
                r#"{}, {merge}, {ridge}"#,
                by_site(r#"[{"exclude": "toy:tall"}, "toy:scale"]"#)
            ),
            "without a model, the list of a group holds X transforms only",
        ),
        (
            format!(
                "{}, {merge}",
                one.replace(r#""steps""#, r#""min_samples": 30, "steps""#)
            ),
            "`min_samples`",
        ),
    ] {
        let error = compile_sites(&format!("[{steps}]"), &facts).unwrap_err();
        assert!(error.to_string().contains(reason), "{steps}: {error}");
    }

    let models = group_models("");
    let tuned = format!(
        r#"{{"schema":"dag-ml.pipeline-dsl.v1","dsl":{models},"tuning":{{"engine":"n4m","n_trials":2,"space":{{"model.alpha":[0.1,1.0]}}}}}}"#
    );
    let tuned = DslTrainingRecipe::from_json(&tuned).unwrap();
    let tuned =
        compile_training_request_with(&tuned, &residual_manifests(), &facts, &mut |_| Ok(()));
    let tuned = tuned.unwrap_err();
    assert!(
        tuned.to_string().contains("have no common search"),
        "{tuned}"
    );
}

#[test]
fn each_group_may_have_its_own_list_and_the_join_needs_no_merge() {
    let facts = site_folds(&KEPT, SITES);
    let written = compile_sites(&group_models(""), &facts).unwrap();
    let open = by_site(r#"[{"model": {"class": "toy:ridge"}}]"#);
    let graph = |dsl: &str| compile_sites(dsl, &facts).unwrap().graph;
    let (left, right) = (
        graph(&format!("[{open}]")),
        graph(&format!(r#"[{open}, {{"merge": "concat"}}]"#)),
    );
    assert_eq!(left, right);
    assert_eq!(left.nodes.len(), written.graph.nodes.len());

    // Another feature for the model of one group.
    let ridge = |feature: usize| json!([{"model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": 0.5}}}]);
    let lists = json!({"A 1": ridge(1), "B": ridge(0), "Lot é": ridge(1)});
    let run = train(
        compile_sites(&format!("[{}]", by_site(&lists.to_string())), &facts).unwrap(),
        &facts,
    );
    let (x, oof) = (features(), run.oof(0));
    for (rows, held) in materialized_folds(&run.request) {
        for id in held {
            let site = |id: &SampleId| {
                facts
                    .relations
                    .records
                    .iter()
                    .find(|row| row.sample_id == *id)
                    .unwrap()
                    .metadata["site"]
                    .clone()
            };
            let own = rows.iter().filter(|row| site(row) == site(&id)).cloned();
            let line = Line::fit(
                &x,
                &own.collect::<Vec<_>>(),
                usize::from(site(&id) != "B"),
                0.5,
            );
            assert_close(oof[&id], line.predict(&x[&id]));
        }
    }

    // Classes: a group whose training rows lack one gives it the lowest score.
    let mut facts = facts;
    facts.task = TrainingTask::Classification;
    let names = ["a", "b", "a", "b", "b", "a", "a", "a"];
    facts.sample_classes = (0..8)
        .map(|index| (sample(index), names[index].into()))
        .collect();
    let run = train(compile_sites(&group_models(""), &facts).unwrap(), &facts);
    let oof = run.oof(0);
    for (rows, held) in materialized_folds(&run.request) {
        for id in held {
            let site = |id: &SampleId| {
                facts
                    .relations
                    .records
                    .iter()
                    .find(|row| row.sample_id == *id)
                    .unwrap()
                    .metadata["site"]
                    .clone()
            };
            let own = rows
                .iter()
                .filter(|row| site(row) == site(&id))
                .cloned()
                .collect::<Vec<_>>();
            let scores = class_scores(
                &facts.sample_classes,
                (&x, &own),
                (&x, std::slice::from_ref(&id)),
                1,
                0.5,
            );
            assert_eq!(oof[&id], best_class(&scores[&id]));
        }
    }
}

/// The first fingerprint was written before the branches by filter and by tag, the
/// second one before the branches by metadata and the stacks.
#[test]
fn a_recipe_without_a_row_branch_keeps_its_request() {
    let sweep = DslTrainingRecipe::from_json(&fixture("dsl_training_recipe.v1.json")).unwrap();
    let request = compile_training_request(&sweep, &manifests(), &facts()).unwrap();
    assert_eq!(
        request.request_fingerprint,
        "f054325c49bf6b042b60640b2d5b963d58cc8e96b4623aa685af6f164f2f5093"
    );
    let by_filter = row_recipe(&by_filter("toy:tall"), r#""features""#);
    let request = compile_rows(&by_filter).unwrap();
    assert_eq!(
        request.request_fingerprint,
        "6c0b4dac52984811791689498be5de2e1b92ae807c63e2d2aaf9a86fabb6a688"
    );
}

/// The toy controllers and the fusion that ends a residual model.
fn residual_manifests() -> Vec<ControllerManifest> {
    let mut manifests = row_manifests();
    let fusion = HostControllerSpec::new("controller:toy.fusion", "1", NodeKind::PredictionJoin);
    let mut fusion = fusion.derive().unwrap();
    fusion.fit_scope = ControllerFitScope::Stateless;
    manifests.push(fusion);
    manifests
}

fn residual_step(options: &str) -> String {
    format!(
        r#"{{"residual": {{
            "base": {{"class": "toy:ridge", "params": {{"feature": 0, "alpha": 0.5}}}},
            "learner": {{"class": "toy:ridge", "params": {{"feature": 1, "alpha": 0.1}}}}{options}
        }}}}"#
    )
}

fn compile_residual(dsl: &str) -> Result<TrainingRequest> {
    compile_training_request(
        &recipe(dsl, r#""seed":null"#),
        &residual_manifests(),
        &facts(),
    )
}

/// The rows of its learner are corrections, which are not on the scale of the target.
#[test]
fn the_name_of_a_residual_model_is_that_of_its_sum() {
    let dsl = format!("[{}]", residual_step(r#", "name": "corrected""#));
    let nodes = compile_residual(&dsl).unwrap().graph.nodes;
    let named = nodes
        .iter()
        .filter(|node| node.metadata.contains_key("dsl_name"));
    let named = named.map(|node| (node.kind.clone(), &node.metadata["dsl_name"]));
    assert_eq!(
        named.collect::<Vec<_>>(),
        [(NodeKind::PredictionJoin, &json!("corrected"))]
    );
}

/// A residual model by hand. Two alternating halves of the fitted rows give the
/// out-of-fold base predictions, and the gate of `auto`.
struct ByHand {
    gate: Option<f64>,
    lambda: f64,
}

type Halves = [(Vec<SampleId>, Vec<SampleId>); 2];

impl ByHand {
    fn halves(rows: &[SampleId]) -> Halves {
        let mut rows = rows.to_vec();
        rows.sort();
        [0, 1].map(|half| {
            let held = |index: &usize| index % 2 == half;
            let pick = |keep: bool| {
                let rows = rows.iter().enumerate();
                rows.filter(|(index, _)| held(index) == keep)
                    .map(|(_, id)| id.clone())
                    .collect()
            };
            (pick(false), pick(true))
        })
    }

    fn residuals(rows: &[SampleId]) -> BTreeMap<SampleId, f64> {
        let (x, y) = (features(), targets());
        let mut residuals = BTreeMap::new();
        for (train, held) in Self::halves(rows) {
            let base = Line::fit(&x, &train, 0, 0.5);
            residuals.extend(held.into_iter().map(|id| {
                let value = y[&id] - base.predict(&x[&id]);
                (id, value)
            }));
        }
        residuals
    }

    fn learner(rows: &[SampleId]) -> Line {
        Line::fit_target(&features(), rows, &Self::residuals(rows), 1, 0.1)
    }

    fn gate(&self, rows: &[SampleId]) -> f64 {
        if let Some(gate) = self.gate {
            return gate;
        }
        let (x, target) = (features(), Self::residuals(rows));
        let mut learned = BTreeMap::new();
        for (train, held) in Self::halves(rows) {
            let learner = Self::learner(&train);
            learned.extend(held.into_iter().map(|id| {
                let value = learner.predict(&x[&id]);
                (id, value)
            }));
        }
        let count = target.len() as f64;
        let mean = target.values().sum::<f64>() / count;
        let spread = target.values().map(|value| (value - mean).powi(2));
        let error = target
            .iter()
            .map(|(id, value)| (value - learned[id]).powi(2));
        if error.sum::<f64>() >= spread.sum::<f64>() {
            return 0.0;
        }
        let product = target
            .iter()
            .map(|(id, value)| value * learned[id])
            .sum::<f64>();
        (product / learned.values().map(|value| value * value).sum::<f64>()).clamp(0.0, 1.0)
    }

    fn predict(&self, rows: &[SampleId], new: &[SampleId]) -> BTreeMap<SampleId, f64> {
        let x = features();
        let base = Line::fit(&x, rows, 0, 0.5);
        let learner = Self::learner(rows);
        let weight = self.lambda * self.gate(rows);
        new.iter()
            .map(|id| {
                let value = base.predict(&x[id]) + weight * learner.predict(&x[id]);
                (id.clone(), value)
            })
            .collect()
    }

    fn oof(&self) -> BTreeMap<SampleId, f64> {
        let folds = alternating();
        let folds = folds.iter();
        folds
            .flat_map(|(train, held)| self.predict(train, held))
            .collect()
    }
}

#[test]
fn a_residual_model_learns_what_its_base_misses_out_of_fold() {
    for (options, gate, lambda) in [
        ("", None, 1.0),
        (r#", "gate": true, "lam": 0.5"#, None, 0.5),
        (r#", "gate": false"#, Some(1.0), 1.0),
        (r#", "gate": 0.25, "rli_threshold": 0.1"#, Some(0.25), 1.0),
    ] {
        let request = compile_residual(&format!("[{}]", residual_step(options))).unwrap();
        assert_eq!(materialized_folds(&request), alternating());
        let run = train(request, &facts());
        let by_hand = ByHand { gate, lambda };
        assert_same_oof(&run.oof(0), &by_hand.oof());

        // The learner sees residuals only, and each row has a base that left it out.
        let rows = features().into_keys().collect::<Vec<_>>();
        for (phase, fold, target) in run.lab.residuals.lock().unwrap().iter() {
            let fitted = target.keys().cloned().collect::<Vec<_>>();
            assert_same_oof(target, &ByHand::residuals(&fitted));
            assert_eq!(fitted == rows, *phase == Phase::Refit, "{phase:?} {fold:?}");
        }
        let lines = run.lab.lines.lock().unwrap();
        assert_eq!(lines.len(), 2);
        let expected = [
            Line::fit(&features(), &rows, 0, 0.5),
            ByHand::learner(&rows),
        ];
        for line in lines.values() {
            for row in features().values() {
                assert_close(line.predict(row), expected[line.feature].predict(row));
            }
        }
        assert_eq!(run.outcome.execution_bundle.refit_artifacts.len(), 2);
        // A prediction from the stored model reads the calibrated gate of the refit.
        let gates = run.outcome.execution_bundle.metadata.get("residual_gates");
        assert_eq!(gates.is_some(), gate.is_none());
        if let Some(gates) = gates {
            let mut gates = gates.as_array().unwrap().iter();
            let refit = gates.find(|gate| gate["fold_id"].is_null()).unwrap();
            assert_close(refit["gate"].as_f64().unwrap(), by_hand.gate(&rows));
        }
    }
}

#[test]
fn a_residual_model_competes_with_a_single_model() {
    let plain = r#"{"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 60.0}}}"#;
    let best = r#"{"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 0.1}}}"#;
    let by_hand = ByHand {
        gate: Some(1.0),
        lambda: 1.0,
    };
    let residual = residual_step(r#", "gate": false"#);
    let plain_config = config(false, 1, 60.0);
    for (choices, winner) in [([plain, &residual], 1), ([&residual, plain], 0)] {
        let dsl = format!(r#"[{{"_or_": [{}, {}]}}]"#, choices[0], choices[1]);
        let run = train(compile_residual(&dsl).unwrap(), &facts());
        let scores = run.scores();
        let score = |ordinal: usize| scores[run.variants()[ordinal].as_str()];
        assert_close(score(winner), rmse(&by_hand.oof()));
        let folds = alternating();
        assert_close(
            score(1 - winner),
            rmse(&expected_oof(&plain_config, &folds)),
        );
        assert_eq!(run.selected_ordinal(), winner);
        assert_same_oof(&run.oof(winner), &by_hand.oof());
        assert_eq!(run.outcome.execution_bundle.refit_artifacts.len(), 2);
    }
    // The same models one after the other are two final models.
    let run = train(
        compile_residual(&format!("[{residual}, {plain}, {residual}]")).unwrap(),
        &facts(),
    );
    assert_same_oof(&run.oof(0), &by_hand.oof());
    assert_same_oof(&run.oof(1), &expected_oof(&plain_config, &alternating()));
    assert_same_oof(&run.oof(2), &by_hand.oof());
    // The other candidate wins too.
    let dsl = format!(r#"[{{"_or_": [{residual}, {best}]}}]"#);
    let run = train(compile_residual(&dsl).unwrap(), &facts());
    assert_eq!(run.selected_ordinal(), 1);
    assert_eq!(run.outcome.execution_bundle.refit_artifacts.len(), 1);
    // Two residual models compete.
    let gated = residual_step("");
    let dsl = format!(r#"[{{"_or_": [{gated}, {residual}]}}]"#);
    let run = train(compile_residual(&dsl).unwrap(), &facts());
    let scores = run.scores();
    let automatic = ByHand {
        gate: None,
        lambda: 1.0,
    };
    for (ordinal, model) in [automatic, by_hand].iter().enumerate() {
        let score = scores[run.variants()[ordinal].as_str()];
        assert_close(score, rmse(&model.oof()));
    }
}

#[test]
fn a_residual_model_reads_the_features_of_the_steps_before_it() {
    let step = residual_step(r#", "gate": false"#);
    let run = train(
        compile_residual(&format!(r#"["toy:scale", {step}]"#)).unwrap(),
        &facts(),
    );
    let mut expected = BTreeMap::new();
    for (train, held) in alternating() {
        let (y, mut target) = (targets(), BTreeMap::new());
        for (inner, inner_held) in ByHand::halves(&train) {
            let x = scale(&features(), &inner);
            let base = Line::fit(&x, &inner, 0, 0.5);
            for id in inner_held {
                target.insert(id.clone(), y[&id] - base.predict(&x[&id]));
            }
        }
        let x = scale(&features(), &train);
        let base = Line::fit(&x, &train, 0, 0.5);
        let learner = Line::fit_target(&x, &train, &target, 1, 0.1);
        for id in held {
            let value = base.predict(&x[&id]) + learner.predict(&x[&id]);
            expected.insert(id, value);
        }
    }
    assert_same_oof(&run.oof(0), &expected);
    // One fold fits the shared step once per fold of the base.
    assert_eq!(run.outcome.execution_bundle.refit_artifacts.len(), 2);
}

#[test]
fn a_residual_model_keeps_the_groups_together_in_its_inner_folds() {
    let mut facts = declaring(&[
        (&[4, 5, 6, 7], &[0, 1, 2, 3]),
        (&[0, 1, 2, 3], &[4, 5, 6, 7]),
    ]);
    // Consecutive samples share a group, so alternating halves would split them.
    set_relations(&mut facts, |index, record| {
        record.group_id = Some(GroupId::new(format!("g{}", index / 2)).unwrap());
    });
    let request = compile_training_request(
        &recipe(
            &format!("[{}]", residual_step(r#", "gate": false"#)),
            r#""seed":null"#,
        ),
        &residual_manifests(),
        &facts,
    )
    .unwrap();
    let run = train(request, &facts);
    let fits = run.lab.fits.lock().unwrap();
    for (.., rows) in fits.iter() {
        assert_eq!(rows.len() % 2, 0);
        for id in rows {
            let index: usize = id.as_str()[1..].parse().unwrap();
            assert!(rows.contains(&sample(index ^ 1)), "{rows:?}");
        }
    }
}

#[test]
fn the_training_parameters_of_a_learner_have_three_places() {
    let inside = residual_step(r#", "train_params": {"alpha": 9.0}"#);
    let beside = residual_step("").replacen('{', r#"{"train_params": {"alpha": 9.0}, "#, 1);
    let learner = r#"{"class": "toy:ridge", "params": {"feature": 1, "alpha": 0.1}}"#;
    let wrapped = format!(r#"{{"model": {learner}, "train_params": {{"alpha": 9.0}}}}"#);
    let wrapped = residual_step("").replace(learner, &wrapped);
    let nearest = wrapped.replacen('{', r#"{"train_params": {"alpha": 2.0}, "#, 1);
    let graph = |step: &str| compile_residual(&format!("[{step}]")).unwrap().graph;
    let expected = graph(&inside);
    assert_ne!(expected, graph(&residual_step("")));
    for step in [beside, wrapped, nearest] {
        assert_eq!(graph(&step), expected, "{step}");
    }
}

#[test]
fn a_residual_step_that_cannot_run_is_refused() {
    let ridge = r#"{"class": "toy:ridge"}"#;
    let step = residual_step("");
    let predictions = format!(r#"{{"branch": [[{{"model": {ridge}}}], [{{"model": {ridge}}}]]}}"#);
    let refused = [
        (
            format!(r#"{{"residual": {{"base": {ridge}}}}}"#),
            "both `base` and `learner`",
        ),
        (
            format!(r#"{{"residual": {{"base": {step}, "learner": {ridge}}}}}"#),
            "is a residual model",
        ),
        (residual_step(r#", "gate": "always""#), "`gate` must be"),
        (residual_step(r#", "lam": "1""#), "`lam` must be a number"),
        (
            residual_step(r#", "finetune_space": {"alpha": [1, 2]}"#),
            "finetune_space",
        ),
        (residual_step(r#", "lambda": 2"#), "lambda"),
        // Only the preparation of X or of the target comes before.
        (
            format!(r#"{predictions}, {{"merge": "all"}}"#),
            "write one model after this merge",
        ),
        (
            format!(
                r#"{}, {{"merge": "concat"}}, {step}"#,
                by_filter("toy:tall")
            ),
            "preprocessing steps only",
        ),
        (
            format!(
                r#"{{"branch": [[{step}], [{{"model": {ridge}}}]]}},
                    {{"merge": "predictions"}}, {{"model": "toy:stack_mean"}}"#
            ),
            "a stack cannot read a residual model",
        ),
    ];
    for (steps, message) in refused {
        let error = compile_residual(&format!("[{steps}]"))
            .unwrap_err()
            .to_string();
        assert!(error.contains(message), "{steps}: {error}");
    }
    let mut facts = facts();
    facts.task = TrainingTask::Classification;
    let recipe = recipe(&format!("[{step}]"), r#""seed":null"#);
    let error = compile_training_request(&recipe, &residual_manifests(), &facts).unwrap_err();
    assert!(
        error.to_string().contains("requires a regression target"),
        "{error}"
    );
}

/// The features of two branches, a target step and a sweep inside the base.
#[test]
fn a_residual_model_follows_a_feature_branch_and_sweeps_its_base() {
    let dsl = r#"[
        {"branch": [["toy:scale"], ["toy:scale", "toy:scale"]]},
        {"merge": "features"},
        {"residual": {
            "base": {"class": "toy:ridge", "params": {"alpha": {"_or_": [0.1, 2.0, 9.0]}}},
            "learner": {"class": "toy:ridge"},
            "train_params": {"rounds": 5}, "name": "Corrected"
        }}
    ]"#;
    let request = compile_residual(dsl).unwrap();
    let nodes = &request.graph.nodes;
    let of_kind = |kind| {
        nodes
            .iter()
            .filter(move |node| node.kind == kind)
            .collect::<Vec<_>>()
    };
    assert_eq!(of_kind(NodeKind::PredictionJoin).len(), 3);
    let learners = of_kind(NodeKind::Model)
        .into_iter()
        .filter(|node| node.metadata.contains_key("residual_target_execution"))
        .collect::<Vec<_>>();
    assert_eq!(learners.len(), 3);
    assert!(learners.iter().all(|node| node.params["rounds"] == 5));
    let alphas = of_kind(NodeKind::Model).into_iter().filter_map(|node| {
        let alpha = node.params.get("alpha")?;
        alpha.as_f64()
    });
    assert_eq!(alphas.collect::<Vec<_>>(), [0.1, 2.0, 9.0]);
}

/// The steps that the Python SDK writes for the same recipe, with toy operators.
#[test]
fn the_graph_of_a_residual_model_is_the_one_of_the_python_sdk() {
    let python = json!({
        "id": "nirs4all-residual-model",
        "inner_cv": {"kind": "kfold", "n_splits": 2, "shuffle": false, "seed": null},
        "steps": [
            {"kind": "transform", "id": "residual.prefix:0", "operator": "toy:scale"},
            {"kind": "branch", "mode": "duplication", "branches": [
                {"id": "branch_0", "steps": [
                    {"kind": "model", "id": "branch:0.node:0", "operator": "toy:ridge",
                     "params": {"feature": 0, "alpha": 0.5}}
                ]}
            ]},
            {"kind": "merge_model", "id": "model:residual.learner", "operator": "toy:ridge",
             "params": {"feature": 1, "alpha": 0.1}, "include_original_data": true,
             "metadata": {
                "controller_id": "controller:nirs4all.residual_learner",
                "residual_target_execution": "nested_oof_v1",
                "stacking_refit_oof": "partitioned_inner_v1",
                "residual_lambda": 0.5,
                "residual_gate": "auto",
                "residual_rli_threshold": 0.0
             }}
        ]
    });
    let mut registry = ControllerRegistry::new();
    for manifest in residual_manifests() {
        registry.register(manifest).unwrap();
    }
    let spec = parse_pipeline_dsl_json(python.to_string().as_bytes()).unwrap();
    let python = compile_pipeline_dsl_with_controller_registry(&spec, &registry).unwrap();
    let step = residual_step(r#", "lam": 0.5"#);
    let native = compile_residual(&format!(r#"["toy:scale", {step}]"#)).unwrap();

    // Python declares the inner folds for the campaign, this route on the learner.
    let mut nodes = native.graph.nodes.iter();
    let inner = nodes.find_map(|node| node.metadata.get("dsl_inner_cv"));
    assert_eq!(inner, Some(&serde_json::to_value(&spec.inner_cv).unwrap()));

    // The names of the nodes, and what each side adds for its own controllers.
    let normal = |graph: &GraphSpec, names: [&str; 3]| {
        let mut text = serde_json::to_string(&(&graph.nodes, &graph.edges)).unwrap();
        for (index, name) in names.iter().enumerate() {
            text = text.replace(name, &format!("n{index}"));
        }
        let mut value: Value = serde_json::from_str(&text).unwrap();
        for node in value[0].as_array_mut().unwrap() {
            node.as_object_mut().unwrap().remove("operator");
            // The reference of an operator, as a parameter of the toy controllers.
            node["params"].as_object_mut().unwrap().remove("method_id");
            let metadata = node["metadata"].as_object_mut().unwrap();
            for own in [
                "controller_id",
                "refit_prediction_partition",
                "dsl_compat_keyword",
                "dsl_minimal_operator_alias",
                "dsl_inner_cv",
            ] {
                metadata.remove(own);
            }
        }
        value
    };
    assert_eq!(
        normal(
            &native.graph,
            ["transform:compat.0", "model:compat.1", "model:compat.2"]
        ),
        normal(
            &python,
            [
                "residual.prefix:0",
                "branch:0.node:0",
                "model:residual.learner"
            ]
        )
    );
}

/// A recipe with `tuning`, whose fields are JSON text.
fn searching(dsl: &str, tuning: &str) -> DslTrainingRecipe {
    let recipe = DslTrainingRecipe::from_json(&format!(
        r#"{{"schema":"dag-ml.pipeline-dsl.v1","dsl":{dsl},"tuning":{{{tuning}}}}}"#
    ));
    recipe.unwrap()
}

fn compile_search(
    recipe: &DslTrainingRecipe,
    facts: &TrainingDataFacts,
) -> Result<TrainingRequest> {
    compile_training_request_with(recipe, &manifests(), facts, &mut |_| Ok(()))
}

const MODELS: &str = r#"[
    {"_or_": [null, "toy:scale"]},
    {"model": {"_or_": [
        {"class": "toy:ridge", "params": {"feature": 0, "alpha": 1.0}},
        {"class": "toy:ridge", "params": {"feature": 1, "alpha": 1.0}}
    ]}}
]"#;

#[test]
fn the_words_of_a_search_are_read_in_any_case_and_with_spaces() {
    let read = |engine: &str, direction: &str, sampler: &str, pruner: &str| {
        let fields = serde_json::json!({"engine": engine, "direction": direction,
            "sampler": sampler, "pruner": pruner, "space": {"model.alpha": [0.1, 2.0]}});
        serde_json::from_value::<DslTuningOptions>(fields)
    };
    let written = read(" N4M ", "MINIMIZE", " RANDOM ", " HyperBand ").unwrap();
    assert_eq!(
        written,
        read("n4m", "minimize", "random", "hyperband").unwrap()
    );
    let (sampler, pruner) = written.optimizer().unwrap();
    assert_eq!(
        (sampler, pruner),
        (HpoSampler::Random, HpoPruner::Hyperband)
    );
    assert!(read("n4 m", "minimize", "random", "none").is_err());
}

#[test]
fn binary_is_the_ternary_sampler_of_methods() {
    let sampler = |text: &str| {
        let options = serde_json::from_str::<DslTuningOptions>(text).unwrap();
        options.optimizer().map(|(sampler, _)| sampler)
    };
    for text in [
        r#"{"sampler": "binary", "space": {"model.alpha": [0.1, 2.0]}}"#,
        r#"{"sampler": "Binary", "space": {"model.alpha": [0.1, 2.0]}}"#,
        r#"{"phases": [{"n_trials": 2, "sampler": "binary"}], "space": {"model.alpha": [0.1, 2.0]}}"#,
    ] {
        assert_eq!(sampler(text).unwrap(), HpoSampler::Ternary);
        assert!(compile_search(&searching(MODELS, &text[1..text.len() - 1]), &facts()).is_ok());
    }
}

/// `auto` of a phase is that of a whole search: a grid for lists, else `tpe`.
#[test]
fn the_phases_of_a_search_name_their_samplers() {
    let options = |phases: &str, alpha: &str| {
        serde_json::from_str::<DslTuningOptions>(&format!(
            r#"{{"engine": "optuna", "phases": {phases}, "space": {{"model.alpha": {alpha}}}}}"#
        ))
    };
    let samplers = |alpha: &str| {
        let phases = r#"[{"n_trials": 1, "sampler": "auto"}, {"n_trials": 2}, {"n_trials": 1, "sampler": "Random"}]"#;
        let options = options(phases, alpha).unwrap();
        let samplers = options.phases.iter();
        let samplers = samplers.map(|phase| options.phase_sampler(phase).to_owned());
        samplers.collect::<Vec<_>>()
    };
    assert_eq!(samplers("[0.1, 2.0]"), ["grid", "tpe", "random"]);
    let range = r#"{"type": "float", "low": 0.1, "high": 2.0}"#;
    assert_eq!(samplers(range), ["tpe", "tpe", "random"]);
    let refused = |phases: &str| options(phases, "[0.1]").unwrap_err().to_string();
    assert!(refused("[]").contains("`phases` is empty"));
    assert!(refused(r#"[[2, "random"]]"#).contains("expected a map"));

    // A grid tries the points of whole numbers and of steps, in the first phase or in another.
    for phases in [
        r#""sampler":"grid""#,
        r#""phases":[{"n_trials":1,"sampler":"random"},{"n_trials":2,"sampler":"grid"}]"#,
    ] {
        let run = |alpha: &str| {
            let tuning = format!(r#""engine":"optuna",{phases},"space":{{"model.alpha":{alpha}}}"#);
            compile_search(&searching(MODELS, &tuning), &facts()).map(|_| ())
        };
        run(r#"{"type":"float","low":0.0,"high":1.0,"step":0.5}"#).unwrap();
        let error = run(r#"{"type":"float","low":0.0,"high":1.0}"#).unwrap_err();
        assert!(
            error.to_string().contains("a grid needs the `step`"),
            "{error}"
        );
    }
}

#[test]
fn a_tuning_that_cannot_run_is_refused_at_the_recipe() {
    let space = r#""space":{"model.alpha":[0.1,2.0]}"#;
    for (tuning, words) in [
        (
            r#""space":{"scale.ddof":[0,1]}"#,
            "key `scale.ddof`: no step of the recipe has this name, and its model has no such parameter; write `<name of the step>.<parameter>`",
        ),
        (
            r#""space":{"alpha":[1],"model__alpha":[0,1]}"#,
            "key `model__alpha`: `alpha` names the same parameter; write one of them",
        ),
        (
            r#""space":{"model.gamma":[1.0]}"#,
            "key `model.gamma`: no model of the recipe has this parameter",
        ),
        (
            r#""space":{"model.method_id":[1.0]}"#,
            "key `model.method_id`: no model",
        ),
        (
            r#""space":{"model.solver":["svd"]}"#,
            "key `model.solver`: no model of the recipe has this parameter",
        ),
        (
            r#""space":{"model.alpha":[]}"#,
            "`model.alpha` has no values",
        ),
        (r#""space":{"model.alpha":[1,1]}"#, "or one twice"),
        (r#""space":{}"#, "search space has no parameters"),
        (
            r#""space":{"model.alpha":{"type":"float","low":2.0,"high":1.0}}"#,
            "`model.alpha` has invalid bounds",
        ),
        (
            r#""space":{"model.alpha":{"type":"float","low":0.0,"high":1.0,"log":true}}"#,
            "`model.alpha` has invalid bounds",
        ),
        (
            r#""space":{"model.alpha":{"type":"int","low":1,"high":2.5}}"#,
            "takes whole numbers",
        ),
        (
            &format!(r#""sampler":"grid","pruner":"median",{space}"#),
            "key `pruner`: a grid tries every value to its end",
        ),
        (
            r#""sampler":"grid","space":{"model.alpha":{"type":"float","low":0.0,"high":1.0}}"#,
            "key `model.alpha`: a grid needs the `step` of a range",
        ),
        (
            &format!(r#""phases":[{{"n_trials":2,"sampler":"grid"}}],{space}"#),
            "key `phases`: `grid` tries every value alone",
        ),
        (
            &format!(r#""n_trials":3,"phases":[{{"n_trials":2}}],{space}"#),
            "key `n_trials`: `n_trials` asks for 3 trials and the `phases` have 2: remove `n_trials`",
        ),
        (
            &format!(r#""force_params":{{"model.alpha":7.0}},{space}"#),
            "key `model.alpha`: 7.0 is not one of the choices",
        ),
        (
            &format!(r#""force_params":{{"model.beta":0.1}},{space}"#),
            "key `model.beta`: this parameter is not searched",
        ),
        (
            r#""space":{"model.alpha":{"type":"float","low":0.0,"high":1.0,"when":{"model.feature":2}},"model.feature":[0,1]}"#,
            "key `model.alpha`: `model.feature` has no choice 2",
        ),
        (
            r#""space":{"model.alpha":{"type":"sorted_tuple","length":["int",1,2],"low":0,"high":1}}"#,
            "key `model.alpha`: `n4m` takes a tuple of one length",
        ),
        (
            &format!(r#""engine":"optuna","sampler":"lhs",{space}"#),
            "key `sampler`: `optuna` has no `lhs`; write one of auto, grid, tpe, random, cmaes",
        ),
        (
            &format!(r#""pruner":"best",{space}"#),
            "`n4m` has no `best`; write one of none, median, successive_halving",
        ),
        (
            &format!(r#""direction":"minimize","metric":"r2",{space}"#),
            "`r2` has the opposite objective",
        ),
        (
            &format!(r#""metric":"speed",{space}"#),
            "unknown metric `speed`; the metrics are mse, rmse",
        ),
    ] {
        let result = compile_search(&searching(MODELS, tuning), &facts());
        let error = result.err().unwrap_or_else(|| panic!("{tuning} runs"));
        assert!(error.to_string().contains(words), "{tuning}: {error}");
        assert_eq!(error.category(), "validation");
    }
    let mut two = searching(MODELS, &format!(r#""metric":"mae",{space}"#));
    two.selection = Some(serde_json::from_value(json!({"metric": "rmse"})).unwrap());
    let error = compile_search(&two, &facts()).unwrap_err().to_string();
    assert!(error.contains("two ranking metrics"), "{error}");
    let stack = r#"[{"branch": [["toy:ridge"], [{"model": {"class": "toy:ridge", "params": {"alpha": 1.0}}}]]},
        {"merge": "predictions"}, {"model": "toy:stack_mean"}]"#;
    let error = compile_search(&searching(stack, space), &facts())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("the pipeline has 3 models: give a `name`"),
        "{error}"
    );
    // The mean of two models is no model.
    let mean = stack.replace(
        r#"{"merge": "predictions"}, {"model": "toy:stack_mean"}"#,
        r#"{"merge": "mean"}"#,
    );
    let error = compile_search(&searching(&mean, space), &facts());
    let error = error.unwrap_err().to_string();
    assert!(error.contains("one last model"), "{error}");

    // A field of the Python SDK only, a range written as text and no trial.
    for text in [
        r#""resume":true,"space":{"model.alpha":[1.0]}"#,
        r#""space":{"model.alpha":"0:1"}"#,
        r#""n_trials":0,"space":{"model.alpha":[1.0]}"#,
    ] {
        let text = format!(
            r#"{{"schema":"dag-ml.pipeline-dsl.v1","dsl":{MODELS},"tuning":{{"engine":"n4m",{text}}}}}"#
        );
        let error = DslTrainingRecipe::from_json(&text).unwrap_err().to_string();
        assert!(
            error.contains("unknown field `resume`")
                || error.contains("a search takes a list of values")
                || error.contains("a nonzero u32"),
            "{error}"
        );
    }
}

#[test]
fn a_host_without_an_optimiser_refuses_a_search() {
    let recipe = searching(MODELS, r#""space":{"model.alpha":[0.1,2.0]}"#);
    let error = compile_training_request(&recipe, &manifests(), &facts()).unwrap_err();
    assert!(
        error.to_string().contains("needs a host with an optimiser"),
        "{error}"
    );
}

#[test]
fn the_request_signs_its_search_and_no_spelling_of_its_numbers() {
    let text = r#""seed":3,"space":{"model.alpha":{"type":"float","low":1,"high":2}}"#;
    let request = |tuning: &str| compile_search(&searching(MODELS, tuning), &facts()).unwrap();
    let signed = request(text);
    let same = request(&text.replace(r#""low":1,"high":2"#, r#""low":1.0,"high":2.0"#));
    assert_eq!(signed.request_fingerprint, same.request_fingerprint);
    let other = request(&text.replace(r#""seed":3"#, r#""seed":4"#));
    assert_ne!(signed.request_id, other.request_id);
    let plain = compile(MODELS).unwrap();
    assert_ne!(signed.request_id, plain.request_id);
    assert!(plain.campaign.metadata["dsl_training_recipe"]
        .get("tuning")
        .is_none());
    let metric = request(r#""metric":"r2","space":{"model.alpha":[0.1]}"#);
    assert_eq!(metric.options.selection.metric.name, "r2");
}

/// An optimiser that follows a list of structures and `alpha` values.
struct Script {
    structures: Vec<HostHpoStructuralRecipe>,
    trials: Vec<(usize, f64)>,
    /// The score above which a trial stops after its first fold.
    prune_above: f64,
    told: Rc<RefCell<Vec<String>>>,
}

impl HostHpoProposalSource for Script {
    fn ask(&mut self, index: u32) -> Result<Option<BTreeMap<String, Value>>> {
        let (structure, alpha) = self.trials[index as usize];
        let structure = &self.structures[structure];
        let mut params = BTreeMap::from([(STRUCTURE_PARAMETER.into(), json!(structure.recipe_id))]);
        params.extend(
            structure
                .parameter_bindings
                .keys()
                .map(|path| (path.clone(), json!(alpha))),
        );
        Ok(Some(params))
    }
    fn tell(&mut self, _: u32, _: f64) -> Result<()> {
        self.told.borrow_mut().push("scored".into());
        Ok(())
    }
    fn report_intermediate(&mut self, _: u32, _: u32, score: f64) -> Result<bool> {
        Ok(score > self.prune_above)
    }
    fn pruned(&mut self, _: u32) -> Result<()> {
        self.told.borrow_mut().push("pruned".into());
        Ok(())
    }
    fn fail(&mut self, _: u32, error: &str) -> Result<()> {
        self.told.borrow_mut().push(error.into());
        Ok(())
    }
}

/// Search with a script, then train the winner.
fn search(
    dsl: &str,
    tuning: &str,
    trials: &[(usize, f64)],
    prune_above: f64,
    facts: &TrainingDataFacts,
) -> Result<(Run, Vec<String>)> {
    search_with(dsl, tuning, trials, prune_above, facts, None)
}

/// Keeps the finished trials and stops the search when it has `stop` of them.
struct Keeper {
    kept: Option<HostHpoCheckpoint>,
    stop: usize,
}

impl HostHpoProgress for Keeper {
    fn checkpoint(&mut self, trials: &HostHpoCheckpoint, _: HostHpoSearchStatus) -> Result<bool> {
        self.kept = Some(trials.clone());
        Ok(trials.trials.len() != self.stop)
    }
}

fn search_with(
    dsl: &str,
    tuning: &str,
    trials: &[(usize, f64)],
    prune_above: f64,
    facts: &TrainingDataFacts,
    keeper: Option<&mut Keeper>,
) -> Result<(Run, Vec<String>)> {
    let count = format!(r#""n_trials":{},"#, trials.len());
    let count = if trials.is_empty() { "" } else { &count };
    let recipe = searching(dsl, &format!("{count}{tuning}"));
    let mut request = compile_search(&recipe, facts)?;
    request.options.artifacts.fitted_artifacts = FittedArtifactMode::AllowHostSidecar;
    request.request_fingerprint = request.compute_fingerprint()?;
    let search = StructureSearch::new(&request, &recipe)?;
    let told = Rc::new(RefCell::new(Vec::new()));
    let mut script = |search: &StructureSearch| {
        Ok(Box::new(Script {
            structures: search.structures().to_vec(),
            trials: trials.to_vec(),
            prune_above,
            told: told.clone(),
        }) as Box<dyn HostHpoProposalSource>)
    };
    let (_, controllers, provider) = bench(&request, facts);
    let checkpoint = keeper.map(|progress| SearchCheckpoint {
        finished: progress.kept.clone(),
        progress,
    });
    let found = search.run(&mut script, &controllers, &provider, checkpoint)?;
    let mut run = try_train(found.request.clone(), facts)?;
    run.outcome = found.describe(run.outcome)?;
    TrainingOutcome::from_json(&serde_json::to_string(&run.outcome).unwrap()).unwrap();
    let told = told.take();
    Ok((run, told))
}

const ALPHA: &str = r#""space":{"model.alpha":[0.05,0.1,2.0,40.0,-1.0]}"#;

/// The mean over the folds of the RMSE of one candidate fitted alone.
fn expected_trial(config: &Config, folds: &Folds) -> f64 {
    let scores = folds
        .iter()
        .map(|fold| rmse(&expected_oof(config, &vec![fold.clone()])));
    scores.sum::<f64>() / folds.len() as f64
}

#[test]
fn a_search_that_stopped_continues_without_fitting_its_finished_trials_again() {
    let facts = declaring(&[
        (&[0, 1, 2, 3], &[4, 5, 6, 7]),
        (&[4, 5, 6, 7], &[0, 1, 2, 3]),
    ]);
    let tuning = format!(r#""pruner":"median",{ALPHA}"#);
    let trials = [(0, 2.0), (3, 40.0), (2, -1.0), (3, 0.05), (2, 0.1)];
    let run =
        |keeper: Option<&mut Keeper>| search_with(MODELS, &tuning, &trials, 5.0, &facts, keeper);
    let (whole, told) = run(None).unwrap();

    // A stop after two trials, then a search of three trials in all.
    let mut keeper = Keeper {
        kept: None,
        stop: 2,
    };
    run(Some(&mut keeper)).unwrap();
    assert_eq!(keeper.kept.as_ref().unwrap().trials.len(), 2);
    keeper.stop = usize::MAX;
    let short = &trials[..3];
    search_with(MODELS, &tuning, short, 5.0, &facts, Some(&mut keeper)).unwrap();
    assert_eq!(keeper.kept.as_ref().unwrap().trials.len(), 3);
    let (resumed, again) = run(Some(&mut keeper)).unwrap();
    assert_eq!(again, told);
    let (whole, resumed) = (whole.outcome, resumed.outcome);
    let known = |run: &TrainingOutcome| {
        let trials = run.variant_records.iter();
        let trials = trials.map(|one| (one.params.clone(), one.status, one.score));
        trials.collect::<Vec<_>>()
    };
    assert_eq!(known(&resumed), known(&whole));
    assert_eq!(resumed.diagnostics["tuning"], whole.diagnostics["tuning"]);
    let timed = |one: &VariantRecord| one.elapsed_ns.is_some();
    assert!(!resumed.variant_records[..3].iter().any(timed));

    // Another proposal, other data and other options are not the same search.
    let other = [(1, 2.0), (3, 40.0), (2, -1.0), (3, 0.05), (2, 0.1)];
    let error = search_with(MODELS, &tuning, &other, 5.0, &facts, Some(&mut keeper));
    let error = error.err().unwrap().to_string();
    assert!(error.contains("other parameters for trial 0"), "{error}");
    // The first trials are also in the space of the last search.
    let wider = tuning.replace("-1.0]", "-1.0,-2.0]");
    let forced = format!(r#""force_params":{{"model.alpha":2.0}},{tuning}"#);
    for options in [ALPHA, &wider, &forced] {
        let error = search_with(MODELS, options, &trials, 5.0, &facts, Some(&mut keeper));
        let error = error.err().unwrap().to_string();
        assert!(error.contains("another search: other options"), "{error}");
    }
    let steps = MODELS.replacen(r#""alpha": 1.0"#, r#""alpha": 3.0"#, 1);
    assert_ne!(steps, MODELS);
    let error = search_with(&steps, &tuning, &trials, 5.0, &facts, Some(&mut keeper));
    let error = error.err().unwrap().to_string();
    assert!(error.contains("another search: another recipe"), "{error}");
}

/// The structures of [`MODELS`]: the scaler and the feature of the model.
const STRUCTURES: [(bool, usize); 4] = [(false, 0), (false, 1), (true, 0), (true, 1)];

#[test]
fn a_search_scores_each_trial_on_the_same_folds_and_trains_the_winner() {
    // Unequal folds: the mean of the folds and the pooled score differ.
    let facts = declaring(&[
        (&[0, 1, 2, 3, 4], &[5, 6, 7]),
        (&[5, 6, 7], &[0, 1, 2, 3, 4]),
    ]);
    let ids = |range: std::ops::Range<usize>| range.map(sample).collect::<Vec<_>>();
    let folds = vec![(ids(0..5), ids(5..8)), (ids(5..8), ids(0..5))];
    // The best trial comes twice: the first one wins.
    let trials = [
        (0, 2.0),
        (3, 2.0),
        (1, 40.0),
        (3, 0.05),
        (2, 0.1),
        (3, 0.05),
        (1, 2.0),
    ];
    let (run, _) = search(MODELS, ALPHA, &trials, f64::INFINITY, &facts).unwrap();
    let configs = trials.map(|(structure, alpha)| {
        let (scaled, feature) = STRUCTURES[structure];
        config(scaled, feature, alpha)
    });
    let scores = configs.iter().map(|config| expected_trial(config, &folds));
    let scores = scores.collect::<Vec<_>>();
    let records = &run.outcome.variant_records;
    assert_eq!(records.len(), trials.len());
    for (index, (record, score)) in records.iter().zip(&scores).enumerate() {
        assert_close(record.score.unwrap(), *score);
        assert_eq!(
            record.variant_id.as_str(),
            format!("host_hpo:trial:{index:010}")
        );
        assert_eq!(record.status, VariantStatus::Scored);
        assert!(record.elapsed_ns.is_some());
        let model = record.choices.last().unwrap();
        assert_eq!(model.params["alpha"], json!(trials[index].1));
        assert_eq!(record.choices.len(), 1 + usize::from(configs[index].scaled));
    }
    let best = (0..scores.len())
        .min_by(|a, b| scores[*a].total_cmp(&scores[*b]))
        .unwrap();
    assert_eq!(best, 3);
    let tuning = &run.outcome.diagnostics["tuning"];
    assert_eq!(tuning["best_trial"], json!(best));
    assert_eq!(tuning["best_params"], json!({"model.alpha": 0.05}));
    assert_close(tuning["best_value"].as_f64().unwrap(), scores[best]);
    assert_eq!(
        records[1].params,
        BTreeMap::from([("model.alpha".into(), json!(2.0))])
    );
    assert_eq!(tuning["engine"], json!("n4m"));
    assert_eq!(
        (
            &tuning["n_scored"],
            &tuning["sampler"],
            &tuning["seed"],
            &tuning["fold_score_reduction"]
        ),
        (&json!(7), &json!("tpe"), &json!(0), &json!("mean"))
    );
    assert_run_is_sound(&run, &[config(true, 1, 0.05)], &folds);
}

#[test]
fn a_failed_or_pruned_trial_is_told_and_never_ranked() {
    let trials = [(1, -1.0), (0, 2.0), (1, 2.0), (3, 0.1), (3, -1.0)];
    let tuning = format!(r#""pruner":"median",{ALPHA}"#);
    let (run, told) = search(MODELS, &tuning, &trials, 3.0, &facts()).unwrap();
    let status = run.outcome.variant_records.iter().map(|trial| trial.status);
    use VariantStatus::{Failed, Pruned, Scored};
    assert_eq!(
        status.collect::<Vec<_>>(),
        [Failed, Pruned, Scored, Scored, Failed]
    );
    assert_eq!(told[1..4], ["pruned", "scored", "scored"]);
    assert!(
        told[0].contains("This error occurred in trial 0 ("),
        "{}",
        told[0]
    );
    let scored = run
        .outcome
        .variant_records
        .iter()
        .map(|trial| trial.score.is_some());
    assert_eq!(
        scored.collect::<Vec<_>>(),
        [false, false, true, true, false]
    );
    let tuning = &run.outcome.diagnostics["tuning"];
    assert_eq!(
        (
            &tuning["best_trial"],
            &tuning["n_scored"],
            &tuning["n_pruned"],
            &tuning["n_failed"]
        ),
        (&json!(3), &json!(2), &json!(1), &json!(2))
    );
    let [warning] = run.outcome.warnings.as_slice() else {
        panic!("{:?}", run.outcome.warnings)
    };
    assert!(
        warning.starts_with(
            "2 of 5 trials failed and are not in the comparison: \"toy:ridge\" {\"alpha\":-1.0"
        ),
        "{warning}"
    );
    assert!(
        warning.contains("(ValueError: alpha is negative, fold 0); "),
        "{warning}"
    );
    assert!(
        warning.ends_with("The best trial is chosen among the 2 that worked."),
        "{warning}"
    );

    let error = search(MODELS, ALPHA, &[(0, -1.0), (3, -1.0)], 9.0, &facts());
    let error = error.err().unwrap().to_string();
    assert!(
        error.contains("the model failed") && error.contains("trial 0"),
        "{error}"
    );
}

#[test]
fn a_recipe_with_one_structure_searches_its_parameters() {
    let dsl = r#"["toy:scale", {"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 1.0}}}]"#;
    let trials = [(0, 40.0), (0, 0.1), (0, 2.0)];
    let (run, _) = search(dsl, ALPHA, &trials, f64::INFINITY, &facts()).unwrap();
    for (record, (_, alpha)) in run.outcome.variant_records.iter().zip(trials) {
        let score = expected_trial(&config(true, 1, alpha), &alternating());
        assert_close(record.score.unwrap(), score);
    }
    assert_eq!(run.outcome.diagnostics["tuning"]["best_trial"], json!(1));
    assert_run_is_sound(&run, &[config(true, 1, 0.1)], &alternating());
}

#[test]
fn one_fold_that_chose_the_winner_is_not_an_independent_test() {
    for (dsl, winner) in [
        (
            r#"{"model": {"_or_": [{"class": "toy:ridge", "params": {"feature": 0, "alpha": 1.0}}, {"class": "toy:ridge", "params": {"feature": 1, "alpha": 1.0}}]}}"#,
            1,
        ),
        (
            r#"{"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 1.0}}}"#,
            0,
        ),
    ] {
        let held = |steps: &str| {
            let mut recipe = given_folds(false, true);
            recipe["split_invocation"]["refit_scope"] = json!("holdout_train");
            recipe["split_invocation"]["fold_set"]["partition_mode"] = json!("resampled");
            recipe["pipeline"] = serde_json::from_str(steps).unwrap();
            recipe.to_string()
        };
        let (run, _) = search(
            &held(&format!("[{dsl}]")),
            ALPHA,
            &[(winner, 0.1)],
            f64::INFINITY,
            &facts(),
        )
        .unwrap();
        assert!(!run.outcome.holdout.as_ref().unwrap().independent_test);
        // The same fixed pipeline has an independent test: nothing was chosen on it.
        let fixed =
            r#"[{"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 0.1}}}]"#;
        let run = train(compile(&held(fixed)).unwrap(), &facts());
        assert!(run.outcome.holdout.unwrap().independent_test);
    }
}

/// The optimiser of one scope: a list of `alpha` values.
struct Alphas {
    trials: Vec<f64>,
    prune_above: f64,
}

impl HostHpoProposalSource for Alphas {
    fn ask(&mut self, index: u32) -> Result<Option<BTreeMap<String, Value>>> {
        let alpha = self.trials[index as usize];
        Ok(Some(BTreeMap::from([("model.alpha".into(), json!(alpha))])))
    }
    fn tell(&mut self, _: u32, _: f64) -> Result<()> {
        Ok(())
    }
    fn report_intermediate(&mut self, _: u32, _: u32, score: f64) -> Result<bool> {
        Ok(score > self.prune_above)
    }
}

/// A `finetune_params` of `alpha`, with other options as JSON text.
fn finetune(alphas: &[f64], options: &str) -> String {
    let count = alphas.len();
    let mut alphas = alphas.to_vec();
    alphas.sort_by(f64::total_cmp);
    alphas.dedup();
    format!(
        r#""finetune_params": {{"engine": "n4m", "n_trials": {count}, {options} "model_params": {{"alpha": {alphas:?}}}}}"#
    )
}

/// The scaler and the ridge of the second feature, with a search.
fn scaled_ridge(search: &str) -> String {
    format!(
        r#"["toy:scale", {{"model": {{"class": "toy:ridge", "params": {{"feature": 1, "alpha": 1.0}}}}, {search}}}]"#
    )
}

/// Train with one new optimiser for each scope.
fn try_finetune(
    dsl: &str,
    facts: &TrainingDataFacts,
    alphas: &[f64],
    prune_above: f64,
    changed: &[usize],
    edit: impl FnOnce(&mut TrainingRequest),
) -> Result<Run> {
    let recipe = recipe(dsl, r#""seed":null"#);
    let mut request = compile_search(&recipe, facts)?;
    edit(&mut request);
    let optimizer = |search: &DslTuningOptions, plan: &ExecutionPlan, node: &NodeId| {
        assert_eq!(search.space.len(), 1);
        assert!(plan.node_plans[node].params.contains_key("alpha"));
        let trials = alphas.to_vec();
        Ok(Box::new(Alphas {
            trials,
            prune_above,
        }) as Box<dyn HostHpoProposalSource>)
    };
    try_train_with(request, facts, changed, Some(&optimizer))
}

type Shelf = Arc<Mutex<BTreeMap<String, HostHpoCheckpoint>>>;

/// Keeps the trials of each scope on a shelf.
struct KeepingHost(Vec<f64>, Shelf);

struct KeptScope(String, Shelf);

impl HostHpoProgress for KeptScope {
    fn checkpoint(&mut self, trials: &HostHpoCheckpoint, _: HostHpoSearchStatus) -> Result<bool> {
        let mut shelf = self.1.lock().unwrap();
        shelf.insert(self.0.clone(), trials.clone());
        Ok(true)
    }
}

impl ScopeHost for KeepingHost {
    fn optimizer(
        &self,
        _: &DslTuningOptions,
        _: &ExecutionPlan,
        _: &NodeId,
    ) -> Result<Box<dyn HostHpoProposalSource>> {
        Ok(Box::new(Alphas {
            trials: self.0.clone(),
            prune_above: f64::INFINITY,
        }))
    }

    fn trials(&self, scope: &str) -> Result<Option<KeptTrials>> {
        Ok(Some(KeptTrials {
            finished: self.1.lock().unwrap().get(scope).cloned(),
            progress: Box::new(KeptScope(scope.into(), self.1.clone())),
        }))
    }
}

#[test]
fn the_searches_of_the_folds_go_on_with_more_trials() {
    let facts = three_folds();
    let run = |alphas: &[f64], shelf: &Shelf| {
        let search =
            json!({"n_trials": alphas.len(), "model_params": {"alpha": [0.05, 2.0, 40.0]}});
        let steps = scaled_ridge(&format!(r#""finetune_params": {search}"#));
        let written = recipe(&steps, r#""seed":null"#);
        let request = compile_search(&written, &facts).unwrap();
        let host = KeepingHost(alphas.to_vec(), shelf.clone());
        try_train_with(request, &facts, &[], Some(&host)).unwrap()
    };
    let alphas = [40.0, 0.05, 2.0];
    let shelf = Shelf::default();
    run(&alphas[..2], &shelf);
    assert_eq!(shelf.lock().unwrap().len(), 4);
    let (resumed, whole) = (run(&alphas, &shelf), run(&alphas, &Shelf::default()));
    let known = |run: &Run| {
        let searches = run.outcome.fold_searches.iter();
        let trials = searches.flat_map(|search| &search.trials);
        trials
            .map(|one| (one.params.clone(), one.score))
            .collect::<Vec<_>>()
    };
    assert_eq!(known(&resumed), known(&whole));
    // Two trials of each search are those of the shelf.
    let trials = resumed.outcome.fold_searches.iter();
    let trials = trials.flat_map(|search| &search.trials);
    assert_eq!(trials.filter(|one| one.elapsed_ns.is_some()).count(), 4);

    // The finished trials are not those of a search with other options.
    for other in [
        json!({"model_params": {"alpha": [0.05, 2.0, 40.0, 50.0]}}),
        json!({"model_params": {"alpha": [0.05, 2.0, 40.0], "feature": 0}}),
        json!({"model_params": {"alpha": [0.05, 2.0, 40.0]}, "train_params": {"feature": 0}}),
    ] {
        let mut search = json!({"n_trials": 3});
        search
            .as_object_mut()
            .unwrap()
            .extend(other.as_object().unwrap().clone());
        let steps = scaled_ridge(&format!(r#""finetune_params": {search}"#));
        let request = compile_search(&recipe(&steps, r#""seed":null"#), &facts).unwrap();
        let host = KeepingHost(alphas.to_vec(), shelf.clone());
        let error = try_train_with(request, &facts, &[], Some(&host))
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("belong to another search"),
            "{search}: {error}"
        );
    }
}

/// The other folds, without the rows outside the training rows of fold `outer`.
fn other_folds(folds: &Folds, outer: usize) -> Folds {
    let inside = |rows: &[SampleId]| {
        let rows = rows.iter().filter(|id| folds[outer].0.contains(id));
        rows.cloned().collect::<Vec<_>>()
    };
    let others = folds
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != outer);
    others
        .map(|(_, (train, validation))| (inside(train), inside(validation)))
        .collect()
}

/// The scores of the `alphas` on the folds of one scope, and the first best one.
fn expected_search(scaled: bool, alphas: &[f64], folds: &Folds) -> (Vec<f64>, f64) {
    let scores = alphas.iter().map(|alpha| {
        let config = config(scaled, 1, *alpha);
        expected_trial(&config, folds)
    });
    let scores = scores.collect::<Vec<_>>();
    let best = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let winner = scores.iter().position(|score| *score == best).unwrap();
    (scores, alphas[winner])
}

/// Check the searches, the outer predictions and the final model of one variant.
fn assert_searches(run: &Run, scaled: bool, alphas: &[f64], outer: &Folds, inner: &[Folds]) {
    let searches = &run.outcome.fold_searches;
    assert_eq!(searches.len(), inner.len());
    let split = run.request.campaign.split_invocation.as_ref().unwrap();
    let names = &split.fold_set.as_ref().unwrap().folds;
    let mut names = names.iter().map(|fold| Some(fold.fold_id.clone()));
    let mut oof = BTreeMap::new();
    let mut winners = Vec::new();
    for (index, (search, folds)) in searches.iter().zip(inner).enumerate() {
        assert_eq!(search.fold_id, names.next().flatten());
        let (scores, winner) = expected_search(scaled, alphas, folds);
        assert_eq!(
            search.params,
            BTreeMap::from([("alpha".into(), json!(winner))])
        );
        assert_eq!(search.trials.len(), alphas.len());
        for (trial, score) in search.trials.iter().zip(&scores) {
            assert_close(trial.score.unwrap(), *score);
        }
        if let Some(fold) = outer.get(index) {
            oof.extend(expected_oof(
                &config(scaled, 1, winner),
                &vec![fold.clone()],
            ));
        }
        winners.push(winner);
    }
    assert_same_oof(&run.oof(run.selected_ordinal()), &oof);
    let score = run.scores()[run.outcome.selected_variant_id.as_str()];
    assert_close(score, rmse(&oof));

    let last = searches.last().unwrap();
    let plan = &run.outcome.effective_plan.node_plans[&last.node_id];
    assert_eq!(plan.params["alpha"], json!(winners.last().unwrap()));
    let everyone = features().into_keys().collect::<Vec<_>>();
    let rows = if scaled {
        scale(&features(), &everyone)
    } else {
        features()
    };
    let refit = Line::fit(&rows, &everyone, 1, *winners.last().unwrap());
    let lines = run.lab.lines.lock().unwrap();
    let line = lines.values().next().unwrap();
    for row in rows.values() {
        assert_close(line.predict(row), refit.predict(row));
    }
}

const ALPHAS: [f64; 7] = [40.0, 0.02, 0.3, 0.02, 0.1, 1.0, 5.0];

fn three_folds() -> TrainingDataFacts {
    declaring(&[
        (&[1, 2, 4, 5, 7], &[0, 3, 6]),
        (&[0, 2, 3, 5, 6], &[1, 4, 7]),
        (&[0, 1, 3, 4, 6, 7], &[2, 5]),
    ])
}

#[test]
fn trial_preprocessing_respects_the_seed_of_each_fold() {
    let facts = three_folds();
    let alphas = &ALPHAS[..3];
    let dsl = scaled_ridge(&finetune(alphas, ""));
    let run = |dsl: &str, policy| {
        try_finetune(dsl, &facts, alphas, f64::INFINITY, &[], |request| {
            request
                .controller_manifests
                .iter_mut()
                .find(|m| m.operator_kind == NodeKind::Transform)
                .unwrap()
                .rng_policy = policy;
        })
        .unwrap()
    };
    let random = dsl.replace(
        r#""toy:scale""#,
        r#"{"class":"toy:scale","params":{"power":"random"}}"#,
    );
    let seeded = run(&random, RngPolicy::UsesCoreSeed);
    let shared = run(&dsl, RngPolicy::IgnoresSeed);
    let every = seeded.lab.trial_scales.lock().unwrap();
    let once = shared.lab.trial_scales.lock().unwrap();
    // Two inner folds for each of the three outer folds, then three for the final model.
    assert_eq!(every.len(), 9);
    assert_eq!(once.len(), 9);
    for (fold, seeds) in every.iter() {
        assert_eq!(seeds.len(), alphas.len());
        assert_eq!(once[fold], seeds[..1]);
    }

    // The seeded scaler uses the low bit to decide whether to scale.
    let first = &every[&FoldId::new("fold:declared:0.inner.0").unwrap()];
    assert_eq!(
        first,
        &[
            8957689192182369947,
            18222973542713072324,
            16382804728096979616
        ]
    );
    let folds = other_folds(&materialized_folds(&seeded.request), 0);
    for (i, trial) in seeded.outcome.fold_searches[0].trials.iter().enumerate() {
        let scores = folds.iter().enumerate().map(|(index, fold)| {
            let id = FoldId::new(format!("fold:declared:0.inner.{index}")).unwrap();
            let scaled = every[&id][i] % 2 == 1;
            expected_trial(&config(scaled, 1, alphas[i]), &vec![fold.clone()])
        });
        assert_close(trial.score.unwrap(), scores.sum::<f64>() / 2.0);
    }
}

#[test]
fn trial_preprocessing_fits_each_searched_setting() {
    let facts = facts();
    let recipe = searching(NAMED, r#""sampler":"grid","space":{"scaler.power":[0,1]}"#);
    let mut controllers = manifests();
    controllers[0].rng_policy = RngPolicy::IgnoresSeed;
    let request =
        compile_training_request_with(&recipe, &controllers, &facts, &mut |_| Ok(())).unwrap();
    let (lab, controllers, provider) = bench(&request, &facts);
    StructureSearch::new(&request, &recipe)
        .unwrap()
        .run(&mut |_| unreachable!(), &controllers, &provider, None)
        .unwrap();
    let fits = lab.trial_scales.lock().unwrap();
    assert_eq!(fits.len(), 2);
    assert!(fits.values().all(|seeds| seeds.len() == 2));
}

#[test]
fn each_fold_and_the_final_model_have_the_winner_of_their_own_search() {
    let facts = three_folds();
    let dsl = scaled_ridge(&finetune(&ALPHAS, ""));
    let run = try_finetune(&dsl, &facts, &ALPHAS, f64::INFINITY, &[], |_| {}).unwrap();
    let outer = materialized_folds(&run.request);
    let mut inner = (0..3)
        .map(|fold| other_folds(&outer, fold))
        .collect::<Vec<_>>();
    inner.push(outer.clone());
    assert_searches(&run, true, &ALPHAS, &outer, &inner);
    let winners = run.outcome.fold_searches.iter();
    let winners = winners.map(|search| search.params["alpha"].to_string());
    assert!(winners.collect::<BTreeSet<_>>().len() > 1);
    assert!(run.outcome.variant_records.is_empty());

    // No fit of a search, and no fit of a fold, has a row outside its scope.
    for (phase, _, fold, rows) in run.lab.fits.lock().unwrap().iter() {
        let Some(name) = fold.as_ref().map(FoldId::as_str) else {
            assert_eq!(*phase, Phase::Refit);
            continue;
        };
        let scope = name.split(".inner.").next().unwrap();
        if let Some(index) = scope.strip_prefix("fold:declared:") {
            let train = &outer[index.parse::<usize>().unwrap()].0;
            assert!(rows.iter().all(|row| train.contains(row)), "{name}");
        } else {
            assert_eq!(scope, "refit");
        }
    }

    // The searches are not signed, but the parameters of the folds are.
    let mut other = run.outcome.clone();
    other.fold_searches[0].trials[0].elapsed_ns = Some(1);
    other.fold_searches[0].score = 0.0;
    assert_eq!(
        other.compute_fingerprint().unwrap(),
        run.outcome.outcome_fingerprint
    );
    other.fold_searches[0]
        .params
        .insert("alpha".into(), json!(7.0));
    assert!(other.validate().is_err());
}

/// The base of a stack is fitted inside the training rows of each outer fold too. Each of
/// these fits has the winner of a search on its own training rows.
#[test]
fn each_fit_of_a_model_below_a_stack_has_its_own_search() {
    let tuned = format!(
        r#"{{"model": {{"class": "toy:ridge", "params": {{"feature": 1, "alpha": 1.0}}}}, {}}}"#,
        finetune(&ALPHAS, "")
    );
    let facts = facts();
    for (split, fits) in [
        (r#"{"split": "toy:blocks", "params": {"block": 2}},"#, 8),
        ("", 6),
    ] {
        let dsl = format!(
            r#"[{split} {{"branch": [["toy:scale", {tuned}], ["toy:ridge"]]}}, {{"merge": "predictions"}}, {{"model": {{"class": "toy:stack_mean", "params": {{"column": 1}}}}}}]"#
        );
        let run = try_finetune(&dsl, &facts, &ALPHAS, f64::INFINITY, &[], |_| {}).unwrap();
        let searches = &run.outcome.fold_searches;
        let calls = run.lab.fits.lock().unwrap();
        // The rows of each fit of the model, outside the trials.
        let found = searches.iter().map(|search| (&search.fold_id, search));
        let found = found.collect::<BTreeMap<_, _>>();
        assert_eq!(found.len(), searches.len());
        assert!(found.len() >= fits, "{} searches", found.len());
        let rows_of = |fold: &Option<FoldId>| {
            let mut own = calls.iter().filter(|call| call.2 == *fold);
            own.next()
                .map(|call| call.3.iter().collect::<BTreeSet<_>>())
        };
        for (fold, search) in &found {
            let rows = rows_of(fold).expect("the scope of a search fits the model");
            let name = fold.as_ref().map_or("refit", |fold| fold.as_str());
            let mut trials = 0;
            for (_, _, trial, inside) in calls.iter() {
                let scope = trial
                    .as_ref()
                    .and_then(|trial| trial.as_str().rsplit_once(".inner."));
                if scope.is_some_and(|(scope, _)| scope == name) && fold != &trial {
                    trials += 1;
                    assert!(inside.iter().all(|row| rows.contains(row)), "{name}");
                }
            }
            assert!(trials >= ALPHAS.len(), "{name}: {trials}");
            let scores = search.trials.iter().map(|trial| trial.score.unwrap());
            let best = scores.clone().fold(f64::INFINITY, f64::min);
            let winner = ALPHAS[scores.clone().position(|score| score == best).unwrap()];
            assert_eq!(search.params["alpha"], json!(winner));
        }
        let scores = searches
            .iter()
            .map(|search| search.trials[0].score.unwrap().to_bits());
        assert!(scores.collect::<BTreeSet<_>>().len() > searches.len() / 2);
    }
}

/// A model with a search beside another one is a candidate like the others.
#[test]
fn a_search_need_not_be_that_of_the_last_model() {
    let ridge = |alpha: f64| {
        format!(r#"{{"class": "toy:ridge", "params": {{"feature": 1, "alpha": {alpha:?}}}}}"#)
    };
    let search = finetune(&ALPHAS, "");
    let facts = three_folds();
    let train = |steps: String| {
        let run = try_finetune(&steps, &facts, &ALPHAS, f64::INFINITY, &[], |_| {});
        run.unwrap()
    };
    let alone = train(format!(r#"[{{"model": {}, {search}}}]"#, ridge(1.0)));
    let fixed = train(format!(r#"[{{"model": {}}}]"#, ridge(100.0)));
    let steps = [
        format!(
            r#"[{{"model": {}, {search}}}, {{"model": {}}}]"#,
            ridge(1.0),
            ridge(100.0)
        ),
        format!(
            r#"[{{"branch": [[{{"model": {}, {search}}}], [{{"model": {}}}]]}}]"#,
            ridge(1.0),
            ridge(100.0)
        ),
    ];
    for steps in steps {
        let both = train(steps);
        assert_eq!(both.oof(0), alone.oof(0));
        assert_eq!(both.oof(1), fixed.oof(0));
        let searches = |run: &Run| {
            let searches = run.outcome.fold_searches.iter();
            let searches = searches.map(|one| (one.fold_id.clone(), one.params.clone(), one.score));
            searches.collect::<Vec<_>>()
        };
        assert_eq!(searches(&both), searches(&alone));
    }
}

/// Each branch has its own search, which reads the steps of this branch.
#[test]
fn a_model_after_a_branch_has_one_search_in_each_branch() {
    let model = format!(
        r#"{{"model": {{"class": "toy:ridge", "params": {{"feature": 1, "alpha": 1.0}}}}, {}}}"#,
        finetune(&ALPHAS, "")
    );
    let facts = three_folds();
    let run = |steps: String| try_finetune(&steps, &facts, &ALPHAS, f64::INFINITY, &[], |_| {});
    let both = run(format!(
        r#"[{{"branch": {{"raw": [null], "scaled": ["toy:scale"]}}}}, {model}]"#
    ))
    .unwrap();
    for (ordinal, steps) in [format!("[{model}]"), format!(r#"["toy:scale", {model}]"#)]
        .into_iter()
        .enumerate()
    {
        assert_same_oof(&both.oof(ordinal), &run(steps).unwrap().oof(0));
    }
    // The outcome has the searches of the branch that it chose, one for each fold.
    let searches = both.outcome.fold_searches.iter();
    assert_eq!(searches.filter(|one| one.fold_id.is_some()).count(), 3);
}

#[test]
fn a_choice_holds_a_model_with_a_search_and_a_model_without_one() {
    let dsl = format!(
        r#"[{{"_or_": [{{"model": {{"class": "toy:ridge", "params": {{"alpha": 1.0}}}}, {}}}, {{"model": "toy:ridge", "params": {{"alpha": 0.5}}}}]}}]"#,
        finetune(&ALPHAS, "")
    );
    let run = try_finetune(&dsl, &three_folds(), &ALPHAS, f64::INFINITY, &[], |_| {}).unwrap();
    assert_eq!(run.outcome.effective_plan.variants.len(), 2);
    // The fits of the plain model: one for each fold.
    let plain = |fit: &&(Phase, _, Option<FoldId>, Vec<_>)| {
        fit.2
            .as_ref()
            .is_some_and(|fold| !fold.as_str().contains(".inner."))
    };
    let fits = run.lab.fits.lock().unwrap();
    assert_eq!(fits.iter().filter(plain).count(), 6);
}

/// `eval_mode: best` scores a trial by its best fold, and the default by the mean of its folds.
/// The two rules choose other models here.
#[test]
fn a_trial_has_the_score_of_its_best_fold_or_the_mean_of_its_folds() {
    let facts = three_folds();
    let search = |options: &str| {
        let dsl = scaled_ridge(&finetune(&ALPHAS, options));
        let run = try_finetune(&dsl, &facts, &ALPHAS, f64::INFINITY, &[], |_| {}).unwrap();
        let folds = materialized_folds(&run.request);
        let search = run.outcome.fold_searches.last().unwrap();
        assert_eq!(search.fold_id, None);
        let scores = search.trials.iter().map(|trial| trial.score.unwrap());
        (scores.collect::<Vec<_>>(), search.params.clone(), folds)
    };
    let mut winners = Vec::new();
    for (options, best) in [
        ("", false),
        (r#""eval_mode": "mean","#, false),
        (r#""eval_mode": "best","#, true),
    ] {
        let (scores, params, folds) = search(options);
        let expected = ALPHAS.map(|alpha| {
            let config = config(true, 1, alpha);
            let folds = folds
                .iter()
                .map(|fold| rmse(&expected_oof(&config, &vec![fold.clone()])));
            let folds = folds.collect::<Vec<_>>();
            if best {
                folds.iter().copied().fold(f64::INFINITY, f64::min)
            } else {
                folds.iter().sum::<f64>() / folds.len() as f64
            }
        });
        assert_eq!(scores.len(), expected.len());
        for (score, expected) in scores.iter().zip(expected) {
            assert_close(*score, expected);
        }
        let least = (0..ALPHAS.len()).min_by(|a, b| expected[*a].total_cmp(&expected[*b]));
        assert_eq!(params["alpha"], json!(ALPHAS[least.unwrap()]), "{options}");
        winners.push(params);
    }
    assert_eq!(winners[0], winners[1]);
    assert_ne!(winners[1], winners[2]);
}

#[test]
fn values_outside_a_scope_never_change_its_search() {
    let facts = three_folds();
    let dsl = scaled_ridge(&finetune(&ALPHAS, ""));
    let run = |changed: &[usize]| {
        try_finetune(&dsl, &facts, &ALPHAS, f64::INFINITY, changed, |_| {}).unwrap()
    };
    let searches = |run: &Run| {
        let searches = run.outcome.fold_searches.iter();
        let searches = searches.map(|search| {
            let scores = search.trials.iter().map(|trial| trial.score);
            (search.params.clone(), scores.collect::<Vec<_>>())
        });
        searches.collect::<Vec<_>>()
    };
    let before = searches(&run(&[]));
    for (fold, rows) in [vec![0, 3, 6], vec![1, 4, 7], vec![2, 5]]
        .iter()
        .enumerate()
    {
        let after = searches(&run(rows));
        for scope in 0..4 {
            assert_eq!(
                after[scope] == before[scope],
                scope == fold,
                "{fold} {scope}"
            );
        }
    }
}

#[test]
fn each_variant_of_a_sweep_has_its_own_searches() {
    let search = finetune(&ALPHAS, "");
    let dsl = scaled_ridge(&search).replace(r#"["toy:scale""#, r#"[{"_or_": [null, "toy:scale"]}"#);
    let run = try_finetune(&dsl, &facts(), &ALPHAS, f64::INFINITY, &[], |_| {}).unwrap();
    // Two alternating folds in each scope, and those of the recipe for the refit.
    let alternate = |rows: &[SampleId]| {
        let half = |parity| {
            rows.iter()
                .skip(parity)
                .step_by(2)
                .cloned()
                .collect::<Vec<_>>()
        };
        vec![(half(1), half(0)), (half(0), half(1))]
    };
    let outer = alternating();
    let mut inner = outer
        .iter()
        .map(|(train, _)| alternate(train))
        .collect::<Vec<_>>();
    inner.push(outer.clone());
    let scores = run.scores();
    for (ordinal, scaled) in [false, true].into_iter().enumerate() {
        let mut oof = BTreeMap::new();
        for (fold, folds) in outer.iter().zip(&inner) {
            let winner = expected_search(scaled, &ALPHAS, folds).1;
            oof.extend(expected_oof(
                &config(scaled, 1, winner),
                &vec![fold.clone()],
            ));
        }
        assert_same_oof(&run.oof(ordinal), &oof);
        assert_close(scores[run.variants()[ordinal].as_str()], rmse(&oof));
    }
    assert_eq!(run.outcome.variant_records.len(), 2);
    assert_searches(&run, run.selected_ordinal() == 1, &ALPHAS, &outer, &inner);
}

#[test]
fn a_splitter_makes_the_inner_folds_and_keeps_the_groups() {
    let mut facts = facts();
    let groups = ["b", "a", "c", "a", "b", "c", "d", "d"];
    set_relations(&mut facts, |index, record| {
        record.group_id = Some(GroupId::new(groups[index]).unwrap());
    });
    let dsl = scaled_ridge(&finetune(&ALPHAS, ""));
    let dsl = dsl.replacen(
        '[',
        r#"[{"split": "toy:blocks", "params": {"block": 0}}, "#,
        1,
    );
    let run = try_finetune(&dsl, &facts, &ALPHAS, f64::INFINITY, &[], |_| {}).unwrap();
    // Leave each group out, in the order of the names.
    let by_group = |rows: &[SampleId]| {
        let rows = rows.iter().map(|id| {
            (
                id.clone(),
                groups[(0..8).position(|i| sample(i) == *id).unwrap()],
            )
        });
        let rows = rows.collect::<Vec<_>>();
        let names = rows
            .iter()
            .map(|(_, group)| *group)
            .collect::<BTreeSet<_>>();
        let part = |name: &str, held: bool| {
            let rows = rows.iter().filter(|(_, group)| (*group == name) == held);
            rows.map(|(id, _)| id.clone()).collect::<Vec<_>>()
        };
        let folds = names
            .into_iter()
            .map(|name| (part(name, false), part(name, true)));
        folds.collect::<Folds>()
    };
    let everyone = (0..8).map(sample).collect::<Vec<_>>();
    let outer = by_group(&everyone);
    assert_eq!(materialized_folds(&run.request), outer);
    let mut inner = outer
        .iter()
        .map(|(train, _)| by_group(train))
        .collect::<Vec<_>>();
    assert_eq!(inner[0].len(), 3);
    inner.push(outer.clone());
    assert_searches(&run, true, &ALPHAS, &outer, &inner);
}

#[test]
fn a_holdout_gives_its_winner_to_the_final_model() {
    let dsl = scaled_ridge(&finetune(&ALPHAS, ""));
    let split = r#"[{"split": "toy:blocks", "params": {"block": 3, "count": 1}}, "#;
    let run = try_finetune(
        &dsl.replacen('[', split, 1),
        &facts(),
        &ALPHAS,
        f64::INFINITY,
        &[],
        |request| {
            let split = request.campaign.split_invocation.as_mut().unwrap();
            split.refit_scope = RefitScope::HoldoutTrain;
        },
    )
    .unwrap();
    let [fold, last] = run.outcome.fold_searches.as_slice() else {
        panic!("{:?}", run.outcome.fold_searches)
    };
    assert_eq!((&fold.params, fold.score), (&last.params, last.score));
    assert!(last.fold_id.is_none() && last.trials.is_empty());
    // The search did not read the held-out rows.
    assert!(run.outcome.holdout.as_ref().unwrap().independent_test);
    let inner = vec![((6..8).map(sample).collect(), (3..6).map(sample).collect())];
    assert_eq!(
        fold.params["alpha"],
        json!(expected_search(true, &ALPHAS, &inner).1)
    );
    let fits = run.lab.fits.lock().unwrap();
    let held = |rows: &[SampleId]| (0..3).any(|row| rows.contains(&sample(row)));
    assert!(fits.iter().all(|(.., rows)| !held(rows)));
}

#[test]
fn failed_and_pruned_trials_stay_out_of_every_search() {
    let alphas = [-1.0, 40.0, 0.3, -1.0, 0.02];
    let dsl = scaled_ridge(&finetune(
        &[0.02, 0.3, 40.0, -1.0],
        r#""pruner": "median","#,
    ));
    let dsl = dsl.replace(r#""n_trials": 4"#, r#""n_trials": 5"#);
    let run = try_finetune(&dsl, &three_folds(), &alphas, 4.0, &[], |_| {}).unwrap();
    for search in &run.outcome.fold_searches {
        let status = search.trials.iter().map(|trial| trial.status);
        let status = status.collect::<Vec<_>>();
        assert_eq!([status[0], status[3]], [VariantStatus::Failed; 2]);
        let scored = search.trials.iter().filter_map(|trial| trial.score);
        assert_eq!(scored.reduce(f64::min), Some(search.score));
        assert_ne!(search.params["alpha"], json!(-1.0));
    }
    let pruned = run
        .outcome
        .fold_searches
        .iter()
        .flat_map(|search| &search.trials);
    assert!(pruned
        .into_iter()
        .any(|trial| trial.status == VariantStatus::Pruned));
    let warnings = &run.outcome.warnings;
    assert_eq!(warnings.len(), 4);
    assert!(
        warnings[0].starts_with("In the search of fold `fold:declared:0`, 2 of 5 trials failed"),
        "{warnings:?}"
    );
    assert!(warnings[3].starts_with("In the search of the final model, 2 of 5"));

    let error = try_finetune(&dsl, &three_folds(), &[-1.0; 5], 9.0, &[], |_| {});
    let error = error.err().unwrap().to_string();
    assert!(
        error.contains("trial 0") && error.contains("the search of fold"),
        "{error}"
    );
}

#[test]
fn a_search_in_each_fold_that_cannot_run_is_refused_before_any_fit() {
    let place = "at `dsl.pipeline[1]` key `finetune_params`: ";
    let refused = |dsl: &str, facts: &TrainingDataFacts, words: &str| {
        let result = try_finetune(dsl, facts, &ALPHAS, f64::INFINITY, &[], |_| {});
        let error = result.err().unwrap_or_else(|| panic!("{dsl} ran"));
        assert!(
            matches!(error, DagMlError::TrainingRecipeRefused(_)),
            "{error}"
        );
        assert!(error.to_string().contains(words), "{dsl}\n{error}\n{words}");
    };
    for params in [
        json!({"alpha": {"_range_": [1, 2]}}),
        json!({"alpha": {"_or_": [1, 2]}}),
        json!({"_grid_": {"alpha": [1, 2]}}),
    ] {
        let options = json!({"model_params": params});
        let dsl = scaled_ridge(&format!(r#""finetune_params": {options}"#));
        refused(&dsl, &three_folds(), "in the parameters of the step");
        refused(&dsl, &three_folds(), r#""params": {"alpha": "#);
    }
    let space = r#""model_params": {"alpha": [0.1, 2.0]}"#;
    for (options, words) in [
        (
            format!(r#""engine": "grid", {space}"#),
            "unknown variant `grid`, expected `n4m` or `optuna`",
        ),
        (
            format!(r#""approach": "each", {space}"#),
            "`approach`: write `grouped` or `single`",
        ),
        (
            format!(r#""n_trials": "many", {space}"#),
            "expected a nonzero u32",
        ),
        (
            format!(r#""engine": "n4m", "sampler": "best", {space}"#),
            "`sampler`: `n4m` has no `best`; write one of auto, grid, binary, tpe, random",
        ),
        (
            format!(r#""engine": "n4m", "train_params": {{"alpha": [1.0]}}, {space}"#),
            "`alpha` is in `model_params` and in `train_params`",
        ),
        (
            r#""model_params": {"solver": {"tol": [1.0]}, "solver__tol": [2.0]}"#.into(),
            "`solver__tol` is written twice, inside its object and alone",
        ),
        (
            r#""model_params": {"solver__tol": 1.0, "alpha": [1.0], "solver": {"tol": [2.0]}}"#
                .into(),
            "`solver__tol` is written twice, inside its object and alone",
        ),
        (
            format!(r#""engine": "n4m", "train_params": {{"epochs": 3}}, {space}"#),
            "`epochs`: the model has no parameter with this name",
        ),
        (
            format!(r#""engine": "n4m", "eval_mode": "robust_best", {space}"#),
            "write `best` or `mean`",
        ),
        (
            format!(r#""engine": "n4m", "n_jobs": 2, {space}"#),
            "`n_jobs`: write `n_jobs` in the options of the run",
        ),
        (
            format!(r#""engine": "n4m", "direction": "maximize", {space}"#),
            "`direction`: `rmse` has the opposite objective",
        ),
        (
            format!(r#""engine": "n4m", "metric": "accuracy", {space}"#),
            "`accuracy`",
        ),
        (
            r#""engine": "n4m""#.into(),
            "write the searched parameters in `model_params`",
        ),
        (
            r#""engine": "n4m", "model_params": {"solver": ["svd"]}"#.into(),
            "`solver`: no model of the recipe has this parameter",
        ),
        (
            r#""engine": "n4m", "model_params": {"alpha": {"type": "range"}}"#.into(),
            "`type` is `int`, `int_log`, `float`, `float_log`, `categorical` or `sorted_tuple`",
        ),
        (
            r#""engine": "n4m", "model_params": {"gamma": [1.0]}"#.into(),
            "`gamma`: no model of the recipe has this parameter",
        ),
        (
            r#""engine": "n4m", "model_params": {"alpha": "0:1"}"#.into(),
            "write the searched parameters in `model_params`",
        ),
    ] {
        let dsl = scaled_ridge(&format!(r#""finetune_params": {{{options}}}"#));
        refused(&dsl, &three_folds(), words);
        refused(&dsl, &three_folds(), place);
    }

    let search = finetune(&[0.1, 2.0], "");
    let one = scaled_ridge(&search);
    let two = declaring(&[
        (&[4, 5, 6, 7], &[0, 1, 2, 3]),
        (&[0, 1, 2, 3], &[4, 5, 6, 7]),
    ]);
    refused(&one, &two, "fold `fold:declared:0` leaves one declared fold to search on; declare at least three folds");
    let alone = declaring(&[(&[4, 5, 6, 7], &[0, 1, 2, 3])]);
    refused(&one, &alone, "leaves no declared fold to search on");
    let twice = scaled_ridge(&format!(r#""train_params": {{"alpha": 0.5}}, {search}"#));
    refused(
        &twice,
        &three_folds(),
        "`alpha` is in `train_params` of the step and in `model_params` of its search: keep one",
    );
    let halves = one.replacen(
        '[',
        r#"[{"split": "toy:blocks", "params": {"block": 4}}, "#,
        1,
    );
    refused(&halves, &facts(), "the splitter cannot make its folds on the 4 training rows of fold `fold:split:campaign:0`: split result fold 0 has no training rows");
    let step = format!(r#"[{{"class": "toy:scale", {search}}}, {{"model": "toy:ridge"}}]"#);
    refused(
        &step,
        &facts(),
        "write the settings of another step as choices of `_or_`",
    );
    let ridge = r#"{"class": "toy:ridge", "params": {"alpha": 1.0}}"#;
    for (steps, reason) in [
        // The base also fits inside each fold, where one other fold is left.
        (
            format!(
                r#"{{"branch": [["toy:ridge"], [{{"model": {ridge}, {search}}}]]}}, {{"merge": "predictions"}}, {{"model": "toy:stack_mean"}}"#
            ),
            "leaves one declared fold to search on",
        ),
        (
            format!(
                r#"{{"branch": [["toy:ridge"], [{{"model": {ridge}}}]]}}, {{"merge": "predictions"}}, {{"model": "toy:stack_mean", {search}}}"#
            ),
            "`alpha`: no model of the recipe has this parameter",
        ),
        (
            format!(r#"{{"residual": {{"base": {ridge}, "learner": {ridge}}}, {search}}}"#),
            "a residual model has no search: write its parameters",
        ),
        (
            format!(
                r#"{{"residual": {{"base": {ridge}, "learner": {{"model": {ridge}, {search}}}}}}}"#
            ),
            "a recipe with a residual model has no search",
        ),
    ] {
        refused(&format!("[{steps}]"), &three_folds(), reason);
    }
    let nested = r#""inner_cv": {"kind": "kfold", "n_splits": 2, "shuffle": false, "seed": null}"#;
    refused(
        &format!(
            r#"[{{"kind": "model", "id": "model:a", "operator": "toy:ridge", "params": {{"alpha": 1.0}}, {nested}, {search}}}]"#
        ),
        &three_folds(),
        "remove `inner_cv`",
    );

    let mut both = searching(&one, r#""space":{"model.alpha":[0.1,2.0]}"#);
    let error = compile_search(&both, &facts()).unwrap_err().to_string();
    assert!(
        error.contains("write one search: `tuning` or `finetune_params`"),
        "{error}"
    );
    both.tuning = None;
    let error = compile_training_request(&both, &manifests(), &facts()).unwrap_err();
    assert!(
        error.to_string().contains("needs a host with an optimiser"),
        "{error}"
    );
    let request = compile_search(&both, &facts()).unwrap();
    let error = try_train(request, &facts()).err().unwrap().to_string();
    assert!(error.contains("needs a host with an optimiser"), "{error}");
}

#[test]
fn the_request_signs_the_search_of_its_model() {
    let request = |options: &str| {
        let dsl = scaled_ridge(&finetune(&[0.1, 2.0], options));
        compile_search(&recipe(&dsl, r#""seed":null"#), &facts()).unwrap()
    };
    let signed = request("");
    assert_ne!(signed.request_id, request(r#""seed": 4,"#).request_id);
    // The default metric of the task is written, and null is not a value.
    let written = request(r#""metric": "rmse", "sampler": null, "approach": "grouped","#);
    assert_eq!(signed.graph, written.graph);
    // `avg` is the mean, capitals count for nothing, and a group without values searches nothing.
    let written = request(r#""eval_mode": "Avg", "approach": "Grouped", "direction": "MINIMIZE","#);
    assert_eq!(signed.graph, written.graph);
    let space = r#""finetune_params": {"model_params": {"alpha": [0.1, 2.0], "solver": {}}}"#;
    let empty = compile_search(&recipe(&scaled_ridge(space), r#""seed":null"#), &facts());
    let none = space.replace(r#", "solver": {}"#, "");
    let none = compile_search(&recipe(&scaled_ridge(&none), r#""seed":null"#), &facts());
    assert_eq!(empty.unwrap().graph, none.unwrap().graph);
    let plain = compile(&scaled_ridge(r#""finetune_params": null"#)).unwrap();
    assert!(plain
        .graph
        .nodes
        .iter()
        .all(|node| !node.metadata.contains_key("dsl_finetune_params")));
}

#[test]
fn a_recipe_gives_each_generated_pipeline_alone() {
    let recipe = json!({"schema": DSL_TRAINING_RECIPE_SCHEMA, "dsl": {"pipeline": [
        {"_or_": ["SNV", "MSC"]}, {"model": {"class": "PLS", "params": {"n": {"_or_": [1, 2.0]}}}}]}});
    let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
    let steps = |index| {
        let one = recipe.pipeline(index).unwrap();
        assert_eq!(one.pipeline(0).unwrap(), one);
        serde_json::to_value(&one.dsl).unwrap()["pipeline"].clone()
    };
    let expected =
        |first: &str, n: Value| json!([first, {"model": {"class": "PLS", "params": {"n": n}}}]);
    assert_eq!(steps(0), expected("SNV", json!(1)));
    assert_eq!(steps(1), expected("SNV", json!(2.0)));
    assert_eq!(steps(3), expected("MSC", json!(2.0)));
    let error = recipe.pipeline(4).unwrap_err().to_string();
    assert!(error.contains("there is no pipeline 4"), "{error}");
}

/// Search the points of a grid, with the parameters that a recipe declares.
fn search_grid(dsl: &str, tuning: &str, facts: &TrainingDataFacts) -> Run {
    search(dsl, tuning, &[], f64::INFINITY, facts).unwrap().0
}

fn trial_params(records: &[VariantRecord]) -> Vec<Value> {
    records.iter().map(|record| json!(record.params)).collect()
}

const FEATURED: &str =
    r#"[{"model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 1.0}}}]"#;

#[test]
fn a_grid_tries_each_point_once_in_order() {
    let space = r#""sampler":"grid","space":{"model.feature":[1,0],"model.alpha":{"type":"float","low":0.1,"high":0.5,"step":0.2}}"#;
    let run = search_grid(FEATURED, space, &facts());
    let points = [
        (0.1, 1),
        (0.1, 0),
        (0.1 + 0.2, 1),
        (0.1 + 0.2, 0),
        (0.5, 1),
        (0.5, 0),
    ];
    let expected =
        points.map(|(alpha, feature)| json!({"model.alpha": alpha, "model.feature": feature}));
    let records = &run.outcome.variant_records;
    assert_eq!(trial_params(records), expected);
    for (record, (alpha, feature)) in records.iter().zip(points) {
        let score = expected_trial(&config(false, feature, alpha), &alternating());
        assert_close(record.score.unwrap(), score);
    }
    let tuning = &run.outcome.diagnostics["tuning"];
    assert_eq!(
        (
            &tuning["n_trials"],
            &tuning["grid_points"],
            &tuning["sampler"]
        ),
        (&json!(6), &json!(6), &json!("grid"))
    );
    assert!(run.outcome.warnings.is_empty());

    // A structure has the points of its own parameters, and an unused one adds none.
    let models = r#"[{"model": {"_or_": [
        {"class": "toy:ridge", "params": {"feature": 0}},
        {"class": "toy:ridge", "params": {"feature": 1, "alpha": 1.0}}]}}]"#;
    let run = search_grid(
        models,
        r#""sampler":"grid","space":{"model.alpha":[0.1,2.0]}"#,
        &facts(),
    );
    let expected = [
        json!({}),
        json!({"model.alpha": 0.1}),
        json!({"model.alpha": 2.0}),
    ];
    assert_eq!(trial_params(&run.outcome.variant_records), expected);
    let conditional = r#""sampler":"grid","space":{"model.feature":[0,1],"model.alpha":{"type":"categorical","choices":[0.1,2.0],"when":{"model.feature":1}}}"#;
    let run = search_grid(FEATURED, conditional, &facts());
    let records = &run.outcome.variant_records;
    let expected = [
        json!({"model.feature": 0}),
        json!({"model.alpha": 0.1, "model.feature": 1}),
        json!({"model.alpha": 2.0, "model.feature": 1}),
    ];
    assert_eq!(trial_params(records), expected);
    // Without its condition, a parameter keeps the value of the step.
    let score = expected_trial(&config(false, 0, 1.0), &alternating());
    assert_close(records[0].score.unwrap(), score);
}

#[test]
fn a_grid_with_fewer_trials_than_points_says_so() {
    let recipe = searching(
        FEATURED,
        r#""sampler":"grid","n_trials":2,"space":{"model.alpha":[0.1,2.0,9.0]}"#,
    );
    let mut request = compile_search(&recipe, &facts()).unwrap();
    request.options.artifacts.fitted_artifacts = FittedArtifactMode::AllowHostSidecar;
    request.request_fingerprint = request.compute_fingerprint().unwrap();
    let search = StructureSearch::new(&request, &recipe).unwrap();
    let (_, controllers, provider) = bench(&request, &facts());
    let mut optimizer = |_: &StructureSearch| panic!("a grid needs no optimiser");
    let found = search
        .run(&mut optimizer, &controllers, &provider, None)
        .unwrap();
    let run = train(found.request.clone(), &facts());
    let outcome = found.describe(run.outcome).unwrap();
    assert_eq!(outcome.variant_records.len(), 2);
    let warning = "the grid has 3 points and `n_trials` is 2: the other points were not tried";
    assert_eq!(outcome.warnings, [warning]);
}

/// The two base models, a step of one branch and the last model, each by its name.
#[test]
fn a_search_tunes_each_named_model_of_a_stack() {
    let stack = |last: Value| {
        let ridge = |name: &str, feature: usize| json!({"name": name, "model": {"class": "toy:ridge", "params": {"feature": feature, "alpha": 1.0}}});
        let scaler = json!({"name": "scaler", "class": "toy:scale", "params": {"power": 1}});
        json!([
            {"branch": {"near": [scaler, ridge("a", 0)], "far": [ridge("b", 1)]}},
            {"merge": "predictions"},
            {"name": "last", "model": {"class": "toy:stack_mean", "params": last}},
        ])
        .to_string()
    };
    let space = r#""sampler":"grid","space":{"a.alpha":[0.1,2.0],"b__alpha":[0.5,9.0],"scaler.power":[0,1]}"#;
    let run = search_grid(&stack(json!({})), space, &facts());
    let records = &run.outcome.variant_records;
    assert_eq!(records.len(), 8);
    let score = |alpha: f64, other: f64, scaled: bool| {
        let folds = alternating();
        let scores = folds.iter().map(|fold| {
            let fold = vec![fold.clone()];
            let first = expected_oof(&config(scaled, 0, alpha), &fold);
            let second = expected_oof(&config(false, 1, other), &fold);
            let mean = |(id, value): (&SampleId, &f64)| (id.clone(), (value + second[id]) / 2.0);
            rmse(&first.iter().map(mean).collect())
        });
        scores.sum::<f64>() / 2.0
    };
    for record in records {
        let value = |name: &str| record.params[name].as_f64().unwrap();
        let expected = score(
            value("a.alpha"),
            value("b__alpha"),
            value("scaler.power") == 1.0,
        );
        assert_close(record.score.unwrap(), expected);
    }
    let scores = |run: &Run| {
        let scores = run.outcome.variant_records.iter();
        scores.map(|one| one.score.unwrap()).collect::<Vec<_>>()
    };
    let both = r#""sampler":"grid","space":{"last.column":[0,1]}"#;
    let both = scores(&search_grid(&stack(json!({"column": 0})), both, &facts()));
    let one = r#""sampler":"grid","space":{"a.alpha":[1.0]}"#;
    for column in [0, 1] {
        let alone = search_grid(&stack(json!({"column": column})), one, &facts());
        assert_close(both[column], scores(&alone)[0]);
    }
    assert_ne!(both[0], both[1]);
    // The models of the branches can lack a name, and the key `model`.
    let mut bare: Value = serde_json::from_str(&stack(json!({"column": 0}))).unwrap();
    for (name, model) in [("near", 1), ("far", 0)] {
        let step = &mut bare[0]["branch"][name][model];
        *step = step["model"].take();
    }
    let space = r#""sampler":"grid","space":{"last.column":[0,1]}"#;
    let bare = scores(&search_grid(&bare.to_string(), space, &facts()));
    assert_eq!(bare, both);

    // The model that two branches share takes one value, as two models of one name do not.
    let shared = json!([
        {"branch": {"raw": [null], "scaled": ["toy:scale"]}},
        {"name": "base", "model": {"class": "toy:ridge", "params": {"feature": 0, "alpha": 1.0}}},
        {"merge": "predictions"},
        {"model": {"class": "toy:stack_mean", "params": {"column": 1}}},
    ]);
    let space = r#""sampler":"grid","space":{"base.alpha":[0.1,2.0]}"#;
    let run = search_grid(&shared.to_string(), space, &facts());
    let found = scores(&run);
    for (score, alpha) in found.iter().zip([0.1, 2.0]) {
        let ridge =
            json!({"model": {"class": "toy:ridge", "params": {"feature": 0, "alpha": alpha}}});
        let written = json!([
            {"branch": {"raw": [ridge], "scaled": ["toy:scale", ridge]}},
            {"merge": "predictions"},
            {"name": "last", "model": {"class": "toy:stack_mean", "params": {"column": 1}}},
        ]);
        let one = r#""sampler":"grid","space":{"last.column":[1]}"#;
        let alone = search_grid(&written.to_string(), one, &facts());
        assert_close(*score, scores(&alone)[0]);
    }
    assert_ne!(found[0], found[1]);

    // One search chooses between a model and a stack, each written as a list of steps.
    let one = json!([{"name": "one", "model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 1.0}}}]);
    let late: Value = serde_json::from_str(&stack(json!({}))).unwrap();
    let choice = json!([{"_or_": [one, late]}]).to_string();
    let space =
        r#""sampler":"grid","n_trials":4,"space":{"one.alpha":[0.5,9.0],"a.alpha":[0.1,2.0]}"#;
    let run = search_grid(&choice, space, &facts());
    let records = &run.outcome.variant_records;
    assert_eq!(records.len(), 4);
    for record in records {
        let expected = match record.params.get("one.alpha") {
            Some(alpha) => {
                let one = config(false, 1, alpha.as_f64().unwrap());
                let folds = alternating();
                let folds = folds.iter().map(|fold| vec![fold.clone()]);
                folds
                    .map(|fold| rmse(&expected_oof(&one, &fold)))
                    .sum::<f64>()
                    / 2.0
            }
            None => score(record.params["a.alpha"].as_f64().unwrap(), 1.0, true),
        };
        assert_close(record.score.unwrap(), expected);
    }
}

/// `metadata` and `params` are fields of a step, and good names for the branch of a source.
#[test]
fn a_branch_with_the_name_of_a_field_is_a_branch_like_the_others() {
    let recipe = |branch: &str, extra: &str| {
        format!(
            r#"[{{"branch": {{"a": ["toy:ridge"], "{branch}": [{{"name": "own", "model": {{"class": "toy:ridge", "params": {{"feature": 1, "alpha": 1.0}}}}{extra}}}]}}}}, {{"merge": "predictions"}}, {{"model": "toy:stack_mean"}}]"#
        )
    };
    let space = r#""sampler":"grid","space":{"own.alpha":[0.5,9.0]}"#;
    let inside = format!(", {}", finetune(&ALPHAS, r#""seed": 3,"#));
    let of = |branch: &str| {
        let whole = search_grid(&recipe(branch, ""), space, &facts());
        let whole = whole.outcome.variant_records.iter();
        let whole = whole.map(|one| one.score.unwrap()).collect::<Vec<_>>();
        let dsl = recipe(branch, &inside);
        let run = try_finetune(&dsl, &facts(), &ALPHAS, f64::INFINITY, &[], |_| {}).unwrap();
        let folds = run.outcome.fold_searches.iter();
        let folds = folds.map(|one| (one.fold_id.clone(), one.params.clone()));
        (whole, folds.collect::<Vec<_>>())
    };
    let plain = of("b");
    assert!(!plain.1.is_empty());
    for branch in ["metadata", "params"] {
        assert_eq!(of(branch), plain, "{branch}");
    }

    // Two branches in a row: each path has its model, whatever the names are.
    let crossed = |name: &str| {
        let dsl = format!(
            r#"[{{"branch": {{"{name}": ["toy:scale"], "b": []}}}}, {{"branch": {{"c": [{{"model": {{"class": "toy:ridge", "params": {{"feature": 0, "alpha": 1.0}}}}}}], "d": [{{"model": {{"class": "toy:ridge", "params": {{"feature": 1, "alpha": 9.0}}}}}}]}}}}, {{"merge": "predictions"}}, {{"model": "toy:stack_mean"}}]"#
        );
        let request = compile(&dsl).unwrap();
        let nodes = request.graph.nodes.iter();
        nodes.filter(|node| node.kind == NodeKind::Model).count()
    };
    for name in ["a", "metadata", "mode", "selector"] {
        assert_eq!(crossed(name), 5, "{name}");
    }
}

#[test]
fn a_recipe_names_an_operator_with_function_as_with_class() {
    let ridge = r#"{"function": "toy:ridge", "params": {"feature": 1, "alpha": 0.5}}"#;
    let run = train(
        compile(&format!(r#"["toy:scale", {{"model": {ridge}}}]"#)).unwrap(),
        &facts(),
    );
    assert_run_is_sound(&run, &[config(true, 1, 0.5)], &alternating());
}

#[test]
fn a_search_changes_a_step_that_it_names() {
    let dsl = r#"[{"name": "scaler", "class": "toy:scale", "params": {"power": 1}},
        {"name": "line", "model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 1.0}}}]"#;
    let space = r#""sampler":"grid","space":{"line.alpha":[0.1,2.0],"scaler.power":[0,1]}"#;
    let run = search_grid(dsl, space, &facts());
    let points = [(0.1, false), (0.1, true), (2.0, false), (2.0, true)];
    let score = |(alpha, scaled)| expected_trial(&config(scaled, 1, alpha), &alternating());
    for (record, point) in run.outcome.variant_records.iter().zip(points) {
        assert_eq!(
            json!(record.params),
            json!({"line.alpha": point.0, "scaler.power": u8::from(point.1)})
        );
        assert_close(record.score.unwrap(), score(point));
    }
    let best = points
        .into_iter()
        .min_by(|a, b| score(*a).total_cmp(&score(*b)))
        .unwrap();
    let nodes = &run.outcome.effective_plan.node_plans;
    let power = nodes.values().find_map(|node| node.params.get("power"));
    assert_eq!(power, Some(&json!(u8::from(best.1))));

    // The name alone searches the step itself.
    for nothing in [json!("passthrough"), json!({"kind": "passthrough"})] {
        let space = format!(
            r#""sampler":"grid","space":{{"scaler":[{nothing},"toy:scale"],"line.alpha":[0.1]}}"#
        );
        let run = search_grid(dsl, &space, &facts());
        let records = &run.outcome.variant_records;
        assert_eq!(records.len(), 2);
        for (record, scaled) in records.iter().zip([false, true]) {
            assert_close(record.score.unwrap(), score((0.1, scaled)));
            let step = if scaled {
                json!("toy:scale")
            } else {
                nothing.clone()
            };
            assert_eq!(json!(record.params["scaler"]), step);
        }
        let better = records[1].score.unwrap() < records[0].score.unwrap();
        assert_eq!(run.trained_pipeline(), usize::from(better));
        let recipe = searching(dsl, &space).pipeline(usize::from(better));
        assert_eq!(json!(recipe.unwrap().dsl)[0].is_null(), !better);
    }
    // A number is written as a number.
    for (option, value) in [
        ("seed", json!(true)),
        ("seed", json!("1")),
        ("n_trials", json!(true)),
        ("n_trials", json!("2")),
    ] {
        let tuning = json!({"space": {"line.alpha": [0.1]}, option: value});
        let read = serde_json::from_value::<DslTuningOptions>(tuning);
        assert!(read.unwrap_err().to_string().contains("invalid type"));
    }
    let error = compile_search(&searching(dsl, r#""space":{"scaler":[null]}"#), &facts());
    let error = error.unwrap_err().to_string();
    assert!(
        error.contains("a search needs one parameter at least"),
        "{error}"
    );
}

/// The steps of this pipeline have names, and its model has the name `line`.
const NAMED: &str = r#"[{"name": "scaler", "class": "toy:scale", "params": {"power": 1}},
    {"name": "line", "model": {"class": "toy:ridge", "params": {"feature": 1, "alpha": 1.0}}}]"#;

#[test]
fn each_spelling_of_a_parameter_gives_one_search_and_its_results_keep_it() {
    let run = |alpha: &str, power: &str| {
        let space = format!(
            r#""sampler":"grid","space":{{"{alpha}":[0.1,2.0],"{power}":{{"options":{{"no":0,"yes":1}}}}}}"#
        );
        search_grid(NAMED, &space, &facts()).outcome
    };
    let first = run("model.alpha", "scaler.power");
    for (alpha, power) in [
        ("alpha", "scaler__power"),
        ("line__alpha", "scaler.power"),
        ("line.alpha", "scaler__power"),
        ("model__alpha", "scaler.power"),
    ] {
        let other = run(alpha, power);
        for (one, other) in first.variant_records.iter().zip(&other.variant_records) {
            assert_eq!(one.score, other.score);
            let written =
                json!({alpha: one.params["model.alpha"], power: one.params["scaler.power"]});
            assert_eq!(json!(other.params), written);
        }
        let best = other.diagnostics["tuning"]["best_params"].as_object();
        assert_eq!(Vec::from_iter(best.unwrap().keys()), {
            let mut names = [alpha, power];
            names.sort_unstable();
            names
        });
        let recipe = &other.effective_plan.campaign.metadata["dsl_training_recipe"];
        assert!(recipe["tuning"]["space"].get(alpha).is_some());
    }

    // The first trial and the condition of a parameter have the same names.
    let forced = r#""force_params":{"line__alpha":7},"space":{"alpha":[0.1,2.0]}"#;
    let error = compile_search(&searching(NAMED, forced), &facts()).unwrap_err();
    let words = "key `alpha`: 7 is not one of the choices";
    assert!(error.to_string().contains(words), "{error}");
    let when = r#""space":{"line__alpha":{"type":"float","low":0.1,"high":1.0,"when":{"scaler__power":7}},"scaler.power":[0,1]}"#;
    let error = compile_search(&searching(NAMED, when), &facts()).unwrap_err();
    let words = "key `line__alpha`: `scaler.power` has no choice 7";
    assert!(error.to_string().contains(words), "{error}");
}

#[test]
fn the_score_rows_choose_the_parameters_and_no_model_learns_from_them() {
    let rows = |rows: &[usize]| rows.iter().copied().map(sample).collect::<Vec<_>>();
    let (train, scored) = (rows(&[0, 1, 3, 4, 6]), rows(&[2, 5, 7]));
    let folds = vec![(train.clone(), scored.clone())];
    let tuning = format!(r#""score_sample_ids":{},{ALPHA}"#, json!(scored));
    let trials = [(0, 40.0), (0, 0.1), (0, 2.0)];
    let (run, _) = search(NAMED, &tuning, &trials, f64::INFINITY, &facts()).unwrap();
    let scores = trials.map(|(_, alpha)| expected_trial(&config(true, 1, alpha), &folds));
    for (record, score) in run.outcome.variant_records.iter().zip(scores) {
        assert_close(record.score.unwrap(), score);
    }
    let fits = run.lab.fits.lock().unwrap();
    assert!(!fits.is_empty());
    for (.., learned) in fits.iter() {
        assert_eq!(*learned, train);
    }
    let split = run.request.campaign.split_invocation.as_ref().unwrap();
    let folds = &split.fold_set.as_ref().unwrap().folds;
    assert_eq!(folds.len(), 1);
    assert_eq!(folds[0].fold_id.as_str(), "score_data");
    assert!(!run.outcome.holdout.as_ref().unwrap().independent_test);

    let refused = |dsl: &str, ids: Value, facts: &TrainingDataFacts| {
        let tuning = format!(r#""score_sample_ids":{ids},{ALPHA}"#);
        let error = compile_search(&searching(dsl, &tuning), facts).unwrap_err();
        assert_eq!(error.category(), "validation");
        error.to_string()
    };
    for (dsl, ids, facts, words) in [
        (
            NAMED,
            json!(["other"]),
            facts(),
            "`other` is not a training row of the dataset",
        ),
        (
            NAMED,
            json!(rows(&[0, 1, 2, 3, 4, 5, 6, 7])),
            facts(),
            "these are all the training rows",
        ),
        (
            NAMED,
            json!(scored),
            declaring(&[(&[0, 2, 3, 5, 6], &[1, 4, 7])]),
            "the folds of the data score the trials",
        ),
        (
            r#"[{"split": "toy:blocks", "params": {"block": 2}}, {"model": {"class": "toy:ridge", "params": {"alpha": 1.0}}}]"#,
            json!(scored),
            facts(),
            "remove the splitter of the recipe",
        ),
    ] {
        let error = refused(dsl, ids, &facts);
        assert!(error.contains(words), "{error}");
    }
    let (recipe, count) = searching(NAMED, &tuning).for_other_rows();
    assert_eq!(count, 3);
    assert_eq!(recipe, searching(NAMED, ALPHA));
}

#[test]
fn the_intervals_of_a_temporary_calibrator_choose_the_parameters() {
    let rows = |rows: &[usize]| rows.iter().copied().map(sample).collect::<Vec<_>>();
    let (train, calibration, scored) = (rows(&[0, 3, 6]), rows(&[1, 4, 7]), rows(&[2, 5]));
    let trials = [(0, 40.0), (0, 0.1), (0, 2.0)];
    // The residuals of the plain model, which learns from the training rows only.
    let residuals_of = |train: &[SampleId], alpha: f64, rows: &[SampleId]| {
        let folds = vec![(train.to_vec(), rows.to_vec())];
        let held = expected_oof(&config(true, 1, alpha), &folds);
        let residuals = held.iter().map(|(id, value)| (value - targets()[id]).abs());
        residuals.collect::<Vec<_>>()
    };
    let residuals = |alpha: f64, rows: &[SampleId]| residuals_of(&train, alpha, rows);
    let tuning = |metric: &str| {
        format!(
            r#""metric":"{metric}","coverage":0.5,"calibration_sample_ids":{},"score_sample_ids":{},{ALPHA}"#,
            json!(calibration),
            json!(scored)
        )
    };
    type Measure = fn(f64, &[f64]) -> f64;
    let measures: [(&str, Measure); 7] = [
        ("conformal_mean_width", |radius, _| 2.0 * radius),
        ("conformal_median_width", |radius, _| 2.0 * radius),
        ("conformal_interval_score", interval_score),
        ("conformal_mean_interval_score", interval_score),
        ("conformal_abs_coverage_gap", |radius, held| {
            (covered(radius, held) - 0.5).abs()
        }),
        ("conformal_missed_rate", |radius, held| {
            1.0 - covered(radius, held)
        }),
        ("conformal_observed_coverage", covered),
    ];
    /// Penalty 2 / (1 - 0.5) of the distance of a missed row to its interval.
    fn interval_score(radius: f64, held: &[f64]) -> f64 {
        let missed = held.iter().map(|one| 4.0 * (one - radius).max(0.0));
        2.0 * radius + missed.sum::<f64>() / held.len() as f64
    }
    fn covered(radius: f64, held: &[f64]) -> f64 {
        held.iter().filter(|one| **one <= radius).count() as f64 / held.len() as f64
    }
    for (metric, measure) in measures {
        let (run, _) = search(NAMED, &tuning(metric), &trials, f64::INFINITY, &facts()).unwrap();
        let expected = trials.map(|(_, alpha)| {
            let mut order = residuals(alpha, &calibration);
            order.sort_by(f64::total_cmp);
            // Rank ceil((3 + 1) * 0.5) of three residuals.
            measure(order[1], &residuals(alpha, &scored))
        });
        for (record, score) in run.outcome.variant_records.iter().zip(expected) {
            assert_close(record.score.unwrap(), score);
        }
        let highest = metric == "conformal_observed_coverage";
        let sign = if highest { -1.0 } else { 1.0 };
        let best = expected.map(|score| sign * score);
        let best = best.into_iter().fold(f64::INFINITY, f64::min) * sign;
        let summary = &run.outcome.diagnostics["tuning"];
        assert_close(summary["best_value"].as_f64().unwrap(), best);

        // No model learns from the calibration rows, and no result has them.
        let fits = run.lab.fits.lock().unwrap();
        assert!(!fits.is_empty());
        for (.., learned) in fits.iter() {
            assert_eq!(*learned, train);
        }
        let scores = &run.outcome.score_set;
        assert_eq!(scores.selection_metric.as_deref(), Some("rmse"));
        for report in &scores.reports {
            assert!(report.row_count <= train.len(), "{report:?}");
            if report.partition == PredictionPartition::Validation {
                assert_eq!(report.row_count, scored.len());
                assert!(report.metrics.contains_key("rmse"), "{report:?}");
            }
        }
        let folds = run.outcome.effective_plan.fold_set.as_ref().unwrap();
        assert_eq!(folds.folds[0].validation_sample_ids, scored);

        // The search obeys, and says what the metric does not see.
        let told = notices(&run.request);
        match metric {
            "conformal_interval_score" | "conformal_mean_interval_score" => {
                assert!(told.is_empty(), "{told:?}");
            }
            "conformal_mean_width" | "conformal_median_width" => {
                assert!(
                    told[0].contains("the 2 score rows do not take part"),
                    "{told:?}"
                );
            }
            _ => assert!(
                told[0].contains("ranks the draw of the score rows"),
                "{told:?}"
            ),
        }
    }

    // The width needs no score rows: the calibration rows validate the only fold, and all the
    // others train.
    let others = rows(&[0, 2, 3, 5, 6]);
    for metric in ["conformal_mean_width", "conformal_median_width"] {
        let listed = format!(r#""score_sample_ids":{},"#, json!(scored));
        let tuning = tuning(metric).replace(&listed, "");
        assert!(!tuning.contains("score_sample_ids"));
        let (run, _) = search(NAMED, &tuning, &trials, f64::INFINITY, &facts()).unwrap();
        for (record, (_, alpha)) in run.outcome.variant_records.iter().zip(trials) {
            let mut order = residuals_of(&others, alpha, &calibration);
            order.sort_by(f64::total_cmp);
            assert_close(record.score.unwrap(), 2.0 * order[1]);
        }
        assert!(notices(&run.request).is_empty());
        for (.., learned) in run.lab.fits.lock().unwrap().iter() {
            assert_eq!(*learned, others);
        }
        let folds = run.outcome.effective_plan.fold_set.as_ref().unwrap();
        assert_eq!(folds.folds[0].fold_id.as_str(), "calibration_data");
        assert_eq!(folds.folds[0].validation_sample_ids, calibration);
    }

    let refused = |tuning: String, facts: &TrainingDataFacts, words: &str| {
        let error = compile_search(&searching(NAMED, &tuning), facts).unwrap_err();
        assert_eq!(error.category(), "validation");
        assert!(error.to_string().contains(words), "{error}");
    };
    let parts = |metric: &str, coverage: f64, calibration: &[usize]| {
        format!(
            r#""metric":"{metric}","coverage":{coverage},"calibration_sample_ids":{},"score_sample_ids":{},{ALPHA}"#,
            json!(rows(calibration)),
            json!(scored)
        )
    };
    let width = "conformal_mean_width";
    for (tuning, words) in [
        (
            format!(
                r#""metric":"conformal_interval_score","coverage":0.5,"calibration_sample_ids":{},{ALPHA}"#,
                json!(calibration)
            ),
            "write both `calibration_sample_ids` and `score_sample_ids`",
        ),
        (parts("rmse", 0.5, &[1]), "only a metric of the intervals"),
        (parts(width, 0.9, &[1, 4, 7]), "needs 9 independent"),
        (parts(width, 1.5, &[1, 4, 7]), "key `coverage`"),
        (parts(width, 0.5, &[1, 2, 7]), "also scores the trials"),
        (parts(width, 0.5, &[]), "needs rows that calibrate"),
        (
            format!(r#""metric":"{width}",{ALPHA}"#),
            "needs rows that calibrate",
        ),
        (
            tuning(width).replace("\"coverage\"", "\"direction\":\"maximize\",\"coverage\""),
            "the opposite objective",
        ),
        (
            tuning(width).replace("\"coverage\"", "\"pruner\":\"median\",\"coverage\""),
            "remove `pruner`",
        ),
    ] {
        refused(tuning, &facts(), words);
    }
    let mut groups = facts();
    set_relations(&mut groups, |index, record| {
        record.group_id = Some(GroupId::new(format!("g{}", index / 2)).unwrap());
    });
    refused(tuning(width), &groups, "Move all rows of a sample or group");
}

/// The options that a recipe gives to the optimiser, after the forms of its values.
fn read_search(options: &str) -> Value {
    let step = format!(
        r#"{{"model": {{"class": "toy:ridge", "params": {{"alpha": 1.0, "feature": 1, "solver": "a", "cfg__mode": 1, "cfg__depth": 1}}}}, "finetune_params": {{{options}}}}}"#
    );
    let request =
        compile_search(&recipe(&format!("[{step}]"), r#""seed":null"#), &facts()).unwrap();
    let mut nodes = request.graph.nodes.iter();
    nodes
        .find_map(|node| node.metadata.get("dsl_finetune_params"))
        .unwrap()
        .clone()
}

/// As four choices, a trial would get the text `float`.
#[test]
fn a_range_with_another_item_is_refused() {
    let step = json!({"model": "toy:ridge",
        "finetune_params": {"model_params": {"alpha": ["float", 0.1, 1.0, "log"]}}});
    let asked = recipe(&json!([step]).to_string(), r#""seed":null"#);
    let error = compile_search(&asked, &facts()).unwrap_err().to_string();
    assert!(error.contains("a range has two numbers"), "{error}");
}

#[test]
fn the_forms_of_the_searched_values_have_one_meaning() {
    let space = |values: &str| {
        read_search(&format!(r#""model_params": {{"alpha": {values}}}"#))["search"]["space"]
            ["model.alpha"]
            .clone()
    };
    let log = json!({"type": "float", "low": 0.1, "high": 10, "log": true});
    for form in [
        r#"["float_log", 0.1, 10]"#,
        r#"["log_float", 0.1, 10]"#,
        r#"{"type": "float_log", "min": 0.1, "max": 10}"#,
        r#"{"type": "float", "low": 0.1, "high": 10, "log": true}"#,
    ] {
        assert_eq!(space(form), log, "{form}");
    }
    assert_eq!(
        space(r#"["int", 1, 4]"#),
        json!({"type": "int", "low": 1, "high": 4, "log": false})
    );
    assert_eq!(
        space(r#"["int", 1, 7, 2]"#),
        json!({"type": "int", "low": 1, "high": 7, "step": 2, "log": false})
    );
    // Two or three values without a type are values.
    assert_eq!(space("[1, 4]"), json!([1, 4]));
    assert_eq!(space(r#"["bool", [true, false]]"#), json!([true, false]));
    assert_eq!(
        space(r#"{"type": "categorical", "values": ["a", null, 3]}"#),
        json!(["a", null, 3])
    );
    let options = json!({"type": "categorical", "options": {"high": 9, "low": 1}});
    assert_eq!(space(&options.to_string()), options);
    let tuple = space(r#"{"type": "sorted_tuple", "length": 3, "min": 0, "max": 2}"#);
    assert_eq!(
        tuple,
        json!({"type": "sorted_tuple", "element_type": "float", "length": 3, "low": 0, "high": 2, "log": false})
    );

    let nested = read_search(
        r#""model_params": {"cfg": {"mode": [1, 2], "depth": 7}, "solver": "b", "alpha": {"type": "int_log", "low": 1, "high": 8, "when_not": {"cfg__mode": 2}}}"#,
    );
    assert_eq!(nested["search"]["engine"], json!("n4m"));
    assert_eq!(
        nested["search"]["space"],
        json!({"model.cfg__mode": [1, 2], "model.alpha": {"type": "int", "low": 1, "high": 8, "log": true, "when_not": {"model.cfg__mode": [2]}}})
    );
}

#[test]
fn a_parameter_with_one_value_is_a_parameter_of_the_step() {
    let step = r#"[{"model": {"class": "toy:ridge", "params": {"alpha": 1.0, "feature": 1}}, "finetune_params": {"sampler": "grid", "model_params": {"feature": 0, "alpha": [0.1, 2.0]}}}]"#;
    let run = try_finetune(step, &three_folds(), &[], f64::INFINITY, &[], |_| {}).unwrap();
    let outer = materialized_folds(&run.request);
    let trials = &run.outcome.fold_searches.last().unwrap().trials;
    for (trial, alpha) in trials.iter().zip([0.1, 2.0]) {
        assert_close(
            trial.score.unwrap(),
            expected_trial(&config(false, 0, alpha), &outer),
        );
    }
}

#[test]
fn a_search_on_held_out_rows_draws_them_as_scikit_learn() {
    // `ShuffleSplit(1, test_size=0.2, random_state=seed)` on the training rows.
    let held: [(&str, &[usize], &[usize]); 2] =
        [("", &[1], &[1, 5]), (r#""seed": 7,"#, &[], &[2, 5])];
    for (options, first, last) in held {
        let options = format!(r#"{options} "approach": "single","#);
        // Two folds leave no inner folds, and the held out rows need none.
        let facts = declaring(&[
            (&[3, 4, 5, 6, 7], &[0, 1, 2]),
            (&[0, 1, 2], &[3, 4, 5, 6, 7]),
        ]);
        let run = try_finetune(
            &scaled_ridge(&finetune(&[0.1, 9.0], &options)),
            &facts,
            &[0.1, 9.0],
            f64::INFINITY,
            &[],
            |_| {},
        )
        .unwrap();
        let split = |rows: &[usize], held: &[usize]| {
            let held = held
                .iter()
                .map(|row| sample(rows[*row]))
                .collect::<Vec<_>>();
            let rows = rows.iter().map(|row| sample(*row));
            let train = rows.filter(|row| !held.contains(row)).collect::<Vec<_>>();
            vec![(train, held)]
        };
        let searches = &run.outcome.fold_searches;
        let folds = [
            (&searches[0], &[3, 4, 5, 6, 7][..], first),
            (&searches[2], &[0, 1, 2, 3, 4, 5, 6, 7], last),
        ];
        for (search, rows, held) in folds {
            if held.is_empty() {
                continue;
            }
            for (trial, alpha) in search.trials.iter().zip([0.1, 9.0]) {
                let score = expected_trial(&config(true, 1, alpha), &split(rows, held));
                assert_close(trial.score.unwrap(), score);
            }
        }
    }
}

#[test]
fn a_dictionary_with_other_keys_than_names_is_one_parameter() {
    let step = r#"[{"model": {"class": "toy:ridge", "params": {"alpha": 1.0, "feature": 1}},
        "finetune_params": {"sampler": "grid", "model_params": {"alpha": [0.1, 2.0]},
            "train_params": {"weights": {"dict": [[0, 1], [1, 40]]}}}}]"#;
    // The model has no such parameter, and the refusal names it without its keys.
    let error = try_finetune(step, &three_folds(), &[], f64::INFINITY, &[], |_| {})
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("`weights`: the model"),
        "{error}"
    );
}

/// The `train_params` of the step win over those that its search tries: the trials have the
/// searched value, and the folds and the final model that of the step.
#[test]
fn a_training_parameter_of_the_step_wins_over_the_searched_one() {
    let step = |own: &str| {
        format!(
            r#"[{{"model": {{"class": "toy:ridge", "params": {{"alpha": 1.0, "feature": 1}}}}{own},
        "finetune_params": {{"sampler": "grid", "model_params": {{"feature": [0, 1]}}, "train_params": {{"alpha": [0.1]}}}}}}]"#
        )
    };
    for (own, alpha) in [("", 0.1), (r#", "train_params": {"alpha": 30.0}"#, 30.0)] {
        let run = try_finetune(&step(own), &three_folds(), &[], f64::INFINITY, &[], |_| {});
        let run = run.unwrap();
        let outer = materialized_folds(&run.request);
        let mut oof = BTreeMap::new();
        for (index, search) in run.outcome.fold_searches.iter().enumerate() {
            assert_eq!(search.params.contains_key("alpha"), own.is_empty());
            let trials = search.trials.iter();
            assert!(trials
                .clone()
                .all(|trial| trial.params["alpha"] == json!(0.1)));
            let feature = search.params["feature"].as_u64().unwrap() as usize;
            if let Some(fold) = outer.get(index) {
                let folds = other_folds(&outer, index);
                for (trial, feature) in trials.zip([0, 1]) {
                    let score = expected_trial(&config(false, feature, 0.1), &folds);
                    assert_close(trial.score.unwrap(), score);
                }
                oof.extend(expected_oof(
                    &config(false, feature, alpha),
                    &vec![fold.clone()],
                ));
            } else {
                let plan = &run.outcome.effective_plan.node_plans[&search.node_id];
                assert_eq!(plan.params["alpha"], json!(alpha));
            }
        }
        assert_same_oof(&run.oof(run.selected_ordinal()), &oof);
    }
}

#[test]
fn the_trials_and_the_final_model_can_have_their_own_parameters() {
    let step = r#"[{"model": {"class": "toy:ridge", "params": {"alpha": 1.0, "feature": 1}},
        "refit_params": {"alpha": 30.0, "verbose": 1},
        "finetune_params": {"sampler": "grid", "model_params": {"alpha": [0.1, 2.0]}, "train_params": {"feature": 0, "verbose": 0}}}]"#;
    let run = try_finetune(step, &three_folds(), &[], f64::INFINITY, &[], |_| {}).unwrap();
    let outer = materialized_folds(&run.request);
    let searches = &run.outcome.fold_searches;
    let mut oof = BTreeMap::new();
    for (index, search) in searches.iter().enumerate() {
        let folds = match outer.get(index) {
            Some(_) => other_folds(&outer, index),
            None => outer.clone(),
        };
        for (trial, alpha) in search.trials.iter().zip([0.1, 2.0]) {
            let score = expected_trial(&config(false, 0, alpha), &folds);
            assert_close(trial.score.unwrap(), score);
            // The record of a trial has all that it used.
            assert_eq!(json!(trial.params), json!({"alpha": alpha, "feature": 0}));
        }
        if let Some(fold) = outer.get(index) {
            let alpha = search.params["alpha"].as_f64().unwrap();
            assert_eq!(search.params.len(), 1);
            oof.extend(expected_oof(&config(false, 1, alpha), &vec![fold.clone()]));
        }
    }
    // The folds have the winner and the feature of the step, and the final model its own alpha.
    assert_same_oof(&run.oof(run.selected_ordinal()), &oof);
    let everyone = features().into_keys().collect::<Vec<_>>();
    let refit = Line::fit(&features(), &everyone, 1, 30.0);
    let lines = run.lab.lines.lock().unwrap();
    for row in features().values() {
        assert_close(
            lines.values().next().unwrap().predict(row),
            refit.predict(row),
        );
    }
    drop(lines);

    let plain = r#"[{"model": {"class": "toy:ridge", "params": {"alpha": 1.0, "feature": 1}}, "refit_params": {"alpha": 30.0}}]"#;
    let run = train(compile(plain).unwrap(), &facts());
    let oof = expected_oof(&config(false, 1, 1.0), &alternating());
    assert_same_oof(&run.oof(run.selected_ordinal()), &oof);
    let unknown = plain.replace(r#""refit_params": {"alpha""#, r#""refit_params": {"gamma""#);
    let error = compile(&unknown).unwrap_err().to_string();
    assert!(
        error.contains("the model has no parameter `gamma`"),
        "{error}"
    );
}

/// `warm_start_fold` names the fold whose fitted model gives its start to the final fit, also
/// with workers and in a run that goes on from its checkpoint.
#[test]
fn the_final_model_starts_from_the_weights_of_the_named_fold() {
    let ridge = |alpha: f64, refit: &str| {
        format!(
            r#"{{"model": {{"class": "toy:ridge", "params": {{"alpha": {alpha:?}, "feature": 1}}}},
            "refit_params": {{{refit}}}}}"#
        )
    };
    let start = r#""warm_start": true, "warm_start_fold": "fold1", "alpha": 3.0"#;
    let run = |model: &str| {
        let request = compile(&format!(
            r#"[{{"split": "toy:blocks", "params": {{"block": 2}}}}, {model}]"#
        ));
        try_train(request.unwrap(), &facts())
    };
    let choices = [ridge(1.0, start), ridge(9.0, start)].join(", ");
    let trained = run(&format!(r#"{{"_or_": [{choices}]}}"#)).unwrap();
    let folds = materialized_folds(&trained.request);
    let line = |rows: &[SampleId], alpha| Line::fit(&features(), rows, 1, alpha);
    // The winner starts from its own model of the second fold.
    let alpha = [1.0, 9.0][trained.selected_ordinal()];
    let everyone = features().into_keys().collect::<Vec<_>>();
    let mut expected = line(&everyone, 3.0);
    expected.slope = (expected.slope + line(&folds[1].0, alpha).slope) / 2.0;
    let lines = trained.lab.lines.lock().unwrap();
    let last = lines.values().next().unwrap();
    for row in features().values() {
        assert_close(last.predict(row), expected.predict(row));
    }
    // The cross-validation is that of the model without the start.
    let oof = expected_oof(&config(false, 1, alpha), &folds);
    assert_same_oof(&trained.oof(trained.selected_ordinal()), &oof);

    for name in ["best", "last", "fold_1", "fold9"] {
        let error = run(&ridge(1.0, &start.replace("fold1", name)))
            .err()
            .unwrap();
        let expected =
            format!("there is no fold `{name}`; the folds are fold0, fold1, fold2, fold3");
        assert!(error.to_string().contains(&expected), "{error}");
    }
    let stack = format!(
        r#"[{{"branch": [[{}], ["toy:ridge"]]}}, {{"merge": "predictions"}}, {{"model": "toy:stack_mean"}}]"#,
        ridge(1.0, start)
    );
    let error = try_train(compile(&stack).unwrap(), &facts()).err().unwrap();
    let expected = "another model learns from the predictions of this model";
    assert!(error.to_string().contains(expected), "{error}");
    let search = ridge(1.0, start).replace(
        r#""refit_params""#,
        r#""finetune_params": {"sampler": "grid", "model_params": {"alpha": [1.0, 2.0]}}, "refit_params""#,
    );
    for (model, expected) in [
        (ridge(1.0, r#""warm_start": true"#), "name it, as in"),
        (
            ridge(1.0, r#""warm_start_fold": "fold0""#),
            "`warm_start_fold` needs `\"warm_start\": true`",
        ),
        (search, "write `tuning`, which chooses once"),
    ] {
        let error = compile(&format!("[{model}]")).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn a_whole_number_and_the_same_real_number_are_two_choices() {
    // scikit-learn reads 1 as one column and 1.0 as all of them.
    let values = |value: Value| DslTuningValues::try_from(value).unwrap();
    let both = values(json!([1.0, 1, "sqrt"]));
    assert_eq!(both.labels(), ["1.0", "1", "sqrt"]);
    let when = values(json!({"choices": [2], "when": {"model.columns": 1}}));
    assert_eq!(when.active_labels(&both).unwrap(), ["1"]);
    // One spelling alone also answers to the other one.
    let when = values(json!({"choices": [2], "when_not": {"model.columns": 1}}));
    assert_eq!(when.active_labels(&values(json!([1.0, 3]))).unwrap(), ["3"]);
}

/// `train_params` go to every fit, over the parameters of the operator, and the owner of the
/// operator types them.
#[test]
fn the_parameters_beside_a_model_reach_its_fits() {
    let compile = |model: &str| {
        let dsl = format!(r#"[{model}]"#);
        let mut seen = Vec::new();
        let mut admit = |binding: DslOperatorBinding<'_>| {
            seen.push((binding.path.to_string(), json!(binding.params)));
            for value in binding.params.values_mut().filter(|value| value.is_u64()) {
                *value = json!(value.as_f64());
            }
            Ok(())
        };
        let recipe = recipe(&dsl, r#""seed":null"#);
        let request = compile_training_request_with(&recipe, &manifests(), &facts(), &mut admit);
        (request.unwrap().graph.nodes.remove(0).params, seen)
    };
    let (params, seen) = compile(
        r#"{"model": {"class": "toy:ridge", "params": {"alpha": 1, "tol": 5}},
            "train_params": {"alpha": 2, "verbose": 1}, "refit_params": {"tol": 7, "use_all_partitions": true}}"#,
    );
    let own = json!({"method_id": "ridge", "alpha": 2, "tol": 5});
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].1, own);
    assert_eq!(
        json!(params),
        json!({"method_id": "ridge", "alpha": 2.0, "tol": 5.0})
    );
}

/// The final model learns from every row: `true` changes nothing, and `false` cannot be followed.
#[test]
fn a_refit_on_a_part_of_the_rows_is_refused() {
    let compile = |asked: bool| {
        let dsl = json!([{"model": "toy:ridge", "refit_params": {"use_all_partitions": asked}}]);
        let recipe = recipe(&dsl.to_string(), r#""seed":null"#);
        compile_training_request(&recipe, &manifests(), &facts())
    };
    compile(true).unwrap();
    let refused = compile(false).unwrap_err().to_string();
    assert!(
        refused.contains("`use_all_partitions` is true or absent"),
        "{refused}"
    );
}

/// The final model of a stack learns with them in the folds too.
#[test]
fn the_training_parameters_of_a_stack_reach_each_of_its_models() {
    let dsl = r#"[
        {"branch": [
            [{"model": {"class": "toy:ridge", "params": {"alpha": 11}}, "train_params": {"alpha": 1}}],
            [{"model": {"class": "toy:ridge", "params": {"alpha": 22}}, "train_params": {"alpha": 2}}]
        ]},
        {"merge": "predictions"},
        {"model": {"class": "toy:ridge", "params": {"alpha": 33}}, "train_params": {"alpha": 3}}
    ]"#;
    let recipe = recipe(dsl, r#""seed":null"#);
    let request = compile_training_request(&recipe, &manifests(), &facts()).unwrap();
    let nodes = request.graph.nodes.iter();
    let models = nodes.filter(|node| node.kind == NodeKind::Model);
    let alphas = models.map(|node| node.params["alpha"].as_f64().unwrap());
    assert_eq!(alphas.collect::<Vec<_>>(), [1.0, 2.0, 3.0]);
}

#[test]
fn a_split_names_the_columns_of_its_groups() {
    let recipe_of = |options: &str| {
        let dsl = format!(
            r#"[{{"split": "toy:blocks", "params": {{"block": 2}}{options}}}, {{"model": "toy:ridge"}}]"#
        );
        recipe(&dsl, r#""seed":null"#)
    };
    let compile = |options: &str, data: &TrainingDataFacts| {
        compile_training_request(&recipe_of(options), &manifests(), data)
    };
    let mut data = facts();
    let refused = compile(r#", "group_by": "batch""#, &data).unwrap_err();
    assert!(refused.to_string().contains("no groups from this column"));
    for (index, record) in data.relations.records.iter_mut().enumerate() {
        record.group_id = Some(GroupId::new(format!("g{}", index / 2)).unwrap());
    }
    data.envelope.relation_fingerprint = Some(data.relations.fingerprint().unwrap());
    data.envelope.coordinator_relations = Some(data.relations.clone());
    for (options, columns) in [
        ("", vec![]),
        (r#", "group_by": null"#, vec![]),
        (r#", "group_by": "batch""#, vec!["batch"]),
        (r#", "group": ["site", "year"]"#, vec!["site", "year"]),
    ] {
        assert_eq!(recipe_of(options).split_groups().unwrap(), columns);
        let split = compile(options, &data)
            .unwrap()
            .campaign
            .into_value()
            .split_invocation;
        let names = split.unwrap().params.into_keys().collect::<Vec<_>>();
        assert_eq!(names, ["block", "method_id"], "{options}");
    }
    let one_row = r#", "group_by": "batch", "group_features": "median", "group_target": "first""#;
    let split = compile(one_row, &data)
        .unwrap()
        .campaign
        .into_value()
        .split_invocation;
    let values = json!({"features": "median", "target": "first"});
    assert_eq!(split.unwrap().params["group_values_v1"], values);
    for (options, message) in [
        (r#", "group_target": "mode""#, "write `group_by` too"),
        (
            r#", "group_by": "batch", "group_features": "mode""#,
            r#"write "mean", "median", "first""#,
        ),
        (
            r#", "group_by": "batch", "group_target": "median""#,
            r#"write "mean", "mode", "first""#,
        ),
    ] {
        let error = compile(options, &data).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }
    for (options, message) in [
        (r#", "group_by": 3"#, "write the name of a metadata column"),
        (r#", "group_by": []"#, "write the name of a metadata column"),
        (r#", "group_by": "a", "group": "a""#, "not both"),
    ] {
        let error = recipe_of(options).split_groups().unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }
}

/// The view of a fit then has the copies of its rows. The other views never have them.
#[test]
fn the_views_of_the_training_take_the_copies_that_a_dataset_has() {
    let dsl = recipe(r#"[{"model": "toy:ridge"}]"#, r#""seed":null"#);
    let text = |copied_rows| {
        let facts = TrainingDataFacts {
            copied_rows,
            ..facts()
        };
        let request = compile_training_request(&dsl, &manifests(), &facts).unwrap();
        serde_json::to_string(&request).unwrap()
    };
    let (without, with) = (text(false), text(true));
    assert!(!without.contains(r#""include_augmented_train":true"#));
    assert!(with.contains(r#""include_augmented_train":true"#));
    assert!(!with.contains(r#""include_augmented_validation":true"#));
}

/// The order of the rules is the meaning of a recipe: a host that changes it trains another one.
#[test]
fn the_rules_on_a_dataset_have_one_order() {
    let rules = |steps: serde_json::Value| {
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
        let recipe: DslTrainingRecipe = serde_json::from_value(recipe).unwrap();
        let rules = recipe.host_needs().unwrap().dataset_rules();
        rules
            .iter()
            .map(|rule| format!("{rule:?}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    assert_eq!(
        rules(json!([{"model": "m"}])),
        "ValidationRows Groups ListedFolds SplitterGroups Task Repetitions"
    );
    assert_eq!(
        rules(
            json!([{"y_processing": "cut"}, {"auto_transfer_preproc": {}}, {"exclude": "filter"},
            {"split": "first"}, {"split": "second"}, {"model": "m"}])
        ),
        "ValidationRows TestSplit Transfer Groups ListedFolds SplitterGroups Task Repetitions \
         Excludes CutTarget"
    );
}

#[test]
fn unread_step_options_are_refused_by_name() {
    let refused = |steps: Value, key: &str| {
        let error = compile(&steps.to_string()).unwrap_err().to_string();
        assert!(error.contains(&format!("`{key}`")), "{steps}: {error}");
    };
    let model = json!({"model": "toy:ridge"});
    let before = |step: Value, key: &str| refused(json!([step, model]), key);
    before(json!({"exclude": "toy:tall", "keep_oof": true}), "keep_oof");
    before(json!({"tag": "toy:tall", "foo": 1}), "foo");
    before(
        json!({"feature_augmentation": ["toy:scale"], "mode": "replace"}),
        "mode",
    );
    before(json!({"concat_transform": ["toy:scale"], "foo": 1}), "foo");
    let mut noise = json!({"transformers": ["toy:noise"], "count": 1});
    before(json!({"sample_augmentation": noise, "count": 3}), "count");
    noise["seed"] = json!(3);
    before(json!({"sample_augmentation": noise}), "seed");
    before(
        json!({"class": "toy:scale", "params": {"power": 1}, "param": {"power": 2}}),
        "param",
    );
    before(
        json!({"y_processing": "toy:scale", "exclude": "toy:tall"}),
        "exclude",
    );

    for (key, value) in [
        ("steps", json!(["toy:scale"])),
        ("fit_on_all", json!(true)),
        ("fill_value", json!(0.0)),
    ] {
        refused(json!([{"model": "toy:ridge", key: value}]), key);
    }
    let branch = json!([["toy:scale"], ["toy:scale"]]);
    let merge = json!({"merge": "features"});
    refused(json!([{"branch": branch, "foo": 1}, merge, model]), "foo");
    refused(
        json!([{"branch": branch, "parallel": true}, merge, model]),
        "parallel",
    );
    refused(
        json!([{"branch": branch}, {"merge": "features", "foo": 1}, model]),
        "foo",
    );
}

/// Steps without a model compile on the spectra alone. A model needs its targets.
#[test]
fn steps_without_a_model_need_no_target() {
    let mut facts = facts();
    facts.targets.clear();
    let compile = |dsl: &str| {
        let recipe = recipe(dsl, r#""seed":null"#);
        compile_training_request(&recipe, &manifests(), &facts)
    };
    let request = compile(r#"["toy:scale", "toy:scale"]"#).unwrap();
    assert!(!dag_ml_core::dsl::has_model(&request.graph));
    assert!(request.campaign.split_invocation.is_none());
    let error = compile(r#"["toy:scale", {"model": "toy:ridge"}]"#).unwrap_err();
    assert!(
        error.to_string().contains("a model needs targets"),
        "{error}"
    );
}
