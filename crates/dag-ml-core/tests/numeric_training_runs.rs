//! Training runs with controllers that fit real, small models.
//!
//! The leakage tests change the features and the target of one row and train
//! again. A fold that excludes this row must keep every fitted state, every
//! selected column and every prediction of the other rows, bit for bit. The row
//! sets of the folds are computed here from the declared split, not from what
//! the runtime delivers.

use dag_ml_core::cv_refit::{compile_cv_refit_campaign, execute_cv_refit, CvRefitCampaign};
use dag_ml_core::Relations;
use dag_ml_core::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

const ROWS: usize = 12;

type Rows = BTreeMap<SampleId, Vec<f64>>;
/// Phase, node, variant and fold of one controller call.
type Scope = (Phase, NodeId, Option<VariantId>, Option<FoldId>);

/// The predictions of one controller call, by partition.
type Predictions = BTreeMap<(Scope, String), Rows>;

fn id(text: impl AsRef<str>) -> SampleId {
    SampleId::new(text.as_ref()).unwrap()
}

fn cohort_rows() -> Vec<SampleId> {
    (0..ROWS).map(|row| id(format!("s{row:02}"))).collect()
}

/// Feature rows and targets of the training cohort `s*` and the external test
/// cohort `t*`.
#[derive(Clone)]
struct World {
    x: Rows,
    y: BTreeMap<SampleId, f64>,
}

impl World {
    fn new() -> Self {
        let mut names = cohort_rows();
        names.extend([id("t0"), id("t1")]);
        let mut x = Rows::new();
        let mut y = BTreeMap::new();
        for (row, name) in names.into_iter().enumerate() {
            let t = row as f64;
            let features = vec![(1.3 * t).sin() * 3.0, (0.7 * t + 1.0).cos() * 2.0, t / 4.0];
            let noise = (2.9 * t).sin() * 0.4;
            y.insert(
                name.clone(),
                1.0 + 2.0 * features[0] - features[1] + 0.5 * features[2] + noise,
            );
            x.insert(name, features);
        }
        Self { x, y }
    }

    fn perturbed(&self, row: &SampleId) -> Self {
        let mut world = self.clone();
        let features = world.x.get_mut(row).unwrap();
        features[0] += 7.0;
        features[1] -= 5.0;
        features[2] *= -3.0;
        *world.y.get_mut(row).unwrap() -= 11.0;
        world
    }
}

/// What a controller learned from its fit rows.
#[derive(Clone, Debug, PartialEq)]
struct Fit {
    state: Vec<f64>,
    columns: Vec<String>,
}

#[derive(Default)]
struct Lab {
    tables: Mutex<Vec<Rows>>,
    fits: Mutex<BTreeMap<Scope, Fit>>,
    predictions: Mutex<Predictions>,
}

/// Ridge regression with an intercept, by the normal equations.
fn ridge(x: &[Vec<f64>], y: &[f64], alpha: f64) -> Vec<f64> {
    let width = x[0].len() + 1;
    let mut system = vec![vec![0.0; width + 1]; width];
    for (row, target) in x.iter().zip(y) {
        let row = row.iter().copied().chain([1.0]).collect::<Vec<_>>();
        for (line, left) in system.iter_mut().zip(&row) {
            for (cell, right) in line.iter_mut().zip(row.iter().chain([target])) {
                *cell += left * right;
            }
        }
    }
    for (index, line) in system.iter_mut().enumerate().take(width - 1) {
        line[index] += alpha;
    }
    for pivot in 0..width {
        let line = system[pivot].clone();
        for (index, other) in system.iter_mut().enumerate() {
            if index != pivot {
                let factor = other[pivot] / line[pivot];
                for (cell, value) in other.iter_mut().zip(&line) {
                    *cell -= factor * value;
                }
            }
        }
    }
    (0..width)
        .map(|row| system[row][width] / system[row][row])
        .collect()
}

fn apply(weights: &[f64], row: &[f64]) -> f64 {
    weights
        .iter()
        .zip(row.iter().chain([&1.0]))
        .map(|(weight, value)| weight * value)
        .sum()
}

struct Operator {
    id: ControllerId,
    lab: Arc<Lab>,
    world: World,
}

impl Operator {
    fn publish(&self, rows: Rows) -> HandleRef {
        let mut tables = self.lab.tables.lock().unwrap();
        tables.push(rows);
        HandleRef {
            handle: tables.len() as u64,
            kind: HandleKind::Data,
            owner_controller: self.id.clone(),
        }
    }

    fn table(&self, handle: &HandleRef) -> Rows {
        match handle.kind {
            HandleKind::Data => self.lab.tables.lock().unwrap()[handle.handle as usize - 1].clone(),
            _ => self.world.x.clone(),
        }
    }

    /// The target of a row; a generated row has the target of its origin.
    fn target(&self, row: &SampleId) -> f64 {
        *self.world.y.get(row).unwrap_or_else(|| {
            let origin = self.world.y.keys().find(|origin| {
                let node = NodeId::new("aug:p").unwrap();
                &generated_sample_id(&node, origin, None, 0).unwrap() == row
            });
            &self.world.y[origin.expect("generated row without origin")]
        })
    }

    fn remember(&self, scope: &Scope, state: Vec<f64>, columns: Vec<String>) {
        let fit = Fit { state, columns };
        let earlier = self
            .lab
            .fits
            .lock()
            .unwrap()
            .insert(scope.clone(), fit.clone());
        assert!(
            earlier.is_none_or(|earlier| earlier == fit),
            "two fits of {scope:?} differ"
        );
    }
}

fn mean(rows: &Rows, ids: &[SampleId]) -> Vec<f64> {
    (0..3)
        .map(|column| ids.iter().map(|id| rows[id][column]).sum::<f64>() / ids.len() as f64)
        .collect()
}

impl RuntimeController for Operator {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let node = &task.node_plan;
        let scope: Scope = (
            task.phase,
            node.node_id.clone(),
            task.variant_id.clone(),
            task.fold_id.clone(),
        );
        let mut params = node.params.clone();
        if let Some(variant) = &task.variant {
            params = variant.effective_params_for_node(&node.node_id, &params)?;
        }
        let view = |key: &str| {
            task.data_views
                .get(key)
                .and_then(|view| view.sample_ids.clone())
        };
        let table = task
            .input_handles
            .get("x")
            .or_else(|| task.input_handles.get("data:x"))
            .map(|handle| self.table(handle));
        let mut result: NodeResult = serde_json::from_value(json!({
            "node_id": node.node_id,
            "lineage": {
                "record_id": format!("lineage:{}:{}:{}:{}", node.node_id, task.phase.as_str(),
                    task.variant_id.as_ref().map_or("base", VariantId::as_str),
                    task.fold_id.as_ref().map_or("full", FoldId::as_str)),
                "run_id": task.run_id, "node_id": node.node_id, "phase": task.phase,
                "controller_id": self.id, "controller_version": node.controller_version,
                "variant_id": task.variant_id, "fold_id": task.fold_id,
                "params_fingerprint": node.params_fingerprint, "seed": task.seed
            }
        }))?;
        match node.kind {
            NodeKind::Transform => {
                let rows = table.expect("transform input");
                let center = mean(&rows, &view("data:x").expect("fit view"));
                self.remember(&scope, center.clone(), Vec::new());
                let centered = rows
                    .into_iter()
                    .map(|(id, row)| (id, row.iter().zip(&center).map(|(v, c)| v - c).collect()))
                    .collect();
                result
                    .outputs
                    .insert("x_out".into(), self.publish(centered));
            }
            NodeKind::Augmentation => {
                // Each fit row gives one row shifted towards the fit mean.
                let mut rows = table.expect("augmentation input");
                let origins = view("data:x").expect("fit view");
                let center = mean(&rows, &origins);
                self.remember(&scope, center.clone(), Vec::new());
                for origin in &origins {
                    let row = rows[origin].iter().zip(&center);
                    let row = row.map(|(v, c)| 0.8 * v + 0.2 * c).collect();
                    rows.insert(generated_sample_id(&node.node_id, origin, None, 0)?, row);
                }
                result.outputs.insert("x_out".into(), self.publish(rows));
                result.lineage.fit_observation = Some(FitObservation::SampleAugmentation {
                    generated_count: origins.len(),
                    mixing: None,
                    origins: None,
                });
            }
            NodeKind::MixedJoin => {
                let features = task
                    .input_handles
                    .values()
                    .find(|handle| handle.kind == HandleKind::Data)
                    .map(|handle| self.table(handle))
                    .expect("feature input");
                let matrix = task.prediction_feature_matrix.as_ref().expect("OOF matrix");
                self.remember(&scope, Vec::new(), matrix.columns.clone());
                let mut rows = Rows::new();
                for matrix in [
                    Some(matrix),
                    task.prediction_feature_off_fold_matrix.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    for (id, values) in matrix.sample_ids.iter().zip(&matrix.values) {
                        let mut row = features[id].clone();
                        row.extend(values);
                        rows.insert(id.clone(), row);
                    }
                }
                result.outputs.insert("x_out".into(), self.publish(rows));
            }
            NodeKind::Model => self.model(task, &scope, &params, table, view, &mut result)?,
            ref other => panic!("unexpected node kind {other:?}"),
        }
        Ok(result)
    }
}

impl Operator {
    fn model(
        &self,
        task: &NodeTask,
        scope: &Scope,
        params: &BTreeMap<String, Value>,
        table: Option<Rows>,
        view: impl Fn(&str) -> Option<Vec<SampleId>>,
        result: &mut NodeResult,
    ) -> Result<()> {
        let node = &task.node_plan;
        let place = task.fold_id.as_ref().map_or("full", FoldId::as_str);
        if params.get("fails_in") == Some(&json!(place)) {
            return Err(DagMlError::operator_failure(
                "no fit\n  at line 3",
                "ValueError: no fit\n  at line 3",
            ));
        }
        // A stacking model reads one column per source, under a suffix that
        // names the rows: none for the fit rows.
        let stacked = |suffix: &str| {
            let inputs = task
                .prediction_inputs
                .iter()
                .filter(|(key, _)| key.ends_with(&format!(".oof{suffix}")))
                .map(|(_, input)| input)
                .collect::<Vec<_>>();
            let ids = inputs.first()?.sample_ids.clone();
            let rows = ids
                .iter()
                .map(|id| {
                    let cell = |input: &&PredictionInputSpec| {
                        let row = input.sample_ids.iter().position(|other| other == id);
                        input.values[row.unwrap()][0]
                    };
                    (id.clone(), inputs.iter().map(cell).collect())
                })
                .collect::<Rows>();
            Some((ids, rows))
        };
        let surface = |data: &str, stack: &str| match &table {
            Some(rows) => view(data).map(|ids| (ids, rows.clone())),
            None => stacked(stack),
        };
        let (fit_ids, fit_rows) = surface("data:x", "").expect("fit rows");
        let columns = params.get("columns").map(|value| {
            serde_json::from_value::<Vec<usize>>(value.clone()).expect("column numbers")
        });
        let design = |row: &Vec<f64>| match &columns {
            Some(columns) => columns.iter().map(|column| row[*column]).collect(),
            None => row.clone(),
        };
        let x = fit_ids
            .iter()
            .map(|id| design(&fit_rows[id]))
            .collect::<Vec<_>>();
        // A classifier learns whether the target is positive and predicts a probability, or the
        // class itself.
        let classify = params.contains_key("classify");
        let decide = params.get("classify") == Some(&json!("label"));
        let observed = |id: &SampleId| match self.target(id) {
            target if classify => f64::from(target > 0.0),
            target => target,
        };
        let y = fit_ids.iter().map(observed).collect::<Vec<_>>();
        let weights = ridge(&x, &y, params["alpha"].as_f64().unwrap());
        let sources = task.prediction_inputs.iter();
        let sources = sources
            .filter(|(key, _)| key.ends_with(".oof"))
            .map(|(_, input)| input.producer_node.to_string())
            .collect();
        self.remember(scope, weights.clone(), sources);
        let predict = |row: &[f64]| match apply(&weights, row) {
            value if classify => value.clamp(0.0, 1.0),
            value => value,
        };

        let mut surfaces = Vec::new();
        if task.phase == Phase::FitCv {
            let validation = surface("data:x:validation", ":outer").expect("validation rows");
            surfaces.push((PredictionPartition::Validation, validation));
            if let Some(test) = surface("data:x:test", ":test") {
                surfaces.push((PredictionPartition::Test, test));
            }
        } else {
            surfaces.push((
                PredictionPartition::Final,
                (fit_ids.clone(), fit_rows.clone()),
            ));
            if let Some(test) = surface("data:x:test", ":refit") {
                surfaces.push((PredictionPartition::Test, test));
            }
        }
        for (partition, (ids, rows)) in surfaces {
            // Generated rows are never predicted.
            let ids = ids
                .into_iter()
                .filter(|id| self.world.y.contains_key(id))
                .collect::<Vec<_>>();
            let mut values = ids
                .iter()
                .map(|id| match params.contains_key("perfect") {
                    true => vec![self.target(id)],
                    false => vec![predict(&design(&rows[id]))],
                })
                .collect::<Vec<_>>();
            if params.get("not_finite_in") == Some(&json!(place)) {
                values[0][0] = f64::NAN;
            }
            let name = format!("{partition:?}");
            self.lab.predictions.lock().unwrap().insert(
                (scope.clone(), name.clone()),
                ids.iter().cloned().zip(values.clone()).collect(),
            );
            if decide || classify && partition == PredictionPartition::Validation {
                let distribution = |row: &Vec<f64>| vec![1.0 - row[0], row[0]];
                result
                    .classification_probabilities
                    .push(ClassificationProbabilityBlock {
                        producer_node: node.node_id.clone(),
                        producer_port: None,
                        partition: partition.clone(),
                        fold_id: task.fold_id.clone(),
                        sample_ids: ids.clone(),
                        class_labels: vec![0.0, 1.0],
                        values: values.iter().map(distribution).collect(),
                        point_is_class_label: decide,
                    });
            }
            let values = if decide {
                let label = |row: &Vec<f64>| vec![f64::from(row[0] > 0.5)];
                values.iter().map(label).collect()
            } else {
                values
            };
            result.predictions.push(PredictionBlock {
                prediction_id: Some(format!("{}:{name}", result.lineage.record_id)),
                producer_node: node.node_id.clone(),
                producer_port: None,
                partition,
                fold_id: task.fold_id.clone(),
                sample_ids: ids.clone(),
                values: values.into(),
                target_names: vec!["y".into()],
            });
            result.regression_targets.push(RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                values: ids.iter().map(|id| vec![observed(id)]).collect(),
                unit_ids: ids.into_iter().map(PredictionUnitId::Sample).collect(),
                target_names: vec!["y".into()],
            });
        }
        result.outputs.insert(
            "oof".into(),
            HandleRef {
                handle: 1,
                kind: HandleKind::Prediction,
                owner_controller: self.id.clone(),
            },
        );
        if task.phase == Phase::Refit {
            let artifact: ArtifactRef = serde_json::from_value(json!({
                "id": format!("artifact:{}", node.node_id), "kind": "ridge",
                "controller_id": self.id, "size_bytes": 8
            }))?;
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
        }
        Ok(())
    }
}

struct Provider(ExternalDataPlanEnvelope);

impl RuntimeDataProvider for Provider {
    fn materialize(&self, _request: &DataMaterializationRequest) -> Result<HandleRef> {
        Ok(HandleRef {
            handle: 1,
            kind: HandleKind::Data,
            owner_controller: ControllerId::new("controller:data").unwrap(),
        })
    }
    fn make_view(&self, _request: &DataViewRequest) -> Result<HandleRef> {
        Ok(HandleRef {
            handle: 1,
            kind: HandleKind::DataView,
            owner_controller: ControllerId::new("controller:data").unwrap(),
        })
    }
    fn coordinator_relations(&self, _binding: &DataBinding) -> Result<Option<Relations>> {
        Ok(self.0.coordinator_relations.clone())
    }
    fn cv_test_cohort(&self, _binding: &DataBinding) -> Result<Option<PredictCohort>> {
        Ok(self.0.predict_cohort.clone())
    }
}

fn relations(rows: &[SampleId], partition: &str) -> Relations {
    let records = rows
        .iter()
        .map(|row| {
            json!({"observation_id": row, "sample_id": row, "tags": [format!("partition:{partition}")]})
        })
        .collect::<Vec<_>>();
    serde_json::from_value(json!({ "records": records })).unwrap()
}

fn envelope() -> ExternalDataPlanEnvelope {
    let train = relations(&cohort_rows(), "train");
    let test = PredictCohort::from_relations(
        PredictCohortRole::ExternalTest,
        relations(&[id("t0"), id("t1")], "test"),
        vec!["y".into()],
        "3".repeat(64),
        Some("4".repeat(64)),
    )
    .unwrap();
    serde_json::from_value(json!({
        "schema_version": 2,
        "schema_fingerprint": "1".repeat(64),
        "plan_fingerprint": "2".repeat(64),
        "relation_fingerprint": train.fingerprint().unwrap(),
        "coordinator_relations": train,
        "predict_cohort": test
    }))
    .unwrap()
}

fn manifests() -> ControllerRegistry {
    let port = |name: &str, kind: &str| {
        json!({"name": name, "kind": kind, "cardinality": "one",
               "representation": (kind == "data").then_some("tabular_numeric")})
    };
    let mut registry = ControllerRegistry::new();
    for (kind, inputs, outputs, capabilities) in [
        (
            "transform",
            json!([port("x", "data")]),
            json!([port("x_out", "data")]),
            json!(["deterministic"]),
        ),
        (
            "augmentation",
            json!([port("x", "data")]),
            json!([port("x_out", "data")]),
            json!(["deterministic", "appends_samples"]),
        ),
        (
            "mixed_join",
            json!([]),
            json!([port("x_out", "data")]),
            json!(["deterministic", "consumes_oof_predictions"]),
        ),
        (
            "model",
            json!([port("x", "data")]),
            json!([port("oof", "prediction")]),
            json!([
                "deterministic",
                "emits_predictions",
                "consumes_oof_predictions",
                "emits_artifacts",
                "stateful"
            ]),
        ),
    ] {
        let manifest: ControllerManifest = serde_json::from_value(json!({
            "controller_id": format!("controller:{kind}"), "controller_version": "1",
            "operator_kind": kind, "priority": 0,
            "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
            "input_ports": inputs, "output_ports": outputs, "data_requirements": null,
            "capabilities": capabilities, "fit_scope": "fold_train",
            "rng_policy": "uses_core_seed", "artifact_policy": "serializable"
        }))
        .unwrap();
        registry.register(manifest).unwrap();
    }
    registry
}

/// Three outer folds; fold `k` validates every third row.
fn outer_folds() -> FoldSet {
    let rows = cohort_rows();
    let folds = (0..3)
        .map(|fold| {
            let part = |held: bool| {
                rows.iter()
                    .enumerate()
                    .filter(|(row, _)| (row % 3 == fold) == held)
                    .map(|(_, id)| id.clone())
                    .collect::<Vec<_>>()
            };
            json!({"fold_id": format!("fold{fold}"), "train_sample_ids": part(false),
                   "validation_sample_ids": part(true)})
        })
        .collect::<Vec<_>>();
    serde_json::from_value(json!({"id": "outer", "sample_ids": rows, "folds": folds})).unwrap()
}

fn recipe(steps: Value, data_nodes: &[&str]) -> String {
    let envelope = envelope();
    let bindings = data_nodes
        .iter()
        .map(|node| {
            json!({"node_id": node, "input_name": "x", "request_id": "x",
                "schema_fingerprint": envelope.schema_fingerprint,
                "plan_fingerprint": envelope.plan_fingerprint,
                "relation_fingerprint": envelope.relation_fingerprint,
                "output_representation": "tabular_numeric", "require_relations": true,
                "view_policy": {"include_refit_test_view": true}})
        })
        .collect::<Vec<_>>();
    json!({"id": "leakage", "root_seed": 7, "inner_cv": inner_cv(), "data_bindings": bindings,
        "split_invocation": {"id": "split", "fold_set": outer_folds()}, "steps": steps})
    .to_string()
}

fn inner_cv() -> NestedCvSpec {
    serde_json::from_value(json!({"kind": "kfold", "n_splits": 2})).unwrap()
}

/// Branch `p` augments its fit rows and has two models; branch `q` centers.
fn prediction_branches() -> Vec<Value> {
    let ridge = |id: &str, params: Value| {
        json!({"kind": "model", "id": id,
               "operator": {"type": "Ridge"}, "params": params})
    };
    vec![
        json!({"id": "p", "metadata": {"retain_model_predictions": true}, "steps": [
            {"kind": "augmentation", "id": "aug:p", "operator": {"type": "Shrink"},
             "shape": {"fit_rows": "fold_train", "predict_rows": "fold_validation",
                "augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"}}},
            ridge("model:p1", json!({"columns": [1], "alpha": 0.1})),
            ridge("model:p2", json!({"columns": [2], "alpha": 0.1}))
        ]}),
        json!({"id": "q", "steps": [
            {"kind": "transform", "id": "center:q", "operator": {"type": "Center"}},
            ridge("model:q", json!({"columns": [0], "alpha": 0.5}))
        ]}),
    ]
}

/// Out-of-fold predictions and centered features, joined for one model. The
/// inner scores select one of the two models of branch `p`.
fn mixed_recipe() -> String {
    let mut branches = prediction_branches();
    branches.push(json!({"id": "x", "steps": [
        {"kind": "transform", "id": "center:x", "operator": {"type": "Center"}}]}));
    recipe(
        json!([
            {"kind": "branch", "mode": "duplication", "branches": branches},
            {"kind": "merge", "id": "join", "merge_mode": "mixed", "output_as": "features",
             "include_original_data": false, "on_missing": "error",
             "selectors": [{"branch": "p", "select": "best", "metric": "rmse"},
                           {"branch": "q", "select": "all", "metric": "rmse"}],
             "metadata": {"feature_branches": ["x"], "prediction_feature_execution": "native_oof_v1",
                          "stacking_oof_execution": "nested_oof_v1"}},
            {"kind": "model", "id": "model:final", "operator": {"type": "Ridge"},
             "params": {"alpha": 0.2}}
        ]),
        &["aug:p", "center:q", "center:x"],
    )
}

fn stacking_recipe() -> String {
    recipe(
        json!([
            {"kind": "branch", "mode": "duplication", "branches": prediction_branches()},
            {"kind": "merge_model", "id": "model:final", "operator": {"type": "Ridge"},
             "include_original_data": false, "merge_mode": "predictions",
             "metadata": {"stacking_oof_execution": "nested_oof_v1",
                          "stacking_refit_oof": "partitioned_inner_v1"},
             "params": {"alpha": 0.2}}
        ]),
        &["aug:p", "center:q"],
    )
}

/// One augmented model with a sweep that the outer scores decide.
fn sweep_recipe() -> String {
    let mut steps = prediction_branches()[0]["steps"].as_array().unwrap()[..1].to_vec();
    steps.push(
        json!({"kind": "model", "id": "model:final", "operator": {"type": "Ridge"},
        "variants": [{"label": "one", "params": {"alpha": 0.1, "columns": [1]}},
                     {"label": "other", "params": {"alpha": 0.1, "columns": [2]}},
                     {"label": "both", "params": {"alpha": 0.1, "columns": [1, 2]}}]}),
    );
    recipe(json!(steps), &["aug:p"])
}

struct Run {
    fits: BTreeMap<Scope, Fit>,
    predictions: Predictions,
    /// The chosen variant, the mixed columns and every validation score.
    selection: Value,
}

/// Train, then refit the `top_k` best variants.
fn execute(recipe: &str, world: &World, top_k: usize) -> Result<(Arc<Lab>, Value)> {
    run(
        compile_cv_refit_campaign(recipe, envelope(), &manifests())?,
        world,
        top_k,
    )
}

fn run(campaign: CvRefitCampaign, world: &World, top_k: usize) -> Result<(Arc<Lab>, Value)> {
    let lab = Arc::new(Lab::default());
    let mut controllers = RuntimeControllerRegistry::new();
    for kind in ["transform", "augmentation", "mixed_join", "model"] {
        controllers
            .register(Box::new(Operator {
                id: ControllerId::new(format!("controller:{kind}")).unwrap(),
                lab: lab.clone(),
                world: world.clone(),
            }))
            .unwrap();
    }
    let run = execute_cv_refit(
        &campaign,
        &controllers,
        &Provider(envelope()),
        RegressionMetricKind::Rmse,
        None,
        true,
        top_k,
        7,
    )?;
    Ok((lab, run.payload))
}

fn train(recipe: &str, world: &World) -> Run {
    let (lab, payload) = execute(recipe, world, 1).unwrap();
    let validation = payload["scores"]["reports"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|report| report["partition"] == "validation")
        .cloned()
        .collect::<Vec<_>>();
    assert!(!validation.is_empty());
    let fits = lab.fits.lock().unwrap().clone();
    let predictions = lab.predictions.lock().unwrap().clone();
    Run {
        fits,
        predictions,
        selection: json!([
            payload["selected_refit_variant_ids"],
            payload["mixed_columns"],
            validation
        ]),
    }
}

/// The rows that each fold may fit on, from the declared split alone.
fn training_rows() -> BTreeMap<FoldId, BTreeSet<SampleId>> {
    let outer = outer_folds();
    let everyone = FoldAssignment {
        fold_id: FoldId::new("stacking.refit").unwrap(),
        train_sample_ids: cohort_rows(),
        validation_sample_ids: Vec::new(),
        metadata: BTreeMap::new(),
    };
    let mut rows = BTreeMap::new();
    for fold in outer.folds.iter().chain([&everyone]) {
        let parent = fold
            .train_sample_ids
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>();
        let inner = inner_cv()
            .build_inner_fold_set(fold, &BTreeMap::new())
            .unwrap();
        for inner in inner.folds {
            let train = inner.train_sample_ids.into_iter().collect::<BTreeSet<_>>();
            assert!(train.is_subset(&parent) && train.len() < parent.len());
            rows.insert(inner.fold_id, train);
        }
        rows.insert(fold.fold_id.clone(), parent);
    }
    rows
}

/// Assert that folds without `row` learn and predict the same, and return the
/// nodes whose fit changed in the folds that do contain it.
fn assert_unseen(base: &Run, changed: &Run, row: &SampleId) -> BTreeSet<NodeId> {
    let training = training_rows();
    let sees = |scope: &Scope| match &scope.3 {
        Some(fold) => training
            .get(fold)
            .unwrap_or_else(|| panic!("undeclared fold {fold}"))
            .contains(row),
        None => row.as_str().starts_with('s'),
    };
    let mut reacted = BTreeSet::new();
    for (scope, fit) in &base.fits {
        if !sees(scope) {
            assert_eq!(
                fit, &changed.fits[scope],
                "{row} reached the fit of {scope:?}"
            );
        } else if changed.fits.get(scope) != Some(fit) {
            reacted.insert(scope.1.clone());
        }
    }
    for (key, predictions) in &base.predictions {
        if sees(&key.0) {
            continue;
        }
        for (id, values) in predictions {
            if id != row {
                assert_eq!(
                    values, &changed.predictions[key][id],
                    "{row} reached the prediction of {id} in {key:?}"
                );
            }
        }
    }
    reacted
}

/// A graph that never fits outside a fold cannot hide a leak from the loops.
fn assert_covers(run: &Run, nodes: &[&str]) {
    for node in nodes {
        let node = NodeId::new(*node).unwrap();
        for fold in ["fold0", "fold1", "fold2"] {
            assert!(
                run.fits.keys().any(|(phase, other, _, id)| {
                    *phase == Phase::FitCv
                        && other == &node
                        && id.as_ref().is_some_and(|id| id.as_str() == fold)
                }),
                "{node} has no fit in {fold}"
            );
        }
        assert!(run
            .fits
            .keys()
            .any(|scope| scope.0 == Phase::Refit && scope.1 == node));
    }
}

/// Perturb rows of both cohorts. With `selects`, the recipe contains a
/// choice that some training rows must be able to change.
fn check(recipe: &str, nodes: &[&str], selects: bool) {
    let world = World::new();
    let base = train(recipe, &world);
    assert_covers(&base, nodes);
    let learners = nodes
        .iter()
        .map(|node| NodeId::new(*node).unwrap())
        .collect::<BTreeSet<_>>();
    let mut selected = BTreeSet::new();
    // One row for each pair of an outer fold and an inner fold.
    for row in [0, 1, 2, 9, 10, 11].map(|row| cohort_rows()[row].clone()) {
        let changed = train(recipe, &world.perturbed(&row));
        let reacted = assert_unseen(&base, &changed, &row);
        // The perturbation is large enough to show in every learner. The join
        // learns only its column order, which need not change for each row.
        assert!(reacted.is_subset(&learners));
        let still = learners.difference(&reacted).collect::<Vec<_>>();
        assert!(
            still.iter().all(|node| node.as_str() == "join"),
            "{row}: {still:?}"
        );
        // The chosen variant and the models that the refit joins.
        selected.insert(format!("{} {}", changed.selection[0], changed.selection[1]));
    }
    for row in [id("t0"), id("t1")] {
        let changed = train(recipe, &world.perturbed(&row));
        assert!(assert_unseen(&base, &changed, &row).is_empty());
        assert_eq!(base.selection, changed.selection, "{row}");
        let moved = base
            .predictions
            .iter()
            .filter(|(key, values)| {
                values
                    .get(&row)
                    .is_some_and(|value| value != &changed.predictions[key][&row])
            })
            .count();
        assert!(moved > 0, "{row} is never predicted");
    }
    if selects {
        assert!(
            selected.len() > 1,
            "no perturbation changes the selection: {selected:?}"
        );
    }
}

#[test]
fn held_out_rows_do_not_reach_nested_stacking_with_augmentation() {
    check(
        &stacking_recipe(),
        &[
            "aug:p",
            "model:p1",
            "model:p2",
            "center:q",
            "model:q",
            "model:final",
        ],
        false,
    );
}

#[test]
fn held_out_rows_do_not_reach_mixed_joins_with_augmentation() {
    let nodes = [
        "aug:p",
        "model:p1",
        "model:p2",
        "center:q",
        "model:q",
        "center:x",
        "join",
        "model:final",
    ];
    check(&mixed_recipe(), &nodes, true);
}

#[test]
fn held_out_rows_do_not_reach_a_sweep_with_augmentation() {
    check(&sweep_recipe(), &["aug:p", "model:final"], true);
}

/// Published releases order exact ties by the text of the variant ID.
#[test]
fn equal_scores_rank_the_variants_by_their_id() {
    // `tag` changes the variant identity, not the model.
    let variants = (1..=5)
        .map(|tag| json!({"label": format!("v{tag}"), "params": {"tag": tag}}))
        .collect::<Vec<_>>();
    let recipe = recipe(
        json!([{"kind": "model", "id": "model:final", "operator": {"type": "Ridge"},
                "params": {"alpha": 0.2}, "variants": variants}]),
        &["model:final"],
    );
    let (_, payload) = execute(&recipe, &World::new(), 5).unwrap();
    let catalog = payload["variant_catalog"].as_array().unwrap();
    let mut ids = catalog
        .iter()
        .map(|variant| variant["variant_id"].as_str().unwrap())
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert_eq!(ids.len(), 5);
    assert_eq!(payload["selected_refit_variant_ids"], json!(ids));
}

/// The run times every controller call, under the variant that it belongs to.
#[test]
fn a_sweep_times_the_folds_of_each_variant_and_the_refits() {
    let (lab, payload) = execute(&sweep_recipe(), &World::new(), 2).unwrap();
    let calls = payload["node_timings"].as_array().unwrap();
    let count = |phase: &str, variant: &Value| {
        calls
            .iter()
            .filter(|call| call["phase"] == phase && call["variant_id"] == *variant)
            .count()
    };
    let refits = payload["selected_refit_variant_ids"].as_array().unwrap();
    assert_eq!(refits.len(), 2);
    let variants = payload["variant_catalog"].as_array().unwrap();
    assert_eq!(variants.len(), 3);
    let folds = count("FIT_CV", &variants[0]["variant_id"]);
    assert!(folds > 0);
    for variant in variants {
        let variant = &variant["variant_id"];
        // An augmentation and a model.
        assert_eq!(count("FIT_CV", variant), folds);
        let nodes = if refits.contains(variant) { 2 } else { 0 };
        assert_eq!(count("REFIT", variant), nodes);
    }
    assert_eq!(calls.len(), 3 * folds + 4);
    // Each call is listed once.
    assert_eq!(calls.len(), lab.fits.lock().unwrap().len());
}

/// No regression model reports a log loss. The models then count equally, as in version 0.12.1.
#[test]
fn a_weighted_mean_without_any_score_is_refused() {
    let recipe = |aggregate: &str, metric: &str| {
        recipe(
            json!([
                {"kind": "branch", "mode": "duplication", "branches": prediction_branches()},
                {"kind": "merge_model", "id": "model:final", "operator": {"type": "Ridge"},
                 "params": {"alpha": 0.2}, "include_original_data": false,
                 "merge_mode": "predictions",
                 "selectors": [{"branch": "p", "select": "all", "metric": metric,
                                "aggregate": aggregate}],
                 "metadata": {"stacking_oof_execution": "nested_oof_v1",
                              "stacking_refit_oof": "partitioned_inner_v1"}}
            ]),
            &["aug:p", "center:q"],
        )
    };
    let world = World::new();
    let error = execute(&recipe("weighted_mean", "log_loss"), &world, 1)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("weighted_mean has no validation `log_loss` for model"),
        "{error}"
    );
    let final_models = |aggregate: &str, metric: &str| {
        let (lab, _) = execute(&recipe(aggregate, metric), &world, 1).unwrap();
        let fits = lab.fits.lock().unwrap();
        let states = fits
            .iter()
            .filter(|((_, node, _, _), _)| node.as_str() == "model:final")
            .map(|(_, fit)| fit.state.clone())
            .collect::<Vec<_>>();
        assert!(!states.is_empty());
        states
    };
    assert_ne!(
        final_models("weighted_mean", "rmse"),
        final_models("mean", "rmse")
    );
}

/// The best of two models `c1` and `c2`, chosen by `metric` for a final model.
fn selecting_stack(metric: &str, classify: Value, columns: [Value; 2]) -> String {
    let model = |id: &str, columns: &Value| {
        let mut params = json!({"columns": columns, "alpha": 0.1});
        if !classify.is_null() {
            params["classify"] = classify.clone();
        }
        json!({"kind": "model", "id": id, "operator": {"type": "Ridge"}, "params": params})
    };
    recipe(
        json!([
            {"kind": "branch", "mode": "duplication", "branches": [
                {"id": "p", "metadata": {"retain_model_predictions": true},
                 "steps": [model("model:c1", &columns[0]), model("model:c2", &columns[1])]},
                {"id": "q", "steps": [model("model:c0", &json!([0]))]}]},
            {"kind": "merge_model", "id": "model:final", "operator": {"type": "Ridge"},
             "params": {"alpha": 0.2}, "include_original_data": false,
             "merge_mode": "predictions",
             "selectors": [{"branch": "p", "select": "best", "metric": metric}],
             "metadata": {"stacking_oof_execution": "nested_oof_v1",
                          "stacking_refit_oof": "partitioned_inner_v1"}}
        ]),
        &["model:c1", "model:c2", "model:c0"],
    )
}

/// The final model reads the expected producer in each outer fold.
fn assert_selected(lab: &Lab, expected: [&str; 3], context: &str) {
    let fits = lab.fits.lock().unwrap();
    for (fold, model) in ["fold0", "fold1", "fold2"].into_iter().zip(expected) {
        let (_, fit) = fits
            .iter()
            .find(|((phase, node, _, id), _)| {
                *phase == Phase::FitCv
                    && node.as_str() == "model:final"
                    && id.as_ref().is_some_and(|id| id.as_str() == fold)
            })
            .unwrap();
        assert_eq!(fit.columns, [model], "{context} in {fold}");
    }
}

/// A recipe must name the metric of a selection. A compiled graph may leave it out: DAG-ML then ranks
/// by `rmse`, for classifiers by the error of their class numbers, as in version 0.12.1.
#[test]
fn a_stack_without_a_metric_ranks_classifiers_by_rmse() {
    // The mean RMSE of the labels in the two inner folds, computed with scikit-learn. Model `c1`
    // reads column 1: 0.7866 in each outer fold. Model `c2` reads column 2: 0.5, 0.8660, 0.8660.
    let expected = ["model:c2", "model:c1", "model:c1"];
    let recipe = selecting_stack("rmse", json!("label"), [json!([1]), json!([2])]);
    for named in [true, false] {
        let mut campaign = compile_cv_refit_campaign(&recipe, envelope(), &manifests()).unwrap();
        if !named {
            let graph = &mut campaign.plan.graph_plan.graph;
            let last = graph
                .nodes
                .iter_mut()
                .find(|node| node.id.as_str() == "model:final")
                .unwrap();
            let selector = last.metadata.get_mut("selectors").unwrap()[0]
                .as_object_mut()
                .unwrap();
            assert_eq!(selector.remove("metric"), Some(json!("rmse")));
            campaign.plan.graph_fingerprint = stable_json_fingerprint(graph).unwrap();
        }
        let (lab, payload) = run(campaign, &World::new(), 1).unwrap();
        assert_selected(&lab, expected, "rmse of the labels");
        // A saved run repeats the selection, so the reports of its folds keep the metric. The two
        // average rows take no part in a selection.
        let kept = payload["scores"]["reports"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|report| {
                report["producer_node"] == "model:c1"
                    && report["partition"] == "validation"
                    && !matches!(report["fold_id"].as_str(), Some("avg" | "w_avg"))
            })
            .collect::<Vec<_>>();
        assert!(!kept.is_empty());
        for report in kept {
            assert!(report["metrics"]["rmse"].is_f64(), "{report}");
            assert!(report["metrics"]["accuracy"].is_f64(), "{report}");
        }
    }
}

#[test]
fn a_stack_selects_its_classifiers_by_auc_or_log_loss() {
    let recipe = |metric: &str, classify: bool| {
        let classify = if classify { json!(true) } else { Value::Null };
        selecting_stack(metric, classify, [json!([1, 2]), json!([2])])
    };
    // The best mean validation score of the inner folds, computed with scikit-learn. The first
    // declared model is rarely the answer, and the two metrics differ in `fold2`.
    for (metric, expected) in [
        ("auc", ["model:c2", "model:c2", "model:c1"]),
        ("log_loss", ["model:c2", "model:c2", "model:c2"]),
    ] {
        let (lab, _) = execute(&recipe(metric, true), &World::new(), 1).unwrap();
        assert_selected(&lab, expected, metric);
        // Without probabilities the metric cannot be computed, and no model is chosen by default.
        let error = execute(&recipe(metric, false), &World::new(), 1)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains(&format!("no validation `{metric}`")),
            "{error}"
        );
    }
}

/// One model with these parameters per variant.
fn grid(variants: &[Value]) -> String {
    let variants = variants
        .iter()
        .enumerate()
        .map(|(index, params)| json!({"label": format!("v{index}"), "params": params}))
        .collect::<Vec<_>>();
    recipe(
        json!([{"kind": "model", "id": "model:final", "operator": {"type": "Ridge"},
                "params": {"alpha": 0.1}, "variants": variants}]),
        &["model:final"],
    )
}

/// The last variant is perfect in two folds, then fails. The result is the one
/// of the search without it.
#[test]
fn a_variant_that_fails_in_a_fold_is_left_out_as_a_whole() {
    let mut variants = vec![json!({"columns": [1]}), json!({"columns": [2]})];
    let (_, expected) = execute(&grid(&variants), &World::new(), 1).unwrap();
    assert!(expected.get("warnings").is_none());
    assert!(expected["scores"].get("failed_variants").is_none());

    variants.push(json!({"columns": [0], "perfect": true, "fails_in": "fold2"}));
    let (_, mut payload) = execute(&grid(&variants), &World::new(), 1).unwrap();
    let trap = payload["variant_catalog"]
        .as_array()
        .unwrap()
        .iter()
        .find(|variant| variant["choices"].to_string().contains("perfect"))
        .unwrap()
        .clone();
    assert_eq!(
        payload["scores"]["failed_variants"],
        json!([{"variant_id": trap["variant_id"], "choices": trap["choices"],
                "error": "ValueError: no fit, fold 2"}])
    );
    assert_eq!(
        payload["warnings"],
        json!(["1 of 3 variants failed and is not in the comparison: columns=[0], fails_in=\"fold2\", perfect=true (ValueError: no fit, fold 2). The best variant is chosen among the 2 that worked."])
    );
    let records = payload["variant_records"].as_array().unwrap();
    let catalog = payload["variant_catalog"].as_array().unwrap();
    assert_eq!(records.len(), 3);
    for (record, variant) in records.iter().zip(catalog) {
        assert_eq!(record["variant_id"], variant["variant_id"]);
        assert!(record["elapsed_ns"].as_u64() > Some(0));
        let failed = record["variant_id"] == trap["variant_id"];
        assert_eq!(record["status"], if failed { "failed" } else { "scored" });
        let fold = if failed { json!("fold2") } else { Value::Null };
        assert_eq!(record["failed_fold"], fold);
        let choice = variant["choices"].as_object().unwrap().values().next();
        let params = &choice.unwrap()["param_overrides"][0]["params"];
        assert_eq!(record["choices"], json!([{"params": params}]));
    }
    // The same run gives the same record.
    let (_, again) = execute(&grid(&variants), &World::new(), 1).unwrap();
    assert_eq!(again["scores"].to_string(), payload["scores"].to_string());

    assert_eq!(payload["scores"]["reports"], expected["scores"]["reports"]);
    for key in [
        "variant_catalog",
        "variant_records",
        "warnings",
        "node_timings",
        "scores",
    ] {
        payload.as_object_mut().unwrap().remove(key);
    }
    let id = trap["variant_id"].as_str().unwrap();
    assert!(!payload.to_string().contains(id));
    assert_eq!(
        payload["selected_refit_variant_ids"],
        expected["selected_refit_variant_ids"]
    );
}

/// One prediction of four is not finite. The three others give no score.
#[test]
fn a_variant_with_a_prediction_that_is_not_finite_is_left_out() {
    let bad = |place: &str| json!({"columns": [0], "perfect": true, "not_finite_in": place});
    let good = json!({"columns": [1]});
    let (_, payload) = execute(&grid(&[bad("fold1"), good.clone()]), &World::new(), 1).unwrap();
    let failed = payload["scores"]["failed_variants"].as_array().unwrap();
    assert_eq!(failed.len(), 1);
    assert_eq!(
        failed[0]["error"],
        "non-finite predictions in 1 of 4 rows, fold 1"
    );
    for report in payload["scores"]["reports"].as_array().unwrap() {
        assert_ne!(report["variant_id"], failed[0]["variant_id"]);
    }
    // One variant, or a refit, stops as before.
    for variants in [vec![bad("fold1")], vec![bad("full"), good]] {
        let error = execute(&grid(&variants), &World::new(), 1).err().unwrap();
        assert!(
            error
                .to_string()
                .contains("emitted non-finite prediction values"),
            "{error}"
        );
    }
}

#[test]
fn a_run_stops_when_nothing_is_left_to_compare_or_a_refit_fails() {
    let stop = |variants: &[Value]| {
        let error = execute(&grid(variants), &World::new(), 1).err().unwrap();
        (error.code(), error.to_string())
    };
    let fails = |column: usize, place: &str| json!({"columns": [column], "fails_in": place});
    // The first error is the result.
    let (code, text) = stop(&[fails(1, "fold1"), fails(2, "fold0")]);
    assert_eq!(code, "operator_failure");
    assert!(
        text.starts_with(
            "runtime validation failed: no fit\n  at line 3\nThis error occurred in variant `"
        ),
        "{text}"
    );
    assert!(text.contains("columns=[1]"), "{text}");
    // A single variant has nothing to be compared with.
    let (_, text) = stop(&[fails(1, "fold1")]);
    assert!(text.contains("no fit"), "{text}");
    let (code, text) = stop(&[fails(1, "full"), fails(2, "full")]);
    assert_eq!(code, "operator_failure");
    assert_eq!(text, "runtime validation failed: no fit\n  at line 3");
}
