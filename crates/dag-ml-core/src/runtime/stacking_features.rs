//! Scheduler-owned coordinates for stacking controllers. Values stay in the
//! original prediction inputs, including availability and target metadata.
use super::*;
use crate::graph::NodeSpec;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StackingDelivery {
    Oof,
    Outer,
    Test,
    Refit,
    Predict,
}

impl StackingDelivery {
    fn partition(self) -> PredictionPartition {
        match self {
            Self::Oof | Self::Outer => PredictionPartition::Validation,
            Self::Test | Self::Refit => PredictionPartition::Test,
            Self::Predict => PredictionPartition::Final,
        }
    }

    pub(crate) fn from_input(key: &str, source: &PredictionInputSpec) -> Result<Self> {
        let prefix = format!("{}.{}", source.producer_node, source.source_port);
        match key.strip_prefix(&prefix) {
            Some("") => Ok(Self::Oof),
            Some(":outer") => Ok(Self::Outer),
            Some(":test") => Ok(Self::Test),
            Some(":refit") => Ok(Self::Refit),
            Some(":predict") => Ok(Self::Predict),
            Some(suffix) => Err(DagMlError::RuntimeValidation(format!(
                "stacking input `{key}` has unsupported suffix `{suffix}`"
            ))),
            None => Err(DagMlError::RuntimeValidation(format!(
                "stacking input `{key}` does not match its producer `{prefix}`"
            ))),
        }
    }

    pub(crate) fn suffix(self) -> &'static str {
        match self {
            Self::Oof => "",
            Self::Outer => ":outer",
            Self::Test => ":test",
            Self::Refit => ":refit",
            Self::Predict => ":predict",
        }
    }
}

/// A selected model in the exact summation order of the fitted branch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StackingMember {
    pub producer_node: NodeId,
    pub source_port: String,
    pub target_names: Vec<String>,
}

/// The actual within-branch operation, before any column projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StackingReduction {
    pub aggregate: String,
    pub members: Vec<StackingMember>,
    /// Unnormalised weights aligned with members. No weights means the
    /// scheduler used a plain mean, including when no score was usable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Vec<f64>>,
}

/// What the selectors of a stack keep of its prediction inputs.
#[derive(Default)]
pub(crate) struct StackingSelection {
    /// The means within a branch, by unsuffixed input key.
    pub(crate) reductions: BTreeMap<String, StackingReduction>,
    /// The unsuffixed input keys in column order, when the selectors decide it.
    pub(crate) order: Option<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StackingSource {
    /// Exact key in NodeTask.prediction_inputs.
    pub key: String,
    /// Row coordinates in first-source sample order. Empty denotes identity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub row_indices: Vec<usize>,
    /// None selects the complete prediction vector, in its declared order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub column: Option<usize>,
    /// Only virtual branch outputs have a reduction to replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reduction: Option<StackingReduction>,
}

/// Inputs in canonical unsuffixed producer/port order for a single delivery.
pub type DeliveryInputs<'a> = BTreeMap<&'a str, &'a PredictionInputSpec>;

/// Resolve the phase's typed deliveries without cloning prediction buffers.
/// A fitted node receives exactly the same sources on its off-fold deliveries.
pub fn stacking_deliveries<'a>(
    node: &NodeId,
    phase: &Phase,
    inputs: &'a BTreeMap<String, PredictionInputSpec>,
) -> Result<BTreeMap<StackingDelivery, DeliveryInputs<'a>>> {
    use StackingDelivery::*;
    let invalid = |why: &str| {
        DagMlError::OofValidation(format!(
            "stacking node `{node}` in {}: {why}",
            phase.as_str()
        ))
    };
    let allowed: &[StackingDelivery] = match phase {
        Phase::FitCv => &[Oof, Outer, Test],
        Phase::Refit => &[Oof, Refit],
        Phase::Predict => &[Predict],
        _ => return Err(invalid("unexpected stacking phase")),
    };
    let mut groups = BTreeMap::<_, DeliveryInputs>::new();
    for (key, source) in inputs {
        let delivery = StackingDelivery::from_input(key, source)?;
        if !allowed.contains(&delivery) {
            return Err(invalid("unexpected stacking delivery"));
        }
        let base = &key[..key.len() - delivery.suffix().len()];
        groups.entry(delivery).or_default().insert(base, source);
    }
    let first = groups
        .get(&allowed[0])
        .ok_or_else(|| invalid("missing primary stacking delivery"))?;
    if *phase == Phase::FitCv && !groups.contains_key(&Outer) {
        return Err(invalid("missing outer validation delivery"));
    }
    for (&delivery, group) in &groups {
        if group.keys().ne(first.keys()) {
            return Err(invalid("source set changed across stacking deliveries"));
        }
        // Controllers bind the rest of each delivery to this same cohort.
        if matches!(delivery, Test | Refit) {
            let train: BTreeSet<_> = first.values().next().unwrap().sample_ids.iter().collect();
            let ids = &group.values().next().unwrap().sample_ids;
            if ids.iter().any(|id| train.contains(id)) {
                return Err(invalid("test delivery overlaps stacking fit samples"));
            }
        }
        for (base, source) in group {
            let original = first[base];
            if source.producer_node != original.producer_node
                || source.source_port != original.source_port
                || source.prediction_width != original.prediction_width
                || source.target_names != original.target_names
                || source.source_presence.is_some() != original.source_presence.is_some()
            {
                return Err(invalid("feature schema changed across stacking deliveries"));
            }
            if source.target_names.iter().collect::<BTreeSet<_>>().len()
                != source.target_names.len()
            {
                return Err(invalid("duplicate prediction column name"));
            }
        }
    }
    Ok(groups)
}

/// Materialize complete numeric columns in the requesting provider's row order.
/// This API uses canonical producer order. Consumers of an explicit ordered
/// layout must follow `NodeTask.stacking_features` instead. Masked features
/// require a controller with an explicit availability policy.
pub fn dense_stacking_matrix(
    node: &NodeId,
    delivery: StackingDelivery,
    sources: &DeliveryInputs<'_>,
    sample_ids: &[SampleId],
) -> Result<NumericMatrix> {
    let inputs = sources.values().copied().collect::<Vec<_>>();
    let permutations = prediction_row_indices(node, &inputs, sample_ids, delivery.partition())?;
    let overflow =
        || DagMlError::OofValidation(format!("stacking matrix size overflow at `{node}`"));
    let mut cols = 0usize;
    for input in &inputs {
        if input.source_presence.is_some() {
            return Err(DagMlError::OofValidation(format!(
                "dense stacking node `{node}` cannot consume masked sources"
            )));
        }
        if !input.unit_ids.is_empty()
            && (input.unit_ids.len() != input.sample_ids.len()
                || input.unit_ids.iter().zip(&input.sample_ids).any(
                    |(unit, sample)| !matches!(unit, PredictionUnitId::Sample(id) if id == sample),
                ))
        {
            return Err(DagMlError::OofValidation(format!(
                "stacking node `{node}` has inconsistent sample and unit IDs"
            )));
        }
        cols = cols
            .checked_add(input.prediction_width)
            .ok_or_else(overflow)?;
    }
    let rows = sample_ids.len();
    let mut values = Vec::with_capacity(rows.checked_mul(cols).ok_or_else(overflow)?);
    for row in 0..rows {
        for (input, indices) in inputs.iter().zip(&permutations) {
            let at = indices.get(row).copied().unwrap_or(row);
            values.extend_from_slice(&input.values[at]);
        }
    }
    Ok(NumericMatrix { rows, cols, values })
}

fn ordered_keys<'a>(
    node: &NodeSpec,
    nodes: &[NodeSpec],
    inputs: &DeliveryInputs<'a>,
    selected: Option<&[String]>,
) -> Result<Vec<&'a str>> {
    let invalid = || {
        DagMlError::OofValidation(format!(
            "stacking node `{}` requires exactly one input per declared prediction source",
            node.id
        ))
    };
    if let Some(order) = selected.filter(|order| order.len() == inputs.len()) {
        let key = |key: &String| inputs.get_key_value(key.as_str()).map(|(&key, _)| key);
        return order.iter().map(|k| key(k).ok_or_else(invalid)).collect();
    }
    let Some(order) = node.metadata.get("prediction_source_order") else {
        if node.metadata.contains_key("stacking_branch_order") {
            return Err(invalid());
        }
        // Sort by the complete unsuffixed key, even for prefix-related IDs.
        return Ok(inputs.keys().copied().collect());
    };
    let mut ordered: Vec<NodeId> = serde_json::from_value(order.clone()).map_err(|_| invalid())?;
    if let Some(value) = node.metadata.get("stacking_branch_order") {
        let branches: Vec<String> = serde_json::from_value(value.clone()).map_err(|_| invalid())?;
        let mut selected = BTreeMap::new();
        for spec in inputs.values() {
            let branch = nodes
                .iter()
                .find(|n| n.id == spec.producer_node)
                .and_then(|n| n.metadata.get("dsl_branch"))
                .and_then(serde_json::Value::as_str)
                .ok_or_else(invalid)?;
            if !ordered.contains(&spec.producer_node)
                || selected.insert(branch, &spec.producer_node).is_some()
            {
                return Err(invalid());
            }
        }
        ordered = branches
            .iter()
            .map(|b| selected.remove(b.as_str()).cloned().ok_or_else(invalid))
            .collect::<Result<_>>()?;
    }
    let ports: BTreeMap<NodeId, String> = node
        .metadata
        .get("prediction_source_ports")
        .map(|v| serde_json::from_value(v.clone()))
        .transpose()
        .map_err(|_| invalid())?
        .unwrap_or_default();
    if ordered.len() != inputs.len()
        || ordered.iter().collect::<BTreeSet<_>>().len() != ordered.len()
    {
        return Err(invalid());
    }
    ordered
        .iter()
        .map(|id| {
            let port = ports.get(id).map(String::as_str).unwrap_or("oof");
            let key = format!("{id}.{port}");
            inputs
                .get_key_value(key.as_str())
                .map(|(&key, _)| key)
                .ok_or_else(invalid)
        })
        .collect()
}

fn check_cohort(
    node: &NodeId,
    delivery: StackingDelivery,
    ids: &[SampleId],
    expected: &[SampleId],
) -> Result<()> {
    if ids != expected
        && (ids.len() != expected.len()
            || ids.iter().collect::<BTreeSet<_>>() != expected.iter().collect::<BTreeSet<_>>())
    {
        return Err(DagMlError::OofValidation(format!(
            "stacking node `{node}` {delivery:?} inputs disagree with the scheduled sample set"
        )));
    }
    Ok(())
}

pub(crate) fn stacking_features_for_task(
    plan: &ExecutionPlan,
    node_plan: &NodePlan,
    inputs: &BTreeMap<String, PredictionInputSpec>,
    scope: &PhaseScope,
    resources: &PhaseScopeResources<'_>,
    selection: StackingSelection,
) -> Result<BTreeMap<StackingDelivery, Vec<StackingSource>>> {
    use StackingDelivery::*;
    let nodes = &plan.graph_plan.graph.nodes;
    let node = nodes
        .iter()
        .find(|n| n.id == node_plan.node_id)
        .expect("validated node plan");
    let Some(profile) = node.metadata.get("stacking_features") else {
        return Ok(BTreeMap::new());
    };
    let invalid = |reason: &str| {
        DagMlError::OofValidation(format!(
            "stacking node `{}` in {}: {reason}",
            node.id,
            scope.phase.as_str()
        ))
    };
    if !matches!(node.kind, NodeKind::Model | NodeKind::PredictionJoin) || profile != "ordered_v1" {
        return Err(invalid("unsupported stacking feature profile"));
    }
    let project = match node.metadata.get("stacking_column_projection") {
        None => false,
        Some(value) if value == "binary_second_multiclass_first" => true,
        Some(_) => return Err(invalid("unsupported stacking column projection")),
    };
    if !matches!(scope.phase, Phase::FitCv | Phase::Refit | Phase::Predict) {
        return Ok(BTreeMap::new());
    }
    let groups = stacking_deliveries(&node.id, &scope.phase, inputs)?;
    let first = &groups[&if scope.phase == Phase::Predict {
        Predict
    } else {
        Oof
    }];
    let keys = ordered_keys(node, nodes, first, selection.order.as_deref())?;
    let primary_ids = &first[keys[0]].sample_ids;
    if scope.phase == Phase::FitCv {
        let nested = resources
            .nested_stacking
            .as_ref()
            .filter(|n| n.meta_node_id == &node.id)
            .ok_or_else(|| invalid("nested fold scope required for training"))?;
        let fold = nested
            .parent_fold_set
            .folds
            .iter()
            .find(|f| Some(&f.fold_id) == scope.fold_id.as_ref())
            .ok_or_else(|| invalid("unknown parent fold"))?;
        check_cohort(&node.id, Oof, primary_ids, &fold.train_sample_ids)?;
        let outer = groups
            .get(&Outer)
            .and_then(|g| g.get(keys[0]))
            .ok_or_else(|| invalid("missing outer validation delivery"))?;
        check_cohort(
            &node.id,
            Outer,
            &outer.sample_ids,
            &fold.validation_sample_ids,
        )?;
    } else if scope.phase == Phase::Refit {
        let refit = plan.refit_sample_ids();
        let expected = resources
            .fold_set_override
            .map(|f| f.sample_ids.as_slice())
            .or(refit.as_deref())
            .or_else(|| plan.fold_set.as_ref().map(|f| f.sample_ids.as_slice()))
            .ok_or_else(|| invalid("missing refit universe"))?;
        check_cohort(&node.id, Oof, primary_ids, expected)?;
    }
    let mut features = BTreeMap::new();
    for (&delivery, group) in &groups {
        let sources: Vec<_> = keys.iter().map(|key| group[key]).collect();
        let ids = &sources[0].sample_ids;
        let permutations = prediction_row_indices(&node.id, &sources, ids, delivery.partition())?;
        let mut refs = Vec::with_capacity(keys.len());
        for ((key, source), row_indices) in keys.iter().zip(sources).zip(permutations) {
            if project && source.source_presence.is_some() {
                return Err(invalid(
                    "masked inputs cannot be projected as class probabilities",
                ));
            }
            let column = (project && source.prediction_width > 1)
                .then_some(usize::from(source.prediction_width == 2));
            refs.push(StackingSource {
                key: format!("{key}{}", delivery.suffix()),
                row_indices,
                column,
                reduction: selection.reductions.get(*key).cloned(),
            });
        }
        features.insert(delivery, refs);
    }
    Ok(features)
}
