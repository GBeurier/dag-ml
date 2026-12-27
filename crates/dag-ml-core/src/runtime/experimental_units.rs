use super::*;

/// The signed entry of the graph that names the independent unit of each training row.
pub(crate) const EXPERIMENTAL_UNIT: &str = "experimental_unit";

/// Explicit statistical units, signed independently of physical row and splitter identities.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExperimentalUnits {
    schema_version: u32,
    sample_ids: Vec<SampleId>,
    independent_unit_ids: Vec<String>,
    fit_influence_policy: FitInfluencePolicy,
    task_type: String,
    target_names: Vec<String>,
    target_values: Vec<Vec<Option<f64>>>,
}

pub(crate) fn experimental_units(plan: &ExecutionPlan) -> Result<Option<ExperimentalUnits>> {
    plan.graph_plan
        .graph
        .metadata
        .get(EXPERIMENTAL_UNIT)
        .map(|value| {
            serde_json::from_value(value.clone()).map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "invalid experimental_unit contract: {error}"
                ))
            })
        })
        .transpose()
}

/// The weight of each row of one fit when each unit counts once: 1/n for a unit that has n of
/// these rows. The rows are those that enter the fit, after the filters and the copies: the
/// weights of a unit then have the sum 1.
pub fn equal_unit_weights<T: Ord>(units: &[T]) -> Vec<f64> {
    let mut rows = BTreeMap::<&T, usize>::new();
    for unit in units {
        *rows.entry(unit).or_default() += 1;
    }
    units.iter().map(|unit| 1.0 / rows[unit] as f64).collect()
}

/// Whether a step before the model learns from the training rows.
fn fits_apart(node: &NodePlan) -> bool {
    matches!(
        node.fit_scope,
        crate::controller::ControllerFitScope::FoldTrain
            | crate::controller::ControllerFitScope::FullTrain
    )
}

fn takes_no_weights(node: &NodePlan) -> DagMlError {
    DagMlError::RuntimeValidation(format!(
        "`{}` learns from the training rows, and its controller `{}` takes no sample weights: a unit with several rows would count several times",
        node.node_id, node.controller_id
    ))
}

struct ExperimentalUnitRows<'a> {
    positions: BTreeMap<&'a SampleId, usize>,
    availability: Option<(&'a PredictionAvailability, BTreeMap<&'a SampleId, usize>)>,
}

impl<'a> ExperimentalUnitRows<'a> {
    fn new(
        positions: BTreeMap<&'a SampleId, usize>,
        availability: Option<&'a PredictionAvailability>,
    ) -> Self {
        Self {
            positions,
            availability: availability.map(|signed| (signed, signed.positions())),
        }
    }

    fn position(&self, id: &SampleId) -> Result<usize> {
        self.positions.get(id).copied().ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "experimental-unit scope contains foreign sample `{id}`"
            ))
        })
    }

    fn present(&self, source: Option<&str>, id: &SampleId) -> Result<bool> {
        match (&self.availability, source) {
            (Some((signed, positions)), Some(source)) => {
                signed.present_with_positions(source, id, positions)
            }
            _ => Ok(true),
        }
    }
}

impl ExperimentalUnits {
    fn validate(&self) -> Result<BTreeMap<&SampleId, usize>> {
        let positions = self
            .sample_ids
            .iter()
            .enumerate()
            .map(|(index, id)| (id, index))
            .collect::<BTreeMap<_, _>>();
        if self.schema_version != 1
            || self.sample_ids.is_empty()
            || self.sample_ids.len() != self.independent_unit_ids.len()
            || positions.len() != self.sample_ids.len()
            || self
                .independent_unit_ids
                .iter()
                .any(|id| id.trim().is_empty())
            || self.fit_influence_policy != FitInfluencePolicy::EqualSampleInfluence
            || !matches!(self.task_type.as_str(), "regression" | "classification")
            || self.target_names.is_empty()
            || self.target_names.iter().any(|name| name.trim().is_empty())
            || self.target_names.iter().collect::<BTreeSet<_>>().len() != self.target_names.len()
            || self.target_values.len() != self.sample_ids.len()
            || self.target_values.iter().any(|row| {
                row.len() != self.target_names.len()
                    || row.iter().flatten().any(|value| !value.is_finite())
            })
        {
            return Err(DagMlError::RuntimeValidation(
                "invalid signed experimental-unit identities/targets".into(),
            ));
        }
        if self.task_type == "classification"
            && (self.target_names.len() != 1
                || self.target_values.iter().any(|row| row[0].is_none()))
        {
            return Err(DagMlError::RuntimeValidation(
                "experimental-unit classification requires complete mono-y".into(),
            ));
        }
        for unit in &self.independent_unit_ids {
            crate::ids::GroupId::new(unit.clone())?;
        }
        let mut truth = BTreeMap::<(&str, usize), f64>::new();
        for (unit, row) in self.independent_unit_ids.iter().zip(&self.target_values) {
            for (target, value) in row.iter().enumerate() {
                if let Some(value) = value {
                    if truth
                        .insert((unit, target), *value)
                        .is_some_and(|previous| previous != *value)
                    {
                        return Err(DagMlError::RuntimeValidation(format!(
                            "independent unit `{unit}` has conflicting observed targets for `{}`: give one value to all its rows, or name it in `groups`, whose rows stay together and can have different values",
                            self.target_names[target]
                        )));
                    }
                }
            }
        }
        Ok(positions)
    }

    fn validate_fold_set(&self, rows: &ExperimentalUnitRows<'_>, folds: &FoldSet) -> Result<()> {
        folds.validate()?;
        if self.task_type == "classification" {
            let mut seen = BTreeSet::new();
            if folds
                .folds
                .iter()
                .flat_map(|fold| fold.validation_sample_ids.iter())
                .any(|id| !seen.insert(id))
            {
                return Err(DagMlError::RuntimeValidation("independent-unit classification requires disjoint native validation folds; overlapping label-feature averages are unsupported".into()));
            }
        }
        for fold in &folds.folds {
            let train = fold
                .train_sample_ids
                .iter()
                .map(|id| {
                    rows.position(id)
                        .map(|position| &self.independent_unit_ids[position])
                })
                .collect::<Result<BTreeSet<_>>>()?;
            for id in &fold.validation_sample_ids {
                if train.contains(&self.independent_unit_ids[rows.position(id)?]) {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "fold `{}` leaks an independent unit between training and validation",
                        fold.fold_id
                    )));
                }
            }
        }
        Ok(())
    }

    fn selected_positions(
        &self,
        rows: &ExperimentalUnitRows<'_>,
        node: &NodePlan,
        source: Option<&str>,
        scope: &[SampleId],
    ) -> Result<Vec<usize>> {
        let mut selected = Vec::new();
        for id in scope {
            let position = rows.position(id)?;
            if rows.present(source, id)? && self.target_values[position].iter().any(Option::is_some)
            {
                selected.push(position);
            }
        }
        if selected.is_empty() {
            return Err(DagMlError::RuntimeValidation(format!(
                "model `{}` has no observed independent-unit fit rows",
                node.node_id
            )));
        }
        for target in 0..self.target_names.len() {
            if !selected
                .iter()
                .any(|position| self.target_values[*position][target].is_some())
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "model `{}` has no observed rows for target `{}`",
                    node.node_id, self.target_names[target]
                )));
            }
        }
        if self.task_type == "classification" {
            let class_bits = |value: f64| if value == 0.0 { 0 } else { value.to_bits() };
            let classes = self
                .target_values
                .iter()
                .map(|row| class_bits(row[0].expect("validated class target")))
                .collect::<BTreeSet<_>>();
            let observed = selected
                .iter()
                .map(|position| {
                    class_bits(self.target_values[*position][0].expect("validated class target"))
                })
                .collect::<BTreeSet<_>>();
            if classes.len() < 2 || observed != classes {
                return Err(DagMlError::RuntimeValidation(
                    "independent-unit training scope is missing a declared class".into(),
                ));
            }
        }
        Ok(selected)
    }

    fn validate_scored_scope(
        &self,
        rows: &ExperimentalUnitRows<'_>,
        source: Option<&str>,
        scope: &[SampleId],
    ) -> Result<()> {
        let mut present = Vec::new();
        for id in scope {
            if rows.present(source, id)? {
                present.push(rows.position(id)?);
            }
        }
        if present.is_empty() && source.is_some() {
            return Ok(());
        } // no genuine raw prediction block
        for column in 0..self.target_names.len() {
            if !present
                .iter()
                .any(|position| self.target_values[*position][column].is_some())
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "independent-unit scored native scope has no observed target `{}`",
                    self.target_names[column]
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn fit_task(
        &self,
        plan: &ExecutionPlan,
        node: &NodePlan,
        data_views: &BTreeMap<String, DataProviderViewSpec>,
        prediction_inputs: &BTreeMap<String, PredictionInputSpec>,
    ) -> Result<FitInfluenceTask> {
        let mut nodes = plan.graph_plan.graph.nodes.iter();
        let is_model =
            nodes.any(|one| one.id == node.node_id && matches!(one.kind, NodeKind::Model));
        if !is_model && !fits_apart(node) {
            return Ok(FitInfluenceTask::default());
        }
        let positions = self.validate()?;
        if !node
            .controller_capabilities
            .contains(&ControllerCapability::SupportsSampleWeights)
        {
            return Err(takes_no_weights(node));
        }
        let scope = data_views
            .values()
            .filter(|view| {
                matches!(
                    view.partition,
                    DataRequestPartition::FoldTrain
                        | DataRequestPartition::FullTrain
                        | DataRequestPartition::AllObservations
                )
            })
            .filter_map(|view| view.sample_ids.as_ref())
            .find(|ids| !ids.is_empty())
            .or_else(|| {
                prediction_inputs
                    .values()
                    .find(|input| {
                        matches!(
                            input.partition,
                            PredictionPartition::Validation | PredictionPartition::Train
                        )
                    })
                    .map(|input| &input.sample_ids)
            });
        let scope = match scope {
            Some(scope) => scope,
            // A step on the target reads no rows here: the model fits it, with its own weights.
            None if !is_model => return Ok(FitInfluenceTask::default()),
            None => {
                return Err(DagMlError::RuntimeValidation(
                    "experimental-unit FIT has no authoritative training row scope".into(),
                ))
            }
        };
        // The controller weighs the copies of a row with their unit when it has them: see
        // `equal_unit_weights`.
        let originals = scope.iter().filter(|id| !is_generated_sample_id(id));
        let scope = originals.cloned().collect::<Vec<_>>();
        let availability = prediction_availability(plan)?;
        let source = availability_source(plan, &node.node_id)?;
        let rows = ExperimentalUnitRows::new(positions, availability.as_ref());
        // A step before the model reads no target: it learns from every row that it has.
        let positions = if is_model {
            self.selected_positions(&rows, node, source, &scope)?
        } else {
            let mut present = Vec::new();
            for id in &scope {
                if rows.present(source, id)? {
                    present.push(rows.position(id)?);
                }
            }
            present
        };
        let units = positions
            .iter()
            .map(|position| self.independent_unit_ids[*position].clone())
            .collect::<Vec<_>>();
        let mut target_counts = BTreeMap::<(&str, usize), usize>::new();
        for (position, unit) in positions.iter().zip(&units) {
            for (target, value) in self.target_values[*position].iter().enumerate() {
                if value.is_some() {
                    *target_counts.entry((unit, target)).or_default() += 1;
                }
            }
        }
        let task = FitInfluenceTask {
            requested_policy: FitInfluencePolicy::EqualSampleInfluence,
            effective_policy: FitInfluencePolicy::EqualSampleInfluence,
            mechanism: FitInfluenceMechanism::SampleWeights,
            row_weights: equal_unit_weights(&units),
            fit_sample_ids: positions
                .iter()
                .map(|position| self.sample_ids[*position].clone())
                .collect(),
            independent_unit_ids: units.clone(),
            target_names: if is_model {
                self.target_names.clone()
            } else {
                Vec::new()
            },
            // Per-target regression fitting also needs this matrix when a
            // particular native fold/source intersection is fully observed.
            target_row_weights: (is_model && self.task_type == "regression").then(|| {
                positions
                    .iter()
                    .zip(&units)
                    .map(|(position, unit)| {
                        self.target_values[*position]
                            .iter()
                            .enumerate()
                            .map(|(target, value)| {
                                if value.is_some() {
                                    1.0 / target_counts[&(unit.as_str(), target)] as f64
                                } else {
                                    0.0
                                }
                            })
                            .collect()
                    })
                    .collect()
            }),
            warnings: Vec::new(),
        };
        task.validate()?;
        Ok(task)
    }

    /// The training rows, each with its unit.
    pub(crate) fn names(&self) -> impl Iterator<Item = (&SampleId, &str)> {
        let units = self.independent_unit_ids.iter().map(String::as_str);
        self.sample_ids.iter().zip(units)
    }

    pub(crate) fn class_labels(&self) -> Option<Vec<f64>> {
        (self.task_type == "classification").then(|| {
            let mut labels = self
                .target_values
                .iter()
                .map(|row| row[0].expect("validated class labels"))
                .collect::<Vec<_>>();
            labels.sort_by(f64::total_cmp);
            labels.dedup();
            labels
        })
    }

    pub(crate) fn validate_relations(&self, relations: &SampleRelationSet) -> Result<()> {
        let key = crate::policy::AggregationGroupingKey::RelationMetadata {
            key: "independent_unit_id".into(),
        };
        let index = key.index(relations)?;
        for (id, unit) in self.sample_ids.iter().zip(&self.independent_unit_ids) {
            if index.group_for_sample(id)?.as_str() != unit {
                return Err(DagMlError::RuntimeValidation(
                    "relation independent units differ from the signed training descriptor".into(),
                ));
            }
        }
        Ok(())
    }
    pub(crate) fn validate_test_cohort(&self, cohort: &crate::data::PredictCohort) -> Result<()> {
        cohort.validate()?;
        if cohort.role != crate::data::PredictCohortRole::ExternalTest {
            return Err(DagMlError::RuntimeValidation(
                "independent-unit CV test authority has a wrong role".into(),
            ));
        }
        let key = crate::policy::AggregationGroupingKey::RelationMetadata {
            key: "independent_unit_id".into(),
        };
        let train = self
            .independent_unit_ids
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        let index = key.index(&cohort.relations)?;
        for id in &cohort.physical_sample_ids {
            let unit = index.group_for_sample(id)?;
            if train.contains(unit.as_str()) {
                return Err(DagMlError::RuntimeValidation(
                    "independent unit leaks between Train and external Test".into(),
                ));
            }
        }
        Ok(())
    }
}

impl ExecutionPlan {
    pub(crate) fn validate_experimental_units(&self) -> Result<()> {
        let Some(units) = experimental_units(self)? else {
            if self.campaign.aggregation_policy.grouping_key.is_some()
                || self.node_plans.values().any(|node| {
                    node.shape_plan
                        .as_ref()
                        .is_some_and(|shape| shape.aggregation_policy.grouping_key.is_some())
                })
            {
                return Err(DagMlError::RuntimeValidation(
                    "independent-unit grouping requires a signed experimental_unit descriptor"
                        .into(),
                ));
            }
            return Ok(());
        };
        let positions = units.validate()?;
        let availability = prediction_availability(self)?;
        let rows = ExperimentalUnitRows::new(positions, availability.as_ref());
        if let Some((availability, positions)) = &rows.availability {
            if availability.target_names != units.target_names {
                return Err(DagMlError::RuntimeValidation(
                    "independent-unit targets differ from availability contract".into(),
                ));
            }
            for (index, id) in units.sample_ids.iter().enumerate() {
                let position = positions.get(id).copied().ok_or_else(|| {
                    DagMlError::RuntimeValidation(
                        "independent-unit sample absent from availability".into(),
                    )
                })?;
                if availability.target_validity_masks[position]
                    .iter()
                    .zip(&units.target_values[index])
                    .any(|(valid, value)| *valid != value.is_some())
                {
                    return Err(DagMlError::RuntimeValidation(
                        "independent-unit target mask differs from availability".into(),
                    ));
                }
                if availability
                    .sample_labels
                    .as_ref()
                    .is_some_and(|labels| labels[position] != units.target_values[index][0])
                {
                    return Err(DagMlError::RuntimeValidation(
                        "independent-unit class labels differ from availability".into(),
                    ));
                }
            }
        }
        let policy = &self.campaign.aggregation_policy;
        let expected_key = crate::policy::AggregationGroupingKey::RelationMetadata {
            key: "independent_unit_id".into(),
        };
        if policy.grouping_key.as_ref() != Some(&expected_key)
            || policy.aggregation_level != PredictionLevel::Group
            || policy.selection_metric_level != PredictionLevel::Group
            || policy.method
                != if units.task_type == "classification" {
                    crate::policy::AggregationMethod::Vote
                } else {
                    crate::policy::AggregationMethod::Mean
                }
        {
            return Err(DagMlError::RuntimeValidation(
                "experimental-unit scoring requires the explicit native Group policy".into(),
            ));
        }
        if let Some(folds) = &self.fold_set {
            // The search of one fold has the rows of this fold only.
            units.validate_fold_set(&rows, folds)?;
        }
        let nested = nested_stacking_campaign_plans(self)?;
        for campaign in &nested {
            for outer in &campaign.outer_scopes {
                units.validate_fold_set(&rows, &outer.inner.inner_fold_set)?;
            }
            if let Some(refit) = &campaign.refit_fold_set {
                units.validate_fold_set(&rows, refit)?;
            }
        }
        for graph_node in &self.graph_plan.graph.nodes {
            let node = &self.node_plans[&graph_node.id];
            if graph_node.kind != NodeKind::Model {
                if fits_apart(node)
                    && !node
                        .controller_capabilities
                        .contains(&ControllerCapability::SupportsSampleWeights)
                {
                    return Err(takes_no_weights(node));
                }
                continue;
            }
            if units.task_type == "classification"
                && graph_node
                    .metadata
                    .get("nirs4all_prediction_output")
                    .and_then(serde_json::Value::as_str)
                    == Some("proba")
                && !(availability
                    .as_ref()
                    .is_some_and(|availability| availability.class_labels.is_some())
                    && availability_source(self, &node.node_id)?.is_some())
            {
                return Err(DagMlError::RuntimeValidation("independent-unit classification cannot score a legacy probability-only prediction projection".into()));
            }
            if !node
                .controller_capabilities
                .contains(&ControllerCapability::SupportsSampleWeights)
            {
                return Err(takes_no_weights(node));
            }
            if node.shape_plan.as_ref().is_some_and(|shape| {
                shape.aggregation_policy.grouping_key.is_some()
                    || shape.aggregation_policy.aggregation_level != PredictionLevel::Sample
            }) {
                return Err(DagMlError::RuntimeValidation(
                    "independent-unit scoring must not alter sample-keyed model/OOF features"
                        .into(),
                ));
            }
            let source = availability_source(self, &node.node_id)?;
            units.selected_positions(&rows, node, source, &units.sample_ids)?;
            if let Some(folds) = &self.fold_set {
                for fold in &folds.folds {
                    units.selected_positions(&rows, node, source, &fold.train_sample_ids)?;
                    units.validate_scored_scope(&rows, source, &fold.validation_sample_ids)?;
                }
            }
            for campaign in &nested {
                if campaign.base_node_ids.contains(&node.node_id) {
                    for outer in &campaign.outer_scopes {
                        for fold in &outer.inner.inner_fold_set.folds {
                            units.selected_positions(
                                &rows,
                                node,
                                source,
                                &fold.train_sample_ids,
                            )?;
                        }
                    }
                    if let Some(refit) = &campaign.refit_fold_set {
                        for fold in &refit.folds {
                            units.selected_positions(
                                &rows,
                                node,
                                source,
                                &fold.train_sample_ids,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
