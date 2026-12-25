//! The nirs4all `exclude` step: one filter, or several judged on the same rows.

use super::*;

/// Node parameter of an `exclude` step with several filters. Its value is a
/// [`CombinedFilters`].
pub const COMBINED_FILTERS_PARAM: &str = "combined_filters_v1";

/// Which rows several filters remove together.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterMode {
    /// The rows that one filter or more flags.
    #[default]
    Any,
    /// The rows that every filter flags.
    All,
}

/// A filter beside the operator of the node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CombinedFilter {
    pub operator: serde_json::Value,
    pub params: BTreeMap<String, serde_json::Value>,
}

/// The filters that a controller applies with the operator of the node. Each
/// one learns from the rows that enter the step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CombinedFilters {
    pub mode: FilterMode,
    pub filters: Vec<CombinedFilter>,
}

impl CombinedFilters {
    /// The filters beside the operator of a node, if it has any.
    pub fn of(params: &BTreeMap<String, serde_json::Value>) -> Result<Option<Self>> {
        params
            .get(COMBINED_FILTERS_PARAM)
            .map(|value| {
                Self::deserialize(value).map_err(|error| {
                    DagMlError::GraphValidation(format!("`{COMBINED_FILTERS_PARAM}`: {error}"))
                })
            })
            .transpose()
    }
}

impl FilterMode {
    /// Join what two filters keep: `true` is a kept row.
    pub fn join(self, keep: &mut [bool], other: &[bool]) {
        debug_assert_eq!(keep.len(), other.len());
        for (keep, other) in keep.iter_mut().zip(other) {
            *keep = match self {
                Self::Any => *keep && *other,
                Self::All => *keep || *other,
            };
        }
    }
}

impl CompatDslLowerer {
    pub(crate) fn lower_exclude_step(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        path: &str,
    ) -> Result<PipelineDslOperatorStep> {
        let invalid = |detail: &str| DagMlError::GraphValidation(format!("{path}: {detail}"));
        let mut object = object.clone();
        let mode = match object.shift_remove("mode") {
            None | Some(serde_json::Value::Null) => FilterMode::default(),
            Some(mode) => FilterMode::deserialize(&mode)
                .map_err(|_| invalid(&format!("`mode` must be `any` or `all`, got {mode}")))?,
        };
        let filters = match &object["exclude"] {
            serde_json::Value::Array(filters) => filters.clone(),
            filter => vec![filter.clone()],
        };
        let Some((first, others)) = filters.split_first() else {
            return Err(invalid("`exclude` needs at least one filter"));
        };
        if !others.is_empty() && object.contains_key("params") {
            return Err(invalid(
                "write the `params` of each filter of `exclude` beside its class",
            ));
        }
        let mut step =
            self.compat_operator_step(Some(&object), "exclude", first, None, None, path)?;
        if !others.is_empty() {
            let combined = CombinedFilters {
                mode,
                filters: others
                    .iter()
                    .map(|filter| CombinedFilter {
                        operator: filter.clone(),
                        params: BTreeMap::new(),
                    })
                    .collect(),
            };
            step.params
                .insert(COMBINED_FILTERS_PARAM.into(), serde_json::json!(combined));
        }
        Ok(step)
    }
}
